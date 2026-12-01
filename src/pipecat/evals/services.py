#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Service constructors for the eval harness: a Pipecat service from a scenario's config mapping.

The dispatchers pick a provider by its ``service:`` name, or call a
``factory``; the per-provider builders do the rest. The built-in names are
the local, keyless services: Ollama for the judge and the persona, Kokoro for
the user's voice, Moonshine and Whisper for the bot's audio. Any other
provider is a ``factory``: a dotted path to a callable that takes the config
mapping and returns the service, so a scenario stays a description of the
test while the provider, its settings, and its key live in code. The path
resolves on ``sys.path``; ``pipecat eval`` adds the working directory, so the
module can sit beside the scenarios::

    # my_evals.py
    def judge(config):
        return OpenAILLMService(settings=OpenAILLMService.Settings(model=config["model"]))

    def voice(config):
        return CartesiaHttpTTSService(
            api_key=os.environ["CARTESIA_API_KEY"],
            settings=CartesiaHttpTTSService.Settings(voice=config["voice"]),
        )

    # in the scenario
    judge:
      eval: {factory: my_evals.judge, model: gpt-4o-mini}
    user:
      speech: {factory: my_evals.voice, voice: 71a7ad14-091c-4e8e-a314-022ece01c121}

What a factory must return: the judge's and the persona's LLM must be
OpenAI-compatible, a ``BaseOpenAILLMService`` subclass; the user's TTS must
be a local or HTTP service, since the cache around it drives ``run_tts``
directly and a WebSocket-streaming one yields nothing there; the bot's STT
must be a ``SegmentedSTTService``, such as ``DeepgramSegmentedSTTService``,
since only its transcripts can be traced to when their audio began. Provider
imports stay inside the functions, so importing this module is cheap.
"""

import asyncio
import importlib
import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import TYPE_CHECKING, Any

from loguru import logger

from pipecat.classifiers.base_classifier import BaseClassifier
from pipecat.classifiers.llm.classifier import LLMClassifier
from pipecat.services.llm_service import LLMService
from pipecat.services.stt_service import STTService
from pipecat.services.tts_service import TTSService
from pipecat.transcriptions.language import Language
from pipecat.utils.deprecation import deprecated, warn_deprecated
from pipecat.utils.types import NOT_GIVEN, NotGiven

if TYPE_CHECKING:
    from pipecat.evals.tts import CachingTTSService


def _cfg_language(cfg: dict) -> Language | NotGiven:
    """A config's optional ``language`` as a :class:`Language`; a code string is accepted too.

    Args:
        cfg: A ``user.speech`` or ``judge.transcription`` config mapping.

    Returns:
        The resolved ``Language``, or ``NOT_GIVEN`` when ``language`` is absent,
        which leaves the service's own default in place.

    Raises:
        ValueError: If ``language`` is set to a value that is not a recognized
            language code.
    """
    value = cfg.get("language")
    if value is None:
        return NOT_GIVEN
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return NOT_GIVEN
    try:
        return Language(value)
    except ValueError as e:
        raise ValueError(
            f"Unknown language {value!r} in eval speech/transcription config; "
            "expected a language code like 'zh' or a Language value."
        ) from e


def stt_service_from_config(config: dict | None) -> STTService:
    """Build the STT that transcribes the bot's audio, from a ``judge.transcription:`` mapping.

    A ``factory`` (a dotted path to a callable taking the config) builds it;
    otherwise the ``service`` name picks one, ``moonshine`` by default. A
    factory must return a ``SegmentedSTTService``, as the built-in ones are;
    the pipeline sets its sample rate.

    Args:
        config: The ``transcription`` mapping, or ``None`` for the Moonshine default.

    Returns:
        A constructed ``STTService`` (model loaded), ready to add to the pipeline.
    """
    config = config or {}

    custom = config.get("factory")
    if custom:
        module_name, _, attr = custom.rpartition(".")
        if not module_name:
            raise ValueError(f"transcription.factory must be a dotted path: {custom!r}")
        factory = getattr(importlib.import_module(module_name), attr)
        return factory(config)

    name = str(config.get("service", "moonshine")).lower()
    if name == "whisper":
        return whisper_service(config)
    if name == "moonshine":
        return moonshine_service(config)
    if name == "deepgram":
        return deepgram_service(config)

    raise ValueError(
        f"Unknown STT service: {name!r}. Known: moonshine, whisper, deepgram. "
        "For any other, set transcription.factory to a 'module.func' returning a "
        "SegmentedSTTService, such as DeepgramSegmentedSTTService."
    )


def tts_service_from_config(
    voice_cfg: dict,
    *,
    cache_dir: str | None = None,
    use_cache: bool = True,
) -> "CachingTTSService":
    """Build the user-audio TTS, wrapped in a cache, from a ``user_audio`` mapping.

    A ``factory`` (a dotted path to a callable taking the voice config) builds
    the inner service; otherwise the ``service`` name picks one, ``kokoro``.
    The wrapper synthesizes each user utterance once and reuses it across
    runs. The pipeline sets the sample rate.

    Args:
        voice_cfg: ``user_audio`` mapping — ``service`` or ``factory``, and
            ``voice``, at minimum. ``service: cartesia`` still builds a
            Cartesia HTTP TTS, with a warning.

            .. deprecated:: 1.9.0
                Use ``factory`` instead of ``service: cartesia``.
                Will be removed in 2.0.0.

        cache_dir: Where to store cached audio (see ``CachingTTSService``).
        use_cache: When False, force fresh synthesis.

    Returns:
        A configured ``CachingTTSService`` (not yet started).
    """
    # Lazy import to keep this module cheap and avoid importing the TTS stack
    # unless a scenario actually needs synthesized user audio.
    from pipecat.evals.tts import CachingTTSService, tts_cache_key

    custom = voice_cfg.get("factory")
    if custom:
        module_name, _, attr = custom.rpartition(".")
        if not module_name:
            raise ValueError(f"user_audio.factory must be a dotted path: {custom!r}")
        factory = getattr(importlib.import_module(module_name), attr)
        inner = factory(voice_cfg)
    else:
        name = str(voice_cfg.get("service", "")).lower()
        voice = str(voice_cfg.get("voice", ""))
        if not name or not voice:
            raise ValueError("user_audio config requires at least 'service' and 'voice'")
        if name == "kokoro":
            inner = kokoro_service(voice_cfg)
        elif name == "cartesia":
            warn_deprecated(
                "`user.speech.service: cartesia` is deprecated since 1.9.0 and will be "
                "removed in 2.0.0. Use `factory` instead.",
                stacklevel=2,
            )
            inner = _cartesia_service(voice_cfg)
        else:
            raise ValueError(
                f"Unknown TTS service: {name!r}. Known: kokoro. "
                "For any other, set user_audio.factory to a 'module.func' returning a TTSService."
            )

    return CachingTTSService(
        inner,
        cache_key=tts_cache_key(voice_cfg),
        cache_dir=cache_dir,
        use_cache=use_cache,
    )


def kokoro_service(voice_cfg: dict) -> TTSService:
    """Build a local Kokoro TTS service from the ``user_audio`` config.

    No API key and no per-run cost; the model is downloaded once and cached
    under ``~/.cache/pipecat/kokoro-onnx``.

    Args:
        voice_cfg: The ``user.speech`` config mapping:

            - ``voice``: Kokoro voice id (e.g. ``af_heart``).
            - ``language``: Optional language code (e.g. ``zh``) or ``Language``.
              When omitted, Kokoro keeps its own default (English). Voices are
              language-specific, so a non-English language needs a matching voice
              — ``af_heart`` speaks US English whatever the language is set to.
            - ``speed``: Optional speech rate multiplier (Kokoro accepts 0.5 to
              2.0; 1.0 is its default). Pauses scale with it too, so a faster
              rate also shortens the silences at commas.
    """
    from pipecat.services.kokoro.tts import KokoroTTSService

    settings = KokoroTTSService.Settings(
        voice=str(voice_cfg.get("voice", "")),
        language=_cfg_language(voice_cfg),
    )
    if voice_cfg.get("speed") is not None:
        settings.speed = float(voice_cfg["speed"])
    return KokoroTTSService(settings=settings)


@deprecated(
    "`cartesia_service` is deprecated since 1.9.0 and will be removed in 2.0.0. "
    "Use `user.speech.factory` instead."
)
def cartesia_service(voice_cfg: dict) -> TTSService:
    """Build a Cartesia TTS service from the ``user_audio`` config.

    .. deprecated:: 1.9.0
        Use ``user.speech.factory`` instead: a factory that constructs
        :class:`~pipecat.services.cartesia.tts.CartesiaHttpTTSService`.
        Will be removed in 2.0.0.

    Args:
        voice_cfg: The ``user.speech`` config mapping:

            - ``voice``: Cartesia voice id.
            - ``model``: Optional model (defaults to ``sonic-2``).
            - ``api_key``: Optional key (falls back to ``$CARTESIA_API_KEY``).
            - ``language``: Optional language code (e.g. ``zh``) or ``Language``.
              When omitted, Cartesia keeps its own default (English).

    Raises:
        RuntimeError: If no API key is given in the config or the environment.
    """
    return _cartesia_service(voice_cfg)


def _cartesia_service(voice_cfg: dict) -> TTSService:
    """A Cartesia HTTP TTS from a ``user.speech`` config, keyed from the config or the environment."""
    from pipecat.services.cartesia.tts import CartesiaHttpTTSService

    # Prefer an explicit api_key in the config; fall back to the env var so
    # committed scenarios don't carry secrets.
    api_key = voice_cfg.get("api_key") or os.environ.get("CARTESIA_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Cartesia API key not found — set $CARTESIA_API_KEY or user_audio.api_key"
        )

    return CartesiaHttpTTSService(
        api_key=api_key,
        settings=CartesiaHttpTTSService.Settings(
            voice=str(voice_cfg.get("voice", "")),
            model=voice_cfg.get("model") or "sonic-2",
            language=_cfg_language(voice_cfg),
        ),
    )


def whisper_service(config: dict) -> STTService:
    """Build a local Whisper STT service from the ``bot_audio`` config.

    It runs on the CPU by default, leaving the GPU to the judge and the audio
    models; transcription is off the hot path, so the latency is fine. Set
    ``device: cuda`` (and ``compute_type``) in the ``transcription`` config
    for GPU.

    Whisper's non-speech filter is disabled: it only ever hears the bot's own
    speech, and the default threshold drops correct transcriptions of TTS
    speech run to run.

    Args:
        config: The ``judge.transcription`` config mapping:

            - ``device``: ``cpu`` (default) or ``cuda``.
            - ``compute_type``: Whisper compute type (``int8`` on CPU).
            - ``model``: Optional Whisper model (left unset to use Whisper's own).
              Whisper's default is English-only, as is every ``.en`` model, so a
              non-English ``language`` needs a multilingual model here (e.g.
              ``large-v3-turbo``).
            - ``language``: Optional language code (e.g. ``es``) or ``Language``.
              When omitted, Whisper keeps its own default (English) — it does not
              auto-detect, so a non-English bot needs this set.

    Raises:
        ValueError: If ``language`` names a language the chosen model can't
            transcribe (raised by :class:`~pipecat.services.whisper.stt.WhisperSTTService`).
    """
    from pipecat.services.whisper.stt import WhisperSTTService

    device = config.get("device", "cpu")
    # int8 keeps CPU transcription reasonably fast with negligible accuracy loss;
    # the default ("default") would pick float32 on CPU, which is much slower.
    compute_type = config.get("compute_type", "int8" if device == "cpu" else "default")
    # NOT_GIVEN (not None) leaves the model unset so Whisper uses its own default.
    return WhisperSTTService(
        device=device,
        compute_type=compute_type,
        settings=WhisperSTTService.Settings(
            no_speech_prob=1.0,
            model=config.get("model", NOT_GIVEN),
            language=_cfg_language(config),
        ),
    )


def moonshine_service(config: dict) -> STTService:
    """Build a local Moonshine STT service from the ``bot_audio`` config.

    Small and fast on the CPU, and steadier than Whisper on the short
    bot-answer segments the harness transcribes.

    Args:
        config: The ``judge.transcription`` config mapping:

            - ``model``: Optional architecture, as a
              :class:`~pipecat.services.moonshine.stt.Model` or the equivalent
              string (default ``Model.SMALL_STREAMING``). Only ``base`` has
              non-English models, so a non-English ``language`` needs it, and
              raises at construction naming the models it does have if the
              pairing has none.
            - ``language``: Optional language code (e.g. ``es``) or ``Language``.
              When omitted, Moonshine keeps its own default (English).

    Prefer :func:`whisper_service` for a non-English bot: Moonshine's non-English
    models transcribe synthesized speech unreliably, returning an empty transcript
    or dropping the tail of an utterance, and an empty transcript is
    indistinguishable from a bot that said nothing.
    """
    from pipecat.services.moonshine.stt import Model, MoonshineSTTService

    return MoonshineSTTService(
        settings=MoonshineSTTService.Settings(
            model=config.get("model") or Model.SMALL_STREAMING,
            language=_cfg_language(config),
        ),
    )


def deepgram_service(config: dict) -> STTService:
    """Build a Deepgram pre-recorded-API STT service from the ``judge.transcription`` config.

    One request per segment, over an HTTP session the service owns and closes
    on cleanup.

    Args:
        config: The ``judge.transcription`` config mapping:

            - ``model``: Optional Deepgram model (default ``nova-3-general``).
            - ``language``: Optional language code (e.g. ``es``) or ``Language``.
            - ``api_key``: Optional; ``DEEPGRAM_API_KEY`` from the environment
              when omitted.

    Raises:
        ValueError: If no API key is configured.
    """
    import aiohttp

    from pipecat.services.deepgram.stt import DeepgramSegmentedSTTService

    api_key = config.get("api_key") or os.environ.get("DEEPGRAM_API_KEY")
    if not api_key:
        raise ValueError(
            "transcription service 'deepgram' needs DEEPGRAM_API_KEY in the environment "
            "or an 'api_key:' in its block"
        )

    class _DeepgramEar(DeepgramSegmentedSTTService):
        async def cleanup(self):
            await super().cleanup()
            await self._session.close()

    return _DeepgramEar(
        api_key=api_key,
        aiohttp_session=aiohttp.ClientSession(),
        settings=DeepgramSegmentedSTTService.Settings(
            model=config.get("model", NOT_GIVEN),
            language=_cfg_language(config),
        ),
    )


DEFAULT_OLLAMA_JUDGE_MODEL = "gemma4:12b"
DEFAULT_OPENAI_MODEL = "gpt-4o"

# The default judge is thinking-capable, and only its JSON verdict is ever read,
# so reasoning buys nothing while costing latency and eating into the token
# budget the verdict needs.
DEFAULT_OLLAMA_JUDGE_EXTRA = {"reasoning_effort": "none"}

# Hosts an Ollama endpoint may name and still be this machine's server.
_LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1", "0.0.0.0")

# Whether building an Ollama service first runs :func:`ensure_ollama`. The
# `pipecat eval` CLI turns it on; a library caller manages the server itself.
AUTO_START_OLLAMA = False

# Seconds to wait for a spawned `ollama serve` to answer /api/version.
OLLAMA_START_TIMEOUT_S = 10.0

# (server root, model) pairs verified this process, so one run's scenarios
# check the server once.
_OLLAMA_VERIFIED: set[tuple[str, str]] = set()


def _ollama_get(url: str, timeout: float = 2.0) -> dict | None:
    """The JSON an Ollama API route answers, or ``None`` when it cannot be reached."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError):
        return None


def ensure_ollama(base_url: str, model: str) -> None:
    """Have the local Ollama server running with ``model`` pulled, or say exactly what to do.

    A remote endpoint is left alone. A local one that does not answer is
    started with ``ollama serve``, detached and left running; the model is
    then looked up so a missing pull fails here, with the command, instead of
    inside the first judge call.

    Args:
        base_url: The service's OpenAI-compatible base URL; the Ollama API is
            at its root.
        model: The model the scenario needs.

    Raises:
        ValueError: If the server cannot be started, or ``model`` is not pulled.
    """
    parts = urllib.parse.urlsplit(base_url)
    if parts.hostname not in _LOCAL_HOSTS:
        return
    root = f"{parts.scheme}://{parts.netloc}"
    if (root, model) in _OLLAMA_VERIFIED:
        return

    if _ollama_get(f"{root}/api/version") is None:
        binary = shutil.which("ollama")
        if binary is None:
            raise ValueError(
                f"ollama is not running at {root} and no `ollama` binary was found; "
                "install it (https://ollama.com) or start the server yourself"
            )
        subprocess.Popen(
            [binary, "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        deadline = time.monotonic() + OLLAMA_START_TIMEOUT_S
        while _ollama_get(f"{root}/api/version", timeout=0.5) is None:
            if time.monotonic() > deadline:
                raise ValueError(
                    f"started `ollama serve` but {root} did not answer within "
                    f"{OLLAMA_START_TIMEOUT_S:.0f}s; start the server yourself and retry"
                )
            time.sleep(0.2)
        print("started ollama serve (left running)")

    tags = _ollama_get(f"{root}/api/tags")
    if tags is not None:
        names = {m.get("name", "") for m in tags.get("models", [])}
        if model not in names and (":" in model or f"{model}:latest" not in names):
            raise ValueError(f"model {model!r} not found in ollama — run: ollama pull {model}")
    _OLLAMA_VERIFIED.add((root, model))


def schema_rejected(error: BaseException) -> bool:
    """Whether a provider error says it cannot enforce a response schema.

    Ollama answers HTTP 501 "structured output is unavailable" for a model or
    server without it; other OpenAI-compatible servers name ``response_format``
    or ``json_schema`` in the error body.
    """
    if getattr(error, "status_code", None) == 501:
        return True
    text = str(error).lower()
    return any(s in text for s in ("structured output", "response_format", "json_schema"))


async def run_schema_inference(
    llm: LLMService[Any],
    context: Any,
    *,
    max_tokens: int,
    system_instruction: str,
    response_schema: dict[str, Any],
    timeout_s: float,
) -> str | None:
    """One-off inference under ``timeout_s``; a provider that rejects the schema answers unenforced.

    Every prompt behind this spells its JSON shape out in text and its caller
    parses leniently, so when the server refuses the enforced schema at
    request time (:func:`schema_rejected`), the same ask runs once more
    without one.

    Args:
        llm: An LLM service exposing ``run_inference()``.
        context: The :class:`LLMContext` holding the ask.
        max_tokens: Generation budget for the answer.
        system_instruction: System instruction for the call.
        response_schema: JSON schema the answer should follow.
        timeout_s: Seconds each attempt may take.

    Returns:
        The LLM's answer, or ``None`` when it generated nothing.
    """
    try:
        return await asyncio.wait_for(
            llm.run_inference(
                context=context,
                max_tokens=max_tokens,
                system_instruction=system_instruction,
                response_schema=response_schema,
            ),
            timeout_s,
        )
    except TimeoutError:
        raise
    except Exception as e:
        if not schema_rejected(e):
            raise
        logger.warning(f"{llm} rejected the response schema ({e}); asking again without it")
        return await asyncio.wait_for(
            llm.run_inference(
                context=context,
                max_tokens=max_tokens,
                system_instruction=system_instruction,
                response_schema=None,
            ),
            timeout_s,
        )


def classifier_from_config(config: dict | None, *, where: str) -> BaseClassifier:
    """Build the classifier a ``judge.eval:`` block names.

    A ``factory`` (a dotted path to a callable taking the config) builds it,
    and may return a :class:`~pipecat.classifiers.base_classifier.BaseClassifier`
    or an LLM service, which an
    :class:`~pipecat.classifiers.llm.classifier.LLMClassifier` then asks.
    Otherwise the block names an LLM, as :func:`llm_service_from_config`
    reads it, and an ``LLMClassifier`` asks that.

    Args:
        config: Mapping with a ``factory``, or the keys
            :func:`llm_service_from_config` reads. ``None`` uses all defaults.
        where: The config block's name in the file, for error messages.

    Returns:
        The configured classifier.

    Raises:
        ValueError: If ``service`` is unknown, ``factory`` is not a dotted
            path, or the factory returned neither a classifier nor an LLM
            service.
    """
    config = config or {}
    custom = config.get("factory")
    if custom:
        module_name, _, attr = custom.rpartition(".")
        if not module_name:
            raise ValueError(f"{where}.factory must be a dotted path: {custom!r}")
        built = getattr(importlib.import_module(module_name), attr)(config)
        if isinstance(built, BaseClassifier):
            return built
        if isinstance(built, LLMService):
            return LLMClassifier(llm=built)
        raise ValueError(
            f"{where}.factory {custom!r} returned {type(built).__name__}, "
            "not a BaseClassifier or an LLM service"
        )
    return LLMClassifier(llm=llm_service_from_config(config, where=where))


def llm_service_from_config(config: dict | None, *, where: str) -> LLMService[Any]:
    """Build an LLM service from a ``service:`` block, the judge's or a persona's.

    A ``factory`` (a dotted path to a callable taking the config) builds it;
    otherwise the ``service`` name picks a provider, ``ollama``, the default.

    Args:
        config: Mapping with keys ``service`` (default ``"ollama"``), ``model``,
            optional ``endpoint``, and an optional ``extra`` mapping forwarded to
            the model as top-level request parameters. ``None`` uses all defaults.
            ``service: openai`` still builds an OpenAI service, with a warning.

            .. deprecated:: 1.9.0
                Use ``factory`` instead of ``service: openai``.
                Will be removed in 2.0.0.

        where: The config block's name in the file, for error messages
            (``"judge.eval"``, ``"simulator"``).

    Returns:
        The configured LLM service.

    Raises:
        ValueError: If ``service`` is unknown or ``factory`` is not a dotted path.
    """
    config = config or {}
    custom = config.get("factory")
    if custom:
        module_name, _, attr = custom.rpartition(".")
        if not module_name:
            raise ValueError(f"{where}.factory must be a dotted path: {custom!r}")
        factory = getattr(importlib.import_module(module_name), attr)
        return factory(config)
    service_name = str(config.get("service", "ollama")).lower()
    if service_name == "ollama":
        return ollama_service(config)
    if service_name == "openai":
        warn_deprecated(
            f"`{where}.service: openai` is deprecated since 1.9.0 and will be removed in "
            "2.0.0. Use `factory` instead.",
            stacklevel=2,
        )
        return _openai_service(config)
    raise ValueError(
        f"Unknown {where} service: {service_name!r}. Known: ollama. "
        f"For any other, set {where}.factory to a 'module.func' returning an LLM service."
    )


def ollama_service(config: dict) -> LLMService[Any]:
    """Build a local Ollama LLM service from the ``judge:`` config.

    With :data:`AUTO_START_OLLAMA` on (the ``pipecat eval`` CLI turns it on),
    a local server that is not running is started first, and the model's
    presence verified, by :func:`ensure_ollama`.

    An ``extra:`` mapping goes to the model as request parameters, which is
    how ``reasoning_effort: none`` reaches a thinking model. The default
    model comes with the extras it needs; a named model gets only the extras
    asked for.
    """
    from pipecat.services.ollama.llm import OLLamaLLMService

    model = config.get("model")
    extra = config.get("extra")
    if extra is None:
        extra = dict(DEFAULT_OLLAMA_JUDGE_EXTRA) if model is None else {}

    base_url = config.get("endpoint") or "http://localhost:11434/v1"
    if AUTO_START_OLLAMA:
        ensure_ollama(base_url, model or DEFAULT_OLLAMA_JUDGE_MODEL)
    return OLLamaLLMService(
        base_url=base_url,
        settings=OLLamaLLMService.Settings(
            model=model or DEFAULT_OLLAMA_JUDGE_MODEL,
            extra=extra,
        ),
    )


@deprecated(
    "`openai_service` is deprecated since 1.9.0 and will be removed in 2.0.0. "
    "Use `judge.eval.factory` instead."
)
def openai_service(config: dict) -> LLMService[Any]:
    """Build an OpenAI LLM service from the ``judge:`` config.

    .. deprecated:: 1.9.0
        Use ``judge.eval.factory`` (or ``simulator.factory``) instead: a
        factory that constructs
        :class:`~pipecat.services.openai.llm.OpenAILLMService`.
        Will be removed in 2.0.0.

    An ``extra:`` mapping is forwarded verbatim as top-level request parameters.
    """
    return _openai_service(config)


def _openai_service(config: dict) -> LLMService[Any]:
    """An OpenAI LLM from a ``service:`` block, its ``extra:`` forwarded as request parameters."""
    from pipecat.services.openai.llm import OpenAILLMService

    return OpenAILLMService(
        settings=OpenAILLMService.Settings(
            model=config.get("model", DEFAULT_OPENAI_MODEL),
            extra=config.get("extra") or {},
        )
    )
