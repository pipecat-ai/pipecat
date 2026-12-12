#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Kokoro TTS service implementation using kokoro-onnx."""

import asyncio
import os
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from loguru import logger
from pydantic import BaseModel

from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    TTSAudioRawFrame,
)
from pipecat.processors.frame_processor import FrameProcessorSetup
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.transcriptions.language import Language, resolve_language
from pipecat.utils.deprecation import deprecated
from pipecat.utils.tracing.service_decorators import traced_tts
from pipecat.utils.types import NOT_GIVEN, NotGiven, assert_given, require_given

try:
    import requests
    from kokoro_onnx import Kokoro
except ModuleNotFoundError as e:
    logger.error(f"Exception: {e}")
    logger.error('In order to use Kokoro, you need to `uv add "pipecat-ai[kokoro]"`.')
    raise ImportError(f"Missing module: {e}") from e

KOKORO_CACHE_DIR = Path(os.path.expanduser("~/.cache/pipecat/kokoro-onnx"))
KOKORO_MODEL_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"
KOKORO_VOICES_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"
)

# Digit "1" phonemizes natively across every espeak-ng locale in LANGUAGE_MAP
# without triggering English fallback.
_WARMUP_TEXT = "1"


def _download_file(url: str, dest: Path):
    """Download a file from a URL to a destination path."""
    logger.debug(f"Downloading {url} to {dest}...")
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Download to a temporary file and move it into place only once it is
    # complete, so an interrupted download never leaves a partial file at
    # ``dest`` that later runs would take as a cached model.
    tmp = dest.with_name(dest.name + ".part")
    try:
        resp = requests.get(url, stream=True, timeout=300)
        resp.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
        tmp.replace(dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    logger.debug(f"Downloaded {dest}")


def _ensure_model_files(model_path: Path, voices_path: Path):
    """Download model files if they don't exist."""
    if not model_path.exists():
        _download_file(KOKORO_MODEL_URL, model_path)
    if not voices_path.exists():
        _download_file(KOKORO_VOICES_URL, voices_path)


def language_to_kokoro_language(language: Language) -> str:
    """Convert a Language enum to kokoro-onnx language code.

    kokoro-onnx phonemizes through espeak-ng, so these are espeak-ng voice names
    rather than ISO codes. They differ for Mandarin (``cmn``, not ``zh``) and
    French, which espeak-ng only offers per-region (``fr-fr``, no bare ``fr``);
    an unsupported name fails at synthesis time.

    Args:
        language: The Language enum value to convert.

    Returns:
        The corresponding kokoro-onnx locale code.

    """
    LANGUAGE_MAP = {
        Language.EN: "en-us",
        Language.EN_US: "en-us",
        Language.EN_GB: "en-gb",
        Language.ES: "es",
        Language.FR: "fr-fr",
        Language.FR_BE: "fr-be",
        Language.FR_CA: "fr-fr",
        Language.FR_CH: "fr-ch",
        Language.FR_FR: "fr-fr",
        Language.HI: "hi",
        Language.IT: "it",
        Language.JA: "ja",
        Language.PT: "pt",
        Language.PT_BR: "pt-br",
        Language.CMN: "cmn",
        Language.YUE: "yue",
        Language.ZH: "cmn",
        Language.ZH_CN: "cmn",
        Language.ZH_HK: "cmn",
        Language.ZH_TW: "cmn",
    }

    return resolve_language(language, LANGUAGE_MAP, use_base_code=True)


@dataclass
class KokoroTTSSettings(TTSSettings):
    """Settings for KokoroTTSService.

    Parameters:
        speed: Speech rate multiplier (0.5-2.0). Defaults to 1.0.
    """

    speed: float | NotGiven = field(default_factory=lambda: NOT_GIVEN)


class KokoroTTSService(TTSService):
    """Kokoro TTS service implementation.

    Provides local text-to-speech synthesis using kokoro-onnx.
    Automatically downloads model files on first use.
    """

    Settings = KokoroTTSSettings
    _settings: Settings

    @deprecated(
        "`KokoroTTSService.InputParams` is deprecated since 0.0.105 and will be removed in 2.0.0. "
        "Use `KokoroTTSService.Settings` instead."
    )
    class InputParams(BaseModel):
        """Input parameters for Kokoro TTS configuration.

        .. deprecated:: 0.0.105
            Use ``KokoroTTSService.Settings`` directly via the ``settings`` parameter instead.
            Will be removed in 2.0.0.

        Parameters:
            language: Language to use for synthesis.
        """

        language: Language = Language.EN

    def __init__(
        self,
        *,
        voice_id: str | None = None,
        model_path: str | None = None,
        voices_path: str | None = None,
        kokoro: Kokoro | None = None,
        warmup: bool = False,
        params: InputParams | None = None,
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize the Kokoro TTS service.

        Args:
            voice_id: Voice identifier to use for synthesis.

                .. deprecated:: 0.0.105
                    Use ``settings=KokoroTTSService.Settings(voice=...)`` instead.
                    Will be removed in 2.0.0.

            model_path: Path to the kokoro ONNX model file. Defaults to auto-downloaded file.
            voices_path: Path to the voices binary file. Defaults to auto-downloaded file.
            kokoro: Pre-loaded ``Kokoro`` instance to reuse across service instances (for
                example, created via ``KokoroTTSService.load_model``). Cannot be specified
                together with ``model_path`` or ``voices_path``. Safe to share across
                concurrent pipelines on a single asyncio event loop; warm up a shared
                instance once at startup and leave ``warmup=False`` on per-session services.
            warmup: Whether to warm up the phonemizer and ONNX runtime during ``setup()``
                off the event loop before the first synthesis request. Defaults to False.
            params: Configuration parameters for synthesis.

                .. deprecated:: 0.0.105
                    Use ``settings=KokoroTTSService.Settings(...)`` instead.
                    Will be removed in 2.0.0.

            settings: Runtime-updatable settings. When provided alongside deprecated
                parameters, ``settings`` values take precedence.
            **kwargs: Additional arguments passed to parent `TTSService`.

        Raises:
            ValueError: If ``kokoro`` is combined with ``model_path`` or ``voices_path``,
                if no voice is configured, or if the configured voice is not present in
                the voices file.
        """
        # 1. Initialize default_settings with hardcoded defaults
        default_settings = self.Settings(
            model=None,
            voice=None,
            language=Language.EN,
            speed=1.0,
        )

        # 2. Apply direct init arg overrides (deprecated)
        if voice_id is not None:
            self._warn_init_param_moved_to_settings("voice_id", "voice")
            default_settings.voice = voice_id

        # 3. Apply params overrides — only if settings not provided
        if params is not None:
            self._warn_init_param_moved_to_settings("params")
            if not settings:
                default_settings.language = params.language

        # 4. Apply settings delta (canonical API, always wins)
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            push_start_frame=True,
            push_stop_frames=True,
            settings=default_settings,
            **kwargs,
        )

        if kokoro is not None and (model_path is not None or voices_path is not None):
            raise ValueError("Cannot specify `kokoro` together with `model_path` or `voices_path`")

        voice = require_given(self._settings.voice, "Kokoro TTS voice")

        self._kokoro = (
            kokoro
            if kokoro is not None
            else self.load_model(model_path=model_path, voices_path=voices_path)
        )

        if voice not in self._kokoro.voices:
            raise ValueError(f"Kokoro TTS voice '{voice}' is not in the voices file")

        self._warmup = warmup

    @staticmethod
    def load_model(
        model_path: str | None = None,
        voices_path: str | None = None,
    ) -> Kokoro:
        """Load a Kokoro ONNX model instance, downloading model files if missing.

        Use this helper to load a shared ``Kokoro`` instance once at startup and
        pass it to multiple ``KokoroTTSService`` instances via the ``kokoro``
        parameter.

        Args:
            model_path: Path to the kokoro ONNX model file. Defaults to the
                auto-downloaded model in ``KOKORO_CACHE_DIR``.
            voices_path: Path to the voices binary file. Defaults to the
                auto-downloaded voices file in ``KOKORO_CACHE_DIR``.

        Returns:
            An initialized ``Kokoro`` instance.
        """
        model_file = Path(model_path) if model_path else KOKORO_CACHE_DIR / "kokoro-v1.0.onnx"
        voices = Path(voices_path) if voices_path else KOKORO_CACHE_DIR / "voices-v1.0.bin"

        _ensure_model_files(model_file, voices)

        return Kokoro(str(model_file), str(voices))

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the Kokoro TTS service and run optional model warmup.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        if self._warmup:
            await self.warmup()

    async def warmup(self) -> None:
        """Warm up the Kokoro phonemizer and ONNX runtime off the event loop.

        Runs a short synthesis call on a worker thread and discards the audio,
        initializing the espeak-ng backend and ONNX session without emitting
        frames or metrics. Exceptions are logged and suppressed so warmup does
        not block pipeline startup.

        When sharing a single ``Kokoro`` instance across sessions on one event
        loop, warm it up once at startup and leave ``warmup=False`` on
        per-session services.
        """
        try:
            voice = require_given(self._settings.voice, "Kokoro TTS voice")
            lang = require_given(self._settings.language, "Kokoro TTS language")
            speed = assert_given(self._settings.speed)
            await asyncio.to_thread(
                self._kokoro.create,
                _WARMUP_TEXT,
                voice=voice,
                lang=lang,
                speed=speed,
            )
        except Exception as e:
            logger.warning(f"{self} warmup failed: {e}")

    def can_generate_metrics(self) -> bool:
        """Indicate that this service supports TTFB and usage metrics."""
        return True

    def language_to_service_language(self, language: Language) -> str:
        """Convert a Language enum to kokoro-onnx language format.

        Args:
            language: The language to convert.

        Returns:
            The kokoro-onnx language code.
        """
        return language_to_kokoro_language(language)

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        """Synthesize speech from text using kokoro-onnx.

        Uses the async streaming API to generate audio frames.

        Args:
            text: The text to synthesize.
            context_id: Unique identifier for this TTS context.

        """
        try:
            await self.start_tts_usage_metrics(text)

            voice = require_given(self._settings.voice, "Kokoro TTS voice")
            lang = require_given(self._settings.language, "Kokoro TTS language")
            speed = assert_given(self._settings.speed)
            stream = self._kokoro.create_stream(text, voice=voice, lang=lang, speed=speed)

            async for samples, sample_rate in stream:
                await self.stop_ttfb_metrics()

                audio_int16 = (samples * 32767).astype(np.int16).tobytes()

                yield TTSAudioRawFrame(
                    audio=audio_int16,
                    sample_rate=sample_rate,
                    num_channels=1,
                    context_id=context_id,
                )
        except Exception as e:
            yield ErrorFrame(error=f"Unknown error occurred: {e}")
        finally:
            await self.stop_ttfb_metrics()
