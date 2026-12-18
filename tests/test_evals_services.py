#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the eval service constructors (config -> EvalJudge/CachingTTSService/STT)."""

import itertools
import json
import os
import unittest
import urllib.error
import uuid
import warnings
import wave
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, Mock, patch

from pipecat.classifiers.base_classifier import BaseClassifier
from pipecat.classifiers.llm.classifier import LLMClassifier
from pipecat.evals.judge import EvalJudge
from pipecat.evals.services import (
    classifier_from_config,
    llm_service_from_config,
    stt_service_from_config,
    tts_service_from_config,
)
from pipecat.evals.tts import (
    CACHE_SAMPLE_RATE,
    CachingTTSService,
    tts_cache_key,
    tts_sample_rate,
)
from pipecat.frames.frames import TTSAudioRawFrame
from pipecat.services.cartesia.tts import CartesiaHttpTTSService
from pipecat.services.llm_service import LLMService
from pipecat.transcriptions.language import Language
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup


def _fake_stt(config):
    return ("FAKE_STT", config)


# The audio of the service _fake_tts builds.
FAKE_TTS_PCM = b"\x01\x00" * 240


def _fake_tts(config):
    return _CountingTTS(FAKE_TTS_PCM, CACHE_SAMPLE_RATE)


def _cartesia_language(config: dict) -> str | None:
    """The language of the Cartesia service the deprecated ``service: cartesia`` builds."""
    built: list[CartesiaHttpTTSService] = []

    def build(*args, **kwargs):
        built.append(CartesiaHttpTTSService(*args, **kwargs))
        return built[-1]

    with patch("pipecat.services.cartesia.tts.CartesiaHttpTTSService", side_effect=build) as cls:
        cls.Settings = CartesiaHttpTTSService.Settings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            tts_service_from_config(
                {"service": "cartesia", "voice": "v", "api_key": "test-key", **config},
                use_cache=False,
            )
    return built[0].settings.language


class _FakeJudgeLLM(LLMService):
    def __init__(self, config):
        super().__init__()
        self.config = config


def _fake_judge_llm(config):
    return _FakeJudgeLLM(config)


def _not_a_judge(config):
    return ("FAKE_JUDGE", config)


class TestSTTServiceFromConfig(unittest.TestCase):
    def test_unknown_service_rejected(self):
        with self.assertRaises(ValueError):
            stt_service_from_config({"service": "nope"})

    def test_factory_escape_hatch(self):
        stt = stt_service_from_config({"factory": "tests.test_evals_services._fake_stt"})
        self.assertEqual(stt[0], "FAKE_STT")


class TestVoiceFromConfig(unittest.TestCase):
    def test_cache_key_excludes_sample_rate(self):
        a = tts_cache_key({"service": "kokoro", "voice": "v", "model": "m", "sample_rate": 16000})
        b = tts_cache_key({"service": "kokoro", "voice": "v", "model": "m", "sample_rate": 24000})
        self.assertEqual(a, b)

    def test_cache_key_distinguishes_voice(self):
        self.assertNotEqual(
            tts_cache_key({"service": "kokoro", "voice": "a"}),
            tts_cache_key({"service": "kokoro", "voice": "b"}),
        )

    def test_cache_key_distinguishes_speed(self):
        # A faster render of the same text is different audio.
        self.assertNotEqual(
            tts_cache_key({"service": "kokoro", "voice": "v"}),
            tts_cache_key({"service": "kokoro", "voice": "v", "speed": 1.3}),
        )
        # An absent speed and the default rate render the same audio.
        self.assertEqual(
            tts_cache_key({"service": "kokoro", "voice": "v"}),
            tts_cache_key({"service": "kokoro", "voice": "v", "speed": 1.0}),
        )

    def test_cache_key_distinguishes_language(self):
        # Two configs identical except for language must not collide, so an
        # English and a Chinese render of the same text get separate cache slots.
        self.assertNotEqual(
            tts_cache_key({"service": "cartesia", "voice": "v", "language": "en"}),
            tts_cache_key({"service": "cartesia", "voice": "v", "language": "zh"}),
        )
        # An absent language and an explicit empty one key to the same slot.
        self.assertEqual(
            tts_cache_key({"service": "cartesia", "voice": "v"}),
            tts_cache_key({"service": "cartesia", "voice": "v", "language": ""}),
        )

    def test_sample_rate_default(self):
        self.assertEqual(tts_sample_rate({}), 16000)
        self.assertEqual(tts_sample_rate({"sample_rate": 24000}), 24000)

    def test_unknown_service_rejected(self):
        with self.assertRaises(ValueError):
            tts_service_from_config({"service": "nope", "voice": "v"})

    def test_missing_service_or_voice_rejected(self):
        with self.assertRaises(ValueError):
            tts_service_from_config({})


class TestFactoryTTS(unittest.IsolatedAsyncioTestCase):
    async def test_factory_escape_hatch(self):
        tts = tts_service_from_config(
            {"factory": "tests.test_evals_services._fake_tts"}, use_cache=False
        )
        self.assertEqual(await _run_tts_audio(tts, "hi"), (FAKE_TTS_PCM, {CACHE_SAMPLE_RATE}))


class TestCartesiaLanguage(unittest.TestCase):
    """Cartesia is the one builder a unit test can construct: Whisper, Moonshine
    and Kokoro load their models at construction time."""

    def test_language_reaches_cartesia_settings(self):
        self.assertEqual(_cartesia_language({"language": "zh"}), Language.ZH)

    def test_no_language_leaves_cartesia_default(self):
        # Omitting language must not force a value; the service keeps its own
        # default, which for Cartesia is Language.EN.
        self.assertEqual(_cartesia_language({}), Language.EN)
        self.assertEqual(_cartesia_language({"language": None}), Language.EN)

    def test_blank_leaves_the_default(self):
        # A key present but empty in the YAML means "unset", not "unknown language".
        self.assertEqual(_cartesia_language({"language": ""}), Language.EN)
        self.assertEqual(_cartesia_language({"language": "   "}), Language.EN)

    def test_code_or_language_accepted(self):
        # Cartesia takes the language without its region.
        self.assertEqual(_cartesia_language({"language": " zh-TW "}), "zh")
        self.assertEqual(_cartesia_language({"language": Language.ES}), Language.ES)

    def test_unknown_code_rejected(self):
        with self.assertRaises(ValueError):
            _cartesia_language({"language": "notalang"})

    def test_non_string_rejected(self):
        # YAML 1.1 reads a bare `language: no` as False rather than Norwegian, so
        # the coercion has to reject non-strings instead of passing them through.
        with self.assertRaises(ValueError):
            _cartesia_language({"language": False})


class TestCachingTTSService(unittest.TestCase):
    def test_websocket_service_rejected(self):
        # run_tts can't be driven without a pipeline to manage the connection, so a
        # websocket-streaming TTS service must be rejected at construction.
        from pipecat.services.websocket_service import WebsocketService

        class _FakeWS(WebsocketService):
            async def _connect_websocket(self):
                pass

            async def _disconnect_websocket(self):
                pass

            async def _receive_messages(self):
                pass

        with self.assertRaises(ValueError):
            CachingTTSService(_FakeWS(), cache_key="k")


class _CountingTTS:
    """Minimal stand-in for a TTSService: run_tts yields one audio frame."""

    def __init__(self, pcm: bytes, sample_rate: int):
        self.pcm = pcm
        self.sample_rate = sample_rate
        self.calls = 0

    async def setup(self, setup):
        pass

    async def cleanup(self):
        pass

    async def run_tts(self, text, context_id):
        self.calls += 1
        yield TTSAudioRawFrame(audio=self.pcm, sample_rate=self.sample_rate, num_channels=1)


async def _run_tts_audio(tts: CachingTTSService, text: str) -> tuple[bytes, set[int]]:
    """Drive ``run_tts`` and return the audio it yields and the rates it's at."""
    pcm, rates = b"", set()
    async for frame in tts.run_tts(text, "ctx"):
        if isinstance(frame, TTSAudioRawFrame):
            pcm += frame.audio
            rates.add(frame.sample_rate)
    return pcm, rates


def _cached_wav(directory: str) -> Path:
    """The one utterance cached in ``directory``."""
    (path,) = Path(directory).glob("*.wav")
    return path


def _read_cached(directory: str) -> tuple[bytes, int]:
    """The audio of the one utterance cached in ``directory``, and its rate."""
    with wave.open(str(_cached_wav(directory)), "rb") as wf:
        return wf.readframes(wf.getnframes()), wf.getframerate()


def _write_cached(directory: str, pcm: bytes, sample_rate: int):
    """Replace the one utterance cached in ``directory``."""
    with wave.open(str(_cached_wav(directory)), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)


async def _caching_tts(inner: _CountingTTS, cache_dir: str, sample_rate: int) -> CachingTTSService:
    """A caching TTS over ``inner``, set up for a pipeline at ``sample_rate``."""
    tts = CachingTTSService(inner, cache_key="k", cache_dir=cache_dir)  # type: ignore[arg-type]
    await tts.setup(frame_processor_setup(TaskManager(), audio_out_sample_rate=sample_rate))
    return tts


def _tone(rate: int, samples: int) -> bytes:
    import numpy as np

    t = np.arange(samples) / rate
    return (np.sin(2 * np.pi * 220 * t) * 8000).astype(np.int16).tobytes()


class TestCachingTTSCache(unittest.IsolatedAsyncioTestCase):
    async def test_cache_round_trip_at_the_cache_rate(self):
        import tempfile

        pcm = _tone(CACHE_SAMPLE_RATE, 2400)

        with tempfile.TemporaryDirectory() as tmp:
            inner = _CountingTTS(pcm, CACHE_SAMPLE_RATE)
            tts = await _caching_tts(inner, tmp, 16000)

            self.assertEqual(await _run_tts_audio(tts, "hello"), (pcm, {CACHE_SAMPLE_RATE}))
            self.assertEqual(_read_cached(tmp), (pcm, CACHE_SAMPLE_RATE))

            # Second call hits the WAV cache; the inner service is not called again.
            self.assertEqual(await _run_tts_audio(tts, "hello"), (pcm, {CACHE_SAMPLE_RATE}))
            self.assertEqual(inner.calls, 1)

            # Another pipeline rate reuses the cached utterance; it's resampled as it plays.
            inner8 = _CountingTTS(pcm, CACHE_SAMPLE_RATE)
            tts8 = await _caching_tts(inner8, tmp, 8000)
            self.assertEqual(await _run_tts_audio(tts8, "hello"), (pcm, {CACHE_SAMPLE_RATE}))
            self.assertEqual(inner8.calls, 0)

            # A file at another rate is regenerated at the cache's rate.
            _write_cached(tmp, _tone(16000, 1600), 16000)
            self.assertEqual(await _run_tts_audio(tts, "hello"), (pcm, {CACHE_SAMPLE_RATE}))
            self.assertEqual(inner.calls, 2)
            self.assertEqual(_read_cached(tmp), (pcm, CACHE_SAMPLE_RATE))
            await tts.cleanup()
            await tts8.cleanup()

    async def test_audio_at_another_inner_rate_is_cached_at_the_cache_rate(self):
        import tempfile

        from pipecat.audio.utils import create_file_resampler

        resampler = create_file_resampler()
        tone = _tone(22050, 2205)
        cached = await resampler.resample(tone, 22050, CACHE_SAMPLE_RATE)

        with tempfile.TemporaryDirectory() as tmp:
            inner = _CountingTTS(tone, 22050)
            tts = await _caching_tts(inner, tmp, 16000)

            self.assertEqual(
                await tts.synthesize("hello"), await resampler.resample(tone, 22050, 16000)
            )
            self.assertEqual(_read_cached(tmp), (cached, CACHE_SAMPLE_RATE))
            # synthesize() returns the cached utterance at this service's rate too.
            self.assertEqual(
                await tts.synthesize("hello"),
                await resampler.resample(cached, CACHE_SAMPLE_RATE, 16000),
            )
            self.assertEqual(inner.calls, 1)
            await tts.cleanup()


def _fake_classifier(config):
    return _FakeClassifier(config)


class _FakeClassifier(BaseClassifier):
    def __init__(self, config):
        super().__init__()
        self.config = config

    async def _ask(self, state, questions, inputs=()):
        raise NotImplementedError


class TestClassifierFromConfig(unittest.TestCase):
    def test_an_llm_block_builds_an_llm_classifier_over_it(self):
        classifier = classifier_from_config({"service": "ollama", "model": "a"}, where="judge.eval")
        self.assertIsInstance(classifier, LLMClassifier)
        self.assertEqual(classifier.llm.settings.model, "a")

    def test_a_factory_returning_a_classifier_is_used_as_is(self):
        config = {"factory": "tests.test_evals_services._fake_classifier", "model": "x"}
        classifier = classifier_from_config(config, where="judge.eval")
        self.assertIsInstance(classifier, _FakeClassifier)
        self.assertIs(classifier.config, config)

    def test_a_factory_returning_an_llm_is_classified_with(self):
        classifier = classifier_from_config(
            {"factory": "tests.test_evals_services._fake_judge_llm"}, where="judge.eval"
        )
        self.assertIsInstance(classifier, LLMClassifier)
        self.assertIsInstance(classifier.llm, _FakeJudgeLLM)

    def test_a_factory_returning_anything_else_is_an_error(self):
        with self.assertRaises(ValueError) as raised:
            classifier_from_config(
                {"factory": "tests.test_evals_services._not_a_judge"}, where="judge.eval"
            )
        self.assertIn("tuple", str(raised.exception))


class TestJudgeFromConfig(unittest.TestCase):
    def test_unknown_service_rejected(self):
        with self.assertRaises(ValueError):
            EvalJudge.from_config({"service": "nope"})

    def test_factory_escape_hatch(self):
        j = EvalJudge.from_config({"factory": "tests.test_evals_services._fake_judge_llm"})
        self.assertIsNotNone(j)
        self.assertIsInstance(j.classifier.llm, _FakeJudgeLLM)


if __name__ == "__main__":
    unittest.main()


class TestPaidServicesAreDeprecated(unittest.TestCase):
    """The built-in names are the local services; a paid one still builds, with a warning."""

    def test_cartesia_by_name_warns_and_builds(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            tts = tts_service_from_config(
                {"service": "cartesia", "voice": "v", "api_key": "test-key"}, use_cache=False
            )
        self.assertIsInstance(tts, CachingTTSService)
        self.assertEqual([w.category for w in caught], [DeprecationWarning])
        self.assertIn("`user.speech.service: cartesia`", str(caught[0].message))

    def test_openai_by_name_warns_and_builds(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                llm_service_from_config({"service": "openai"}, where="simulator")
        self.assertEqual([w.category for w in caught], [DeprecationWarning])
        self.assertIn("`simulator.service: openai`", str(caught[0].message))

    def test_unknown_names_point_at_the_factory(self):
        with self.assertRaises(ValueError) as cm:
            tts_service_from_config({"service": "elevenlabs", "voice": "v"})
        self.assertIn("Known: kokoro.", str(cm.exception))
        self.assertIn("factory", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            llm_service_from_config({"service": "anthropic"}, where="judge.eval")
        self.assertIn("Known: ollama.", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            stt_service_from_config({"service": "assemblyai"})
        self.assertIn("Known: moonshine, whisper, deepgram.", str(cm.exception))


class TestDeepgramEar(unittest.IsolatedAsyncioTestCase):
    """``service: deepgram`` builds a segmented Deepgram STT for the bot's audio."""

    async def test_builds_a_segmented_stt_with_the_model(self):
        from pipecat.services.deepgram.stt import DeepgramSegmentedSTTService

        with (
            patch.dict(os.environ, {"DEEPGRAM_API_KEY": "test-key"}),
            patch("aiohttp.ClientSession") as client_session,
        ):
            stt = stt_service_from_config({"service": "deepgram", "model": "nova-3"})
            self.assertIsInstance(stt, DeepgramSegmentedSTTService)
            self.assertEqual(stt.settings.model, "nova-3")
            # The HTTP session waits for start (and a running loop); cleanup
            # without one is a no-op.
            await stt.cleanup()
        client_session.assert_not_called()

    async def test_session_outlives_start_and_closes_at_cleanup(self):
        session = Mock(close=AsyncMock())
        with (
            patch.dict(os.environ, {"DEEPGRAM_API_KEY": "test-key"}),
            patch("aiohttp.ClientSession", return_value=session) as client_session,
            patch("pipecat.services.stt_service.SegmentedSTTService.start", new=AsyncMock()),
        ):
            stt = stt_service_from_config({"service": "deepgram"})
            await stt.start(Mock())
            client_session.assert_called_once_with()
            session.close.assert_not_awaited()
            await stt.cleanup()
        session.close.assert_awaited_once()

    def test_no_api_key_is_an_error(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError) as cm:
                stt_service_from_config({"service": "deepgram"})
        self.assertIn("DEEPGRAM_API_KEY", str(cm.exception))


def _local_ollama() -> tuple[str, str]:
    """A local base URL and model no other test has verified, as verified pairs are kept."""
    return f"http://localhost:{next(_OLLAMA_PORTS)}/v1", f"model-{uuid.uuid4().hex[:8]}"


_OLLAMA_PORTS = itertools.count(41000)


class _OllamaAPI:
    """Stands in for ``urllib.request.urlopen``: answers Ollama routes by path suffix.

    A route mapped to ``None`` (or not mapped) is unreachable.
    """

    def __init__(self, by_suffix: dict):
        self.by_suffix = by_suffix
        self.urls: list[str] = []

    def __call__(self, url, timeout=None):
        self.urls.append(url)
        for suffix, answer in self.by_suffix.items():
            if url.endswith(suffix):
                if callable(answer):
                    answer = answer()
                if answer is not None:
                    response = MagicMock()
                    response.__enter__.return_value = response
                    response.read.return_value = json.dumps(answer).encode()
                    return response
        raise urllib.error.URLError("connection refused")


class TestEnsureOllama(unittest.TestCase):
    """The Ollama preflight: start a local server that is down, verify the model is pulled."""

    def setUp(self):
        from pipecat.evals import services

        self.services = services

    def test_a_remote_endpoint_is_left_alone(self):
        api = _OllamaAPI({})
        with patch("urllib.request.urlopen", side_effect=api):
            self.services.ensure_ollama("http://judge.example.com:11434/v1", "gemma4:12b")
        self.assertEqual(api.urls, [])

    def test_a_running_server_with_the_model_checks_once(self):
        url, model = _local_ollama()
        api = _OllamaAPI(
            {"/api/version": {"version": "x"}, "/api/tags": {"models": [{"name": model}]}}
        )
        with (
            patch("urllib.request.urlopen", side_effect=api),
            patch("subprocess.Popen") as popen,
        ):
            self.services.ensure_ollama(url, model)
            self.services.ensure_ollama(url, model)
        popen.assert_not_called()
        self.assertEqual(len(api.urls), 2)  # one version + one tags; the second call is cached

    def test_a_missing_model_names_the_pull_command(self):
        url, model = _local_ollama()
        api = _OllamaAPI({"/api/version": {"version": "x"}, "/api/tags": {"models": []}})
        with patch("urllib.request.urlopen", side_effect=api):
            with self.assertRaises(ValueError) as cm:
                self.services.ensure_ollama(url, model)
        self.assertIn(f"ollama pull {model}", str(cm.exception))

    def test_an_untagged_model_matches_latest(self):
        url, model = _local_ollama()
        api = _OllamaAPI(
            {
                "/api/version": {"version": "x"},
                "/api/tags": {"models": [{"name": f"{model}:latest"}]},
            }
        )
        with patch("urllib.request.urlopen", side_effect=api):
            self.services.ensure_ollama(url, model)

    def test_no_server_and_no_binary_is_an_error(self):
        url, model = _local_ollama()
        with (
            patch("urllib.request.urlopen", side_effect=_OllamaAPI({})),
            patch("shutil.which", return_value=None),
        ):
            with self.assertRaises(ValueError) as cm:
                self.services.ensure_ollama(url, model)
        self.assertIn("ollama is not running", str(cm.exception))
        self.assertIn("install it", str(cm.exception))

    def test_a_down_server_is_started_and_left_running(self):
        import contextlib
        import io

        url, model = _local_ollama()
        versions = iter([None])  # down at first, up after the spawn

        api = _OllamaAPI(
            {
                "/api/version": lambda: next(versions, {"version": "x"}),
                "/api/tags": {"models": [{"name": model}]},
            }
        )
        out = io.StringIO()
        with (
            patch("urllib.request.urlopen", side_effect=api),
            patch("shutil.which", return_value="/usr/bin/ollama"),
            patch("subprocess.Popen") as popen,
            contextlib.redirect_stdout(out),
        ):
            self.services.ensure_ollama(url, model)
        self.assertEqual(popen.call_args.args[0], ["/usr/bin/ollama", "serve"])
        self.assertIn("started ollama serve (left running)", out.getvalue())

    def test_a_spawn_that_never_answers_is_an_error(self):
        url, model = _local_ollama()
        with (
            patch("urllib.request.urlopen", side_effect=_OllamaAPI({})),
            patch("shutil.which", return_value="/usr/bin/ollama"),
            patch("subprocess.Popen"),
            patch.object(self.services, "OLLAMA_START_TIMEOUT_S", 0.0),
        ):
            with self.assertRaises(ValueError) as cm:
                self.services.ensure_ollama(url, model)
        self.assertIn("did not answer", str(cm.exception))

    def test_ollama_service_runs_the_preflight_only_under_the_cli_flag(self):
        from pipecat.evals.services import ollama_service

        with patch.object(self.services, "ensure_ollama") as ensure:
            ollama_service({})
        ensure.assert_not_called()
        with (
            patch.object(self.services, "AUTO_START_OLLAMA", True),
            patch.object(self.services, "ensure_ollama") as ensure,
        ):
            ollama_service({"model": "m"})
        ensure.assert_called_once_with("http://localhost:11434/v1", "m")
