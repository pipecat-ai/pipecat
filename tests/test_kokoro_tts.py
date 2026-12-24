#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for KokoroTTSService shared model reuse and warmup.

The service module is imported with ``pytest.importorskip`` so the suite is
skipped when the kokoro extra is not installed. The Kokoro engine and file
downloads are replaced with mocks so all tests run offline.
"""

import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

pytest.importorskip("pipecat.services.kokoro.tts", exc_type=ImportError)

from pipecat.frames.frames import (  # noqa: E402
    ErrorFrame,
    MetricsFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.pipeline.worker import PipelineParams  # noqa: E402
from pipecat.services.kokoro.tts import (  # noqa: E402
    KOKORO_CACHE_DIR,
    KokoroTTSService,
)
from pipecat.tests.utils import run_test  # noqa: E402
from pipecat.transcriptions.language import Language  # noqa: E402

SAMPLE_RATE = 24000


def _make_mock_kokoro(*voices: str) -> MagicMock:
    voice_names = voices or ("af_heart",)
    kokoro = MagicMock()
    kokoro.voices = {name: object() for name in voice_names}
    kokoro.create.return_value = (np.zeros(480, dtype=np.float32), SAMPLE_RATE)

    async def _create_stream(text: str, *, voice: str, lang: str, speed: float):
        yield np.zeros(480, dtype=np.float32), SAMPLE_RATE

    kokoro.create_stream.side_effect = _create_stream
    return kokoro


def test_shared_kokoro_instance_skips_download_and_model_load():
    shared = _make_mock_kokoro("af_heart", "am_adam")

    with (
        patch("pipecat.services.kokoro.tts._ensure_model_files") as mock_ensure,
        patch("pipecat.services.kokoro.tts.Kokoro") as mock_kokoro_cls,
    ):
        tts1 = KokoroTTSService(
            kokoro=shared,
            settings=KokoroTTSService.Settings(voice="af_heart"),
        )
        tts2 = KokoroTTSService(
            kokoro=shared,
            settings=KokoroTTSService.Settings(voice="am_adam"),
        )

    mock_ensure.assert_not_called()
    mock_kokoro_cls.assert_not_called()
    assert tts1._kokoro is shared
    assert tts2._kokoro is shared


@pytest.mark.parametrize("voice", [None, ""], ids=["none", "blank"])
def test_shared_kokoro_validates_missing_or_blank_voice(voice):
    shared = _make_mock_kokoro("af_heart")

    with pytest.raises(ValueError, match="Kokoro TTS voice must be specified"):
        KokoroTTSService(
            kokoro=shared,
            settings=KokoroTTSService.Settings(voice=voice),
        )


def test_shared_kokoro_validates_voice():
    shared = _make_mock_kokoro("af_heart")

    with pytest.raises(ValueError, match="'af_nope' is not in the voices file"):
        KokoroTTSService(
            kokoro=shared,
            settings=KokoroTTSService.Settings(voice="af_nope"),
        )


@pytest.mark.parametrize(
    "path_kwargs",
    [
        {"model_path": "/tmp/model.onnx"},
        {"voices_path": "/tmp/voices.bin"},
        {"model_path": "/tmp/model.onnx", "voices_path": "/tmp/voices.bin"},
    ],
    ids=["model_path", "voices_path", "both"],
)
def test_kokoro_with_model_or_voices_path_rejected(path_kwargs):
    shared = _make_mock_kokoro("af_heart")

    with (
        patch("pipecat.services.kokoro.tts._ensure_model_files") as mock_ensure,
        patch("pipecat.services.kokoro.tts.Kokoro") as mock_kokoro_cls,
    ):
        with pytest.raises(
            ValueError,
            match="Cannot specify `kokoro` together with `model_path` or `voices_path`",
        ):
            KokoroTTSService(
                kokoro=shared,
                settings=KokoroTTSService.Settings(voice="af_heart"),
                **path_kwargs,
            )

    mock_ensure.assert_not_called()
    mock_kokoro_cls.assert_not_called()


@pytest.mark.parametrize("voice", [None, ""], ids=["none", "blank"])
def test_missing_voice_rejected_before_loading_model(voice):
    with (
        patch("pipecat.services.kokoro.tts._ensure_model_files") as mock_ensure,
        patch("pipecat.services.kokoro.tts.Kokoro") as mock_kokoro_cls,
    ):
        with pytest.raises(ValueError, match="Kokoro TTS voice must be specified"):
            KokoroTTSService(settings=KokoroTTSService.Settings(voice=voice))

    mock_ensure.assert_not_called()
    mock_kokoro_cls.assert_not_called()


def test_load_model_default_and_custom_paths(tmp_path):
    default_model = KOKORO_CACHE_DIR / "kokoro-v1.0.onnx"
    default_voices = KOKORO_CACHE_DIR / "voices-v1.0.bin"

    with (
        patch("pipecat.services.kokoro.tts._ensure_model_files") as mock_ensure,
        patch("pipecat.services.kokoro.tts.Kokoro") as mock_kokoro_cls,
    ):
        instance = KokoroTTSService.load_model()

    mock_ensure.assert_called_once_with(default_model, default_voices)
    mock_kokoro_cls.assert_called_once_with(str(default_model), str(default_voices))
    assert instance is mock_kokoro_cls.return_value

    custom_model = tmp_path / "custom.onnx"
    custom_voices = tmp_path / "custom-voices.bin"

    with (
        patch("pipecat.services.kokoro.tts._ensure_model_files") as mock_ensure,
        patch("pipecat.services.kokoro.tts.Kokoro") as mock_kokoro_cls,
    ):
        instance = KokoroTTSService.load_model(
            model_path=str(custom_model),
            voices_path=str(custom_voices),
        )

    mock_ensure.assert_called_once_with(Path(custom_model), Path(custom_voices))
    mock_kokoro_cls.assert_called_once_with(str(custom_model), str(custom_voices))
    assert instance is mock_kokoro_cls.return_value


@pytest.mark.asyncio
async def test_warmup_disabled_by_default():
    shared = _make_mock_kokoro("af_heart")
    tts = KokoroTTSService(
        kokoro=shared,
        settings=KokoroTTSService.Settings(voice="af_heart"),
    )

    await run_test(tts, frames_to_send=[], expected_down_frames=[], expected_up_frames=[])

    shared.create.assert_not_called()


@pytest.mark.asyncio
async def test_warmup_runs_in_setup_off_event_loop_without_emitting_frames():
    shared = _make_mock_kokoro("af_heart")
    caller_thread = threading.current_thread()
    observed_threads: list[threading.Thread] = []

    def _record_thread(*args, **kwargs):
        observed_threads.append(threading.current_thread())
        return np.zeros(480, dtype=np.float32), SAMPLE_RATE

    shared.create.side_effect = _record_thread

    tts = KokoroTTSService(
        kokoro=shared,
        warmup=True,
        settings=KokoroTTSService.Settings(voice="af_heart"),
    )

    down_frames, up_frames = await run_test(
        tts,
        frames_to_send=[],
        expected_down_frames=[],
        expected_up_frames=[],
        pipeline_params=PipelineParams(enable_metrics=False, enable_usage_metrics=True),
    )

    shared.create.assert_called_once_with("1", voice="af_heart", lang="en-us", speed=1.0)
    assert len(observed_threads) == 1
    assert observed_threads[0] is not caller_thread
    assert not any(
        isinstance(
            f, (TTSStartedFrame, TTSAudioRawFrame, TTSStoppedFrame, ErrorFrame, MetricsFrame)
        )
        for f in (*down_frames, *up_frames)
    )


@pytest.mark.asyncio
async def test_warmup_uses_configured_language_and_speed():
    shared = _make_mock_kokoro("zf_xiaobei")
    tts = KokoroTTSService(
        kokoro=shared,
        warmup=True,
        settings=KokoroTTSService.Settings(
            voice="zf_xiaobei",
            language=Language.ZH,
            speed=1.25,
        ),
    )

    await run_test(tts, frames_to_send=[], expected_down_frames=[], expected_up_frames=[])

    shared.create.assert_called_once_with("1", voice="zf_xiaobei", lang="cmn", speed=1.25)


@pytest.mark.asyncio
async def test_warmup_failure_does_not_fail_pipeline():
    shared = _make_mock_kokoro("af_heart")
    shared.create.side_effect = RuntimeError("warmup synthesis failed")

    tts = KokoroTTSService(
        kokoro=shared,
        warmup=True,
        settings=KokoroTTSService.Settings(voice="af_heart"),
    )

    down_frames, up_frames = await run_test(
        tts,
        frames_to_send=[TTSSpeakFrame(text="Hello.")],
    )

    shared.create.assert_called_once_with("1", voice="af_heart", lang="en-us", speed=1.0)
    frame_types = [type(f) for f in down_frames]
    assert TTSStartedFrame in frame_types
    assert TTSAudioRawFrame in frame_types
    assert TTSStoppedFrame in frame_types
    assert not any(isinstance(f, ErrorFrame) for f in (*down_frames, *up_frames))


@pytest.mark.asyncio
async def test_explicit_warmup_method():
    shared = _make_mock_kokoro("af_heart")
    caller_thread = threading.current_thread()
    observed_threads: list[threading.Thread] = []

    def _record_thread(*args, **kwargs):
        observed_threads.append(threading.current_thread())
        return np.zeros(480, dtype=np.float32), SAMPLE_RATE

    shared.create.side_effect = _record_thread

    tts = KokoroTTSService(
        kokoro=shared,
        warmup=False,
        settings=KokoroTTSService.Settings(voice="af_heart", speed=1.1),
    )

    await tts.warmup()

    shared.create.assert_called_once_with("1", voice="af_heart", lang="en-us", speed=1.1)
    assert len(observed_threads) == 1
    assert observed_threads[0] is not caller_thread
