#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the Moonshine STT service."""

import importlib
import sys
import types

import pytest

from pipecat.frames.frames import (
    ErrorFrame,
    InputAudioRawFrame,
    MetricsFrame,
    STTUpdateSettingsFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import ProcessingMetricsData
from pipecat.pipeline.worker import PipelineParams
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transcriptions.language import Language

# Architectures published per language, best first. English has the widest range;
# the other languages have one to four models each.
FAKE_MODELS = {
    "ar": ["tiny-streaming", "base"],
    "de": ["small-streaming", "tiny-streaming"],
    "es": ["small-streaming", "tiny-streaming", "base"],
    "en": ["medium-streaming", "small-streaming", "base", "tiny-streaming", "tiny"],
    "ja": ["small-streaming", "tiny-streaming", "base", "tiny"],
    "ko": ["tiny"],
    "tl": ["tiny-streaming"],
    "vi": ["tiny-streaming", "base"],
    "uk": ["base"],
    "zh": ["tiny-streaming", "base"],
}


@pytest.fixture()
def moonshine_module(monkeypatch):
    class FakeTranscriber:
        instances = []

        def __init__(self, model_path, model_arch, options=None):
            self.model_path = model_path
            self.model_arch = model_arch
            self.options = options
            self.instances.append(self)

        def transcribe_without_streaming(self, audio, sample_rate):
            self.audio = audio
            self.sample_rate = sample_rate
            line = types.SimpleNamespace(text=" hello there ")
            return types.SimpleNamespace(lines=[line])

    def get_model_for_language(language, model_arch=None):
        if language not in FAKE_MODELS:
            raise ValueError(f"Language not found: {language}")
        available = FAKE_MODELS[language]
        if model_arch is None:
            model_arch = available[0]
        if model_arch not in available:
            raise ValueError(f"Model not found for language: {language} and arch: {model_arch}")
        return f"/models/{language}-{model_arch}", model_arch

    def string_to_model_arch(model_arch_string):
        if model_arch_string not in FAKE_MODELS["en"]:
            raise ValueError(f"Invalid model architecture string: {model_arch_string}")
        return model_arch_string

    moonshine_voice = types.ModuleType("moonshine_voice")
    moonshine_voice.Transcriber = FakeTranscriber
    moonshine_voice.get_model_for_language = get_model_for_language
    moonshine_voice.model_arch_to_string = lambda model_arch: model_arch
    moonshine_voice.string_to_model_arch = string_to_model_arch
    moonshine_voice.supported_languages = lambda: list(FAKE_MODELS)
    moonshine_voice.supported_languages_friendly = lambda: ", ".join(FAKE_MODELS)

    monkeypatch.setitem(sys.modules, "moonshine_voice", moonshine_voice)
    sys.modules.pop("pipecat.services.moonshine.stt", None)

    module = importlib.import_module("pipecat.services.moonshine.stt")
    FakeTranscriber.instances = []
    yield module, FakeTranscriber

    sys.modules.pop("pipecat.services.moonshine.stt", None)


def test_defaults_load_the_english_streaming_model(moonshine_module):
    stt, fake_transcriber = moonshine_module

    service = stt.MoonshineSTTService()

    assert service.settings.model == "small-streaming"
    assert service.settings.language == "en"
    assert fake_transcriber.instances[-1].model_path == "/models/en-small-streaming"
    assert fake_transcriber.instances[-1].model_arch == "small-streaming"


def test_regional_variants_resolve_to_the_base_code(moonshine_module):
    stt, fake_transcriber = moonshine_module

    service = stt.MoonshineSTTService(
        settings=stt.MoonshineSTTService.Settings(language=Language.EN_GB)
    )

    assert service.settings.language == "en"
    assert fake_transcriber.instances[-1].model_path == "/models/en-small-streaming"


def test_unavailable_architecture_falls_back_to_the_language_default(moonshine_module):
    stt, fake_transcriber = moonshine_module

    service = stt.MoonshineSTTService(
        settings=stt.MoonshineSTTService.Settings(language=Language.UK_UA)
    )

    assert service.settings.language == "uk"
    assert service.settings.model == "base"
    assert fake_transcriber.instances[-1].model_path == "/models/uk-base"


def test_requested_architecture_is_kept_when_available(moonshine_module):
    stt, fake_transcriber = moonshine_module

    service = stt.MoonshineSTTService(
        settings=stt.MoonshineSTTService.Settings(
            model=stt.Model.TINY,
            language=Language.JA,
        )
    )

    assert service.settings.model == "tiny"
    assert fake_transcriber.instances[-1].model_path == "/models/ja-tiny"


@pytest.mark.parametrize(
    "language, expected",
    [
        (Language.EN, None),
        (Language.ES, None),
        (Language.JA, "13.0"),
        (Language.ZH, "13.0"),
        (Language.UK, "13.0"),
    ],
)
def test_non_latin_languages_raise_the_token_rate_cap(moonshine_module, language, expected):
    stt, fake_transcriber = moonshine_module

    stt.MoonshineSTTService(settings=stt.MoonshineSTTService.Settings(language=language))

    options = fake_transcriber.instances[-1].options
    assert options.get("max_tokens_per_second") == expected


def test_unsupported_language_raises(moonshine_module):
    stt, _ = moonshine_module

    with pytest.raises(ValueError, match="does not support language 'fr'"):
        stt.MoonshineSTTService(settings=stt.MoonshineSTTService.Settings(language=Language.FR))


def test_unknown_model_raises(moonshine_module):
    stt, _ = moonshine_module

    with pytest.raises(ValueError, match="Invalid model architecture string"):
        stt.MoonshineSTTService(settings=stt.MoonshineSTTService.Settings(model="huge"))


def test_language_to_moonshine_language(moonshine_module):
    stt, _ = moonshine_module

    assert stt.language_to_moonshine_language(Language.EN_US) == "en"
    assert stt.language_to_moonshine_language(Language.ZH_TW) == "zh"
    assert stt.language_to_moonshine_language(Language.UK) == "uk"
    assert stt.language_to_moonshine_language(Language.DE) == "de"
    assert stt.language_to_moonshine_language(Language.TL) == "tl"
    assert stt.language_to_moonshine_language(Language.FIL) == "tl"


def test_moonshine_language_to_frame_language(moonshine_module):
    stt, _ = moonshine_module

    assert stt.moonshine_language_to_frame_language("es") == Language.ES
    assert stt.moonshine_language_to_frame_language(None) is None
    assert stt.moonshine_language_to_frame_language("not-a-language") is None


def test_service_exposes_metrics_and_language_mapping(moonshine_module):
    stt, _ = moonshine_module
    service = stt.MoonshineSTTService()

    assert service.can_generate_metrics() is True
    assert service.language_to_service_language(Language.EN_US) == "en"


@pytest.mark.asyncio
async def test_run_stt_yields_a_transcription_frame(moonshine_module):
    stt, fake_transcriber = moonshine_module
    service = stt.MoonshineSTTService(
        settings=stt.MoonshineSTTService.Settings(language=Language.ES)
    )

    frames = [frame async for frame in service.run_stt(b"\x00\x00" * 160)]

    assert len(frames) == 1
    assert isinstance(frames[0], TranscriptionFrame)
    assert frames[0].text == "hello there"
    assert frames[0].language == Language.ES
    assert fake_transcriber.instances[-1].sample_rate == stt.MOONSHINE_SAMPLE_RATE


@pytest.mark.asyncio
async def test_8khz_input_reaches_the_model_at_16khz(moonshine_module):
    stt, fake_transcriber = moonshine_module
    service = stt.MoonshineSTTService(trailing_silence_secs=0)
    one_second = b"\x00\x00" * 8000

    await run_test(
        service,
        frames_to_send=[
            VADUserStartedSpeakingFrame(),
            InputAudioRawFrame(audio=one_second, sample_rate=8000, num_channels=1),
            VADUserStoppedSpeakingFrame(),
        ],
        pipeline_params=PipelineParams(audio_in_sample_rate=8000),
    )

    assert len(fake_transcriber.instances[-1].audio) == stt.MOONSHINE_SAMPLE_RATE


def _speech():
    # The speech frames are system frames, so the settings update ahead of them
    # gets time to apply first.
    return [
        SleepFrame(sleep=0.1),
        VADUserStartedSpeakingFrame(),
        InputAudioRawFrame(audio=b"\x00\x00" * 1600, sample_rate=16000, num_channels=1),
        VADUserStoppedSpeakingFrame(),
    ]


@pytest.mark.asyncio
async def test_language_update_reloads_the_model(moonshine_module):
    stt, fake_transcriber = moonshine_module
    service = stt.MoonshineSTTService(trailing_silence_secs=0)
    loaded = fake_transcriber.instances[-1]

    await run_test(
        service,
        frames_to_send=[
            STTUpdateSettingsFrame(delta=stt.MoonshineSTTService.Settings(language=Language.UK)),
            *_speech(),
        ],
    )

    assert service.settings.language == "uk"
    assert service.settings.model == "base"
    reloaded = fake_transcriber.instances[-1]
    assert reloaded is not loaded
    assert reloaded.model_path == "/models/uk-base"
    assert hasattr(reloaded, "audio") and not hasattr(loaded, "audio")


@pytest.mark.asyncio
async def test_failed_reload_keeps_the_loaded_model(moonshine_module, monkeypatch):
    stt, fake_transcriber = moonshine_module
    service = stt.MoonshineSTTService(trailing_silence_secs=0)
    loaded = fake_transcriber.instances[-1]

    def failing_transcriber(model_path, model_arch, options=None):
        raise RuntimeError("boom")

    monkeypatch.setattr(stt, "Transcriber", failing_transcriber)

    _, up_frames = await run_test(
        service,
        frames_to_send=[
            STTUpdateSettingsFrame(delta=stt.MoonshineSTTService.Settings(language=Language.JA)),
            *_speech(),
        ],
    )

    assert hasattr(loaded, "audio")
    errors = [frame.error for frame in up_frames if isinstance(frame, ErrorFrame)]
    assert errors == ["Moonshine model load error: boom"]


@pytest.mark.parametrize("model", [None, ""], ids=["none", "blank"])
def test_missing_or_blank_model_is_rejected(moonshine_module, model):
    stt, _ = moonshine_module

    with pytest.raises(ValueError, match="Moonshine model must be specified"):
        stt.MoonshineSTTService(settings=stt.MoonshineSTTService.Settings(model=model))


@pytest.mark.asyncio
async def test_segment_stops_processing_metrics_on_failure(moonshine_module):
    stt, fake_transcriber = moonshine_module
    service = stt.MoonshineSTTService(trailing_silence_secs=0)
    loaded = fake_transcriber.instances[-1]

    def fail(audio, sample_rate):
        raise RuntimeError("decode failed")

    loaded.transcribe_without_streaming = fail

    received_down, received_up = await run_test(
        service,
        frames_to_send=[
            VADUserStartedSpeakingFrame(),
            InputAudioRawFrame(audio=b"\x00\x00" * 1600, sample_rate=16000, num_channels=1),
            VADUserStoppedSpeakingFrame(),
        ],
        pipeline_params=PipelineParams(enable_metrics=True),
    )

    assert any(isinstance(f, ErrorFrame) and "decode failed" in f.error for f in received_up)
    assert not any(isinstance(f, TranscriptionFrame) for f in received_down)
    processing_metrics = [
        f.data[0]
        for f in received_down
        if isinstance(f, MetricsFrame)
        and len(f.data) == 1
        and isinstance(f.data[0], ProcessingMetricsData)
    ]
    assert len(processing_metrics) == 1


@pytest.mark.asyncio
async def test_run_stt_yields_error_frame_on_failure(moonshine_module):
    stt, fake_transcriber = moonshine_module
    service = stt.MoonshineSTTService()
    loaded = fake_transcriber.instances[-1]

    def fail(audio, sample_rate):
        raise RuntimeError("decode failed")

    loaded.transcribe_without_streaming = fail

    frames = [frame async for frame in service.run_stt(b"\x00\x00" * 1600)]

    assert len(frames) == 1
    assert isinstance(frames[0], ErrorFrame)
    assert "decode failed" in frames[0].error
