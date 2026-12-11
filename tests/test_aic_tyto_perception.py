#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the processor that gives the LLM the latest Tyto audio quality scores."""

from unittest.mock import AsyncMock, patch

import numpy as np
import pytest

pytest.importorskip("aic_sdk")

from pipecat.expressive.instructions import expression_instructions
from pipecat.expressive.perception import (
    PerceptionCapabilities,
    PerceptionSignal,
    PerceptionTerm,
)
from pipecat.expressive.processors.aic_tyto_perception import AICTytoPerceptionProcessor
from pipecat.frames.frames import (
    ErrorFrame,
    InputAudioRawFrame,
    PerceptionMetadataFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.observers.aic_tyto_observer import AICAudioQualityScores
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMUserAggregator,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.turns.user_stop import SpeechTimeoutUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from tests.aic_mocks import MockAnalysisResult, MockAnalyzer, MockCollector, MockModel

AIC_TYTO_MODULE = "pipecat.observers.aic_tyto_observer"
SAMPLE_RATE = 16000
TIMEOUT = 0.1

TYTO_SIGNALS = [
    "risk_score",
    "noise",
    "speaker_reverb",
    "speaker_loudness",
    "interfering_speech",
    "packet_loss",
    "codec_degradation",
]
TONE = [PerceptionSignal("tone", labels=[("neutral", 0.81), ("frustrated", 0.12)])]


class _TapFilter:
    def __init__(self):
        self.tap = None
        self.taps = []

    def set_pre_process_tap(self, tap):
        self.tap = tap
        self.taps.append(tap)


class _TapFeeder(FrameProcessor):
    """Stands in for the input transport, which calls the filter tap for each block."""

    def __init__(self, audio_filter: _TapFilter):
        super().__init__()
        self.audio_filter = audio_filter

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, InputAudioRawFrame) and self.audio_filter.tap is not None:
            samples = np.frombuffer(frame.audio, dtype=np.int16).astype(np.float32)
            for block in samples.reshape(-1, 160):
                self.audio_filter.tap(block, frame.sample_rate)
        await self.push_frame(frame, direction)


def _audio(secs: float) -> InputAudioRawFrame:
    samples = np.zeros(int(secs * SAMPLE_RATE), dtype=np.int16)
    return InputAudioRawFrame(audio=samples.tobytes(), sample_rate=SAMPLE_RATE, num_channels=1)


def _transcription(text: str, perception=None) -> TranscriptionFrame:
    return TranscriptionFrame(text=text, user_id="", timestamp="now", perception=perception)


def _reading(**values: float) -> list[PerceptionSignal]:
    return [PerceptionSignal(name, value=values.get(name, 0.0)) for name in TYTO_SIGNALS]


def _transcriptions(frames) -> list[TranscriptionFrame]:
    return [frame for frame in frames if isinstance(frame, TranscriptionFrame)]


def _declarations(frames) -> list[PerceptionCapabilities]:
    return [frame.perception for frame in frames if isinstance(frame, PerceptionMetadataFrame)]


def _tyto(**kwargs) -> AICTytoPerceptionProcessor:
    return AICTytoPerceptionProcessor(license_key="test-key", **kwargs)


@pytest.fixture
def collector():
    return MockCollector()


@pytest.fixture
def analyzer():
    return MockAnalyzer()


@pytest.fixture
def manager(collector, analyzer):
    with (
        patch(f"{AIC_TYTO_MODULE}.set_sdk_id"),
        patch(f"{AIC_TYTO_MODULE}.AICModelManager") as manager,
        patch(f"{AIC_TYTO_MODULE}.analyzer_pair", return_value=(collector, analyzer)),
    ):
        manager.acquire = AsyncMock(return_value=(MockModel(), "test-cache-key"))
        yield manager


@pytest.mark.asyncio
async def test_declares_the_tyto_signals_as_values_after_start(manager):
    down, _ = await run_test(_tyto(), frames_to_send=[])

    [declared] = _declarations(down)
    assert [term.name for term in declared.signals] == TYTO_SIGNALS
    for term in declared.signals:
        assert term.labels == []
        assert "from 0 to 1" in term.description.lower()
        if term.name == "speaker_loudness":
            assert "not a degradation" in term.description
        else:
            assert "higher is more degraded" in term.description
    instructions = expression_instructions(None, perception=declared)
    assert all(f"- {name}: " in instructions for name in TYTO_SIGNALS)


@pytest.mark.asyncio
async def test_the_risk_score_description_gives_the_degraded_threshold(manager):
    default, _ = await run_test(_tyto(), frames_to_send=[])
    custom, _ = await run_test(_tyto(degraded_threshold=0.45), frames_to_send=[])

    assert "0.3 or more is degraded audio" in _declarations(default)[0].signals[0].description
    assert "0.45 or more is degraded audio" in _declarations(custom)[0].signals[0].description


@pytest.mark.parametrize("degraded_threshold", [-0.1, 1.5])
def test_a_degraded_threshold_outside_0_to_1_is_refused(manager, degraded_threshold):
    with pytest.raises(ValueError):
        _tyto(degraded_threshold=degraded_threshold)


@pytest.mark.asyncio
async def test_declares_the_signals_declared_before_it_too(manager):
    before = PerceptionCapabilities([PerceptionTerm("tone", labels=["neutral", "frustrated"])])

    down, _ = await run_test(
        _tyto(),
        frames_to_send=[PerceptionMetadataFrame(service_name="reader", perception=before)],
    )

    declared = _declarations(down)[-1]
    assert [term.name for term in declared.signals] == ["tone", *TYTO_SIGNALS]
    assert declared.signals[0].labels == ["neutral", "frustrated"]


@pytest.mark.asyncio
async def test_sets_the_latest_scores_on_each_transcription_after_the_first_window(
    manager, analyzer
):
    analyzer.results = [
        MockAnalysisResult(risk_score=0.4213, noise=0.6087),
        MockAnalysisResult(risk_score=0.1, packet_loss=0.75),
    ]

    down, _ = await run_test(
        _tyto(),
        frames_to_send=[
            _transcription("Before the first window."),
            # Audio frames are system frames, which go ahead of queued frames.
            SleepFrame(),
            _audio(6.0),
            SleepFrame(sleep=0.3),
            _transcription("After the first window.", perception=TONE),
            _audio(5.0),
            SleepFrame(sleep=0.3),
            _transcription("After the second window."),
        ],
    )

    before, first, second = _transcriptions(down)
    assert before.perception is None
    assert first.perception == [*TONE, *_reading(risk_score=0.42, noise=0.61)]
    assert second.perception == _reading(risk_score=0.1, packet_loss=0.75)


@pytest.mark.asyncio
async def test_with_a_filter_analyzes_only_the_audio_before_enhancement(manager, analyzer):
    analyzer.results = [MockAnalysisResult(risk_score=0.3)]
    audio_filter = _TapFilter()
    tyto = _tyto(audio_filter=audio_filter)

    def frames():
        return [_audio(6.0), SleepFrame(sleep=0.3), _transcription("Hello.")]

    # Without the feeder the frames carry enhanced audio, which is not analyzed.
    unfed, _ = await run_test(tyto, frames_to_send=frames())
    fed, _ = await run_test(Pipeline([_TapFeeder(audio_filter), tyto]), frames_to_send=frames())

    assert _transcriptions(unfed)[0].perception is None
    assert _transcriptions(fed)[0].perception == _reading(risk_score=0.3)
    assert analyzer.analyze_calls == 1
    assert audio_filter.taps == [tyto._analysis._on_filter_block, None] * 2


@pytest.mark.asyncio
async def test_pushes_each_transcription_in_the_same_call(manager):
    tyto = _tyto()
    tyto.push_frame = AsyncMock()

    before = _transcription("Before the first window.")
    await tyto.process_frame(before, FrameDirection.DOWNSTREAM)
    tyto.push_frame.assert_awaited_once_with(before, FrameDirection.DOWNSTREAM)

    scores = AICAudioQualityScores(**{name: 0.0 for name in TYTO_SIGNALS} | {"risk_score": 0.5})
    await tyto._handle_result(scores, 5.0)
    tyto.push_frame.reset_mock()
    after = _transcription("After the first window.")
    await tyto.process_frame(after, FrameDirection.DOWNSTREAM)
    tyto.push_frame.assert_awaited_once_with(after, FrameDirection.DOWNSTREAM)
    assert after.perception == _reading(risk_score=0.5)


@pytest.mark.asyncio
async def test_a_new_start_clears_the_latest_scores_and_starts_a_new_session(
    manager, analyzer, collector
):
    analyzer.results = [MockAnalysisResult(risk_score=0.9)]
    tyto = _tyto()

    first_run, _ = await run_test(
        tyto, frames_to_send=[_audio(6.0), SleepFrame(sleep=0.3), _transcription("First call.")]
    )
    second_run, _ = await run_test(
        tyto, frames_to_send=[_audio(0.1), _transcription("Second call.")]
    )

    assert _transcriptions(first_run)[0].perception == _reading(risk_score=0.9)
    assert _transcriptions(second_run)[0].perception is None
    assert len(collector.configs) == 2
    assert manager.release.call_count == 2


@pytest.mark.asyncio
async def test_the_user_message_starts_with_the_reading(manager, analyzer):
    analyzer.results = [MockAnalysisResult(risk_score=0.42, noise=0.61, speaker_loudness=0.5)]
    context = LLMContext()
    aggregator = LLMUserAggregator(
        context,
        params=LLMUserAggregatorParams(
            user_turn_strategies=UserTurnStrategies(
                stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=TIMEOUT)]
            )
        ),
    )

    await run_test(
        Pipeline([_tyto(), aggregator]),
        frames_to_send=[
            _audio(6.0),
            SleepFrame(sleep=0.3),
            VADUserStartedSpeakingFrame(),
            _transcription("I can't hear you well."),
            SleepFrame(),
            VADUserStoppedSpeakingFrame(),
            SleepFrame(sleep=TIMEOUT + 0.1),
        ],
        pipeline_params=PipelineParams(enable_expressive_conversation=True),
    )

    [message] = [m["content"] for m in context.messages if m["role"] == "user"]
    assert message == (
        "([risk_score value=0.42],[noise value=0.61],[speaker_reverb value=0],"
        "[speaker_loudness value=0.5],[interfering_speech value=0],[packet_loss value=0],"
        "[codec_degradation value=0]) I can't hear you well."
    )


@pytest.mark.asyncio
async def test_a_failed_setup_leaves_the_processor_unusable(manager, analyzer):
    manager.acquire = AsyncMock(side_effect=RuntimeError("no license"))
    tyto = _tyto()

    down, up = await run_test(
        tyto, frames_to_send=[_audio(6.0), SleepFrame(sleep=0.3), _transcription("Hello.")]
    )

    assert not tyto.is_usable
    assert [f for f in up if isinstance(f, ErrorFrame)]
    assert _declarations(down) == []
    assert [f.perception for f in _transcriptions(down)] == [None]
    assert analyzer.analyze_calls == 0


@pytest.mark.asyncio
async def test_a_failed_analysis_leaves_the_processor_unusable(manager, analyzer):
    analyzer.results = [MockAnalysisResult(risk_score=0.2)]
    analyze_buffered = analyzer.analyze_buffered

    def fail_after_the_first_window():
        if analyzer.analyze_calls:
            analyzer.error = RuntimeError("processing not allowed")
        return analyze_buffered()

    analyzer.analyze_buffered = fail_after_the_first_window
    tyto = _tyto()

    down, up = await run_test(
        tyto,
        frames_to_send=[
            _audio(6.0),
            SleepFrame(sleep=0.3),
            _transcription("Before the failure."),
            _audio(5.0),
            SleepFrame(sleep=0.3),
            _transcription("After the failure."),
        ],
    )

    assert not tyto.is_usable
    assert [f for f in up if isinstance(f, ErrorFrame)]
    assert [f.perception for f in _transcriptions(down)] == [_reading(risk_score=0.2), None]
