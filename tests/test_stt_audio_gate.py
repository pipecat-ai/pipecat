#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for STTAudioGate and how STT services honor it."""

import asyncio
import io
from collections.abc import AsyncGenerator
from dataclasses import dataclass

import pytest
from loguru import logger

from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    ManuallySwitchServiceFrame,
    SpeechControlParamsFrame,
    STTAudioGating,
    STTAudioGatingFrame,
    STTMetadataFrame,
    STTMuteFrame,
    STTUpdateSettingsFrame,
    SystemFrame,
    UserMuteStartedFrame,
    UserMuteStoppedFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.parallel_pipeline import ParallelPipeline
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.service_switcher import ServiceSwitcher
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregator
from pipecat.processors.audio.stt_audio_gate import STTAudioGate
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.deepgram.flux.stt import DeepgramFluxSTTService
from pipecat.services.gladia.stt import GladiaSTTService, GladiaSTTSettings
from pipecat.services.settings import STTSettings
from pipecat.services.soniox.stt import SonioxSTTService, SonioxSTTSettings
from pipecat.services.stt_service import SegmentedSTTService, STTService
from pipecat.services.zoom_ai.stt import ZoomAISTTService
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies

SAMPLE_RATE = 16000
CHUNK_SECS = 0.02
CHUNK_BYTES = int(SAMPLE_RATE * CHUNK_SECS) * 2
VAD = VADParams(start_secs=0.2, stop_secs=0.2)

PARAMS = PipelineParams(
    audio_in_sample_rate=SAMPLE_RATE, enable_metrics=False, enable_usage_metrics=False
)


def _make_stt(
    gating: STTAudioGating = STTAudioGating.FULL, *, server_turns: bool = False
) -> STTService:
    """Build an STT service that records each audio chunk handed to run_stt().

    A factory, so the service-discovery scan in test_service_init.py skips it.
    """

    class _RecordingSTTService(STTService):
        def __init__(self):
            super().__init__()
            self.received: list[bytes] = []

        @property
        def audio_gating(self) -> STTAudioGating:
            return gating

        def service_metadata_frame(self) -> STTMetadataFrame:
            frame = super().service_metadata_frame()
            if server_turns:
                frame.user_turn_strategies = ExternalUserTurnStrategies()
            return frame

        async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
            self.received.append(audio)
            yield None

    return _RecordingSTTService()


# A model that takes agent text needs every frame, as Soniox's does.
NEEDS_EVERY_FRAME_MODEL = "needs-every-frame"


def _make_model_gated_stt(model: str | None = None) -> STTService:
    """Build a recording STT service whose gating depends on its model setting."""

    class _ModelGatedSTTService(STTService):
        def __init__(self):
            super().__init__(settings=STTSettings(model=model))
            self.received: list[bytes] = []

        @property
        def audio_gating(self) -> STTAudioGating:
            if self._settings.model == NEEDS_EVERY_FRAME_MODEL:
                return STTAudioGating.NONE
            return STTAudioGating.FULL

        async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
            self.received.append(audio)
            yield None

    return _ModelGatedSTTService()


def _set_model(model: str) -> list[Frame]:
    # Let the STT metadata the change broadcasts reach the gate.
    return [STTUpdateSettingsFrame(delta=STTSettings(model=model)), SleepFrame(sleep=0.05)]


def _chunk(tag: int) -> InputAudioRawFrame:
    """A 20 ms chunk whose every byte is ``tag``, so it can be told apart."""
    return InputAudioRawFrame(
        audio=bytes([tag]) * CHUNK_BYTES, sample_rate=SAMPLE_RATE, num_channels=1
    )


def _gated(gating: STTAudioGating | None, preroll_secs: float = 1.0) -> STTAudioGatingFrame:
    """What an STTAudioGate sends ahead of the audio it gates."""
    return STTAudioGatingFrame(gated=gating, preroll_secs=preroll_secs)


def _tags(chunks: list[bytes]) -> list[int]:
    return [chunk[0] for chunk in chunks]


def _setup_frames(vad: VADParams | None = VAD) -> list[Frame]:
    # Let the STT metadata broadcast at start reach the gate first.
    frames: list[Frame] = [SleepFrame(sleep=0.05)]
    if vad is not None:
        frames.append(SpeechControlParamsFrame(vad_params=vad))
    return frames


async def _run(gate: STTAudioGate, stt: STTService, frames: list[Frame]):
    return await run_test(Pipeline([gate, stt]), frames_to_send=frames, pipeline_params=PARAMS)


def _audio_tags(frames) -> list[int]:
    return [f.audio[0] for f in frames if isinstance(f, InputAudioRawFrame)]


@pytest.mark.asyncio
async def test_silence_is_withheld_and_speech_onset_released():
    gate, stt = STTAudioGate(preroll_margin_secs=0.0), _make_stt()
    # 0.2 s pre-roll at 20 ms chunks: the last 10 silent chunks.
    silent = [_chunk(i) for i in range(1, 16)]
    speech = [_chunk(100), _chunk(101)]
    after = [_chunk(200), _chunk(201)]

    down, _ = await _run(
        gate,
        stt,
        [
            *_setup_frames(),
            *silent,
            VADUserStartedSpeakingFrame(start_secs=0.2),
            *speech,
            VADUserStoppedSpeakingFrame(stop_secs=0.2),
            *after,
        ],
    )

    assert _tags(stt.received) == [*range(6, 16), 100, 101]
    # Every chunk still reaches the processors after the STT service, once.
    assert _audio_tags(down) == [*range(1, 16), 100, 101, 200, 201]
    assert not any(isinstance(f, STTAudioGatingFrame) for f in down)


@pytest.mark.asyncio
async def test_silence_within_a_user_turn_reaches_the_stt():
    gate, stt = STTAudioGate(preroll_margin_secs=0.0), _make_stt()

    await _run(
        gate,
        stt,
        [
            *_setup_frames(),
            VADUserStartedSpeakingFrame(start_secs=0.2),
            UserStartedSpeakingFrame(),
            _chunk(100),
            VADUserStoppedSpeakingFrame(stop_secs=0.2),
            # Silence before the turn ends, which a service ending turns itself needs.
            _chunk(150),
            _chunk(151),
            UserStoppedSpeakingFrame(),
            _chunk(200),
        ],
    )

    assert _tags(stt.received) == [100, 150, 151]


@pytest.mark.asyncio
async def test_audio_kept_before_a_turn_opens_reaches_the_stt_first():
    # A turn can open without a VAD start, e.g. on a transcript.
    gate, stt = STTAudioGate(preroll_margin_secs=0.0), _make_stt()

    await _run(
        gate,
        stt,
        [
            *_setup_frames(),
            VADUserStartedSpeakingFrame(start_secs=0.2),
            _chunk(10),
            VADUserStoppedSpeakingFrame(stop_secs=0.2),
            _chunk(20),
            _chunk(21),
            UserStartedSpeakingFrame(),
            _chunk(30),
            VADUserStartedSpeakingFrame(start_secs=0.2),
            _chunk(40),
        ],
    )

    assert _tags(stt.received) == [10, 20, 21, 30, 40]


@pytest.mark.asyncio
async def test_silence_is_not_gated_while_the_vad_is_stopped():
    gate, stt = STTAudioGate(preroll_margin_secs=0.0), _make_stt()

    await _run(
        gate,
        stt,
        [
            *_setup_frames(),
            _chunk(1),
            # Nothing would report the next speech, so the kept audio goes first.
            SpeechControlParamsFrame(vad_params=VAD, vad_active=False),
            _chunk(2),
            SpeechControlParamsFrame(vad_params=VAD, vad_active=True),
            _chunk(3),
        ],
    )

    assert _tags(stt.received) == [1, 2]


@pytest.mark.asyncio
async def test_new_vad_params_keep_the_speech_under_way():
    # The VAD reports the end of that speech as usual.
    gate, stt = STTAudioGate(preroll_margin_secs=0.0), _make_stt()

    await _run(
        gate,
        stt,
        [
            *_setup_frames(),
            VADUserStartedSpeakingFrame(start_secs=0.2),
            _chunk(1),
            SpeechControlParamsFrame(vad_params=VAD),
            _chunk(2),
        ],
    )

    assert _tags(stt.received) == [1, 2]


@pytest.mark.asyncio
async def test_stt_hears_speech_when_its_turn_strategies_stop_the_default_vad():
    # Recommending external turn strategies stops the aggregator's default VAD,
    # which has already announced its parameters, so no VAD frame will come.
    gate, stt = STTAudioGate(), _make_stt(server_turns=True)
    aggregator = LLMUserAggregator(LLMContext())

    await run_test(
        Pipeline([gate, stt, aggregator]),
        frames_to_send=[SleepFrame(sleep=0.3), _chunk(1), _chunk(2)],
        pipeline_params=PARAMS,
    )

    assert _tags(stt.received) == [1, 2]


def test_stt_without_audio_passthrough_allows_no_gating():
    # A VAD after the service would hear no audio.
    service = DeepgramFluxSTTService(api_key="test-key", audio_passthrough=False)
    assert service.audio_gating == STTAudioGating.NONE


@pytest.mark.asyncio
async def test_audio_from_while_the_stt_is_muted_is_not_released():
    gate, stt = STTAudioGate(preroll_margin_secs=0.0), _make_stt()

    await _run(
        gate,
        stt,
        [
            *_setup_frames(),
            STTMuteFrame(mute=True),
            _chunk(1),
            STTMuteFrame(mute=False),
            _chunk(2),
            VADUserStartedSpeakingFrame(start_secs=0.2),
            _chunk(3),
        ],
    )

    assert _tags(stt.received) == [2, 3]


@pytest.mark.asyncio
async def test_gate_in_one_parallel_branch_leaves_the_other_branch_alone():
    gate, gated_stt, other_stt = STTAudioGate(), _make_stt(), _make_stt()

    await run_test(
        Pipeline([ParallelPipeline([gate, gated_stt], [other_stt])]),
        frames_to_send=[*_setup_frames(), _chunk(1), _chunk(2)],
        pipeline_params=PARAMS,
    )

    assert _tags(gated_stt.received) == []
    assert _tags(other_stt.received) == [1, 2]


@pytest.mark.asyncio
async def test_service_switched_to_is_told_what_audio_is_gated():
    gate, first, second = STTAudioGate(preroll_margin_secs=0.0), _make_stt(), _make_stt()
    switcher = ServiceSwitcher(services=[first, second])

    await run_test(
        Pipeline([gate, switcher]),
        frames_to_send=[
            *_setup_frames(),
            _chunk(1),
            ManuallySwitchServiceFrame(service=second),
            SleepFrame(sleep=0.05),
            _chunk(2),
            VADUserStartedSpeakingFrame(start_secs=0.2),
            _chunk(3),
        ],
        pipeline_params=PARAMS,
    )

    # Audio skipped before the switch stays with the service that skipped it.
    assert _tags(first.received) == []
    assert _tags(second.received) == [2, 3]


@pytest.mark.asyncio
async def test_service_switched_back_to_gives_back_nothing_from_before():
    gate, first, second = STTAudioGate(preroll_margin_secs=0.0), _make_stt(), _make_stt()
    switcher = ServiceSwitcher(services=[first, second])

    await run_test(
        Pipeline([gate, switcher]),
        frames_to_send=[
            *_setup_frames(),
            _chunk(1),
            ManuallySwitchServiceFrame(service=second),
            SleepFrame(sleep=0.05),
            ManuallySwitchServiceFrame(service=first),
            SleepFrame(sleep=0.05),
            VADUserStartedSpeakingFrame(start_secs=0.2),
            _chunk(2),
        ],
        pipeline_params=PARAMS,
    )

    assert _tags(first.received) == [2]


@pytest.mark.asyncio
async def test_one_service_muted_leaves_the_service_switched_to_gated_as_usual():
    gate, first, second = STTAudioGate(preroll_margin_secs=0.0), _make_stt(), _make_stt()
    switcher = ServiceSwitcher(services=[first, second])

    await run_test(
        Pipeline([gate, switcher]),
        frames_to_send=[
            *_setup_frames(),
            STTMuteFrame(mute=True),
            ManuallySwitchServiceFrame(service=second),
            SleepFrame(sleep=0.05),
            _chunk(1),
            VADUserStartedSpeakingFrame(start_secs=0.2),
            _chunk(2),
        ],
        pipeline_params=PARAMS,
    )

    assert _tags(second.received) == [1, 2]


@pytest.mark.asyncio
async def test_muted_audio_within_a_user_turn_reaches_the_stt():
    # A service that ends utterances on silence still hears the turn end.
    gate, stt = STTAudioGate(), _make_stt(STTAudioGating.MUTE)

    await _run(
        gate,
        stt,
        [
            *_setup_frames(),
            UserStartedSpeakingFrame(),
            UserMuteStartedFrame(),
            _chunk(1),
            UserStoppedSpeakingFrame(),
            _chunk(2),
        ],
    )

    assert _tags(stt.received) == [1]


@pytest.mark.asyncio
async def test_preroll_covers_vad_start_secs_plus_margin():
    gate, stt = STTAudioGate(preroll_margin_secs=0.1), _make_stt()

    await _run(
        gate,
        stt,
        [
            *_setup_frames(),
            *[_chunk(i) for i in range(1, 31)],
            VADUserStartedSpeakingFrame(start_secs=0.2),
        ],
    )

    assert _tags(stt.received) == list(range(16, 31))


@pytest.mark.asyncio
async def test_fixed_preroll_ignores_vad_params():
    gate, stt = STTAudioGate(preroll_secs=0.06), _make_stt()

    await _run(
        gate,
        stt,
        [
            *_setup_frames(),
            *[_chunk(i) for i in range(1, 11)],
            VADUserStartedSpeakingFrame(start_secs=0.2),
        ],
    )

    assert _tags(stt.received) == [8, 9, 10]


@pytest.mark.asyncio
async def test_without_vad_params_all_audio_is_transcribed():
    gate, stt = STTAudioGate(), _make_stt()

    await _run(gate, stt, [*_setup_frames(vad=None), _chunk(1), _chunk(2)])

    assert _tags(stt.received) == [1, 2]


@pytest.mark.asyncio
async def test_service_that_needs_every_frame_is_not_gated():
    gate, stt = STTAudioGate(), _make_stt(STTAudioGating.NONE)

    await _run(
        gate,
        stt,
        [*_setup_frames(), _chunk(1), UserMuteStartedFrame(), _chunk(2), UserMuteStoppedFrame()],
    )

    assert _tags(stt.received) == [1, 2]


@pytest.mark.asyncio
async def test_mute_only_service_hears_silence_but_not_muted_audio():
    gate, stt = STTAudioGate(), _make_stt(STTAudioGating.MUTE)

    await _run(
        gate,
        stt,
        [
            *_setup_frames(),
            _chunk(1),
            UserMuteStartedFrame(),
            _chunk(2),
            UserMuteStoppedFrame(),
            _chunk(3),
        ],
    )

    assert _tags(stt.received) == [1, 3]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "gating,expected",
    [(STTAudioGating.FULL, []), (STTAudioGating.MUTE, [1])],
)
async def test_server_side_turn_detection_is_gated_as_far_as_the_stt_allows(gating, expected):
    gate, stt = STTAudioGate(), _make_stt(gating, server_turns=True)

    await _run(
        gate,
        stt,
        [*_setup_frames(), _chunk(1), UserMuteStartedFrame(), _chunk(2), UserMuteStoppedFrame()],
    )

    assert _tags(stt.received) == expected


@pytest.mark.asyncio
async def test_audio_kept_before_a_mute_is_not_released_after_it():
    gate, stt = STTAudioGate(preroll_margin_secs=0.0), _make_stt()

    await _run(
        gate,
        stt,
        [
            *_setup_frames(),
            _chunk(1),
            _chunk(2),
            UserMuteStartedFrame(),
            _chunk(3),
            UserMuteStoppedFrame(),
            _chunk(4),
            VADUserStartedSpeakingFrame(start_secs=0.2),
            _chunk(5),
        ],
    )

    assert _tags(stt.received) == [4, 5]


@pytest.mark.asyncio
async def test_speech_started_while_muted_is_transcribed_from_unmute():
    gate, stt = STTAudioGate(), _make_stt()

    await _run(
        gate,
        stt,
        [
            *_setup_frames(),
            UserMuteStartedFrame(),
            _chunk(1),
            VADUserStartedSpeakingFrame(start_secs=0.2),
            _chunk(2),
            UserMuteStoppedFrame(),
            _chunk(3),
        ],
    )

    assert _tags(stt.received) == [3]


@dataclass
class _SpeechStarted(SystemFrame):
    """Tells _UpstreamVAD to report speech, unseen by the processors before it."""


class _UpstreamVAD(FrameProcessor):
    """Stands in for the user aggregator's VAD, which reports speech upstream."""

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, _SpeechStarted):
            await self.push_frame(
                VADUserStartedSpeakingFrame(start_secs=0.2), FrameDirection.UPSTREAM
            )
        else:
            await self.push_frame(frame, direction)


@pytest.mark.asyncio
async def test_vad_after_the_stt_service_opens_the_gate():
    gate, stt = STTAudioGate(preroll_margin_secs=0.0), _make_stt()

    await run_test(
        Pipeline([gate, stt, _UpstreamVAD()]),
        frames_to_send=[
            *_setup_frames(),
            *[_chunk(i) for i in range(1, 13)],
            _SpeechStarted(),
            SleepFrame(sleep=0.05),
            _chunk(100),
        ],
        pipeline_params=PARAMS,
    )

    assert _tags(stt.received) == [*range(3, 13), 100]


@pytest.mark.asyncio
async def test_metadata_from_an_stt_service_before_the_gate_is_ignored():
    stt, gate = _make_stt(), STTAudioGate()

    down, _ = await run_test(
        Pipeline([stt, gate]),
        frames_to_send=[*_setup_frames(), _chunk(1), _chunk(2)],
        pipeline_params=PARAMS,
    )

    assert sum(isinstance(f, InputAudioRawFrame) for f in down) == 2
    assert not any(isinstance(f, STTAudioGatingFrame) for f in down)


@pytest.mark.asyncio
async def test_gating_narrowed_mid_call_stops_the_gate():
    gate, stt = STTAudioGate(), _make_model_gated_stt()

    down, _ = await _run(
        gate,
        stt,
        [
            *_setup_frames(),
            *[_chunk(i) for i in range(1, 4)],
            *_set_model(NEEDS_EVERY_FRAME_MODEL),
            *[_chunk(i) for i in range(4, 7)],
        ],
    )

    # The STT drops the silence it skipped, 1-3, and transcribes from then on.
    assert _tags(stt.received) == [4, 5, 6]
    # The change goes only to the gate; downstream keeps the metadata from start.
    assert sum(isinstance(f, STTMetadataFrame) for f in down) == 1


@pytest.mark.asyncio
async def test_gating_widened_mid_call_starts_the_gate():
    gate, stt = STTAudioGate(), _make_model_gated_stt(NEEDS_EVERY_FRAME_MODEL)

    down, _ = await _run(
        gate,
        stt,
        [
            *_setup_frames(),
            *[_chunk(i) for i in range(1, 4)],
            *_set_model("any-other-model"),
            *[_chunk(i) for i in range(4, 7)],
        ],
    )

    assert _tags(stt.received) == [1, 2, 3]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "gating, expected",
    [(STTAudioGating.NONE, [1, 2]), (STTAudioGating.MUTE, [2])],
)
async def test_stt_service_skips_muted_audio_only_if_its_gating_allows(gating, expected):
    stt = _make_stt(gating)
    frames = [_gated(STTAudioGating.MUTE), _chunk(1), _gated(None), _chunk(2)]

    await run_test(Pipeline([stt]), frames_to_send=frames, pipeline_params=PARAMS)

    assert _tags(stt.received) == expected


@pytest.mark.asyncio
async def test_audio_gated_after_gating_narrowed_is_transcribed():
    stt = _make_model_gated_stt()
    skipped = [_chunk(i) for i in (1, 2)]
    # Gated by a gate that has not yet heard the gating narrowed.
    late = _chunk(3)

    await run_test(
        Pipeline([stt]),
        frames_to_send=[
            _gated(STTAudioGating.FULL),
            *skipped,
            *_set_model(NEEDS_EVERY_FRAME_MODEL),
            late,
            _gated(None),
            _chunk(4),
        ],
        pipeline_params=PARAMS,
    )

    assert _tags(stt.received) == [3, 4]


def _make_segmented_stt() -> SegmentedSTTService:
    """Build a segmented STT service that records each segment it transcribes."""

    class _RecordingSegmentedSTTService(SegmentedSTTService):
        def __init__(self):
            super().__init__(sample_rate=SAMPLE_RATE, trailing_silence_secs=0)
            self.segments: list[bytes] = []

        @property
        def wants_wav_segments(self) -> bool:
            return False

        async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
            self.segments.append(audio)
            yield None

    return _RecordingSegmentedSTTService()


@pytest.mark.asyncio
async def test_segment_does_not_open_with_audio_from_before_a_mute():
    gate, stt = STTAudioGate(), _make_segmented_stt()

    await _run(
        gate,
        stt,
        [
            *_setup_frames(),
            _chunk(1),
            UserMuteStartedFrame(),
            _chunk(2),
            VADUserStartedSpeakingFrame(start_secs=0.2),
            _chunk(3),
            VADUserStoppedSpeakingFrame(stop_secs=0.2),
        ],
    )

    assert stt.segments == []


@dataclass
class _ReconnectStarted(SystemFrame):
    """Tells the reconnecting STT service to start a reconnect it holds open."""


@dataclass
class _ReconnectDone(SystemFrame):
    """Tells the reconnecting STT service to finish its reconnect."""


def _make_resampler_logging_stt(*, reconnect_fails: bool = False) -> STTService:
    """Build an STT service that logs each resampled chunk and resampler reset.

    A reconnect starts on ``_ReconnectStarted`` and lasts until ``_ReconnectDone``.
    """

    class _LoggingResampler:
        def __init__(self, log: list):
            self._log = log

        async def resample(self, audio: bytes, in_rate: int, out_rate: int) -> bytes:
            self._log.append(audio[0])
            return audio

        async def reset(self):
            self._log.append("reset")

    class _ReconnectingSTTService(STTService):
        def __init__(self):
            super().__init__()
            self.log: list = []
            self._send_resampler = _LoggingResampler(self.log)
            self._reconnected = asyncio.Event()

        @property
        def audio_gating(self) -> STTAudioGating:
            return STTAudioGating.FULL

        async def process_frame(self, frame: Frame, direction: FrameDirection):
            if isinstance(frame, _ReconnectStarted):
                self.create_task(self._reconnect())
            elif isinstance(frame, _ReconnectDone):
                self._reconnected.set()
            await super().process_frame(frame, direction)

        async def _do_reconnect(self):
            await self._reconnected.wait()
            if reconnect_fails:
                raise ConnectionError("reconnect refused")

        async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
            yield None

    return _ReconnectingSTTService()


@pytest.mark.asyncio
async def test_audio_withheld_during_a_reconnect_resets_the_resampler_in_order():
    stt = _make_resampler_logging_stt()

    await run_test(
        Pipeline([stt]),
        frames_to_send=[
            _chunk(1),
            _ReconnectStarted(),
            SleepFrame(sleep=0.05),
            _chunk(2),
            # Kept nothing, so nothing is given back.
            _gated(STTAudioGating.FULL, preroll_secs=0.0),
            _chunk(3),
            _gated(None),
            _chunk(4),
            _ReconnectDone(),
            SleepFrame(sleep=0.05),
        ],
        pipeline_params=PARAMS,
    )

    # The resampler restarts where the withheld chunk was, not where it was queued.
    assert stt.log == [1, 2, "reset", 4]


@pytest.mark.asyncio
async def test_a_gap_after_the_audio_held_in_a_reconnect_resets_before_the_next_audio():
    stt = _make_resampler_logging_stt()

    await run_test(
        Pipeline([stt]),
        frames_to_send=[
            _chunk(1),
            _ReconnectStarted(),
            SleepFrame(sleep=0.05),
            _chunk(2),
            # Kept nothing, so nothing is given back.
            _gated(STTAudioGating.FULL, preroll_secs=0.0),
            _chunk(3),
            _gated(None),
            _ReconnectDone(),
            SleepFrame(sleep=0.05),
            _chunk(4),
        ],
        pipeline_params=PARAMS,
    )

    assert stt.log == [1, 2, "reset", 4]


@pytest.mark.asyncio
async def test_audio_dropped_by_a_failed_reconnect_resets_before_the_next_audio():
    stt = _make_resampler_logging_stt(reconnect_fails=True)

    await run_test(
        Pipeline([stt]),
        frames_to_send=[
            _chunk(1),
            _ReconnectStarted(),
            SleepFrame(sleep=0.05),
            _chunk(2),
            _ReconnectDone(),
            SleepFrame(sleep=0.05),
            _chunk(3),
        ],
        pipeline_params=PARAMS,
    )

    assert stt.log == [1, "reset", 3]


@pytest.mark.asyncio
async def test_audio_withheld_again_after_a_release_is_a_new_gap():
    stt = _make_resampler_logging_stt()
    first, second = _chunk(1), _chunk(2)

    await run_test(
        Pipeline([stt]),
        frames_to_send=[
            _gated(STTAudioGating.FULL),
            first,
            _gated(None),
            _gated(STTAudioGating.FULL),
            second,
            _gated(None),
        ],
        pipeline_params=PARAMS,
    )

    assert stt.log == ["reset", 1, "reset", 2]


@pytest.mark.asyncio
async def test_silence_skipped_before_gating_narrowed_is_dropped():
    # A settings update runs beside the incoming audio, so the silence would
    # reach the service after newer audio.
    stt = _make_model_gated_stt()

    await run_test(
        Pipeline([stt]),
        frames_to_send=[
            _gated(STTAudioGating.FULL),
            _chunk(1),
            *_set_model(NEEDS_EVERY_FRAME_MODEL),
        ],
        pipeline_params=PARAMS,
    )

    assert _tags(stt.received) == []


@pytest.mark.asyncio
async def test_settings_update_to_an_inactive_service_sends_nothing_it_kept():
    gate, first, second = (
        STTAudioGate(preroll_margin_secs=0.0),
        _make_model_gated_stt(),
        _make_model_gated_stt(),
    )
    switcher = ServiceSwitcher(services=[first, second])

    await run_test(
        Pipeline([gate, switcher]),
        frames_to_send=[
            *_setup_frames(),
            _chunk(1),
            ManuallySwitchServiceFrame(service=second),
            SleepFrame(sleep=0.05),
            STTUpdateSettingsFrame(delta=STTSettings(model=NEEDS_EVERY_FRAME_MODEL), service=first),
            SleepFrame(sleep=0.05),
        ],
        pipeline_params=PARAMS,
    )

    assert _tags(first.received) == []


def test_default_gating_follows_keepalive():
    class _Plain(STTService):
        async def run_stt(self, audio: bytes):
            yield None

    assert _Plain().audio_gating == STTAudioGating.NONE
    assert _Plain(keepalive_timeout=3.0).audio_gating == STTAudioGating.FULL
    assert _Plain(keepalive_timeout=3.0).service_metadata_frame().audio_gating == (
        STTAudioGating.FULL
    )


def test_segmented_services_gate_only_muted_audio():
    class _Segmented(SegmentedSTTService):
        async def run_stt(self, audio: bytes):
            yield None

    assert _Segmented().audio_gating == STTAudioGating.MUTE


def test_flux_can_be_fully_gated():
    assert DeepgramFluxSTTService(api_key="test-key").audio_gating == STTAudioGating.FULL


@pytest.mark.parametrize(
    "service",
    [
        lambda: SonioxSTTService(
            api_key="test-key",
            vad_force_turn_endpoint=False,
            settings=SonioxSTTSettings(enable_agent_text_input=False),
        ),
        lambda: GladiaSTTService(api_key="test-key", settings=GladiaSTTSettings(enable_vad=True)),
        lambda: ZoomAISTTService(api_key="test-key", vad_force_turn_endpoint=False),
    ],
    ids=["soniox", "gladia", "zoom"],
)
def test_server_side_turn_detection_can_be_fully_gated(service):
    # The gate passes on the silence within a user turn, which ends the turn.
    assert service().audio_gating == STTAudioGating.FULL


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "gating,warning",
    [
        (STTAudioGating.FULL, ""),
        (STTAudioGating.MUTE, "so its silence is not gated"),
        (STTAudioGating.NONE, "so its silence and muted audio is not gated"),
    ],
)
async def test_gate_warns_when_the_stt_limits_what_it_gates(gating, warning):
    sink = io.StringIO()
    handler_id = logger.add(sink, level="WARNING", format="{message}")
    try:
        await _run(STTAudioGate(), _make_stt(gating), _setup_frames())
    finally:
        logger.remove(handler_id)

    if warning:
        assert warning in sink.getvalue()
    else:
        assert "is not gated" not in sink.getvalue()


def test_negative_preroll_is_rejected():
    with pytest.raises(ValueError):
        STTAudioGate(preroll_secs=-1)
    with pytest.raises(ValueError):
        STTAudioGate(preroll_margin_secs=-1)
