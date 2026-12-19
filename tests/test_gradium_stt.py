#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import base64
import json
from collections.abc import Callable
from contextlib import asynccontextmanager

import pytest
from websockets.protocol import State

from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    StartFrame,
    STTUpdateSettingsFrame,
    TranscriptionFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.gradium import stt as gradium_stt
from pipecat.services.gradium.stt import GradiumSTTService
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup


class FakeGradiumConnection:
    """A Gradium connection that records what the service sends.

    The test plays the server: it feeds the messages the service receives, or
    closes the connection from the server side.
    """

    def __init__(self):
        self.state = State.OPEN
        self.sent: list[dict] = []
        self.incoming: asyncio.Queue[str | None] = asyncio.Queue()
        self.idle = asyncio.Event()

    async def send(self, message):
        self.sent.append(json.loads(message))

    async def recv(self):
        return json.dumps({"type": "ready"})

    async def ping(self):
        return None

    async def close(self):
        self.state = State.CLOSED
        self.incoming.put_nowait(None)

    async def feed(self, *messages: dict):
        """Deliver server messages and wait until the service has handled them."""
        self.idle.clear()
        for message in messages:
            self.incoming.put_nowait(json.dumps(message))
        await asyncio.wait_for(self.idle.wait(), timeout=1.0)

    def close_from_server(self):
        self.incoming.put_nowait(None)

    def sent_of_type(self, type_: str) -> list[dict]:
        return [message for message in self.sent if message["type"] == type_]

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.incoming.empty():
            self.idle.set()
        message = await self.incoming.get()
        if message is None:
            raise StopAsyncIteration
        return message


@pytest.fixture
def connections(monkeypatch) -> list[FakeGradiumConnection]:
    """Every connection the service opens, in order."""
    opened: list[FakeGradiumConnection] = []

    async def websocket_connect(uri, **kwargs):
        connection = FakeGradiumConnection()
        opened.append(connection)
        return connection

    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", websocket_connect)
    return opened


def _service(*, enable_turn_detection: bool = True, **kwargs) -> GradiumSTTService:
    return GradiumSTTService(
        api_key="test-key",
        sample_rate=16000,
        enable_turn_detection=enable_turn_detection,
        **kwargs,
    )


def _record(service: GradiumSTTService) -> list[Frame]:
    """Record the frames the service pushes and broadcasts, each broadcast once."""
    frames: list[Frame] = []

    async def broadcast_frame(frame_cls: type[Frame], **kwargs):
        frames.append(frame_cls(**kwargs))

    @service.event_handler("on_after_push_frame")
    async def on_after_push_frame(processor, frame):
        frames.append(frame)

    service.broadcast_frame = broadcast_frame
    return frames


def _of_type(frames: list[Frame], frame_type: type) -> list:
    return [frame for frame in frames if isinstance(frame, frame_type)]


async def _wait_until(predicate: Callable[[], bool]):
    async with asyncio.timeout(1.0):
        while not predicate():
            await asyncio.sleep(0.005)


@asynccontextmanager
async def _running(service: GradiumSTTService, *, sample_rate: int = 16000):
    await service.setup(frame_processor_setup(TaskManager(), audio_in_sample_rate=sample_rate))
    try:
        await service.process_frame(
            StartFrame(audio_in_sample_rate=sample_rate), FrameDirection.DOWNSTREAM
        )
        yield
    finally:
        await service.cleanup()


def _step(inactivity: float, horizon: float = 3.0) -> dict:
    return {"type": "step", "vad": [{"horizon_s": horizon, "inactivity_prob": inactivity}]}


def test_gradium_recommends_external_strategies_only_with_turn_detection():
    assert isinstance(
        _service().service_metadata_frame().user_turn_strategies, ExternalUserTurnStrategies
    )
    assert (
        _service(enable_turn_detection=False).service_metadata_frame().user_turn_strategies is None
    )


def test_gradium_turn_detection_settings_are_set_only_with_turn_detection():
    on = _service().settings
    off = _service(enable_turn_detection=False).settings

    assert (on.eot_horizon_s, on.eot_threshold, on.post_flush_cooldown_frames) == (3.0, 0.5, 8)
    assert (off.eot_horizon_s, off.eot_threshold, off.post_flush_cooldown_frames) == (
        None,
        None,
        None,
    )


def test_gradium_turn_detection_settings_passed_in_win_over_the_defaults():
    settings = _service(settings=GradiumSTTService.Settings(eot_threshold=0.7)).settings

    assert settings.eot_threshold == 0.7
    assert settings.eot_horizon_s == 3.0


@pytest.mark.asyncio
async def test_gradium_update_reconnects_only_for_connection_bound_settings(connections):
    for delta, opened in (
        (GradiumSTTService.Settings(eot_threshold=0.7), 1),
        (GradiumSTTService.Settings(delay_in_frames=8), 2),
    ):
        connections.clear()
        service = _service()
        async with _running(service):
            await service.process_frame(
                STTUpdateSettingsFrame(delta=delta), FrameDirection.DOWNSTREAM
            )

            assert len(connections) == opened
            setup = connections[-1].sent_of_type("setup")[0]
            assert setup["json_config"]["delay_in_frames"] == service.settings.delay_in_frames


def test_gradium_supports_ttfs_only_without_turn_detection():
    assert not _service().supports_ttfs
    assert _service(enable_turn_detection=False).supports_ttfs


@pytest.mark.asyncio
async def test_gradium_a_vad_stop_flushes_only_without_turn_detection(connections):
    for enable_turn_detection, flushes in ((False, 1), (True, 0)):
        connections.clear()
        service = _service(enable_turn_detection=enable_turn_detection)
        async with _running(service):
            await service.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)

            assert len(connections[0].sent_of_type("flush")) == flushes


@pytest.mark.asyncio
async def test_gradium_a_vad_stop_transcript_is_finalized_by_its_flush_ack(
    connections, monkeypatch
):
    monkeypatch.setattr(gradium_stt, "TRANSCRIPT_AGGREGATION_DELAY", 0)
    service = _service(enable_turn_detection=False)
    frames = _record(service)
    async with _running(service):
        connection = connections[0]
        await service.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        assert connection.sent_of_type("flush") == [{"type": "flush", "flush_id": "1"}]

        # The server returns the id as a number.
        await connection.feed({"type": "text", "text": "hello"}, {"type": "flushed", "flush_id": 1})
        await _wait_until(lambda: _of_type(frames, TranscriptionFrame))

    [transcription] = _of_type(frames, TranscriptionFrame)
    assert transcription.text == "hello"
    assert transcription.finalized


@pytest.mark.asyncio
async def test_gradium_the_ack_of_an_earlier_flush_does_not_finalize_the_transcript(
    connections, monkeypatch
):
    monkeypatch.setattr(gradium_stt, "TRANSCRIPT_AGGREGATION_DELAY", 0)
    service = _service(enable_turn_detection=False)
    frames = _record(service)
    async with _running(service):
        connection = connections[0]
        # Two VAD stops in a row: the first flush's ack arrives after the second flush.
        await service.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        await service.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)

        await connection.feed({"type": "text", "text": "hello"}, {"type": "flushed", "flush_id": 1})
        await _wait_until(lambda: len(_of_type(frames, TranscriptionFrame)) == 1)
        await connection.feed({"type": "text", "text": "world"}, {"type": "flushed", "flush_id": 2})
        await _wait_until(lambda: len(_of_type(frames, TranscriptionFrame)) == 2)

    assert [(f.text, f.finalized) for f in _of_type(frames, TranscriptionFrame)] == [
        ("hello", False),
        ("world", True),
    ]


@pytest.mark.asyncio
async def test_gradium_a_vad_stop_with_no_connection_requests_no_finalization(
    connections, monkeypatch
):
    monkeypatch.setattr(gradium_stt, "TRANSCRIPT_AGGREGATION_DELAY", 0)
    service = _service(enable_turn_detection=False)
    frames = _record(service)
    async with _running(service):
        connection = connections[0]
        connection.state = State.CLOSED

        await service.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        assert not connection.sent_of_type("flush")

        # An ack carrying the current flush count confirms a requested finalization.
        await connection.feed({"type": "text", "text": "hello"}, {"type": "flushed", "flush_id": 0})
        await _wait_until(lambda: _of_type(frames, TranscriptionFrame))

    assert not _of_type(frames, TranscriptionFrame)[0].finalized


@pytest.mark.asyncio
async def test_gradium_turn_detection_the_signal_falling_below_the_threshold_proposes_a_turn_start(
    connections,
):
    service = _service()
    frames = _record(service)
    async with _running(service):
        await connections[0].feed(_step(0.9), _step(0.2))

    assert len(_of_type(frames, ProposedUserStartedSpeakingFrame)) == 1
    # The strategies own the interruption; the service only proposes.
    assert not _of_type(frames, InterruptionFrame)


@pytest.mark.asyncio
async def test_gradium_turn_detection_a_signal_that_starts_low_opens_nothing(connections):
    # With nothing heard yet the estimate starts low and climbs; that is not
    # speech. Only a dip after the signal has read inactive is.
    service = _service()
    frames = _record(service)
    async with _running(service):
        await connections[0].feed(_step(0.1), _step(0.3), _step(0.45))

    assert not _of_type(frames, ProposedUserStartedSpeakingFrame)


@pytest.mark.asyncio
async def test_gradium_turn_detection_watches_the_horizon_closest_to_the_setting(connections):
    service = _service(settings=GradiumSTTService.Settings(eot_horizon_s=1.0))
    frames = _record(service)

    def step(one_second: float, three_seconds: float) -> dict:
        return {
            "type": "step",
            "vad": [
                {"horizon_s": 1.0, "inactivity_prob": one_second},
                {"horizon_s": 3.0, "inactivity_prob": three_seconds},
            ],
        }

    async with _running(service):
        await connections[0].feed(step(0.9, 0.1), step(0.2, 0.1))

    assert len(_of_type(frames, ProposedUserStartedSpeakingFrame)) == 1


@pytest.mark.asyncio
async def test_gradium_turn_detection_a_step_at_the_threshold_ends_an_open_turn_with_a_flush(
    connections,
):
    service = _service()
    frames = _record(service)
    async with _running(service):
        connection = connections[0]
        await connection.feed(_step(0.9), _step(0.2))

        await connection.feed(_step(0.5))

        assert len(connection.sent_of_type("flush")) == 1
    assert isinstance(frames[-1], ProposedUserStoppedSpeakingFrame)


@pytest.mark.asyncio
async def test_gradium_turn_detection_the_flush_ack_holds_the_ending_phase_until_the_transcript(
    connections,
):
    # The turn's transcript is still aggregating, so no new turn may start yet.
    service = _service(settings=GradiumSTTService.Settings(post_flush_cooldown_frames=0))
    frames = _record(service)
    async with _running(service):
        connection = connections[0]
        await connection.feed(_step(0.9), _step(0.2), {"type": "text", "text": "hi"}, _step(0.9))

        await connection.feed({"type": "flushed", "flush_id": 1}, _step(0.9), _step(0.2))

        assert len(_of_type(frames, ProposedUserStartedSpeakingFrame)) == 1
        await _wait_until(lambda: _of_type(frames, TranscriptionFrame))


@pytest.mark.asyncio
async def test_gradium_turn_detection_speech_continuing_through_a_flush_opens_a_turn(
    connections, monkeypatch
):
    # After a flush the signal follows the audio: a user who keeps talking
    # reads low straight away, without first reading inactive.
    monkeypatch.setattr(gradium_stt, "TRANSCRIPT_AGGREGATION_DELAY", 0)
    service = _service(settings=GradiumSTTService.Settings(post_flush_cooldown_frames=2))
    frames = _record(service)
    async with _running(service):
        connection = connections[0]
        await connection.feed(
            _step(0.9), _step(0.2), {"type": "text", "text": "I'd like to book a"}, _step(0.9)
        )
        await connection.feed({"type": "flushed", "flush_id": 1})
        await _wait_until(lambda: _of_type(frames, TranscriptionFrame))

        await connection.feed(_step(0.1), _step(0.1), _step(0.1))

    assert _of_type(frames, TranscriptionFrame)[0].text == "I'd like to book a"
    assert len(_of_type(frames, ProposedUserStartedSpeakingFrame)) == 2
    assert isinstance(frames[-1], ProposedUserStartedSpeakingFrame)


@pytest.mark.asyncio
async def test_gradium_turn_detection_an_empty_turn_still_arms_the_next_turn(
    connections, monkeypatch
):
    monkeypatch.setattr(gradium_stt, "TRANSCRIPT_AGGREGATION_DELAY", 0)
    service = _service(settings=GradiumSTTService.Settings(post_flush_cooldown_frames=0))
    frames = _record(service)
    async with _running(service):
        connection = connections[0]
        await connection.feed(_step(0.9), _step(0.2), _step(0.9), {"type": "flushed"})
        # Let the transcript aggregation, which has nothing to push, finish.
        await asyncio.sleep(0.05)

        await connection.feed(_step(0.2))

    assert not _of_type(frames, TranscriptionFrame)
    assert len(_of_type(frames, ProposedUserStartedSpeakingFrame)) == 2


@pytest.mark.asyncio
async def test_gradium_turn_detection_no_start_before_the_previous_transcript_is_pushed(
    connections, monkeypatch
):
    # With no cooldown, steps after the flush ack are read at once; the turn's
    # transcript must still go out before the next start proposal.
    monkeypatch.setattr(gradium_stt, "TRANSCRIPT_AGGREGATION_DELAY", 0)
    service = _service(settings=GradiumSTTService.Settings(post_flush_cooldown_frames=0))
    frames = _record(service)
    async with _running(service):
        connection = connections[0]
        await connection.feed(
            _step(0.9), _step(0.2), {"type": "text", "text": "first turn"}, _step(0.9)
        )

        await connection.feed({"type": "flushed", "flush_id": 1}, _step(0.1))
        assert len(_of_type(frames, ProposedUserStartedSpeakingFrame)) == 1

        await _wait_until(lambda: _of_type(frames, TranscriptionFrame))
        await connection.feed(_step(0.1))

    assert _of_type(frames, TranscriptionFrame)[0].text == "first turn"
    assert len(_of_type(frames, ProposedUserStartedSpeakingFrame)) == 2
    assert isinstance(frames[-1], ProposedUserStartedSpeakingFrame)


@pytest.mark.asyncio
async def test_gradium_without_turn_detection_a_flush_ack_leaves_turns_alone(
    connections, monkeypatch
):
    monkeypatch.setattr(gradium_stt, "TRANSCRIPT_AGGREGATION_DELAY", 0)
    service = _service(enable_turn_detection=False)
    frames = _record(service)
    async with _running(service):
        await connections[0].feed(
            {"type": "text", "text": "hello"}, {"type": "flushed"}, _step(0.9), _step(0.1)
        )
        await _wait_until(lambda: _of_type(frames, TranscriptionFrame))

    assert _of_type(frames, TranscriptionFrame)[0].text == "hello"
    assert not _of_type(
        frames, (ProposedUserStartedSpeakingFrame, ProposedUserStoppedSpeakingFrame)
    )


@pytest.mark.asyncio
async def test_gradium_turn_detection_a_failed_transcript_push_still_arms_the_next_turn(
    connections, monkeypatch
):
    monkeypatch.setattr(gradium_stt, "TRANSCRIPT_AGGREGATION_DELAY", 0)
    service = _service(settings=GradiumSTTService.Settings(post_flush_cooldown_frames=0))
    frames = _record(service)
    failed = asyncio.Event()

    async def emit_stt_usage_metrics():
        failed.set()
        raise RuntimeError("push failed")

    service.emit_stt_usage_metrics = emit_stt_usage_metrics
    async with _running(service):
        connection = connections[0]
        await connection.feed(
            _step(0.9),
            _step(0.2),
            {"type": "text", "text": "lost"},
            _step(0.9),
            {"type": "flushed"},
        )
        await asyncio.wait_for(failed.wait(), timeout=1.0)
        # Let the failed transcript aggregation finish.
        await asyncio.sleep(0.05)

        await connection.feed(_step(0.2))

    assert not _of_type(frames, TranscriptionFrame)
    assert len(_of_type(frames, ProposedUserStartedSpeakingFrame)) == 2


@pytest.mark.asyncio
async def test_gradium_turn_detection_the_transcript_finalizes_on_the_spot_when_the_flush_cannot_be_sent(
    connections,
):
    # The connection isn't open, so no "flushed" acknowledgment is coming to finalize it.
    service = _service()
    frames = _record(service)
    async with _running(service):
        connection = connections[0]
        await connection.feed(_step(0.9), _step(0.2), {"type": "text", "text": "so far"})
        connection.state = State.CLOSED

        await connection.feed(_step(0.9))

        assert not connection.sent_of_type("flush")
        assert _of_type(frames, TranscriptionFrame)[0].text == "so far"
        assert len(_of_type(frames, ProposedUserStoppedSpeakingFrame)) == 1

        # Turn detection starts over: a dip opens a turn only after an inactive reading.
        await connection.feed(_step(0.2))
        assert len(_of_type(frames, ProposedUserStartedSpeakingFrame)) == 1
        await connection.feed(_step(0.9), _step(0.2))
        assert len(_of_type(frames, ProposedUserStartedSpeakingFrame)) == 2


@pytest.mark.asyncio
async def test_gradium_turn_detection_ignores_the_signal_during_the_post_flush_cooldown(
    connections, monkeypatch
):
    # The steps right after a flush can read as speech resuming; none of them
    # may open a turn, and the first one past the cooldown may.
    monkeypatch.setattr(gradium_stt, "TRANSCRIPT_AGGREGATION_DELAY", 0)
    service = _service(settings=GradiumSTTService.Settings(post_flush_cooldown_frames=2))
    frames = _record(service)
    async with _running(service):
        connection = connections[0]
        await connection.feed(
            _step(0.9), _step(0.2), {"type": "text", "text": "hi"}, _step(0.9), {"type": "flushed"}
        )
        await _wait_until(lambda: _of_type(frames, TranscriptionFrame))

        # Neither an inactive reading nor the dip after it counts while cooling down.
        await connection.feed(_step(0.9), _step(0.2))
        assert len(_of_type(frames, ProposedUserStartedSpeakingFrame)) == 1

        await connection.feed(_step(0.9), _step(0.2))
        assert len(_of_type(frames, ProposedUserStartedSpeakingFrame)) == 2


@pytest.mark.asyncio
async def test_gradium_turn_detection_no_new_start_while_the_flush_is_unacknowledged(connections):
    service = _service()
    frames = _record(service)
    async with _running(service):
        await connections[0].feed(_step(0.9), _step(0.2), _step(0.9), _step(0.2))

    assert len(_of_type(frames, ProposedUserStartedSpeakingFrame)) == 1


@pytest.mark.asyncio
async def test_gradium_a_reconnect_pushes_the_text_so_far_and_keeps_an_open_turn_open(
    connections, monkeypatch
):
    # The user may still be speaking; the new connection's signal ends the turn.
    monkeypatch.setattr(gradium_stt, "TRANSCRIPT_AGGREGATION_DELAY", 0)
    service = _service(settings=GradiumSTTService.Settings(post_flush_cooldown_frames=0))
    frames = _record(service)
    async with _running(service):
        first = connections[0]
        # A first turn, so the second turn's flush would count past 1.
        await first.feed(_step(0.9), _step(0.2), {"type": "text", "text": "hi"}, _step(0.9))
        await first.feed({"type": "flushed", "flush_id": 1})
        await _wait_until(lambda: _of_type(frames, TranscriptionFrame))
        await first.feed(_step(0.2), {"type": "text", "text": "book a table"})

        first.close_from_server()
        await _wait_until(lambda: len(connections) == 2)
        second = connections[1]

        transcriptions = _of_type(frames, TranscriptionFrame)
        assert [f.text for f in transcriptions] == ["hi", "book a table"]
        assert len(_of_type(frames, ProposedUserStoppedSpeakingFrame)) == 1

        # The turn is still open, and the new connection counts flushes from 1.
        await second.feed(_step(0.9))
        assert len(_of_type(frames, ProposedUserStoppedSpeakingFrame)) == 2
        assert second.sent_of_type("flush") == [{"type": "flush", "flush_id": "1"}]


@pytest.mark.asyncio
async def test_gradium_a_reconnect_clears_the_post_flush_cooldown(connections, monkeypatch):
    monkeypatch.setattr(gradium_stt, "TRANSCRIPT_AGGREGATION_DELAY", 0)
    service = _service()
    frames = _record(service)
    async with _running(service):
        first = connections[0]
        await first.feed(_step(0.9), _step(0.2), {"type": "text", "text": "hi"}, _step(0.9))
        await first.feed({"type": "flushed", "flush_id": 1})
        await _wait_until(lambda: _of_type(frames, TranscriptionFrame))

        first.close_from_server()
        await _wait_until(lambda: len(connections) == 2)

        await connections[1].feed(_step(0.9), _step(0.2))

    assert len(_of_type(frames, ProposedUserStartedSpeakingFrame)) == 2


@pytest.mark.asyncio
async def test_gradium_a_reconnect_while_ending_pushes_the_transcript_without_a_second_stop(
    connections,
):
    service = _service()
    frames = _record(service)
    async with _running(service):
        first = connections[0]
        await first.feed(_step(0.9), _step(0.2), {"type": "text", "text": "the tail"}, _step(0.9))

        first.close_from_server()
        await _wait_until(lambda: len(connections) == 2)
        second = connections[1]

        assert _of_type(frames, TranscriptionFrame)[0].text == "the tail"
        assert len(_of_type(frames, ProposedUserStoppedSpeakingFrame)) == 1

        # Turn detection starts over: a dip opens a turn only after an inactive reading.
        await second.feed(_step(0.2))
        assert len(_of_type(frames, ProposedUserStartedSpeakingFrame)) == 1
        await second.feed(_step(0.9), _step(0.2))
        assert len(_of_type(frames, ProposedUserStartedSpeakingFrame)) == 2


@pytest.mark.asyncio
async def test_gradium_a_failed_first_connect_still_starts_the_receive_loop(monkeypatch):
    # The receive loop is what retries the connection.
    opened: list[FakeGradiumConnection] = []

    async def websocket_connect(uri, **kwargs):
        if not opened:
            opened.append(FakeGradiumConnection())
            raise ConnectionRefusedError("server not ready")
        connection = FakeGradiumConnection()
        opened.append(connection)
        return connection

    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", websocket_connect)
    service = _service(enable_turn_detection=False)
    frames = _record(service)
    async with _running(service):
        await _wait_until(lambda: len(opened) == 2)

        await opened[1].feed({"type": "text", "text": "hello"})

    assert _of_type(frames, InterimTranscriptionFrame)[0].text == "hello"


@pytest.mark.parametrize(
    "pipeline_rate, sent_rate",
    [(8000, 8000), (16000, 16000), (24000, 24000), (11025, 16000), (22050, 24000), (48000, 24000)],
)
@pytest.mark.asyncio
async def test_gradium_pcm_input_is_sent_at_a_rate_gradium_accepts(
    connections, pipeline_rate, sent_rate
):
    service = GradiumSTTService(api_key="test-key")
    async with _running(service, sample_rate=pipeline_rate):
        assert service.send_sample_rate == sent_rate
        assert connections[0].sent_of_type("setup")[0]["input_format"] == f"pcm_{sent_rate}"


@pytest.mark.asyncio
async def test_gradium_audio_at_an_unsupported_rate_is_resampled_before_chunking(connections):
    service = GradiumSTTService(api_key="test-key")
    frame = InputAudioRawFrame(audio=b"\x00\x00" * 48000, sample_rate=48000, num_channels=1)
    async with _running(service, sample_rate=48000):
        await service.process_audio_frame(frame, FrameDirection.DOWNSTREAM)

        chunks = [base64.b64decode(m["audio"]) for m in connections[0].sent_of_type("audio")]

    # One second at 48 kHz is one second at 24 kHz, sent in 80 ms chunks: 12 of
    # them, or 11 if the resampler holds some samples back.
    assert all(len(chunk) == 80 * 24000 * 2 // 1000 for chunk in chunks)
    assert 11 <= len(chunks) <= 12
