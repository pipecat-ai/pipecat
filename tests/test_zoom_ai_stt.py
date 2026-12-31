#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the Zoom Scribe Live and Fast STT services."""

import asyncio
import json
from contextlib import asynccontextmanager

import pytest
from websockets.datastructures import Headers
from websockets.exceptions import InvalidStatus
from websockets.http11 import Response
from websockets.protocol import State

from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    ErrorFrame,
    InputAudioRawFrame,
    MetricsFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    StartFrame,
    STTUpdateSettingsFrame,
    TranscriptionFinalizedFrame,
    TranscriptionFrame,
    UserAudioRawFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import ProcessingMetricsData, STTUsageMetricsData
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.stt_latency import ZOOM_AI_TTFS_P99
from pipecat.services.zoom_ai import stt as zoom_ai_stt
from pipecat.services.zoom_ai.stt import ZoomAISTTService
from pipecat.transcriptions.language import Language
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.utils.errors import ErrorCategory
from tests.frame_processor_helpers import frame_processor_setup

TIMEOUT = 2

TURN_FRAMES = (
    ProposedUserStartedSpeakingFrame,
    TranscriptionFrame,
    ProposedUserStoppedSpeakingFrame,
)


class FakeScribe:
    """A Scribe Live connection: records what is sent, and the test plays the server.

    Scribe answers ``session.close`` with ``closing_events`` (by default
    ``session.closed``) after ``closing_delay`` seconds, then closes the connection.
    """

    def __init__(self):
        self.state = State.OPEN
        self.sent = []
        self.closing_events = [{"type": "session.closed", "reason": "client"}]
        self.closing_delay = 0.0
        self.incoming = asyncio.Queue()
        self.idle = asyncio.Event()

    @property
    def messages(self) -> list[dict]:
        return [json.loads(m) for m in self.sent if isinstance(m, str)]

    @property
    def audio(self) -> list[bytes]:
        return [m for m in self.sent if isinstance(m, bytes)]

    async def send(self, payload):
        self.sent.append(payload)
        if isinstance(payload, str) and json.loads(payload)["type"] == "session.close":
            asyncio.get_running_loop().call_later(self.closing_delay, self._answer_close)

    def _answer_close(self):
        for event in self.closing_events:
            self.incoming.put_nowait(json.dumps(event))
        self.incoming.put_nowait(None)

    async def ping(self):
        return None

    async def close(self):
        self.state = State.CLOSED
        self.incoming.put_nowait(None)

    def drop(self):
        """Close the connection from Scribe's side."""
        self.incoming.put_nowait(None)

    async def deliver(self, *events: dict):
        """Send events to the service and wait until it has handled them."""
        self.idle.clear()
        for event in events:
            self.incoming.put_nowait(json.dumps(event))
        async with asyncio.timeout(TIMEOUT):
            await self.idle.wait()

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.incoming.empty():
            self.idle.set()
        message = await self.incoming.get()
        self.idle.clear()
        if message is None:
            self.state = State.CLOSED
            raise StopAsyncIteration
        return message


class FakeConnect:
    """Stands in for ``websocket_connect``, opening a new :class:`FakeScribe` each time."""

    def __init__(self, failures=()):
        self.calls = []
        self.sockets: list[FakeScribe] = []
        self.failures = list(failures)

    async def __call__(self, uri, **kwargs):
        self.calls.append({"uri": uri, "kwargs": kwargs})
        if self.failures:
            raise self.failures.pop(0)
        websocket = FakeScribe()
        self.sockets.append(websocket)
        return websocket

    @property
    def scribe(self) -> FakeScribe:
        return self.sockets[-1]

    @property
    def session_update(self) -> dict:
        return self.scribe.messages[0]

    @property
    def tracking_id(self) -> str:
        return self.calls[-1]["kwargs"]["additional_headers"]["x-zm-trackingid"]


class Capture(FrameProcessor):
    def __init__(self):
        super().__init__(enable_direct_mode=True)
        self.frames = []

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        self.frames.append(frame)
        await self.push_frame(frame, direction)

    def of(self, *types) -> list:
        return [f for f in self.frames if isinstance(f, types)]

    @property
    def usage_seconds(self) -> list[float]:
        return [
            data.value.audio_seconds
            for frame in self.of(MetricsFrame)
            for data in frame.data
            if isinstance(data, STTUsageMetricsData)
        ]


async def wait_until(predicate):
    async with asyncio.timeout(TIMEOUT):
        while not predicate():
            await asyncio.sleep(0.001)


@pytest.fixture
def connect(monkeypatch) -> FakeConnect:
    connector = FakeConnect()
    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", connector)
    return connector


@asynccontextmanager
async def running(service: ZoomAISTTService):
    """Run the service between two capturing processors: ``(upstream, downstream)``."""
    manager = TaskManager()
    setup = frame_processor_setup(manager, enable_metrics=True, enable_usage_metrics=True)
    before, after = Capture(), Capture()
    before.link(service)
    service.link(after)
    processors = [before, service, after]
    for processor in processors:
        await processor.setup(setup)
    await before.process_frame(StartFrame(), FrameDirection.DOWNSTREAM)
    await wait_until(lambda: after.of(StartFrame))
    try:
        yield before, after
    finally:
        for processor in processors:
            await processor.cleanup()
        for task in list(manager.current_tasks()):
            await manager.cancel_task(task)


async def end(before: Capture, after: Capture):
    await before.process_frame(EndFrame(), FrameDirection.DOWNSTREAM)
    await wait_until(lambda: after.of(EndFrame))


async def send(service, *frames):
    for frame in frames:
        await service.process_frame(frame, FrameDirection.DOWNSTREAM)


def _live(**kwargs) -> ZoomAISTTService:
    return ZoomAISTTService(api_key="test-key", **kwargs)


def _event(kind: str, **fields) -> dict:
    return {"type": kind, **fields}


def _turn(after: Capture) -> list:
    return [f if isinstance(f, TranscriptionFrame) else type(f) for f in after.of(*TURN_FRAMES)]


async def _session_update(connect: FakeConnect, **kwargs) -> dict:
    async with running(_live(**kwargs)):
        return connect.session_update


async def _transcripts(connect: FakeConnect, events: list[dict], **kwargs) -> list:
    async with running(_live(**kwargs)) as (_, after):
        await connect.scribe.deliver(*events)
        return after.of(TranscriptionFrame)


# Scribe Live


@pytest.mark.asyncio
async def test_connect_sends_the_session_update(connect):
    update = await _session_update(connect)

    [call] = connect.calls
    assert call["uri"] == "wss://api.zoom.us/v2/aiservices/scribe/live"
    assert call["kwargs"]["subprotocols"] == ["live-asr"]
    headers = call["kwargs"]["additional_headers"]
    assert headers["Authorization"] == "Bearer test-key"
    assert headers["User-Agent"].startswith("pipecat/")
    assert headers["x-zm-trackingid"].startswith("zoom_ai_community_pipecat_")
    assert update == {
        "type": "session.update",
        "language": "en-US",
        "audio": {"format": "pcm16"},
        "turn_detection": {"silence_duration_ms": 350},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("silence_duration_ms", "expected"),
    [
        (500, {"silence_duration_ms": 500}),
        (None, None),  # Scribe's server default: exactly the documented session.update
    ],
)
async def test_silence_duration_setting(connect, silence_duration_ms, expected):
    update = await _session_update(
        connect, settings=ZoomAISTTService.Settings(silence_duration_ms=silence_duration_ms)
    )

    assert update.get("turn_detection") == expected


@pytest.mark.asyncio
async def test_language_setting_maps_to_a_scribe_locale(connect):
    update = await _session_update(
        connect, settings=ZoomAISTTService.Settings(language=Language.DE_DE)
    )

    assert update["language"] == "de-DE"


@pytest.mark.asyncio
@pytest.mark.parametrize("turn_open", [True, False])
async def test_input_gap_mid_turn_sends_silence_to_end_it(monkeypatch, connect, turn_open):
    """Input stopping mid-turn (e.g. a mute) gets enough silence for Scribe to end the turn."""
    monkeypatch.setattr(zoom_ai_stt, "INPUT_GAP_SECS", 0.02)
    async with running(_live()) as (before, after):
        if turn_open:
            await connect.scribe.deliver(_event("input_audio_buffer.speech_started"))
        await asyncio.sleep(0.1)
        await end(before, after)

    # silence_duration_ms (350) plus 100 ms, once per gap; nothing without an open turn
    assert connect.scribe.audio == ([bytes(16000 * 2 * 450 // 1000)] if turn_open else [])
    assert after.usage_seconds == pytest.approx([0.45] if turn_open else [])


@pytest.mark.asyncio
async def test_input_gap_silence_is_sent_and_counted_at_16_khz(monkeypatch, connect):
    monkeypatch.setattr(zoom_ai_stt, "INPUT_GAP_SECS", 0.02)
    async with running(_live(sample_rate=8000)) as (before, after):
        await connect.scribe.deliver(_event("input_audio_buffer.speech_started"))
        await asyncio.sleep(0.1)
        await end(before, after)

    assert len(b"".join(connect.scribe.audio)) == 16000 * 2 * 450 // 1000
    assert after.usage_seconds == pytest.approx([0.45])


class QuickKeepaliveZoomAISTTService(ZoomAISTTService):
    """Sends keepalive silence as soon as the connection is idle, checking every 100 ms."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._keepalive_timeout = 0.001
        self._keepalive_interval = 0.1


@pytest.mark.asyncio
async def test_keepalive_silence_is_sent_and_counted(connect):
    service = QuickKeepaliveZoomAISTTService(api_key="test-key", sample_rate=24000)
    async with running(service) as (before, after):
        await wait_until(lambda: connect.scribe.audio)
        await end(before, after)

    # 100 ms at 16 kHz, Scribe's rate, whatever the input rate.
    assert connect.scribe.audio == [bytes(16000 * 2 // 10)]
    assert after.usage_seconds == pytest.approx([0.1])


def test_plaintext_urls_warn_except_for_localhost(monkeypatch):
    warnings = []
    monkeypatch.setattr(zoom_ai_stt.logger, "warning", lambda msg, *a, **k: warnings.append(msg))
    ZoomAISTTService(api_key="test-key", url="ws://scribe.example.com/live")
    assert len(warnings) == 1 and "not encrypted" in warnings[0]
    warnings.clear()
    ZoomAISTTService(api_key="test-key", url="ws://localhost:8080/live")
    ZoomAISTTService(api_key="test-key")
    assert warnings == []


@pytest.mark.asyncio
async def test_audio_is_sent_as_it_arrives(connect):
    service = _live()
    async with running(service):
        await send(
            service,
            InputAudioRawFrame(audio=b"\x01" * 640, sample_rate=16000, num_channels=1),
            InputAudioRawFrame(audio=b"\x02" * 640, sample_rate=16000, num_channels=1),
        )

        assert connect.scribe.audio == [b"\x01" * 640, b"\x02" * 640]


@pytest.mark.asyncio
async def test_off_rate_audio_is_resampled_to_16_khz(connect):
    service = _live(sample_rate=8000)
    async with running(service):
        for _ in range(10):
            await send(
                service, InputAudioRawFrame(audio=b"\x00" * 1600, sample_rate=8000, num_channels=1)
            )

        audio_sent = b"".join(connect.scribe.audio)
    # 8 kHz in, 16 kHz out: twice the bytes, less what the resampler still holds.
    assert 0.9 < len(audio_sent) / (2 * 10 * 1600) <= 1.0


@pytest.mark.asyncio
async def test_scribe_turn_brackets_the_final_transcript(connect):
    async with running(_live()) as (_, after):
        await connect.scribe.deliver(
            _event("session.updated"),
            _event("input_audio_buffer.speech_started", item_id="item_1", audio_start_ms=100),
            _event("input_audio_buffer.speech_stopped", item_id="item_1", audio_end_ms=900),
            _event(
                "transcription.completed",
                item_id="item_1",
                transcript="[Speaker 1] What is the capital of France?",
                audio_start_ms=100,
                audio_end_ms=900,
            ),
        )

    [started, transcript, stopped] = _turn(after)
    assert (started, stopped) == (
        ProposedUserStartedSpeakingFrame,
        ProposedUserStoppedSpeakingFrame,
    )
    assert transcript.text == "What is the capital of France?"
    assert transcript.finalized
    assert transcript.language is Language.EN_US


@pytest.mark.asyncio
async def test_repeated_speech_start_opens_one_turn(connect):
    async with running(_live()) as (_, after):
        await connect.scribe.deliver(
            _event("input_audio_buffer.speech_started"),
            _event("input_audio_buffer.speech_started"),
        )

        assert _turn(after) == [ProposedUserStartedSpeakingFrame]


@pytest.mark.asyncio
async def test_usage_is_reported_before_the_transcription_frame(connect):
    service = _live()
    async with running(service) as (_, after):
        await send(service, InputAudioRawFrame(audio=bytes(640), sample_rate=16000, num_channels=1))
        await connect.scribe.deliver(
            _event("input_audio_buffer.speech_started", item_id="item_1"),
            _event("transcription.completed", item_id="item_1", transcript="Berlin."),
        )

    reported = [
        "usage" if isinstance(f, MetricsFrame) else "transcription"
        for f in after.of(MetricsFrame, TranscriptionFrame)
        if isinstance(f, TranscriptionFrame)
        or any(isinstance(data, STTUsageMetricsData) for data in f.data)
    ]
    assert reported == ["usage", "transcription"]
    assert after.usage_seconds == pytest.approx([0.02])


@pytest.mark.asyncio
async def test_disconnect_closes_an_open_turn(connect):
    async with running(_live()) as (before, after):
        await connect.scribe.deliver(_event("input_audio_buffer.speech_started"))
        await end(before, after)

    assert _turn(after) == [ProposedUserStartedSpeakingFrame, ProposedUserStoppedSpeakingFrame]


@pytest.mark.asyncio
async def test_rejected_session_settings_are_a_permanent_error(connect):
    async with running(_live()) as (before, _):
        await connect.scribe.deliver(
            _event("session.created"),
            _event(
                "error",
                error={"code": "invalid_config", "message": "no polishing", "fatal": False},
            ),
            _event(
                "error",
                error={"code": "missing_config", "message": "send config", "fatal": True},
            ),
        )

    tracking_id = connect.tracking_id
    [non_fatal, fatal] = before.of(ErrorFrame)
    assert non_fatal.error == (
        f"Zoom Scribe Live error invalid_config: no polishing (tracking_id={tracking_id})"
    )
    assert non_fatal.category is not ErrorCategory.INVALID_REQUEST
    assert fatal.error == (
        f"Zoom Scribe Live error missing_config: send config (tracking_id={tracking_id})"
    )
    assert fatal.category is ErrorCategory.INVALID_REQUEST


@pytest.mark.asyncio
@pytest.mark.parametrize("fatal", [True, False])
async def test_errors_after_the_session_starts_are_reported(connect, fatal):
    async with running(_live()) as (before, _):
        await connect.scribe.deliver(
            _event("session.updated"),
            _event("error", error={"code": "internal", "message": "bad things", "fatal": fatal}),
        )

    [error] = before.of(ErrorFrame)
    assert error.error == (
        f"Zoom Scribe Live error internal: bad things (tracking_id={connect.tracking_id})"
    )
    assert error.category is not ErrorCategory.INVALID_REQUEST


@pytest.mark.asyncio
async def test_settings_change_reconnects(connect):
    service = _live()
    async with running(service):
        await send(
            service,
            STTUpdateSettingsFrame(delta=ZoomAISTTService.Settings(language=Language.JA_JP)),
        )

        assert service.settings.language == "ja-JP"
        assert len(connect.sockets) == 2
        assert connect.session_update["language"] == "ja-JP"


@pytest.mark.asyncio
async def test_live_diarization_is_requested_only_when_on(connect):
    update = await _session_update(connect, settings=ZoomAISTTService.Settings(diarization=True))

    assert update == {
        "type": "session.update",
        "language": "en-US",
        "audio": {"format": "pcm16"},
        "config": {"diarization": True},
        "turn_detection": {"silence_duration_ms": 350},
    }


@pytest.mark.asyncio
async def test_live_recognition_options_are_requested_only_when_set(connect):
    update = await _session_update(
        connect,
        settings=ZoomAISTTService.Settings(
            model="zoom-scribe-multilingual",
            language_detection="continuous",
            vocabulary=["Pipecat", "LiveKit"],
            text_polishing=True,
            extra={"config": {"profanity_filter": True}},
        ),
    )

    assert update["config"] == {
        "model": "zoom-scribe-multilingual",
        "language_detection": {"mode": "continuous"},
        "profanity_filter": True,
        "vocabulary": {"phrases": ["Pipecat", "LiveKit"]},
    }
    assert update["outputs"] == {"text_polishing": {"enabled": True, "include_transcript": True}}


@pytest.mark.asyncio
async def test_live_extra_is_merged_into_the_session_update(connect):
    extra = {
        "config": {"vocabulary_id": "acct_vocab_1", "diarization": False},
        "turn_detection": {"max_segment_duration_ms": 15000},
        "outputs": {"future_output": {"enabled": True}},
        "audio": {"format": "opus"},  # the service sends PCM16, so this is kept
    }

    update = await _session_update(
        connect, settings=ZoomAISTTService.Settings(diarization=True, extra=extra)
    )

    assert update["config"] == {"diarization": False, "vocabulary_id": "acct_vocab_1"}
    assert update["turn_detection"] == {
        "silence_duration_ms": 350,
        "max_segment_duration_ms": 15000,
    }
    assert update["outputs"] == {"future_output": {"enabled": True}}
    assert update["audio"] == {"format": "pcm16"}
    assert extra["audio"] == {"format": "opus"}  # the caller's dict isn't modified


@pytest.mark.asyncio
async def test_live_acts_on_settings_given_through_extra(connect):
    service = _live(
        settings=ZoomAISTTService.Settings(extra={"outputs": {"text_polishing": {"enabled": True}}})
    )
    async with running(service) as (_, after):
        # The transcript is the fallback when polishing fails, so it is always requested.
        assert connect.session_update["outputs"] == {
            "text_polishing": {"enabled": True, "include_transcript": True}
        }
        await connect.scribe.deliver(
            _event(
                "transcription.completed",
                item_id="item_1",
                transcript="Um, hello hello there.",
                outputs={"text_polishing": {"text": "Hello there."}},
            )
        )

    [frame] = after.of(TranscriptionFrame)
    assert frame.text == "Hello there."


@pytest.mark.asyncio
async def test_live_frame_language_is_none_when_detection_reports_none(connect):
    [frame] = await _transcripts(
        connect,
        [_event("transcription.completed", item_id="item_1", transcript="Hola.")],
        settings=ZoomAISTTService.Settings(language_detection="continuous"),
    )

    assert frame.language is None


@pytest.mark.asyncio
async def test_live_frames_carry_the_detected_language(connect):
    [frame] = await _transcripts(
        connect,
        [
            _event(
                "transcription.completed",
                item_id="item_1",
                transcript="Buenos días.",
                language="es",
            )
        ],
        settings=ZoomAISTTService.Settings(language_detection="continuous"),
    )

    assert frame.language is Language.ES


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("polished", "expected"),
    [
        ("[polishing_failed: timeout]", "Um, hello hello there."),  # falls back to the transcript
        ("[Speaker 1] Hello there.", "Hello there."),  # speaker tags removed
    ],
)
async def test_live_polished_text_edge_cases(connect, polished, expected):
    [frame] = await _transcripts(
        connect,
        [
            _event(
                "transcription.completed",
                item_id="item_1",
                transcript="Um, hello hello there.",
                outputs={"text_polishing": {"text": polished}},
            )
        ],
        settings=ZoomAISTTService.Settings(text_polishing=True),
    )

    assert frame.text == expected


@pytest.mark.asyncio
async def test_live_text_polishing_pushes_the_polished_text(connect):
    [frame] = await _transcripts(
        connect,
        [
            _event(
                "transcription.completed",
                item_id="item_1",
                transcript="Um, hello hello there.",
                outputs={"text_polishing": {"text": "Hello there."}},
            )
        ],
        settings=ZoomAISTTService.Settings(text_polishing=True),
    )

    assert frame.text == "Hello there."
    assert frame.result["transcript"] == "Um, hello hello there."


@pytest.mark.asyncio
async def test_live_transcripts_carry_scribes_speaker(connect):
    first, second = await _transcripts(
        connect,
        [
            _event(
                "transcription.completed",
                item_id="item_1",
                transcript="My favorite fruit is the mango.",
                speaker="Speaker 1",
            ),
            _event(
                "transcription.completed",
                item_id="item_2",
                transcript="Mine is the banana.",
                speaker="Speaker 2",
            ),
        ],
        settings=ZoomAISTTService.Settings(
            diarization=True, speaker_format="[Speaker {speaker_number}] {text}"
        ),
    )

    assert (first.speaker.label, first.speaker.number) == ("Speaker 1", 1)
    assert first.text == "[Speaker 1] My favorite fruit is the mango."
    assert (second.speaker.label, second.speaker.number) == ("Speaker 2", 2)
    assert second.text == "[Speaker 2] Mine is the banana."
    assert first.finalized and second.finalized


@pytest.mark.asyncio
async def test_live_transcript_with_several_speakers_is_split_by_speaker(connect):
    spans = [  # sent only when the speaker changed mid-utterance
        {"speaker": "Speaker 1", "transcript": "Hi", "audio_start_ms": 0, "audio_end_ms": 500},
        {"speaker": "Speaker 2", "transcript": "fine", "audio_start_ms": 500, "audio_end_ms": 900},
    ]
    runs = await _transcripts(
        connect,
        [
            _event(
                "transcription.completed",
                item_id="item_1",
                transcript="[Speaker 1] Hi [Speaker 2] fine",
                speaker="Speaker 1",
                speaker_segments=spans,
            ),
        ],
        settings=ZoomAISTTService.Settings(diarization=True),
    )

    assert [(f.speaker.label, f.text, f.finalized) for f in runs] == [
        ("Speaker 1", "Hi", False),
        ("Speaker 2", "fine", True),
    ]
    assert all(f.result["speaker_segments"] == spans for f in runs)


@pytest.mark.asyncio
async def test_live_transcripts_have_no_speaker_without_diarization(connect):
    [frame] = await _transcripts(
        connect,
        [_event("transcription.completed", item_id="item_1", transcript="Hi", speaker="Speaker 1")],
        settings=ZoomAISTTService.Settings(speaker_format="{speaker}: {text}"),
    )

    assert frame.speaker is None
    assert frame.text == "Hi"


@pytest.mark.asyncio
async def test_pipecat_mode_finalizes_only_the_last_speaker_run(connect):
    service = _live(
        vad_force_turn_endpoint=True, settings=ZoomAISTTService.Settings(diarization=True)
    )
    spans = [
        {"speaker": "Speaker 1", "transcript": "Hi"},
        {"speaker": "Speaker 2", "transcript": "fine"},
    ]
    async with running(service) as (_, after):
        await send(service, VADUserStartedSpeakingFrame(), VADUserStoppedSpeakingFrame())
        await connect.scribe.deliver(
            _event(
                "transcription.completed",
                item_id="item_1",
                transcript="Hi fine",
                speaker="Speaker 1",
                speaker_segments=spans,
            ),
        )

    assert [(f.speaker.label, f.finalized) for f in after.of(TranscriptionFrame)] == [
        ("Speaker 1", False),
        ("Speaker 2", True),
    ]


@pytest.mark.asyncio
async def test_speaker_format_change_does_not_reconnect(connect):
    service = _live()
    async with running(service):
        await send(
            service,
            STTUpdateSettingsFrame(
                delta=ZoomAISTTService.Settings(speaker_format="{speaker}: {text}")
            ),
        )

        assert service.settings.speaker_format == "{speaker}: {text}"
        assert len(connect.sockets) == 1

        # A later reconnect doesn't send it to Scribe either.
        await send(
            service, STTUpdateSettingsFrame(delta=ZoomAISTTService.Settings(language=Language.FR))
        )
        assert len(connect.sockets) == 2
        assert "speaker_format" not in json.dumps(connect.session_update)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("diarization", "diarization_enabled", "warned"),
    [(True, False, True), (True, True, False), (True, None, False), (False, False, False)],
)
async def test_live_warns_when_scribe_cannot_diarize(
    monkeypatch, connect, diarization, diarization_enabled, warned
):
    warnings = []
    monkeypatch.setattr(zoom_ai_stt.logger, "warning", lambda msg, *a, **k: warnings.append(msg))
    fields = {} if diarization_enabled is None else {"diarization_enabled": diarization_enabled}
    async with running(_live(settings=ZoomAISTTService.Settings(diarization=diarization))):
        await connect.scribe.deliver(_event("session.updated", **fields))

    assert any("can't label speakers" in w for w in warnings) is warned


@pytest.mark.parametrize("should_interrupt", [True, False])
def test_metadata_recommends_external_turn_strategies(should_interrupt):
    service = _live(should_interrupt=should_interrupt)

    strategies = service.service_metadata_frame().user_turn_strategies

    assert isinstance(strategies, ExternalUserTurnStrategies)
    assert strategies.enable_interruptions is should_interrupt
    assert service.supports_ttfs is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("language", "locale"),
    [
        (Language.EN, "en-US"),
        (Language.PT, "pt-BR"),
        (Language.PT_PT, "pt-PT"),
        (Language.KO, "ko-KR"),
        (Language.NL_NL, "nl-NL"),
    ],
)
async def test_base_languages_map_to_a_scribe_locale(connect, language, locale):
    update = await _session_update(connect, settings=ZoomAISTTService.Settings(language=language))

    assert update["language"] == locale


@pytest.mark.parametrize(
    ("language", "locale"),
    [(Language.EN_GB, "en-US"), (Language.ES_MX, "es-ES"), ("en-GB", "en-US"), (Language.XH, "xh")],
)
def test_unlisted_languages_resolve_through_their_base_language(language, locale):
    service = _live(settings=ZoomAISTTService.Settings(language=language))

    assert service.settings.language == locale


@pytest.mark.asyncio
async def test_stop_closes_the_session(connect):
    async with running(_live()) as (before, after):
        await end(before, after)

    assert connect.scribe.messages[-1] == {"type": "session.close"}
    # Scribe closing the socket after session.closed is the shutdown, not a drop.
    assert len(connect.sockets) == 1


@pytest.mark.asyncio
async def test_stop_waits_for_the_last_transcript(connect):
    async with running(_live()) as (before, after):
        # Scribe sends the pending final, then session.closed, after session.close.
        connect.scribe.closing_events.insert(
            0, _event("transcription.completed", transcript="Last words.")
        )
        connect.scribe.closing_delay = 0.05
        await end(before, after)

    assert connect.scribe.messages[-1] == {"type": "session.close"}
    assert [f.text for f in after.of(TranscriptionFrame)] == ["Last words."]
    assert after.frames.index(after.of(TranscriptionFrame)[0]) < after.frames.index(
        after.of(EndFrame)[0]
    )


@pytest.mark.asyncio
async def test_stop_gives_up_waiting_after_the_timeout(monkeypatch, connect):
    monkeypatch.setattr(zoom_ai_stt, "SESSION_CLOSE_TIMEOUT_SECS", 0.05)
    async with running(_live()) as (before, after):
        connect.scribe.closing_events.clear()  # Scribe never confirms
        await before.process_frame(EndFrame(), FrameDirection.DOWNSTREAM)
        async with asyncio.timeout(1):
            while not after.of(EndFrame):
                await asyncio.sleep(0.001)


@pytest.mark.asyncio
async def test_transcript_without_speech_started_opens_its_own_turn(connect):
    async with running(_live()) as (_, after):
        await connect.scribe.deliver(
            _event("transcription.completed", item_id="item_1", transcript="Hello.")
        )

    [started, transcript, stopped] = _turn(after)
    assert started is ProposedUserStartedSpeakingFrame
    assert transcript.text == "Hello."
    assert stopped is ProposedUserStoppedSpeakingFrame


@pytest.mark.asyncio
async def test_empty_transcript_ends_the_turn_without_a_transcription(connect):
    async with running(_live()) as (_, after):
        await connect.scribe.deliver(
            _event("input_audio_buffer.speech_started", item_id="item_1"),
            _event("transcription.completed", item_id="item_1", transcript=""),
        )

        assert _turn(after) == [ProposedUserStartedSpeakingFrame, ProposedUserStoppedSpeakingFrame]


@pytest.mark.asyncio
async def test_live_reports_no_processing_metrics(connect):
    async with running(_live()) as (_, after):
        await connect.scribe.deliver(
            _event("input_audio_buffer.speech_started", item_id="item_1"),
            _event("input_audio_buffer.speech_stopped", item_id="item_1"),
            _event("transcription.completed", item_id="item_1", transcript="Hi."),
        )

    assert after.of(TranscriptionFrame)
    assert not [
        data
        for frame in after.of(MetricsFrame)
        for data in frame.data
        if isinstance(data, ProcessingMetricsData)
    ]


@pytest.mark.asyncio
async def test_settings_change_waits_for_the_scribe_turn_to_end(connect):
    service = _live()
    async with running(service):
        # Scribe heard speech; no local VAD in this pipeline.
        await connect.scribe.deliver(_event("input_audio_buffer.speech_started", item_id="item_1"))
        await send(
            service,
            STTUpdateSettingsFrame(delta=ZoomAISTTService.Settings(language=Language.JA_JP)),
        )

        assert len(connect.sockets) == 1


@pytest.mark.asyncio
async def test_held_settings_change_applies_when_the_scribe_turn_ends(connect):
    # No user aggregator, and the turn ends with an empty transcript: the change must
    # still be applied once Scribe's turn is over.
    service = _live()
    async with running(service):
        await connect.scribe.deliver(_event("input_audio_buffer.speech_started", item_id="item_1"))
        await send(
            service,
            STTUpdateSettingsFrame(delta=ZoomAISTTService.Settings(silence_duration_ms=500)),
        )
        assert len(connect.sockets) == 1

        await connect.scribe.deliver(_event("transcription.completed", transcript=""))
        await wait_until(lambda: len(connect.sockets) == 2)
        assert connect.session_update["turn_detection"] == {"silence_duration_ms": 500}

        # Once a turn with no change held is over, the next change reconnects right away.
        await connect.scribe.deliver(
            _event("input_audio_buffer.speech_started", item_id="item_2"),
            _event("transcription.completed", item_id="item_2", transcript="Hi."),
        )
        await send(
            service,
            STTUpdateSettingsFrame(delta=ZoomAISTTService.Settings(silence_duration_ms=600)),
        )
        assert len(connect.sockets) == 3


@pytest.mark.asyncio
async def test_settings_change_reconnects_with_the_new_config(connect):
    service = _live()
    async with running(service) as (before, after):
        await connect.scribe.deliver(_event("session.closed", reason="server"))
        await send(
            service,
            STTUpdateSettingsFrame(
                delta=ZoomAISTTService.Settings(silence_duration_ms=500, diarization=True)
            ),
        )
        update = connect.session_update
        assert update["config"] == {"diarization": True}
        assert update["turn_detection"] == {"silence_duration_ms": 500}

        # stop() waits for the new session to close, not the old one.
        connect.scribe.closing_events.insert(
            0, _event("transcription.completed", transcript="Last words.")
        )
        connect.scribe.closing_delay = 0.05
        await end(before, after)

    assert [f.text for f in after.of(TranscriptionFrame)] == ["Last words."]


@pytest.mark.asyncio
async def test_cancel_does_not_close_the_session_gracefully(connect):
    async with running(_live()) as (before, after):
        await before.process_frame(CancelFrame(), FrameDirection.DOWNSTREAM)
        await wait_until(lambda: after.of(CancelFrame))

    assert {"type": "session.close"} not in connect.scribe.messages


@pytest.mark.asyncio
async def test_disconnect_reports_once(connect):
    service = _live()
    disconnects = []

    @service.event_handler("on_disconnected")
    async def on_disconnected(service):
        disconnects.append(service)

    async with running(service) as (before, after):
        await end(before, after)  # disconnects; the cleanup that follows disconnects again
    await asyncio.sleep(0.01)

    assert len(disconnects) == 1


@pytest.mark.asyncio
async def test_failed_first_connect_still_starts_the_receive_loop(monkeypatch):
    # The receive loop owns reconnecting, so it must run even without a socket.
    connect = FakeConnect(failures=[ConnectionError("network down")])
    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", connect)
    async with running(_live()) as (before, after):
        await wait_until(lambda: connect.sockets)
        await connect.scribe.deliver(_event("input_audio_buffer.speech_started"))

        assert len(connect.calls) == 2
        assert "network down" in before.of(ErrorFrame)[0].error
        assert _turn(after) == [ProposedUserStartedSpeakingFrame]


@pytest.mark.asyncio
async def test_dropped_connection_after_a_reconnect_reconnects(connect):
    service = _live()
    async with running(service):
        await send(
            service, STTUpdateSettingsFrame(delta=ZoomAISTTService.Settings(language=Language.FR))
        )
        assert len(connect.sockets) == 2

        connect.scribe.drop()
        await wait_until(lambda: len(connect.sockets) == 3)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (
            b'{"code":124, "message":"Invalid Access token"}',
            "Zoom refused the connection (HTTP 401): Invalid Access token",
        ),
        (
            b"",
            "Unable to connect to Zoom Scribe Live: server rejected WebSocket connection: HTTP 401",
        ),
    ],
)
async def test_refused_handshake_reports_zoom_reason(monkeypatch, body, expected):
    refusal = InvalidStatus(Response(401, "Unauthorized", Headers(), body))
    connect = FakeConnect(failures=[refusal])
    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", connect)
    service = _live()
    connection_errors = []

    @service.event_handler("on_connection_error")
    async def on_connection_error(service, error):
        connection_errors.append(error)

    async with running(service) as (before, _):
        await wait_until(lambda: connection_errors and before.of(ErrorFrame))

        error = before.of(ErrorFrame)[0]
        assert error.error == expected
        assert error.exception is refusal
        assert connection_errors[0] == expected.removeprefix(
            "Unable to connect to Zoom Scribe Live: "
        )


# Pipecat turn detection (vad_force_turn_endpoint=True)


@pytest.mark.asyncio
async def test_pipecat_mode_turns_off_scribe_vad(connect):
    update = await _session_update(
        connect,
        vad_force_turn_endpoint=True,
        # Neither the silence length nor ``extra`` can turn Scribe's VAD back on.
        settings=ZoomAISTTService.Settings(
            silence_duration_ms=500, extra={"turn_detection": {"silence_duration_ms": 600}}
        ),
    )

    assert update["turn_detection"] == {"type": "none"}


@pytest.mark.asyncio
@pytest.mark.parametrize("vad_force_turn_endpoint", [True, False])
async def test_vad_stop_commits_only_in_pipecat_mode(connect, vad_force_turn_endpoint):
    service = _live(vad_force_turn_endpoint=vad_force_turn_endpoint)
    async with running(service):
        await send(service, VADUserStartedSpeakingFrame(), VADUserStoppedSpeakingFrame())

        sent = connect.scribe.messages[1:]  # after the session.update
    assert (sent == [{"type": "input_audio_buffer.commit"}]) is vad_force_turn_endpoint


@pytest.mark.asyncio
async def test_pipecat_mode_pushes_the_committed_final_without_turn_frames(connect):
    service = _live(vad_force_turn_endpoint=True)
    async with running(service) as (_, after):
        await send(service, VADUserStoppedSpeakingFrame())
        await connect.scribe.deliver(
            _event("session.updated"),
            _event("input_audio_buffer.speech_started", item_id="item_1", audio_start_ms=0),
            _event("input_audio_buffer.committed", item_id="item_1"),
            _event(
                "transcription.completed",
                item_id="item_1",
                transcript="What is the capital of France?",
                audio_start_ms=0,
                audio_end_ms=900,
            ),
            # Scribe opens its next turn right after the commit.
            _event("input_audio_buffer.speech_started", item_id="item_2", audio_start_ms=900),
        )

        [frame] = _turn(after)
        assert frame.text == "What is the capital of France?"
        assert frame.finalized

        # Scribe's turn events don't hold settings-change reconnects.
        await send(
            service, STTUpdateSettingsFrame(delta=ZoomAISTTService.Settings(language=Language.FR))
        )
        assert len(connect.sockets) == 2


@pytest.mark.asyncio
async def test_pipecat_mode_skips_an_empty_final(connect):
    async with running(_live(vad_force_turn_endpoint=True)) as (_, after):
        await connect.scribe.deliver(_event("transcription.completed", transcript=""))

    assert after.of(TranscriptionFrame, TranscriptionFinalizedFrame) == []


@pytest.mark.asyncio
async def test_pipecat_mode_empty_final_for_a_commit_confirms_the_finalization(connect):
    """A commit whose audio held no words still answers the VAD stop's finalize.

    Without the confirmation the user turn stop strategies wait out the STT
    p99 timeout before ending the turn on the transcripts already pushed.
    """
    service = _live(vad_force_turn_endpoint=True)
    async with running(service) as (_, after):
        await send(
            service,
            UserAudioRawFrame(
                audio=bytes(640), sample_rate=16000, num_channels=1, user_id="session-user"
            ),
            VADUserStartedSpeakingFrame(),
            VADUserStoppedSpeakingFrame(),
        )
        await connect.scribe.deliver(_event("transcription.completed", transcript=""))

        [confirmation] = after.of(TranscriptionFinalizedFrame)
        assert confirmation.user_id == "session-user"
        assert after.of(TranscriptionFrame) == []


def test_pipecat_mode_reports_ttfs_and_keeps_default_turn_strategies():
    service = _live(vad_force_turn_endpoint=True)

    frame = service.service_metadata_frame()

    assert frame.user_turn_strategies is None
    assert service.supports_ttfs is True
    assert frame.ttfs_p99_latency == ZOOM_AI_TTFS_P99
