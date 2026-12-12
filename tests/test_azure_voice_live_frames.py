#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for frame emission in AzureVoiceLiveLLMService.

These tests drive the service's receive task handler with scripted Voice Live
server events and assert on the frames pushed downstream, using the event
names and payload shapes the live service sends.
"""

import base64
import json
from typing import Any

import pytest

from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    SpeechControlParamsFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.azure.voice_live import events
from pipecat.services.azure.voice_live.llm import AzureVoiceLiveLLMService

RESPONSE_ID = "resp_1"
ITEM_ID = "msg_1"


def _make_service() -> AzureVoiceLiveLLMService:
    """Construct a service with no real connection. ``__init__`` does no I/O."""
    return AzureVoiceLiveLLMService(
        api_key="test-key",
        endpoint="https://my-resource.services.ai.azure.com",
    )


class _FakeWebSocket:
    """Minimal async-iterable websocket that yields scripted JSON strings."""

    def __init__(self, messages: list[str]):
        self._messages = list(messages)

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        if not self._messages:
            raise StopAsyncIteration
        return self._messages.pop(0)


class _FrameRecorder:
    """Records frames passed to a service's ``push_frame``."""

    def __init__(self):
        self.frames: list[Any] = []

    async def __call__(self, frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        self.frames.append(frame)

    def of_types(self, *types) -> list[Any]:
        return [f for f in self.frames if isinstance(f, types)]


class _BroadcastRecorder:
    """Records frame types broadcast via ``broadcast_frame``."""

    def __init__(self):
        self.types: list[Any] = []

    async def __call__(self, frame_type):
        self.types.append(frame_type)


async def _noop_error(**kwargs) -> None:
    """Stand-in for ``push_error``, which needs a linked processor."""


async def _drive(service: AzureVoiceLiveLLMService, scripted: list[dict[str, Any]]) -> None:
    """Feed scripted server-event dicts through the receive handler."""
    service._websocket = _FakeWebSocket([json.dumps(e) for e in scripted])
    await service._receive_task_handler()


def _audio_delta(payload: bytes = b"\x00\x01\x02\x03") -> dict[str, Any]:
    return {
        "type": "response.audio.delta",
        "event_id": "event_audio",
        "response_id": RESPONSE_ID,
        "item_id": ITEM_ID,
        "output_index": 0,
        "content_index": 0,
        "delta": base64.b64encode(payload).decode(),
    }


def _audio_done() -> dict[str, Any]:
    return {
        "type": "response.audio.done",
        "event_id": "event_audio_done",
        "response_id": RESPONSE_ID,
        "item_id": ITEM_ID,
        "output_index": 0,
        "content_index": 0,
    }


def _response_done(status: str = "completed") -> dict[str, Any]:
    return {
        "type": "response.done",
        "event_id": "event_done",
        "response": {
            "object": "realtime.response",
            "id": RESPONSE_ID,
            "status": status,
            "status_details": None,
            "output": [],
            "usage": {"total_tokens": 10, "input_tokens": 4, "output_tokens": 6},
        },
    }


@pytest.mark.asyncio
async def test_audio_deltas_are_bracketed_by_tts_frames():
    service = _make_service()
    recorder = _FrameRecorder()
    service.push_frame = recorder

    await _drive(service, [_audio_delta(), _audio_delta(), _audio_done(), _response_done()])

    started = recorder.of_types(TTSStartedFrame)
    stopped = recorder.of_types(TTSStoppedFrame)
    audio = recorder.of_types(TTSAudioRawFrame)

    assert len(started) == 1
    assert len(stopped) == 1
    assert len(audio) == 2

    started_idx = recorder.frames.index(started[0])
    stopped_idx = recorder.frames.index(stopped[0])
    assert all(started_idx < recorder.frames.index(f) < stopped_idx for f in audio)


@pytest.mark.asyncio
async def test_a_second_audio_item_stays_in_the_open_tts_turn():
    """A new item that starts before the previous one reports done opens no second turn."""
    service = _make_service()
    recorder = _FrameRecorder()
    service.push_frame = recorder

    second_item = {**_audio_delta(), "item_id": "msg_2"}
    await _drive(
        service,
        [_audio_delta(), second_item, {**_audio_done(), "item_id": "msg_2"}, _response_done()],
    )

    assert len(recorder.of_types(TTSStartedFrame)) == 1
    assert len(recorder.of_types(TTSStoppedFrame)) == 1
    assert service._current_audio_response.item_id == "msg_2"


@pytest.mark.asyncio
async def test_audio_items_in_one_response_share_one_tts_turn():
    """An item that starts after the previous one reports done opens no second turn."""
    service = _make_service()
    recorder = _FrameRecorder()
    service.push_frame = recorder

    second_item = {**_audio_delta(), "item_id": "msg_2"}
    await _drive(
        service,
        [
            _audio_delta(),
            _audio_done(),
            second_item,
            {**_audio_done(), "item_id": "msg_2"},
            _response_done(),
        ],
    )

    assert [type(f) for f in recorder.of_types(TTSStartedFrame, TTSStoppedFrame)] == [
        TTSStartedFrame,
        TTSStoppedFrame,
    ]
    stopped_idx = recorder.frames.index(recorder.of_types(TTSStoppedFrame)[0])
    assert all(recorder.frames.index(f) < stopped_idx for f in recorder.of_types(TTSAudioRawFrame))


@pytest.mark.asyncio
async def test_audio_frames_carry_the_configured_output_rate():
    service = _make_service()
    service._ensure_audio_config(16000, 16000)
    recorder = _FrameRecorder()
    service.push_frame = recorder

    await _drive(service, [_audio_delta()])

    audio = recorder.of_types(TTSAudioRawFrame)
    assert audio[0].sample_rate == 16000
    assert audio[0].num_channels == 1


@pytest.mark.asyncio
async def test_assistant_item_opens_and_response_done_closes_the_llm_response():
    service = _make_service()
    recorder = _FrameRecorder()
    service.push_frame = recorder

    scripted = [
        {
            "type": "response.output_item.added",
            "event_id": "event_item",
            "response_id": RESPONSE_ID,
            "output_index": 0,
            "item": {
                "id": ITEM_ID,
                "object": "realtime.item",
                "type": "message",
                "status": "incomplete",
                "role": "assistant",
                "content": [],
            },
        },
        _response_done(),
    ]
    await _drive(service, scripted)

    assert len(recorder.of_types(LLMFullResponseStartFrame)) == 1
    assert len(recorder.of_types(LLMFullResponseEndFrame)) == 1


@pytest.mark.parametrize(
    "modalities, expect_tts_stop",
    [(["text", "audio"], True), (["text"], False)],
    ids=["audio", "text-only"],
)
@pytest.mark.asyncio
async def test_an_interruption_reports_a_tts_stop_only_when_one_started(
    modalities, expect_tts_stop
):
    """A text-only session never opens a TTS turn, so it has no stop to report."""
    service = AzureVoiceLiveLLMService(
        api_key="test-key",
        endpoint="https://my-resource.services.ai.azure.com",
        settings=AzureVoiceLiveLLMService.Settings(
            session_properties=events.SessionProperties(modalities=modalities)
        ),
    )
    recorder = _FrameRecorder()
    service.push_frame = recorder

    async def _sent(event):
        return None

    service.send_client_event = _sent

    item = {
        "id": ITEM_ID,
        "object": "realtime.item",
        "type": "message",
        "status": "incomplete",
        "role": "assistant",
        "content": [],
    }
    script: list[dict[str, Any]] = [
        {
            "type": "response.output_item.added",
            "event_id": "e1",
            "response_id": RESPONSE_ID,
            "output_index": 0,
            "item": item,
        }
    ]
    if expect_tts_stop:
        script.append(_audio_delta())
    await _drive(service, script)
    recorder.frames.clear()

    await service._handle_interruption()

    assert bool(recorder.of_types(TTSStoppedFrame)) is expect_tts_stop
    assert len(recorder.of_types(LLMFullResponseEndFrame)) == 1


@pytest.mark.parametrize("audio_done_first", [False, True], ids=["mid-audio", "after-audio-done"])
@pytest.mark.asyncio
async def test_a_server_vad_interruption_closes_the_tts_turn_exactly_once(audio_done_first):
    """speech_started truncates, and so clears the audio tracking, before the interruption."""
    service = _make_service()
    recorder = _FrameRecorder()
    service.push_frame = recorder
    service.broadcast_frame = _BroadcastRecorder()

    async def _sent(event):
        return None

    service.send_client_event = _sent

    script: list[dict[str, Any]] = [
        {
            "type": "response.output_item.added",
            "event_id": "e1",
            "response_id": RESPONSE_ID,
            "output_index": 0,
            "item": {
                "id": ITEM_ID,
                "object": "realtime.item",
                "type": "message",
                "status": "incomplete",
                "role": "assistant",
                "content": [],
            },
        },
        _audio_delta(),
    ]
    if audio_done_first:
        script.append(_audio_done())
    script.append({"type": "input_audio_buffer.speech_started", "event_id": "e2"})
    await _drive(service, script)

    await service._handle_interruption()

    assert len(recorder.of_types(TTSStartedFrame)) == 1
    assert len(recorder.of_types(TTSStoppedFrame)) == 1


@pytest.mark.parametrize("manual", [False, True], ids=["server-vad", "manual"])
@pytest.mark.asyncio
async def test_an_interruption_cancels_the_response_and_drops_what_it_still_streams(manual):
    """A cancelled response streams what it generated until response.done."""
    session = (
        events.SessionProperties(turn_detection=None) if manual else events.SessionProperties()
    )
    service = AzureVoiceLiveLLMService(
        api_key="test-key",
        endpoint="https://my-resource.services.ai.azure.com",
        settings=AzureVoiceLiveLLMService.Settings(session_properties=session),
    )
    recorder = _FrameRecorder()
    service.push_frame = recorder
    sent: list[str] = []

    async def record(event):
        sent.append(type(event).__name__)

    service.send_client_event = record

    await _drive(
        service,
        [
            {"type": "response.created", "event_id": "e1", "response": {"id": RESPONSE_ID}},
            _audio_delta(),
        ],
    )
    await service._handle_interruption()
    assert "ResponseCancelEvent" in sent

    recorder.frames.clear()
    transcript = {
        "type": "response.audio_transcript.delta",
        "event_id": "e2",
        "response_id": RESPONSE_ID,
        "item_id": ITEM_ID,
        "output_index": 0,
        "content_index": 0,
        "delta": "three, four",
    }
    await _drive(
        service,
        [
            _audio_delta(),
            transcript,
            _response_done(status="cancelled"),
            {"type": "response.created", "event_id": "e3", "response": {"id": "resp_2"}},
            {**_audio_delta(), "response_id": "resp_2", "item_id": "msg_2"},
        ],
    )

    assert not recorder.of_types(TTSTextFrame)
    assert len(recorder.of_types(TTSAudioRawFrame)) == 1


@pytest.mark.asyncio
async def test_a_response_interrupted_before_it_is_announced_is_still_dropped():
    """A split utterance can interrupt a response Voice Live hasn't announced yet."""
    service = AzureVoiceLiveLLMService(
        api_key="test-key",
        endpoint="https://my-resource.services.ai.azure.com",
        settings=AzureVoiceLiveLLMService.Settings(
            session_properties=events.SessionProperties(turn_detection=None)
        ),
    )
    recorder = _FrameRecorder()
    service.push_frame = recorder
    sent: list[str] = []

    async def record(event):
        sent.append(type(event).__name__)

    service.send_client_event = record
    service._api_session_ready = True
    service._llm_needs_conversation_setup = False
    service._context_sync._context = LLMContext([{"role": "user", "content": "hi"}])

    await service._handle_user_stopped_speaking(None)
    await service._handle_interruption()
    assert "ResponseCancelEvent" in sent

    # The caller stops again before the cancelled response has finished.
    await service._handle_user_stopped_speaking(None)
    assert sent.count("ResponseCreateEvent") == 1

    await _drive(
        service,
        [
            {"type": "response.created", "event_id": "e1", "response": {"id": RESPONSE_ID}},
            _audio_delta(),
            _response_done(status="cancelled"),
        ],
    )

    assert not recorder.of_types(TTSAudioRawFrame)
    assert sent.count("ResponseCreateEvent") == 2


@pytest.mark.asyncio
async def test_an_interruption_with_no_response_running_sends_no_cancel():
    service = _make_service()
    service.push_frame = _FrameRecorder()
    sent: list[str] = []

    async def record(event):
        sent.append(type(event).__name__)

    service.send_client_event = record

    await service._handle_interruption()

    assert "ResponseCancelEvent" not in sent


@pytest.mark.parametrize("manual", [True, False], ids=["manual", "server-vad"])
@pytest.mark.asyncio
async def test_a_manual_interruption_replays_the_speech_onset_after_clearing(manual):
    """Local VAD confirms speech after its onset was sent, and the clear would discard it."""
    session = (
        events.SessionProperties(turn_detection=None) if manual else events.SessionProperties()
    )
    service = AzureVoiceLiveLLMService(
        api_key="test-key",
        endpoint="https://my-resource.services.ai.azure.com",
        settings=AzureVoiceLiveLLMService.Settings(session_properties=session),
    )
    service.push_frame = _FrameRecorder()
    sent: list[Any] = []

    async def record(event):
        sent.append(event)

    service.send_client_event = record
    service._llm_needs_conversation_setup = False
    service._handle_speech_control_params(
        SpeechControlParamsFrame(vad_params=VADParams(start_secs=0.2))
    )

    # One second of 16 kHz audio in 20 ms frames, each frame holding its index.
    for i in range(50):
        audio = bytes([i, 0]) * 320
        await service._send_user_audio(
            InputAudioRawFrame(audio=audio, sample_rate=16000, num_channels=1)
        )
    sent.clear()

    await service._handle_interruption()

    kinds = [type(e).__name__ for e in sent]
    if not manual:
        assert "InputAudioBufferClearEvent" not in kinds
        return
    assert kinds[:2] == ["InputAudioBufferClearEvent", "InputAudioBufferAppendEvent"]
    replayed = base64.b64decode(sent[1].audio)
    # start_secs plus the margin, ending with the last frame sent.
    assert len(replayed) == int(16000 * 2 * 0.5)
    assert replayed[-2:] == bytes([49, 0])


@pytest.mark.asyncio
async def test_truncation_never_passes_the_audio_received():
    """Playback lags generation, and Voice Live rejects a truncation beyond the audio."""
    service = _make_service()
    service.push_frame = _FrameRecorder()
    sent: list[Any] = []

    async def record(event):
        sent.append(event)

    service.send_client_event = record

    # 100 ms of 24 kHz mono PCM16.
    await _drive(service, [_audio_delta(b"\x00" * 4800)])
    assert service._current_audio_response is not None
    service._current_audio_response.start_time_ms -= 30_000

    await service._truncate_current_audio_response()

    truncates = [e for e in sent if isinstance(e, events.ConversationItemTruncateEvent)]
    assert [t.audio_end_ms for t in truncates] == [100]


@pytest.mark.asyncio
async def test_audio_transcript_delta_pushes_tts_text():
    service = _make_service()
    recorder = _FrameRecorder()
    service.push_frame = recorder

    scripted = [
        {
            "type": "response.audio_transcript.delta",
            "event_id": "event_t",
            "response_id": RESPONSE_ID,
            "item_id": ITEM_ID,
            "output_index": 0,
            "content_index": 0,
            "delta": "Hello",
        }
    ]
    await _drive(service, scripted)

    text_frames = recorder.of_types(TTSTextFrame)
    assert [f.text for f in text_frames] == ["Hello"]


@pytest.mark.asyncio
async def test_input_transcription_deltas_accumulate_then_finalize():
    service = _make_service()
    recorder = _FrameRecorder()
    service.push_frame = recorder

    scripted = [
        {
            "type": "conversation.item.input_audio_transcription.delta",
            "event_id": "e1",
            "item_id": "item_u",
            "content_index": 0,
            "delta": "what's the ",
        },
        {
            "type": "conversation.item.input_audio_transcription.delta",
            "event_id": "e2",
            "item_id": "item_u",
            "content_index": 0,
            "delta": "weather",
        },
        {
            "type": "conversation.item.input_audio_transcription.completed",
            "event_id": "e3",
            "item_id": "item_u",
            "content_index": 0,
            "transcript": "What's the weather?",
        },
    ]
    await _drive(service, scripted)

    interim = recorder.of_types(InterimTranscriptionFrame)
    final = recorder.of_types(TranscriptionFrame)

    assert [f.text for f in interim] == ["what's the ", "what's the weather"]
    assert [f.text for f in final] == ["What's the weather?"]
    assert service._interim_transcription_text == ""


@pytest.mark.asyncio
async def test_server_vad_speech_events_propose_user_turns():
    service = _make_service()
    service.push_frame = _FrameRecorder()
    broadcasts = _BroadcastRecorder()
    service.broadcast_frame = broadcasts

    scripted = [
        {"type": "input_audio_buffer.speech_started", "event_id": "e1", "audio_start_ms": 100},
        {"type": "input_audio_buffer.speech_stopped", "event_id": "e2", "audio_end_ms": 900},
    ]
    await _drive(service, scripted)

    assert broadcasts.types == [
        ProposedUserStartedSpeakingFrame,
        ProposedUserStoppedSpeakingFrame,
    ]


@pytest.mark.asyncio
async def test_manual_turn_detection_suppresses_proposed_turn_frames():
    """With server VAD off, the caller's own strategy drives turn frames."""
    service = AzureVoiceLiveLLMService(
        api_key="test-key",
        endpoint="https://my-resource.services.ai.azure.com",
        settings=AzureVoiceLiveLLMService.Settings(
            session_properties=events.SessionProperties(turn_detection=None)
        ),
    )
    service.push_frame = _FrameRecorder()
    broadcasts = _BroadcastRecorder()
    service.broadcast_frame = broadcasts

    scripted = [
        {"type": "input_audio_buffer.speech_started", "event_id": "e1", "audio_start_ms": 100},
        {"type": "input_audio_buffer.speech_stopped", "event_id": "e2", "audio_end_ms": 900},
    ]
    await _drive(service, scripted)

    assert broadcasts.types == []


@pytest.mark.parametrize(
    "code, reported",
    [
        # Routine during turn-taking, including re-truncating what `auto_truncate` cut.
        ("response_cancel_not_active", False),
        ("conversation_already_has_active_response", False),
        ("item_already_truncated", False),
        ("item_not_found", True),
        ("invalid_value", True),
    ],
)
@pytest.mark.asyncio
async def test_an_error_event_is_reported_and_the_session_continues(code, reported):
    """An error event rejects one request; a session-ending error closes the connection."""
    service = _make_service()
    recorder = _FrameRecorder()
    service.push_frame = recorder
    errors: list[bool] = []

    async def record_error(error_msg, **kwargs):
        errors.append(kwargs.get("force_treat_as_permanent", False))

    service.push_error = record_error

    scripted = [
        {
            "type": "error",
            "event_id": "e1",
            "error": {"type": "invalid_request_error", "code": code, "message": "rejected"},
        },
        _audio_delta(),
    ]
    await _drive(service, scripted)

    assert errors == ([False] if reported else [])
    assert recorder.of_types(TTSAudioRawFrame)


@pytest.mark.asyncio
async def test_an_assistant_item_opens_the_response_only_once():
    """The same item is announced by both conversation.item.created and
    response.output_item.added."""
    service = _make_service()
    recorder = _FrameRecorder()
    service.push_frame = recorder

    item = {
        "id": ITEM_ID,
        "object": "realtime.item",
        "type": "message",
        "status": "incomplete",
        "role": "assistant",
        "content": [],
    }
    scripted = [
        {
            "type": "conversation.item.created",
            "event_id": "e1",
            "previous_item_id": "",
            "item": item,
        },
        {
            "type": "response.output_item.added",
            "event_id": "e2",
            "response_id": RESPONSE_ID,
            "output_index": 0,
            "item": item,
        },
        _response_done(),
    ]
    created: list[str] = []

    async def record_event(event_name, *args):
        if event_name == "on_conversation_item_created":
            created.append(args[0])

    service._call_event_handler = record_event

    await _drive(service, scripted)

    assert len(recorder.of_types(LLMFullResponseStartFrame)) == 1
    assert len(recorder.of_types(LLMFullResponseEndFrame)) == 1
    assert created == [ITEM_ID]


@pytest.mark.asyncio
async def test_caller_audio_streams_before_the_first_context():
    """Server VAD can hear the caller before the app sends its first context."""
    service = _make_service()
    sent: list[Any] = []

    async def record(event):
        sent.append(event)

    service.send_client_event = record

    await service._send_user_audio(
        InputAudioRawFrame(audio=b"\x00\x00" * 160, sample_rate=16000, num_channels=1)
    )

    assert [type(e) for e in sent] == [events.InputAudioBufferAppendEvent]


@pytest.mark.asyncio
async def test_a_manual_turn_before_the_first_context_creates_no_response():
    service = _make_service()
    service._settings.session_properties.turn_detection = None
    sent: list[Any] = []

    async def record(event):
        sent.append(event)

    service.send_client_event = record

    await service._handle_user_stopped_speaking(None)

    assert sent == []


@pytest.mark.asyncio
async def test_interruption_closes_the_turn_only_once():
    """A cancelled response still reports done after the turn was closed."""
    service = _make_service()
    recorder = _FrameRecorder()
    service.push_frame = recorder

    item = {
        "id": ITEM_ID,
        "object": "realtime.item",
        "type": "message",
        "status": "incomplete",
        "role": "assistant",
        "content": [],
    }
    await _drive(
        service,
        [
            {
                "type": "response.output_item.added",
                "event_id": "e1",
                "response_id": RESPONSE_ID,
                "output_index": 0,
                "item": item,
            },
            _audio_delta(),
        ],
    )

    await service._handle_interruption()
    await _drive(service, [_response_done(status="cancelled")])

    assert len(recorder.of_types(LLMFullResponseStartFrame)) == 1
    assert len(recorder.of_types(LLMFullResponseEndFrame)) == 1


@pytest.mark.asyncio
async def test_a_response_asked_for_mid_flight_waits_for_response_done():
    """Voice Live rejects a second response while one is running."""
    service = _make_service()
    service.push_frame = _FrameRecorder()
    sent: list[Any] = []

    async def record(event):
        sent.append(type(event).__name__)

    service.send_client_event = record
    service._api_session_ready = True
    service._llm_needs_conversation_setup = False
    service._context_sync._context = LLMContext([{"role": "user", "content": "hi"}])

    # A response is running.
    await _drive(service, [{"type": "response.created", "event_id": "e1", "response": {}}])
    assert service._response_in_flight is True

    # A tool result asks for the follow-up before that response finished.
    await service._create_response()
    assert "ResponseCreateEvent" not in sent
    assert service._run_llm_when_response_done is True

    # It goes out once the running response reports done.
    await _drive(service, [_response_done()])
    assert "ResponseCreateEvent" in sent
    assert service._run_llm_when_response_done is False


@pytest.mark.asyncio
async def test_a_response_takes_the_session_modalities():
    """Native-audio voices reject ["text", "audio"] as a per-response override."""
    service = _make_service()
    service.push_frame = _FrameRecorder()
    sent: list[Any] = []

    async def record(event):
        sent.append(event)

    service.send_client_event = record
    service._api_session_ready = True
    service._llm_needs_conversation_setup = False
    service._context_sync._context = LLMContext([{"role": "user", "content": "hi"}])

    await service._create_response()

    creates = [e for e in sent if isinstance(e, events.ResponseCreateEvent)]
    assert len(creates) == 1
    assert "response" not in creates[0].model_dump(exclude_none=True)


@pytest.mark.asyncio
async def test_a_deferred_response_survives_a_failed_response():
    """A tool result owed a response still gets one when the response it waited on fails."""
    service = _make_service()
    service.push_frame = _FrameRecorder()
    service.push_error = _noop_error
    sent: list[Any] = []

    async def record(event):
        sent.append(type(event).__name__)

    service.send_client_event = record
    service._api_session_ready = True
    service._llm_needs_conversation_setup = False
    service._context_sync._context = LLMContext([{"role": "user", "content": "hi"}])

    await _drive(service, [{"type": "response.created", "event_id": "e1", "response": {}}])
    await service._create_response()
    assert service._run_llm_when_response_done is True

    sent.clear()
    await _drive(service, [_response_done(status="failed")])

    assert "ResponseCreateEvent" in sent
    assert service._run_llm_when_response_done is False


def _error_for(event_id: str | None, code: str) -> dict[str, Any]:
    return {
        "type": "error",
        "event_id": "server_evt",
        "error": {
            "type": "invalid_request_error",
            "code": code,
            "message": "rejected",
            "event_id": event_id,
        },
    }


def _response_service() -> tuple[AzureVoiceLiveLLMService, list[Any]]:
    """A service ready to create responses, recording the client events it sends."""
    service = _make_service()
    service.push_frame = _FrameRecorder()
    service.push_error = _noop_error
    sent: list[Any] = []

    async def record(event):
        sent.append(event)

    service.send_client_event = record
    service._api_session_ready = True
    service._llm_needs_conversation_setup = False
    service._context_sync._context = LLMContext([{"role": "user", "content": "hi"}])
    return service, sent


def _creates(sent: list[Any]) -> list[events.ResponseCreateEvent]:
    return [e for e in sent if isinstance(e, events.ResponseCreateEvent)]


@pytest.mark.asyncio
async def test_a_rejected_response_request_frees_the_next_one():
    """No response.done follows a rejected request, so the error itself clears it."""
    service, sent = _response_service()

    await service._create_response()
    request = _creates(sent)[0]
    await _drive(service, [_error_for(request.event_id, "invalid_value")])

    assert service._response_in_flight is False
    await service._create_response()
    assert len(_creates(sent)) == 2


@pytest.mark.asyncio
async def test_a_rejected_response_request_releases_the_deferred_response():
    service, sent = _response_service()

    await service._create_response()
    request = _creates(sent)[0]
    # A tool result asks for a follow-up before the request is answered.
    await service._create_response()
    assert service._run_llm_when_response_done is True

    await _drive(service, [_error_for(request.event_id, "invalid_value")])

    assert len(_creates(sent)) == 2
    assert service._run_llm_when_response_done is False


@pytest.mark.parametrize(
    "event_id, code",
    [
        # Voice Live is already running a response of its own; its response.done clears it.
        ("request", "conversation_already_has_active_response"),
        # The error is about some other client event.
        ("other", "invalid_value"),
        (None, "invalid_value"),
    ],
)
@pytest.mark.asyncio
async def test_other_errors_leave_the_response_request_running(event_id, code):
    service, sent = _response_service()

    await service._create_response()
    request = _creates(sent)[0]
    if event_id == "request":
        event_id = request.event_id
    await _drive(service, [_error_for(event_id, code)])

    assert service._response_in_flight is True


@pytest.mark.asyncio
async def test_text_deltas_push_llm_text_when_audio_is_off():
    """A text-only session reports its response through response.text.delta."""
    service = _make_service()
    recorder = _FrameRecorder()
    service.push_frame = recorder

    await _drive(
        service,
        [
            {
                "type": "response.text.delta",
                "event_id": "e1",
                "response_id": RESPONSE_ID,
                "item_id": ITEM_ID,
                "output_index": 0,
                "content_index": 0,
                "delta": "Hello",
            },
            _response_done(),
        ],
    )

    assert [f.text for f in recorder.of_types(LLMTextFrame)] == ["Hello"]


@pytest.mark.asyncio
async def test_an_interruption_drops_a_deferred_response():
    """The interrupting turn asks for its own response."""
    service = _make_service()
    service.push_frame = _FrameRecorder()
    sent: list[Any] = []

    async def record(event):
        sent.append(type(event).__name__)

    service.send_client_event = record
    service._api_session_ready = True
    service._response_in_flight = True
    service._run_llm_when_response_done = True

    await service._handle_interruption()

    assert service._run_llm_when_response_done is False

    await _drive(service, [_response_done(status="cancelled")])
    assert "ResponseCreateEvent" not in sent


@pytest.mark.asyncio
async def test_a_failed_transcription_clears_the_interim_text():
    """Only a completed transcription clears it, so a failure would carry over."""
    service = _make_service()
    service.push_frame = _FrameRecorder()
    errors: list[str] = []

    async def record_error(error_msg, **kwargs):
        errors.append(error_msg)

    service.push_error = record_error

    await _drive(
        service,
        [
            {
                "type": "conversation.item.input_audio_transcription.delta",
                "event_id": "e1",
                "item_id": "item_u",
                "content_index": 0,
                "delta": "what's the ",
            },
            {
                "type": "conversation.item.input_audio_transcription.failed",
                "event_id": "e2",
                "item_id": "item_u",
                "content_index": 0,
                "error": {"type": "server_error", "message": "audio was unintelligible"},
            },
        ],
    )

    assert service._interim_transcription_text == ""
    assert len(errors) == 1
    assert "unintelligible" in errors[0]
