#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for frame emission in AzureVoiceLiveLLMService.

These tests feed scripted Voice Live server events through a fake connection
and assert on the frames the service pushes and the client events it sends,
using the event names and payload shapes the live service sends.
"""

import base64
from typing import Any
from unittest.mock import patch

import pytest

from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    FunctionCallResultFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
    LLMTextFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    SpeechControlParamsFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.azure.voice_live import events
from tests.azure_voice_live_helpers import (
    ITEM_ID,
    RESPONSE_ID,
    VoiceLive,
    assistant_item_added,
    audio_delta,
    audio_done,
    connected,
    response_created,
    response_done,
    voice_live_service,
)


def _manual_session() -> events.SessionProperties:
    return events.SessionProperties(turn_detection=None)


def _transcript_delta(delta: str) -> dict[str, Any]:
    return {
        "type": "response.audio_transcript.delta",
        "event_id": "ev_transcript",
        "response_id": RESPONSE_ID,
        "item_id": ITEM_ID,
        "output_index": 0,
        "content_index": 0,
        "delta": delta,
    }


def _input_transcription_delta(delta: str) -> dict[str, Any]:
    return {
        "type": "conversation.item.input_audio_transcription.delta",
        "event_id": "ev_input_delta",
        "item_id": "item_u",
        "content_index": 0,
        "delta": delta,
    }


async def _tool_result(live: VoiceLive, context: LLMContext, call_id: str = "call_1"):
    """Push a function call's result, and have the assistant aggregator ask for a response to it."""
    await live.service.push_frame(
        FunctionCallResultFrame(
            function_name="get_current_weather", tool_call_id=call_id, arguments={}, result={}
        )
    )
    # The assistant aggregator records the result, then asks for a response.
    context.add_message({"role": "tool", "tool_call_id": call_id, "content": "{}"})
    await live.send(LLMContextFrame(context=context), FrameDirection.UPSTREAM)


@pytest.mark.asyncio
async def test_audio_deltas_are_bracketed_by_tts_frames():
    async with connected(voice_live_service()) as live:
        await live.socket.feed(audio_delta(), audio_delta(), audio_done(), response_done())

        started = live.of_types(TTSStartedFrame)
        stopped = live.of_types(TTSStoppedFrame)
        audio = live.of_types(TTSAudioRawFrame)

        assert len(started) == 1
        assert len(stopped) == 1
        assert len(audio) == 2

        started_idx = live.frames.index(started[0])
        stopped_idx = live.frames.index(stopped[0])
        assert all(started_idx < live.frames.index(f) < stopped_idx for f in audio)


@pytest.mark.asyncio
async def test_a_second_audio_item_stays_in_the_open_tts_turn():
    """A new item that starts before the previous one reports done opens no second turn."""
    async with connected(voice_live_service()) as live:
        await live.socket.feed(
            audio_delta(), audio_delta(item_id="msg_2"), audio_done("msg_2"), response_done()
        )

        assert len(live.of_types(TTSStartedFrame)) == 1
        assert len(live.of_types(TTSStoppedFrame)) == 1

        # An interruption truncates the newest item.
        await live.send(InterruptionFrame())
        (truncate,) = live.socket.of_type("conversation.item.truncate")
        assert truncate["item_id"] == "msg_2"


@pytest.mark.asyncio
async def test_audio_items_in_one_response_share_one_tts_turn():
    """An item that starts after the previous one reports done opens no second turn."""
    async with connected(voice_live_service()) as live:
        await live.socket.feed(
            audio_delta(),
            audio_done(),
            audio_delta(item_id="msg_2"),
            audio_done("msg_2"),
            response_done(),
        )

        assert [type(f) for f in live.of_types(TTSStartedFrame, TTSStoppedFrame)] == [
            TTSStartedFrame,
            TTSStoppedFrame,
        ]
        stopped_idx = live.frames.index(live.of_types(TTSStoppedFrame)[0])
        assert all(live.frames.index(f) < stopped_idx for f in live.of_types(TTSAudioRawFrame))


@pytest.mark.asyncio
async def test_audio_frames_carry_the_configured_output_rate():
    async with connected(
        voice_live_service(), audio_in_sample_rate=16000, audio_out_sample_rate=16000
    ) as live:
        await live.socket.feed(audio_delta())

        audio = live.of_types(TTSAudioRawFrame)
        assert audio[0].sample_rate == 16000
        assert audio[0].num_channels == 1


@pytest.mark.asyncio
async def test_assistant_item_opens_and_response_done_closes_the_llm_response():
    async with connected(voice_live_service()) as live:
        await live.socket.feed(assistant_item_added(), response_done())

        assert len(live.of_types(LLMFullResponseStartFrame)) == 1
        assert len(live.of_types(LLMFullResponseEndFrame)) == 1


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
    service = voice_live_service(events.SessionProperties(modalities=modalities))
    async with connected(service) as live:
        await live.socket.feed(assistant_item_added())
        if expect_tts_stop:
            await live.socket.feed(audio_delta())
        live.frames.clear()

        await live.send(InterruptionFrame())

        assert bool(live.of_types(TTSStoppedFrame)) is expect_tts_stop
        assert len(live.of_types(LLMFullResponseEndFrame)) == 1


@pytest.mark.parametrize("audio_done_first", [False, True], ids=["mid-audio", "after-audio-done"])
@pytest.mark.asyncio
async def test_a_server_vad_interruption_closes_the_tts_turn_exactly_once(audio_done_first):
    """speech_started truncates, and so clears the audio tracking, before the interruption."""
    async with connected(voice_live_service()) as live:
        await live.socket.feed(assistant_item_added(), audio_delta())
        if audio_done_first:
            await live.socket.feed(audio_done())
        await live.socket.feed({"type": "input_audio_buffer.speech_started", "event_id": "e2"})

        await live.send(InterruptionFrame())

        assert len(live.of_types(TTSStartedFrame)) == 1
        assert len(live.of_types(TTSStoppedFrame)) == 1


@pytest.mark.parametrize("manual", [False, True], ids=["server-vad", "manual"])
@pytest.mark.asyncio
async def test_an_interruption_cancels_the_response_and_drops_what_it_still_streams(manual):
    """A cancelled response streams what it generated until response.done."""
    session = _manual_session() if manual else events.SessionProperties()
    async with connected(voice_live_service(session)) as live:
        await live.socket.feed(response_created(), audio_delta())
        await live.send(InterruptionFrame())
        assert "response.cancel" in live.socket.kinds()

        live.frames.clear()
        await live.socket.feed(
            audio_delta(),
            _transcript_delta("three, four"),
            response_done(status="cancelled"),
            response_created("resp_2"),
            audio_delta(item_id="msg_2", response_id="resp_2"),
        )

        assert not live.of_types(TTSTextFrame)
        assert len(live.of_types(TTSAudioRawFrame)) == 1


@pytest.mark.asyncio
async def test_a_response_interrupted_before_it_is_announced_is_still_dropped():
    """A split utterance can interrupt a response Voice Live hasn't announced yet."""
    async with connected(voice_live_service(_manual_session())) as live:
        await live.start_conversation(LLMContext([{"role": "user", "content": "hi"}]))

        await live.send(UserStoppedSpeakingFrame())
        await live.send(InterruptionFrame())
        assert "response.cancel" in live.socket.kinds()

        # The caller stops again before the cancelled response has finished.
        await live.send(UserStoppedSpeakingFrame())
        assert len(live.socket.of_type("response.create")) == 1

        await live.socket.feed(response_created(), audio_delta(), response_done(status="cancelled"))

        assert not live.of_types(TTSAudioRawFrame)
        assert len(live.socket.of_type("response.create")) == 2


@pytest.mark.asyncio
async def test_an_interruption_with_no_response_running_sends_no_cancel():
    async with connected(voice_live_service()) as live:
        await live.send(InterruptionFrame())

        assert "response.cancel" not in live.socket.kinds()


@pytest.mark.parametrize("manual", [True, False], ids=["manual", "server-vad"])
@pytest.mark.asyncio
async def test_a_manual_interruption_replays_the_speech_onset_after_clearing(manual):
    """Local VAD confirms speech after its onset was sent, and the clear would discard it."""
    session = _manual_session() if manual else events.SessionProperties()
    async with connected(voice_live_service(session)) as live:
        await live.send(SpeechControlParamsFrame(vad_params=VADParams(start_secs=0.4)))

        # One second of 16 kHz audio in 20 ms frames, each frame holding its index.
        for i in range(50):
            audio = bytes([i, 0]) * 320
            await live.send(InputAudioRawFrame(audio=audio, sample_rate=16000, num_channels=1))
        live.socket.sent.clear()

        await live.send(InterruptionFrame())

        sent = live.socket.sent
        kinds = live.socket.kinds()
        if not manual:
            assert "input_audio_buffer.clear" not in kinds
            return
        assert kinds[:2] == ["input_audio_buffer.clear", "input_audio_buffer.append"]
        replayed = base64.b64decode(sent[1]["audio"])
        # start_secs plus the margin, ending with the last frame sent.
        assert len(replayed) == int(16000 * 2 * 0.7)
        assert replayed[-2:] == bytes([49, 0])


@pytest.mark.asyncio
async def test_truncation_never_passes_the_audio_received():
    """Playback lags generation, and Voice Live rejects a truncation beyond the audio."""
    async with connected(voice_live_service()) as live:
        with patch("pipecat.services.azure.voice_live.llm.time") as clock:
            clock.time.return_value = 1000.0
            # 100 ms of 24 kHz mono PCM16.
            await live.socket.feed(audio_delta(b"\x00" * 4800))

            clock.time.return_value = 1030.0
            await live.send(InterruptionFrame())

        truncates = live.socket.of_type("conversation.item.truncate")
        assert [t["audio_end_ms"] for t in truncates] == [100]


@pytest.mark.asyncio
async def test_audio_transcript_delta_pushes_tts_text():
    async with connected(voice_live_service()) as live:
        await live.socket.feed(_transcript_delta("Hello"))

        assert [f.text for f in live.of_types(TTSTextFrame)] == ["Hello"]


@pytest.mark.asyncio
async def test_input_transcription_deltas_accumulate_then_finalize():
    async with connected(voice_live_service()) as live:
        await live.socket.feed(
            _input_transcription_delta("what's the "),
            _input_transcription_delta("weather"),
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "event_id": "e3",
                "item_id": "item_u",
                "content_index": 0,
                "transcript": "What's the weather?",
            },
        )

        interim = live.of_types(InterimTranscriptionFrame)
        final = live.of_types(TranscriptionFrame)

        assert [f.text for f in interim] == ["what's the ", "what's the weather"]
        assert [f.text for f in final] == ["What's the weather?"]

        # The next turn's partial transcript starts afresh.
        await live.socket.feed(_input_transcription_delta("and "))
        assert live.of_types(InterimTranscriptionFrame)[-1].text == "and "


@pytest.mark.asyncio
async def test_server_vad_speech_events_propose_user_turns():
    async with connected(voice_live_service()) as live:
        await live.socket.feed(
            {"type": "input_audio_buffer.speech_started", "event_id": "e1", "audio_start_ms": 100},
            {"type": "input_audio_buffer.speech_stopped", "event_id": "e2", "audio_end_ms": 900},
        )

        # Each is broadcast, upstream and downstream.
        proposed = live.of_types(ProposedUserStartedSpeakingFrame, ProposedUserStoppedSpeakingFrame)
        assert [type(f) for f in proposed] == [
            ProposedUserStartedSpeakingFrame,
            ProposedUserStartedSpeakingFrame,
            ProposedUserStoppedSpeakingFrame,
            ProposedUserStoppedSpeakingFrame,
        ]


@pytest.mark.asyncio
async def test_manual_turn_detection_suppresses_proposed_turn_frames():
    """With server VAD off, the caller's own strategy drives turn frames."""
    async with connected(voice_live_service(_manual_session())) as live:
        await live.socket.feed(
            {"type": "input_audio_buffer.speech_started", "event_id": "e1", "audio_start_ms": 100},
            {"type": "input_audio_buffer.speech_stopped", "event_id": "e2", "audio_end_ms": 900},
        )

        assert not live.of_types(ProposedUserStartedSpeakingFrame, ProposedUserStoppedSpeakingFrame)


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
    async with connected(voice_live_service()) as live:
        await live.socket.feed(
            {
                "type": "error",
                "event_id": "e1",
                "error": {"type": "invalid_request_error", "code": code, "message": "rejected"},
            },
            audio_delta(),
        )

        assert len(live.errors) == (1 if reported else 0)
        assert live.service.is_usable
        assert live.of_types(TTSAudioRawFrame)


@pytest.mark.asyncio
async def test_an_assistant_item_opens_the_response_only_once():
    """The same item is announced by both conversation.item.created and
    response.output_item.added."""
    service = voice_live_service()
    created: list[str] = []

    @service.event_handler("on_conversation_item_created")
    async def on_conversation_item_created(service, item_id, item):
        created.append(item_id)

    async with connected(service) as live:
        added = assistant_item_added()
        await live.socket.feed(
            {
                "type": "conversation.item.created",
                "event_id": "e1",
                "previous_item_id": "",
                "item": added["item"],
            },
            added,
            response_done(),
        )
        await live.wait_for(lambda: bool(created))

        assert len(live.of_types(LLMFullResponseStartFrame)) == 1
        assert len(live.of_types(LLMFullResponseEndFrame)) == 1
        assert created == [ITEM_ID]


@pytest.mark.asyncio
async def test_caller_audio_streams_before_the_first_context():
    """Server VAD can hear the caller before the app sends its first context."""
    async with connected(voice_live_service()) as live:
        await live.send(
            InputAudioRawFrame(audio=b"\x00\x00" * 160, sample_rate=16000, num_channels=1)
        )

        assert live.socket.kinds() == ["input_audio_buffer.append"]


@pytest.mark.asyncio
async def test_a_manual_turn_before_the_first_context_creates_no_response():
    async with connected(voice_live_service(_manual_session())) as live:
        await live.send(UserStoppedSpeakingFrame())

        assert live.socket.sent == []


@pytest.mark.asyncio
async def test_interruption_closes_the_turn_only_once():
    """A cancelled response still reports done after the turn was closed."""
    async with connected(voice_live_service()) as live:
        await live.socket.feed(assistant_item_added(), audio_delta())

        await live.send(InterruptionFrame())
        await live.socket.feed(response_done(status="cancelled"))

        assert len(live.of_types(LLMFullResponseStartFrame)) == 1
        assert len(live.of_types(LLMFullResponseEndFrame)) == 1


@pytest.mark.asyncio
async def test_a_response_asked_for_mid_flight_waits_for_response_done():
    """Voice Live rejects a second response while one is running."""
    async with connected(voice_live_service()) as live:
        context = LLMContext([{"role": "user", "content": "hi"}])
        await live.start_conversation(context)

        # A response is running.
        await live.socket.feed(response_created())

        # A tool result asks for the follow-up before that response finished.
        await _tool_result(live, context)
        assert live.socket.of_type("response.create") == []

        # It goes out once the running response reports done.
        await live.socket.feed(response_done())
        assert len(live.socket.of_type("response.create")) == 1


@pytest.mark.asyncio
async def test_a_response_takes_the_session_modalities():
    """Native-audio voices reject ["text", "audio"] as a per-response override."""
    async with connected(voice_live_service()) as live:
        await live.send(LLMContextFrame(context=LLMContext([{"role": "user", "content": "hi"}])))

        creates = live.socket.of_type("response.create")
        assert len(creates) == 1
        assert "response" not in creates[0]


@pytest.mark.asyncio
async def test_a_deferred_response_survives_a_failed_response():
    """A tool result owed a response still gets one when the response it waited on fails."""
    async with connected(voice_live_service()) as live:
        context = LLMContext([{"role": "user", "content": "hi"}])
        await live.start_conversation(context)

        await live.socket.feed(response_created())
        await _tool_result(live, context)
        assert live.socket.of_type("response.create") == []

        await live.socket.feed(response_done(status="failed"))

        assert len(live.socket.of_type("response.create")) == 1
        assert len(live.errors) == 1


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


class _ResponseRequests:
    """A started conversation where each typed user turn asks for a response."""

    def __init__(self, live: VoiceLive, context: LLMContext):
        self.live = live
        self.context = context

    async def ask(self):
        frame = LLMMessagesAppendFrame(
            messages=[{"role": "user", "content": "And now?"}], run_llm=True
        )
        await self.live.send(frame)
        # The assistant aggregator records the turn, then asks for a response.
        assert frame.realtime_patch is not None
        self.context.apply_realtime_patch(frame.realtime_patch)
        await self.live.send(LLMContextFrame(context=self.context), FrameDirection.UPSTREAM)

    def creates(self) -> list[dict[str, Any]]:
        return self.live.socket.of_type("response.create")


async def _response_requests(live: VoiceLive) -> _ResponseRequests:
    context = LLMContext([{"role": "user", "content": "hi"}])
    await live.start_conversation(context)
    return _ResponseRequests(live, context)


@pytest.mark.asyncio
async def test_a_rejected_response_request_frees_the_next_one():
    """No response.done follows a rejected request, so the error itself clears it."""
    async with connected(voice_live_service()) as live:
        requests = await _response_requests(live)

        await requests.ask()
        request = requests.creates()[0]
        await live.socket.feed(_error_for(request["event_id"], "invalid_value"))

        await requests.ask()
        assert len(requests.creates()) == 2


@pytest.mark.asyncio
async def test_a_rejected_response_request_releases_the_deferred_response():
    async with connected(voice_live_service()) as live:
        requests = await _response_requests(live)

        await requests.ask()
        request = requests.creates()[0]
        # Another turn asks for a response before the request is answered.
        await requests.ask()
        assert len(requests.creates()) == 1

        await live.socket.feed(_error_for(request["event_id"], "invalid_value"))

        assert len(requests.creates()) == 2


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
    async with connected(voice_live_service()) as live:
        requests = await _response_requests(live)

        await requests.ask()
        request = requests.creates()[0]
        if event_id == "request":
            event_id = request["event_id"]
        await live.socket.feed(_error_for(event_id, code))

        # A response asked for now waits for the running one.
        await requests.ask()
        assert len(requests.creates()) == 1


@pytest.mark.asyncio
async def test_text_deltas_push_llm_text_when_audio_is_off():
    """A text-only session reports its response through response.text.delta."""
    async with connected(voice_live_service()) as live:
        await live.socket.feed(
            {
                "type": "response.text.delta",
                "event_id": "e1",
                "response_id": RESPONSE_ID,
                "item_id": ITEM_ID,
                "output_index": 0,
                "content_index": 0,
                "delta": "Hello",
            },
            response_done(),
        )

        assert [f.text for f in live.of_types(LLMTextFrame)] == ["Hello"]


@pytest.mark.asyncio
async def test_an_interruption_drops_a_deferred_response():
    """The interrupting turn asks for its own response."""
    async with connected(voice_live_service()) as live:
        context = LLMContext([{"role": "user", "content": "hi"}])
        await live.start_conversation(context)
        await live.socket.feed(response_created())
        await _tool_result(live, context)

        await live.send(InterruptionFrame())
        await live.socket.feed(response_done(status="cancelled"))

        assert live.socket.of_type("response.create") == []


@pytest.mark.asyncio
async def test_a_failed_transcription_clears_the_interim_text():
    """Only a completed transcription clears it, so a failure would carry over."""
    async with connected(voice_live_service()) as live:
        await live.socket.feed(
            _input_transcription_delta("what's the "),
            {
                "type": "conversation.item.input_audio_transcription.failed",
                "event_id": "e2",
                "item_id": "item_u",
                "content_index": 0,
                "error": {"type": "server_error", "message": "audio was unintelligible"},
            },
            _input_transcription_delta("and "),
        )

        assert live.of_types(InterimTranscriptionFrame)[-1].text == "and "
        assert len(live.errors) == 1
        assert "unintelligible" in live.errors[0].error
