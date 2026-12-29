#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Muse Realtime Voice wire models: the handshake, the envelope, server event parsing."""

import base64
import json

import pytest

from pipecat.services.meta.realtime import events


def _envelope(kind, **message):
    return json.dumps({"event_id": "e1", "type": kind, "message": {"type": kind, **message}})


def test_handshake_wire_shape():
    handshake = events.HandshakeRequest(
        model="muse-realtime-voice-1.0",
        session=events.SessionConfig(
            audio=events.AudioConfig(
                input=events.AudioInput(
                    turn_detection=events.TurnDetection(
                        create_response=False,
                        vad_settings=events.VadSettings(type="manual_endpointing"),
                    )
                ),
                output=events.AudioOutput(voice="test-voice"),
            ),
            instructions="Be brief.",
            delegation_instructions="Delegate weather questions.",
            max_output_tokens=512,
            delegation=events.Delegation(
                type="RESPONSES",
                responses=events.ResponsesDelegation(
                    model="backend-model",
                    tools=[{"type": "function", "name": "f"}],
                    max_tool_calls_per_answer=3,
                    reasoning=events.Reasoning(effort="low"),
                ),
            ),
            preseeded_history=[
                events.HistoryEntry(role="user", text="a"),
                events.HistoryEntry(role="developer", text="b"),
            ],
        ),
        authorization=events.Authorization(access_token="LLM|1|key"),
    )
    pcm = {"type": "audio/pcm", "rate": 24000}
    assert handshake.to_wire() == {
        "model": "muse-realtime-voice-1.0",
        "session": {
            "audio": {
                "input": {
                    "format": pcm,
                    "turn_detection": {
                        "create_response": False,
                        "vad_settings": {"type": "manual_endpointing"},
                    },
                },
                "output": {"format": pcm, "voice": "test-voice"},
            },
            "instructions": "Be brief.",
            "delegation_instructions": "Delegate weather questions.",
            "max_output_tokens": 512,
            "delegation": {
                "type": "RESPONSES",
                "responses": {
                    "model": "backend-model",
                    "tools": [{"type": "function", "name": "f"}],
                    "max_tool_calls_per_answer": 3,
                    "reasoning": {"effort": "low"},
                },
            },
            "preseeded_history": [
                {"role": "user", "text": "a"},
                {"role": "developer", "text": "b"},
            ],
        },
        "authorization": {"access_token": "LLM|1|key"},
    }


def test_handshake_leaves_unset_fields_out():
    handshake = events.HandshakeRequest(
        model="m",
        session=events.SessionConfig(),
        authorization=events.Authorization(access_token="LLM|1|key"),
    )
    session = handshake.to_wire()["session"]
    assert session == {
        "audio": {
            "input": {
                "format": {"type": "audio/pcm", "rate": 24000},
                "turn_detection": {"create_response": True, "vad_settings": {"type": "native_vad"}},
            },
            "output": {"format": {"type": "audio/pcm", "rate": 24000}},
        }
    }


def test_access_token_is_left_out_of_repr():
    handshake = events.HandshakeRequest(
        model="m",
        session=events.SessionConfig(),
        authorization=events.Authorization(access_token="LLM|1|hidden-key"),
    )
    assert "hidden-key" not in repr(handshake)


def test_client_events_travel_in_the_envelope():
    sent = [
        events.InputAudioBufferAppendEvent(audio=base64.b64encode(b"\x01\x02").decode()),
        events.InputAudioBufferCommitEvent(),
        events.ResponseCreateEvent(),
        events.ResponseCancelEvent(),
        events.ConversationItemCreateEvent(item=events.ConversationItem.instruction("x")),
        events.DelegationResponseCreateEvent(),
    ]
    wires = [event.to_wire() for event in sent]
    for wire in wires:
        assert set(wire) == {"event_id", "type", "message"}
        assert wire["type"] == wire["message"]["type"]
        assert "event_id" not in wire["message"]
    assert len({wire["event_id"] for wire in wires}) == len(wires)
    assert wires[0]["message"]["audio"] == base64.b64encode(b"\x01\x02").decode()
    assert wires[2]["message"] == {"type": "response.create"}
    assert wires[3]["message"] == {"type": "response.cancel"}
    # It names no delegation: the server matches results to their calls.
    assert wires[5]["message"] == {"type": "delegation.response.create"}


def test_character_limits_leave_room_under_the_token_limits():
    # The server counts tokens, about four characters each in English.
    for chars, tokens in (
        (events.MAX_INSTRUCTIONS_CHARS, 16_384),
        (events.MAX_DELEGATION_INSTRUCTIONS_CHARS, 4_096),
        (events.MAX_HISTORY_CHARS, 8_192),
    ):
        assert chars <= tokens * 4 * 0.75
    assert events.ResponseCancelEvent(response_id="r1").to_wire()["message"]["response_id"] == "r1"


def test_conversation_items():
    def item(i):
        return events.ConversationItemCreateEvent(item=i).to_wire()["message"]["item"]

    # No user or assistant text items: the server takes none.
    assert not hasattr(events.ConversationItem, "message")
    assert item(events.ConversationItem.instruction("be brief")) == {
        "type": "instruction",
        "role": "developer",
        "content": [{"type": "input_text", "text": "be brief"}],
    }
    assert item(events.ConversationItem.delegation_output("d1", "42")) == {
        "type": "commentary",
        "role": "delegation_output",
        "delegation_id": "d1",
        "content": [{"type": "input_text", "text": "42"}],
    }


def test_delegation_result():
    output = events.FunctionCallOutput(call_id="c1", output=events.TextValue(value='{"t": 1}'))
    assert events.DelegationItemCreateEvent(item=output).to_wire()["message"] == {
        "type": "delegation.item.create",
        "item": {
            "type": "function_call_output",
            "call_id": "c1",
            "output": {"type": "text", "value": '{"t": 1}'},
        },
    }


def test_every_server_event_parses():
    pcm = b"\x01\x00" * 4
    cases = [
        (_envelope("session.created", session={}), events.SessionCreatedEvent),
        (
            _envelope("input_audio_buffer.speech_started", audio_start_ms=1),
            events.InputAudioBufferSpeechStartedEvent,
        ),
        (
            _envelope("input_audio_buffer.speech_stopped", audio_end_ms=2),
            events.InputAudioBufferSpeechStoppedEvent,
        ),
        (
            _envelope("conversation.item.input_audio_transcription.delta", delta="he"),
            events.InputAudioTranscriptionDeltaEvent,
        ),
        (
            _envelope("conversation.item.input_audio_transcription.completed", transcript="hello"),
            events.InputAudioTranscriptionCompletedEvent,
        ),
        (
            _envelope(
                "conversation.item.input_audio_transcription.failed",
                item_id="i",
                error={"type": "server_error", "message": "m"},
            ),
            events.InputAudioTranscriptionFailedEvent,
        ),
        (
            _envelope("conversation.item.added", item={"id": "i", "role": "assistant"}),
            events.ConversationItemAddedEvent,
        ),
        (_envelope("response.created", response={"id": "r"}), events.ResponseCreatedEvent),
        (
            _envelope(
                "response.output_audio.delta", response_id="r", delta=base64.b64encode(pcm).decode()
            ),
            events.ResponseOutputAudioDeltaEvent,
        ),
        (
            _envelope("response.output_audio_transcript.delta", response_id="r", delta="x"),
            events.ResponseOutputAudioTranscriptDeltaEvent,
        ),
        (
            _envelope("response.done", response={"id": "r", "status": "completed"}),
            events.ResponseDoneEvent,
        ),
        (
            _envelope("conversation.delegation.created", delegation_id="d"),
            events.ConversationDelegationCreatedEvent,
        ),
        (
            _envelope(
                "delegation.tool_call", delegation_id="d", call_id="c", name="f", arguments="{}"
            ),
            events.DelegationToolCallEvent,
        ),
        (
            _envelope(
                "delegation.response.done",
                delegation_id="d",
                status="failed",
                error={"message": "m"},
            ),
            events.DelegationResponseDoneEvent,
        ),
        (_envelope("safety_violation", violation_type="PROMPT"), events.SafetyViolationEvent),
        (
            _envelope("error", error={"type": "invalid_request_error", "message": "m"}),
            events.ErrorEvent,
        ),
    ]
    for raw, cls in cases:
        event = events.parse_server_event(raw)
        assert isinstance(event, cls), raw
        assert event.event_id == "e1"
    audio = events.parse_server_event(cases[8][0])
    assert isinstance(audio, events.ResponseOutputAudioDeltaEvent) and audio.audio == pcm
    added = events.parse_server_event(cases[6][0])
    assert isinstance(added, events.ConversationItemAddedEvent) and added.item.role == "assistant"


def test_parsed_fields():
    done = events.parse_server_event(
        _envelope(
            "response.done",
            response={
                "id": "r",
                "status": "cancelled",
                "status_details": {"type": "cancelled", "reason": "turn_detected"},
                "usage": {"total_tokens": 9, "output_tokens": 4},
            },
        )
    )
    assert isinstance(done, events.ResponseDoneEvent)
    assert done.response.status == "cancelled"
    assert done.response.status_details and done.response.status_details.reason == "turn_detected"
    assert done.response.usage and done.response.usage.total_tokens == 9
    error = events.parse_server_event(
        _envelope(
            "error",
            error={"type": "invalid_request_error", "message": "m", "param": "p", "event_id": "c1"},
        )
    )
    assert isinstance(error, events.ErrorEvent)
    assert (error.error.type, error.error.message, error.error.param, error.error.event_id) == (
        "invalid_request_error",
        "m",
        "p",
        "c1",
    )


def test_a_missing_message_parses_with_defaults():
    event = events.parse_server_event(
        json.dumps({"event_id": "e", "type": "response.output_audio.delta", "message": None})
    )
    assert isinstance(event, events.ResponseOutputAudioDeltaEvent)
    assert event.audio == b"" and event.response_id is None
    bad_audio = events.parse_server_event(_envelope("response.output_audio.delta", delta="%%%"))
    assert isinstance(bad_audio, events.ResponseOutputAudioDeltaEvent) and bad_audio.audio == b""


def test_unknown_and_garbage_frames_are_ignored():
    for raw in (b"\x00\x01", "not json", "[1]", "null", _envelope("delegation.item.created")):
        assert events.parse_server_event(raw) is None


def test_tool_call_arguments_object_becomes_json():
    event = events.parse_server_event(
        _envelope("delegation.tool_call", call_id="c", name="f", arguments={"city": "Paris"})
    )
    assert isinstance(event, events.DelegationToolCallEvent)
    assert json.loads(event.arguments) == {"city": "Paris"}


def test_a_malformed_known_event_raises_without_its_values():
    with pytest.raises(events.MalformedEventError) as raised:
        events.parse_server_event(_envelope("response.created", response="not an object"))
    assert raised.value.event_type == "response.created"
    assert raised.value.error_type == "ValidationError"
    assert raised.value.__cause__ is None and raised.value.__suppress_context__
    secret = "my order number is 12345"
    with pytest.raises(ValueError) as raised:
        events.parse_server_event(
            _envelope("conversation.item.input_audio_transcription.completed", transcript=[secret])
        )
    assert "12345" not in str(raised.value) and "transcription.completed" in str(raised.value)
