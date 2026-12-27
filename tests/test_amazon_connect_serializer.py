#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the Amazon Connect A2A serializer."""

import asyncio
import base64
import json

import pytest
from pydantic import ValidationError

from pipecat.audio.dtmf.types import KeypadEntry
from pipecat.frames.frames import (
    FunctionCallCancelFrame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallResultProperties,
    FunctionCallsStartedFrame,
    InputAudioRawFrame,
    InputDTMFFrame,
    InterruptionFrame,
    LLMContextUserTurnFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
    LLMTextFrame,
    OutputAudioRawFrame,
    OutputTransportMessageFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    UserTurnResponseCancelFrame,
)
from pipecat.serializers.amazon_connect import (
    EXTENSION_URI,
    ConnectA2ASerializer,
    error_message,
    finish_message,
)
from pipecat.services.llm_service import FunctionCallFromLLM
from tests.frame_processor_helpers import frame_processor_setup

EVENT = f"{EXTENSION_URI}/eventType"


def request(event, data=None, rpc_id="1", parts=None):
    return json.dumps(
        {
            "jsonrpc": "2.0",
            "method": "SendMessage",
            "id": rpc_id,
            "params": {
                "message": {
                    "messageId": "m-1",
                    "contextId": "ctx-1",
                    "role": "ROLE_USER",
                    "parts": parts or [{"data": data, "mediaType": "application/json"}],
                    "metadata": {EVENT: event} if event else {},
                }
            },
        }
    )


def audio_config(rate):
    return {
        "encoding": "LINEAR_PCM",
        "sampleRateHertz": rate,
        "sampleSizeBits": 16,
        "channelCount": 1,
    }


VOICE_INIT = {
    "initSession": {
        "instanceArn": "arn:instance",
        "contactArn": "arn:contact",
        "supportedFinishTypes": ["COMPLETE", "ESCALATE"],
        "audioInputConfiguration": audio_config(8000),
        "audioOutputConfiguration": audio_config(16000),
    }
}
CHAT_INIT = {
    "initSession": {
        "supportedFinishTypes": ["COMPLETE"],
        "history": [{"messageId": "h", "role": "ROLE_USER", "parts": [{"text": "hi"}]}],
    }
}


async def first(serializer, data):
    """Deserialize ``data`` and return its only frame, or None when it carries none."""
    frames = await serializer.deserialize(data)
    assert len(frames) <= 1
    return frames[0] if frames else None


def raw(frame):
    return ConnectA2ASerializer.take_raw_reply([frame] if frame else [])


async def make(init, sample_rate=16000, **params):
    serializer = ConnectA2ASerializer(ConnectA2ASerializer.InputParams(**params))
    await serializer.setup(frame_processor_setup(audio_in_sample_rate=sample_rate))
    reply = await first(serializer, request("INIT_SESSION", init))
    return serializer, reply


async def ready(serializer):
    await first(serializer, request("CHANNEL_STATE", {"channelState": {"state": "READY"}}))


async def send(serializer, *frames):
    """Serialize frames in order and return every A2A result written, in order."""
    out = []
    for frame in frames:
        out += await serializer.serialize(frame)
    return [json.loads(text)["result"] for text in out]


def user_turn(text):
    return LLMContextUserTurnFrame(text=text, timestamp="2026-01-01T00:00:00Z")


def audio(n=320):
    return OutputAudioRawFrame(b"\x01\x00" * n, 16000, 1)


def event_of(result):
    for key in ("artifactUpdate", "statusUpdate", "message"):
        if key in result:
            body = result[key]
            if key == "artifactUpdate":
                return body["artifact"]["metadata"][EVENT]
            if key == "message":
                return body["metadata"][EVENT]
            return body["status"]["state"]
    raise AssertionError(result)


class TestSessionInit:
    @pytest.mark.asyncio
    async def test_init_replies_with_the_request_id(self):
        serializer, reply = await make(VOICE_INIT)
        message = json.loads(raw(reply))
        assert message["id"] == "1"
        body = message["result"]["message"]
        assert body["metadata"][EVENT] == "INIT_SESSION_RESPONSE"
        assert body["extensions"] == [EXTENSION_URI]
        assert body["parts"][0]["data"]["initSessionResponse"] == {"statusCode": "200"}

    @pytest.mark.asyncio
    async def test_init_records_session_details(self):
        serializer, _ = await make(VOICE_INIT)
        assert serializer.context_id == "ctx-1"
        assert serializer.contact_arn == "arn:contact"
        assert serializer.supported_finish_types == ["COMPLETE", "ESCALATE"]
        assert serializer.is_audio_session

    @pytest.mark.asyncio
    async def test_audio_rates_are_taken_from_the_proposal(self):
        serializer, _ = await make(VOICE_INIT)
        assert serializer.audio_in_sample_rate == 8000
        assert serializer.audio_out_sample_rate == 16000

    @pytest.mark.asyncio
    async def test_preferred_output_rate_counter_proposes_the_full_config(self):
        serializer, reply = await make(VOICE_INIT, preferred_output_rate=24000)
        response = json.loads(raw(reply))["result"]["message"]["parts"][0]["data"][
            "initSessionResponse"
        ]
        assert response["audioOutputConfiguration"] == audio_config(24000)
        assert serializer.audio_out_sample_rate == 24000

    @pytest.mark.asyncio
    async def test_unsupported_rate_is_rejected(self):
        with pytest.raises(ValueError):
            await make(VOICE_INIT, preferred_output_rate=44100)

    @pytest.mark.asyncio
    async def test_chat_session_has_no_audio_and_keeps_history(self):
        serializer, _ = await make(CHAT_INIT)
        assert not serializer.is_audio_session
        assert serializer.history[0]["parts"][0]["text"] == "hi"

    @pytest.mark.asyncio
    async def test_reinit_resets_readiness(self):
        serializer, _ = await make(VOICE_INIT)
        await ready(serializer)
        assert serializer.is_ready
        await first(serializer, request("INIT_SESSION", VOICE_INIT))
        assert not serializer.is_ready

    @pytest.mark.asyncio
    async def test_ready_event_handler_fires(self):
        serializer, _ = await make(VOICE_INIT)
        fired = []

        @serializer.event_handler("on_ready")
        async def on_ready(_):
            fired.append(True)

        await ready(serializer)
        await asyncio.sleep(0.05)
        assert fired == [True]


class TestInbound:
    @pytest.mark.asyncio
    async def test_audio_is_resampled_to_the_pipeline_rate(self):
        serializer, _ = await make(VOICE_INIT, sample_rate=16000)
        pcm = b"\x01\x00" * 160  # 20 ms at 8 kHz
        frame = await first(
            serializer,
            request(
                None, parts=[{"raw": base64.b64encode(pcm).decode(), "mediaType": "audio/lpcm"}]
            ),
        )
        assert isinstance(frame, InputAudioRawFrame)
        assert frame.sample_rate == 16000
        assert len(frame.audio) == pytest.approx(640, abs=64)

    @pytest.mark.asyncio
    async def test_chat_message_becomes_a_user_message_that_runs_the_llm(self):
        serializer, _ = await make(CHAT_INIT)
        frame = await first(
            serializer, request(None, parts=[{"text": "my bill", "mediaType": "text/plain"}])
        )
        assert isinstance(frame, LLMMessagesAppendFrame)
        assert frame.messages == [{"role": "user", "content": "my bill"}]
        assert frame.run_llm is True

    @pytest.mark.asyncio
    async def test_silence_becomes_the_configured_user_message(self):
        serializer = ConnectA2ASerializer(
            ConnectA2ASerializer.InputParams(silence_message="(still there?)")
        )
        await serializer.deserialize(request("INIT_SESSION", CHAT_INIT))
        frame = await first(
            serializer,
            request(None, parts=[{"text": "<EMPTY_USER_INPUT>", "mediaType": "text/plain"}]),
        )
        assert frame.messages == [{"role": "user", "content": "(still there?)"}]

    @pytest.mark.asyncio
    async def test_text_event_handler_fires_for_messages_and_silence(self):
        serializer, _ = await make(CHAT_INIT)
        events = []

        @serializer.event_handler("on_text")
        async def on_text(_, text, silence):
            events.append((text, silence))

        for text in ("my bill", "<EMPTY_USER_INPUT>"):
            await first(
                serializer, request(None, parts=[{"text": text, "mediaType": "text/plain"}])
            )
        await asyncio.sleep(0.05)
        assert events == [("my bill", False), ("<EMPTY_USER_INPUT>", True)]

    @pytest.mark.asyncio
    async def test_a_keypad_entry_becomes_one_dtmf_frame_per_key(self):
        serializer, _ = await make(VOICE_INIT)
        frames = await serializer.deserialize(
            request(
                "DTMF_INPUT_COMPLETE",
                {
                    "dtmfInputComplete": {
                        "inputString": "12#*",
                        "terminationReason": "END_CHARACTER",
                    }
                },
            )
        )
        assert all(isinstance(frame, InputDTMFFrame) for frame in frames)
        assert [frame.button for frame in frames] == [
            KeypadEntry.ONE,
            KeypadEntry.TWO,
            KeypadEntry.POUND,
            KeypadEntry.STAR,
        ]

    @pytest.mark.asyncio
    async def test_fragments_are_reassembled(self):
        serializer, _ = await make(CHAT_INIT)
        inner = request(None, parts=[{"text": "split across frames", "mediaType": "text/plain"}])
        payload = base64.b64encode(inner.encode()).decode()
        halves = [payload[: len(payload) // 2], payload[len(payload) // 2 :]]

        def fragment(number):
            return request(
                "FRAGMENT",
                {
                    "fragment": {
                        "fragmentId": "f-1",
                        "partNumber": number,
                        "totalParts": 2,
                        "payload": halves[number],
                        "encoding": "base64",
                    }
                },
            )

        assert await first(serializer, fragment(1)) is None
        frame = await first(serializer, fragment(0))
        assert frame.messages[0]["content"] == "split across frames"

    @pytest.mark.asyncio
    async def test_malformed_frame_gets_a_json_rpc_error(self):
        serializer, _ = await make(CHAT_INIT)
        reply = json.loads(raw(await first(serializer, "not json")))
        assert reply["error"]["code"] == -32700
        assert reply["error"]["data"][0]["domain"] == "a2a-protocol.org"

    @pytest.mark.asyncio
    async def test_unknown_method_gets_a_json_rpc_error(self):
        serializer, _ = await make(CHAT_INIT)
        frame = await first(
            serializer, json.dumps({"jsonrpc": "2.0", "id": "9", "method": "GetTask"})
        )
        reply = json.loads(raw(frame))
        assert reply["id"] == "9"
        assert reply["error"]["code"] == -32601


class TestVoiceOutput:
    @pytest.mark.asyncio
    async def test_audio_is_held_until_the_channel_is_ready(self):
        serializer, _ = await make(VOICE_INIT)
        assert await send(serializer, audio()) == []

    @pytest.mark.asyncio
    async def test_response_is_one_artifact_then_trace_then_status(self):
        serializer, _ = await make(VOICE_INIT)
        await ready(serializer)
        out = await send(
            serializer,
            user_turn("hello"),
            audio(),
            audio(),
            TTSTextFrame("hi", "t"),
            TTSTextFrame("there", "t"),
            TTSStoppedFrame(),
        )
        assert [event_of(r) for r in out] == [
            "AUDIO_RESPONSE_CHUNK",
            "AUDIO_RESPONSE_CHUNK",
            "AUDIO_RESPONSE_CHUNK",
            "TRACING_SPAN",
            "TASK_STATE_COMPLETED",
        ]
        chunks = [r["artifactUpdate"] for r in out[:3]]
        assert [c["append"] for c in chunks] == [False, True, True]
        assert [c["lastChunk"] for c in chunks] == [False, False, True]
        assert len({c["artifact"]["artifactId"] for c in chunks}) == 1
        assert len({r.get("artifactUpdate", r.get("statusUpdate"))["taskId"] for r in out}) == 1
        assert trace_contents(out) == ["hello", "hi there"]

    @pytest.mark.asyncio
    async def test_output_audio_is_resampled_to_the_wire_rate(self):
        serializer, _ = await make(VOICE_INIT, preferred_output_rate=8000)
        await ready(serializer)
        out = await send(serializer, audio(640))
        raw = base64.b64decode(out[0]["artifactUpdate"]["artifact"]["parts"][0]["raw"])
        assert len(raw) == pytest.approx(640, abs=64)

    @pytest.mark.asyncio
    async def test_large_audio_is_split_into_independent_chunks(self):
        serializer, _ = await make(VOICE_INIT, max_audio_chunk_bytes=1000)
        await ready(serializer)
        out = await send(serializer, audio(1500))
        sizes = [
            len(base64.b64decode(r["artifactUpdate"]["artifact"]["parts"][0]["raw"])) for r in out
        ]
        assert max(sizes) <= 1000 and len(sizes) >= 3

    @pytest.mark.asyncio
    async def test_trace_carries_required_fields(self):
        serializer, _ = await make(VOICE_INIT, agent_name="bot", model="m")
        serializer.set_trace_context("00-550e8400e29b41d4a716446655440000-6ba7b8109dad11d1-01")
        await ready(serializer)
        out = await send(
            serializer, user_turn("q"), audio(), TTSTextFrame("a", "t"), TTSStoppedFrame()
        )
        trace = next(r for r in out if "artifactUpdate" in r and event_of(r) == "TRACING_SPAN")
        assert trace["artifactUpdate"]["taskId"] == out[0]["artifactUpdate"]["taskId"]
        span = spans_of(out)[0]
        assert span["traceId"] == "550e8400e29b41d4a716446655440000"
        assert span["parentSpanId"] == "6ba7b8109dad11d1"
        assert span["name"] == "invoke_agent bot"
        assert int(span["endTimeUnixNano"]) >= int(span["startTimeUnixNano"]) > 0
        assert trace_contents(out) == ["q", "a"]

    @pytest.mark.asyncio
    async def test_interruption_flushes_playback_and_closes_the_task_without_last_chunk(self):
        serializer, _ = await make(VOICE_INIT)
        await ready(serializer)
        await send(serializer, audio())
        out = await send(serializer, InterruptionFrame())
        assert [event_of(r) for r in out] == [
            "INTERRUPTION",
            "TRACING_SPAN",
            "TASK_STATE_COMPLETED",
        ]

    @pytest.mark.asyncio
    async def test_interruption_flushes_audio_still_playing_after_the_task_closed(
        self, monkeypatch
    ):
        now = [1000.0]
        monkeypatch.setattr("pipecat.serializers.amazon_connect.time.monotonic", lambda: now[0])
        serializer, _ = await make(VOICE_INIT)
        await ready(serializer)
        await send(serializer, audio(), TTSStoppedFrame())  # 20 ms of audio
        now[0] += 0.01
        out = await send(serializer, InterruptionFrame())
        assert [event_of(r) for r in out] == ["INTERRUPTION"]

        await send(serializer, audio(), TTSStoppedFrame())
        now[0] += 0.05  # The audio has finished playing.
        assert await send(serializer, InterruptionFrame()) == []

    @pytest.mark.asyncio
    async def test_idle_interruption_sends_nothing(self):
        serializer, _ = await make(VOICE_INIT)
        await ready(serializer)
        assert await send(serializer, InterruptionFrame()) == []

    @pytest.mark.asyncio
    async def test_the_end_of_the_llm_response_does_not_close_a_voice_response(self):
        serializer, _ = await make(VOICE_INIT)
        await ready(serializer)
        out = await send(serializer, audio(), TTSTextFrame("Hi", "t"), LLMFullResponseEndFrame())
        assert [event_of(r) for r in out] == ["AUDIO_RESPONSE_CHUNK"]

    @pytest.mark.asyncio
    async def test_a_speech_stop_with_no_open_response_sends_nothing(self):
        serializer, _ = await make(VOICE_INIT)
        await ready(serializer)
        assert await send(serializer, TTSStoppedFrame()) == []

    @pytest.mark.asyncio
    async def test_an_interrupted_response_does_not_leak_its_text_into_the_next_trace(self):
        serializer, _ = await make(VOICE_INIT)
        await ready(serializer)
        await send(serializer, audio(), TTSTextFrame("cut off", "t"), InterruptionFrame())
        out = await send(serializer, audio(), TTSTextFrame("fresh", "t"), TTSStoppedFrame())
        assert trace_contents(out)[-1] == "fresh"


class TestChatOutput:
    @pytest.mark.asyncio
    async def test_text_response_marks_only_the_final_chunk_last(self):
        serializer, _ = await make(CHAT_INIT)
        await ready(serializer)
        await first(serializer, request(None, parts=[{"text": "why", "mediaType": "text/plain"}]))
        out = await send(
            serializer,
            LLMFullResponseStartFrame(),
            LLMTextFrame("Your bill "),
            LLMTextFrame("went up "),
            LLMTextFrame("by $4."),
            LLMFullResponseEndFrame(),
        )
        assert [event_of(r) for r in out] == [
            "TEXT_RESPONSE_CHUNK",
            "TEXT_RESPONSE_CHUNK",
            "TEXT_RESPONSE_CHUNK",
            "TRACING_SPAN",
            "TASK_STATE_COMPLETED",
        ]
        chunks = [r["artifactUpdate"] for r in out[:3]]
        assert (
            "".join(c["artifact"]["parts"][0]["text"] for c in chunks) == "Your bill went up by $4."
        )
        assert [c["lastChunk"] for c in chunks] == [False, False, True]
        assert [c["append"] for c in chunks] == [False, True, True]
        assert trace_contents(out) == ["why", "Your bill went up by $4."]

    @pytest.mark.asyncio
    async def test_text_is_held_until_the_channel_is_ready(self):
        serializer, _ = await make(CHAT_INIT)
        assert await send(serializer, LLMTextFrame("hi")) == []

    @pytest.mark.asyncio
    async def test_audio_frames_are_ignored_in_a_chat_session(self):
        serializer, _ = await make(CHAT_INIT)
        await ready(serializer)
        assert await send(serializer, audio()) == []

    @pytest.mark.asyncio
    async def test_the_silence_marker_is_not_recorded_as_customer_text(self):
        serializer, _ = await make(CHAT_INIT)
        await ready(serializer)
        await first(
            serializer,
            request(None, parts=[{"text": "<EMPTY_USER_INPUT>", "mediaType": "text/plain"}]),
        )
        out = await send(serializer, LLMTextFrame("Still there?"), LLMFullResponseEndFrame())
        assert trace_contents(out) == ["(no transcript)", "Still there?"]


class TestFinishAndFailure:
    @pytest.mark.asyncio
    async def test_finish_carries_type_and_reason_then_silences_the_session(self):
        serializer, _ = await make(VOICE_INIT)
        await ready(serializer)
        out = await send(serializer, finish_message("ESCALATE", "wants a person"))
        message = out[-1]["statusUpdate"]["status"]["message"]
        assert out[-1]["statusUpdate"]["status"]["state"] == "TASK_STATE_COMPLETED"
        assert message["metadata"][EVENT] == "FINISH"
        assert message["parts"][0]["data"]["finish"] == {
            "type": "ESCALATE",
            "reason": "wants a person",
        }
        assert await send(serializer, audio()) == []

    @pytest.mark.asyncio
    async def test_finish_type_must_be_supported(self):
        serializer, _ = await make(CHAT_INIT)  # supports COMPLETE only
        await ready(serializer)
        assert await send(serializer, finish_message("ESCALATE", "x")) == []

    @pytest.mark.asyncio
    async def test_finish_closes_an_open_response_first(self):
        serializer, _ = await make(VOICE_INIT)
        await ready(serializer)
        out = await send(serializer, audio(), finish_message("COMPLETE", "done"))
        assert [event_of(r) for r in out] == [
            "AUDIO_RESPONSE_CHUNK",
            "AUDIO_RESPONSE_CHUNK",
            "TRACING_SPAN",
            "TASK_STATE_COMPLETED",
        ]
        status = out[-1]["statusUpdate"]
        assert status["status"]["message"]["parts"][0]["data"]["finish"] == {
            "type": "COMPLETE",
            "reason": "done",
        }
        assert len({r.get("artifactUpdate", r.get("statusUpdate"))["taskId"] for r in out}) == 1

    @pytest.mark.asyncio
    async def test_failure_sends_a_structured_error_and_ends_the_session(self):
        serializer, _ = await make(VOICE_INIT)
        await ready(serializer)
        out = await send(serializer, error_message(424, "lookup timed out", "DEPENDENCY_FAILURE"))
        status = out[-1]["statusUpdate"]["status"]
        assert status["state"] == "TASK_STATE_FAILED"
        assert status["message"]["parts"][0]["data"]["error"] == {
            "errorCode": 424,
            "errorReason": "lookup timed out",
            "errorCategory": "DEPENDENCY_FAILURE",
        }
        assert await send(serializer, audio()) == []

    @pytest.mark.asyncio
    async def test_a_failed_turn_is_traced_with_the_error_before_the_status(self):
        serializer, _ = await make(VOICE_INIT)
        await ready(serializer)
        out = await send(serializer, error_message(424, "lookup timed out", "DEPENDENCY_FAILURE"))

        assert [event_of(r) for r in out] == ["TRACING_SPAN", "TASK_STATE_FAILED"]
        (root, *_) = spans_of(out)
        assert root["status"] == {"code": 2, "message": "lookup timed out"}
        assert attrs(root)["aws.connect.error.type"] == "DEPENDENCY_FAILURE"


def call(name, tool_id):
    return FunctionCallFromLLM(context=None, tool_call_id=tool_id, function_name=name, arguments={})


def tool_frames(name="lookup", tool_id="call-1", arguments=None, result="ok", error=None, **kw):
    arguments = arguments or {"order": 7}
    return [
        FunctionCallInProgressFrame(name, tool_id, arguments),
        FunctionCallResultFrame(name, tool_id, arguments, result, error=error, **kw),
    ]


def spans_of(out):
    trace = next(r for r in out if "artifactUpdate" in r and event_of(r) == "TRACING_SPAN")
    data = trace["artifactUpdate"]["artifact"]["parts"][0]["data"]["tracingSpan"]
    return data["otlp"]["resourceSpans"][0]["scopeSpans"][0]["spans"]


def attrs(item):
    return {a["key"]: a["value"]["stringValue"] for a in item["attributes"]}


def trace_contents(out):
    (root, *_) = spans_of(out)
    return [
        a["value"]["stringValue"]
        for e in root["events"]
        for a in e["attributes"]
        if a["key"] == "aws.connect.span.message.content"
    ]


class TestToolSpans:
    async def respond(self, *tool_calls, init=VOICE_INIT):
        serializer, _ = await make(init)
        await ready(serializer)
        frames = [audio(), TTSTextFrame("a", "t")]
        for tool in tool_calls:
            frames += tool
        return await send(serializer, *frames, TTSStoppedFrame())

    @pytest.mark.asyncio
    async def test_each_tool_call_is_a_child_span_with_input_and_result(self):
        spans = spans_of(await self.respond(tool_frames()))

        root, tool = spans
        assert tool["name"] == "execute_tool lookup"
        assert tool["parentSpanId"] == root["spanId"]
        assert tool["traceId"] == root["traceId"]
        assert int(tool["endTimeUnixNano"]) >= int(tool["startTimeUnixNano"]) > 0
        assert attrs(tool)["aws.connect.span.message.tool_id"] == "call-1"
        assert attrs(tool)["gen_ai.tool.name"] == "lookup"
        assert tool["status"] == {"code": 1}
        roles = {attrs(e)["aws.connect.span.message.role"]: e for e in tool["events"]}
        assert json.loads(attrs(roles["input"])["aws.connect.span.message.content"]) == {"order": 7}
        assert attrs(roles["output"])["aws.connect.span.message.content"] == "ok"

    @pytest.mark.asyncio
    async def test_a_failed_tool_call_marks_its_span_as_an_error(self):
        spans = spans_of(await self.respond(tool_frames(error="timed out")))

        assert spans[1]["status"] == {"code": 2, "message": "timed out"}
        assert attrs(spans[1])["aws.connect.error.type"] == "TOOL_ERROR"

    @pytest.mark.asyncio
    async def test_a_response_without_tool_calls_has_only_the_root_span(self):
        assert len(spans_of(await self.respond())) == 1

    @pytest.mark.asyncio
    async def test_a_result_without_its_start_still_produces_a_span(self):
        serializer, _ = await make(VOICE_INIT)
        await ready(serializer)
        out = await send(
            serializer,
            audio(),
            FunctionCallResultFrame("lookup", "c1", {}, "ok"),
            TTSStoppedFrame(),
        )
        assert spans_of(out)[1]["name"] == "execute_tool lookup"

    @pytest.mark.asyncio
    async def test_chat_responses_carry_tool_spans_too(self):
        serializer, _ = await make(CHAT_INIT)
        await ready(serializer)
        out = await send(
            serializer,
            LLMTextFrame("hi"),
            *tool_frames(run_llm=False),
            LLMFullResponseEndFrame(),
        )
        assert len(spans_of(out)) == 2

    @pytest.mark.asyncio
    async def test_finish_is_traced_before_its_status(self):
        serializer, _ = await make(VOICE_INIT)
        await ready(serializer)
        out = await send(
            serializer,
            user_turn("bye"),
            *tool_frames("end_call", "c9", {}, {"status": "handing back"}, run_llm=False),
            finish_message("COMPLETE", "done"),
        )

        assert [event_of(r) for r in out] == ["TRACING_SPAN", "TASK_STATE_COMPLETED"]
        assert out[0]["artifactUpdate"]["taskId"] == out[1]["statusUpdate"]["taskId"]
        assert spans_of(out)[1]["name"] == "execute_tool end_call"
        assert trace_contents(out)[0] == "bye"

    @pytest.mark.asyncio
    async def test_a_cancelled_tool_call_is_not_traced(self):
        spans = spans_of(
            await self.respond(
                [
                    FunctionCallInProgressFrame("slow", "c1", {}),
                    FunctionCallCancelFrame("slow", "c1"),
                ]
            )
        )
        assert len(spans) == 1

    @pytest.mark.asyncio
    async def test_an_intermediate_async_result_is_not_a_finished_call(self):
        spans = spans_of(
            await self.respond(
                [
                    FunctionCallInProgressFrame("slow", "c1", {}),
                    FunctionCallResultFrame(
                        "slow",
                        "c1",
                        {},
                        "working",
                        properties=FunctionCallResultProperties(is_final=False),
                    ),
                ]
            )
        )
        assert len(spans) == 1


class TestToolCallFollowUp:
    @pytest.mark.asyncio
    async def test_chat_response_stays_open_for_the_answer_after_a_tool_call(self):
        serializer, _ = await make(CHAT_INIT)
        await ready(serializer)
        out = await send(
            serializer,
            LLMFullResponseStartFrame(),
            LLMTextFrame("Checking."),
            FunctionCallsStartedFrame([call("weather", "c1")]),
            FunctionCallInProgressFrame("weather", "c1", {"city": "Seattle"}),
            LLMFullResponseEndFrame(),
            FunctionCallResultFrame("weather", "c1", {"city": "Seattle"}, "sunny", run_llm=True),
            LLMFullResponseStartFrame(),
            LLMTextFrame("It is sunny."),
            LLMFullResponseEndFrame(),
        )

        assert [event_of(r) for r in out].count("TASK_STATE_COMPLETED") == 1
        assert trace_contents(out)[-1] == "Checking. It is sunny."
        assert [s["name"] for s in spans_of(out)] == [
            "invoke_agent pipecat-agent",
            "execute_tool weather",
        ]

    @pytest.mark.asyncio
    async def test_chat_response_closes_when_the_tool_result_needs_no_answer(self):
        serializer, _ = await make(CHAT_INIT)
        await ready(serializer)
        out = await send(
            serializer,
            LLMTextFrame("Bye."),
            FunctionCallsStartedFrame([call("end_call", "c1")]),
            FunctionCallInProgressFrame("end_call", "c1", {}),
            LLMFullResponseEndFrame(),
        )
        assert "TASK_STATE_COMPLETED" not in [event_of(r) for r in out]

        out = await send(
            serializer, FunctionCallResultFrame("end_call", "c1", {}, "ok", run_llm=False)
        )
        assert [event_of(r) for r in out] == [
            "TEXT_RESPONSE_CHUNK",
            "TRACING_SPAN",
            "TASK_STATE_COMPLETED",
        ]
        assert trace_contents(out)[-1] == "Bye. "


class TestUserText:
    async def close(self, serializer, agent_text):
        out = await send(serializer, audio(), TTSTextFrame(agent_text, "t"), TTSStoppedFrame())
        return trace_contents(out)[0]

    @pytest.mark.asyncio
    async def test_the_trace_records_the_latest_user_turn(self):
        serializer, _ = await make(VOICE_INIT)
        await ready(serializer)
        await send(serializer, user_turn("first"))
        await send(serializer, user_turn("what is my balance"))
        assert await self.close(serializer, "Ten dollars.") == "what is my balance"

    @pytest.mark.asyncio
    async def test_a_repeated_message_is_reported_every_time(self):
        serializer, _ = await make(VOICE_INIT)
        await ready(serializer)
        await send(serializer, user_turn("yes"))
        assert await self.close(serializer, "Done.") == "yes"
        await send(serializer, user_turn("yes"))
        assert await self.close(serializer, "Again.") == "yes"

    @pytest.mark.asyncio
    async def test_without_a_turn_there_is_no_transcript(self):
        serializer, _ = await make(VOICE_INIT)
        await ready(serializer)
        assert await self.close(serializer, "Hello.") == "(no transcript)"


class TestFollowUpAfterToolCall:
    @pytest.mark.asyncio
    async def test_the_answer_to_a_tool_result_reports_the_customers_last_message(self):
        serializer, _ = await make(VOICE_INIT)
        await ready(serializer)

        first = await send(
            serializer,
            user_turn("weather in Seattle"),
            audio(),
            *tool_frames("weather", "c1"),
            TTSTextFrame("Checking.", "t"),
            TTSStoppedFrame(),
        )
        assert trace_contents(first)[0] == "weather in Seattle"

        second = await send(serializer, audio(), TTSTextFrame("Sunny.", "t"), TTSStoppedFrame())
        assert trace_contents(second)[0] == "weather in Seattle"

        third = await send(
            serializer, audio(), TTSTextFrame("Anything else?", "t"), TTSStoppedFrame()
        )
        assert trace_contents(third)[0] == "(no transcript)"


class TestResponseBookkeeping:
    @pytest.mark.asyncio
    async def test_a_timed_out_tool_call_keeps_the_answer_in_the_same_response(self):
        serializer, _ = await make(CHAT_INIT)
        await ready(serializer)
        out = await send(
            serializer,
            LLMFullResponseStartFrame(),
            LLMTextFrame("Checking."),
            FunctionCallsStartedFrame([call("slow", "c1")]),
            FunctionCallInProgressFrame("slow", "c1", {}),
            LLMFullResponseEndFrame(),
            FunctionCallCancelFrame("slow", "c1", run_llm=True),
            LLMFullResponseStartFrame(),
            LLMTextFrame("It timed out."),
            LLMFullResponseEndFrame(),
        )
        assert [event_of(r) for r in out].count("TASK_STATE_COMPLETED") == 1
        tool_span = spans_of(out)[1]
        assert tool_span["name"] == "execute_tool slow"
        assert tool_span["status"]["code"] == 2
        assert trace_contents(out)[-1] == "Checking. It timed out."

    @pytest.mark.asyncio
    async def test_a_keypad_entry_is_the_user_text_of_the_next_trace(self):
        serializer, _ = await make(VOICE_INIT)
        await ready(serializer)
        await send(serializer, user_turn("my account number"))
        await send(serializer, audio(), TTSStoppedFrame())
        await serializer.deserialize(
            request("DTMF_INPUT_COMPLETE", {"dtmfInputComplete": {"inputString": "1234"}}),
        )
        out = await send(serializer, audio(), TTSTextFrame("Thanks.", "t"), TTSStoppedFrame())
        assert trace_contents(out)[0] == "1234"

    @pytest.mark.asyncio
    async def test_text_written_before_ready_is_not_reported_after_it(self):
        serializer, _ = await make(CHAT_INIT)
        await send(serializer, LLMTextFrame("Too early."), LLMFullResponseEndFrame())
        await ready(serializer)
        out = await send(serializer, LLMTextFrame("Hello."), LLMFullResponseEndFrame())
        assert trace_contents(out)[1] == "Hello."

    @pytest.mark.asyncio
    async def test_a_cancelled_tool_call_lets_the_deferred_response_end(self):
        serializer, _ = await make(CHAT_INIT)
        await ready(serializer)
        out = await send(
            serializer,
            LLMFullResponseStartFrame(),
            LLMTextFrame("Checking."),
            FunctionCallsStartedFrame([call("slow", "c1")]),
            FunctionCallInProgressFrame("slow", "c1", {}),
            LLMFullResponseEndFrame(),
        )
        assert "TASK_STATE_COMPLETED" not in [event_of(r) for r in out]

        out = await send(serializer, FunctionCallCancelFrame("slow", "c1"))
        assert [event_of(r) for r in out] == [
            "TEXT_RESPONSE_CHUNK",
            "TRACING_SPAN",
            "TASK_STATE_COMPLETED",
        ]

        later = await send(
            serializer, LLMFullResponseStartFrame(), LLMTextFrame("Hi."), LLMFullResponseEndFrame()
        )
        assert event_of(later[-1]) == "TASK_STATE_COMPLETED"

    @pytest.mark.asyncio
    async def test_words_that_trail_the_end_of_the_speech_do_not_reach_the_next_trace(self):
        serializer, _ = await make(VOICE_INIT)
        await ready(serializer)
        first = await send(
            serializer,
            audio(),
            TTSTextFrame("Hello", "t"),
            TTSStoppedFrame(),
            TTSTextFrame("there.", "t"),
        )
        assert trace_contents(first)[1] == "Hello"

        second = await send(serializer, audio(), TTSTextFrame("Bye.", "t"), TTSStoppedFrame())
        assert trace_contents(second)[1] == "Bye."


DELEGATE_INIT = {"initSession": {"interactionMode": "DELEGATE", "subscribeToTracingEvents": True}}


class TestDelegatedSession:
    @pytest.mark.asyncio
    async def test_the_mode_is_read_from_init_session(self):
        delegated, _ = await make(DELEGATE_INIT)
        handed_off, _ = await make({"initSession": {"interactionMode": "HANDOFF"}})
        unspecified, _ = await make(CHAT_INIT)

        assert delegated.is_delegated and delegated.interaction_mode == "DELEGATE"
        assert not handed_off.is_delegated and handed_off.interaction_mode == "HANDOFF"
        assert unspecified.interaction_mode == "HANDOFF"

    @pytest.mark.asyncio
    async def test_a_delegated_session_needs_no_ready_event(self):
        serializer, _ = await make(DELEGATE_INIT)
        assert serializer.is_ready

        out = await send(serializer, LLMTextFrame("Approved."), LLMFullResponseEndFrame())

        assert [event_of(r) for r in out] == [
            "TEXT_RESPONSE_CHUNK",
            "TRACING_SPAN",
            "TASK_STATE_COMPLETED",
        ]
        assert trace_contents(out)[-1] == "Approved."

    @pytest.mark.asyncio
    async def test_a_handoff_session_still_waits_for_ready(self):
        serializer, _ = await make({"initSession": {"interactionMode": "HANDOFF"}})
        assert not serializer.is_ready
        assert await send(serializer, LLMTextFrame("Early."), LLMFullResponseEndFrame()) == []

    @pytest.mark.asyncio
    async def test_the_request_text_reaches_the_pipeline(self):
        serializer, _ = await make(DELEGATE_INIT)
        frame = await first(serializer, request(None, parts=[{"text": "12345"}]))

        assert isinstance(frame, LLMMessagesAppendFrame)
        assert frame.messages[0]["content"] == "12345"

    @pytest.mark.asyncio
    async def test_finish_is_not_sent(self):
        serializer, _ = await make(DELEGATE_INIT)
        assert await send(serializer, finish_message("COMPLETE", "done")) == []

    @pytest.mark.asyncio
    async def test_a_new_init_session_changes_the_mode(self):
        serializer, _ = await make(DELEGATE_INIT)
        await first(serializer, request("INIT_SESSION", {"initSession": {}}))
        assert not serializer.is_delegated and not serializer.is_ready


class TestSessionAccessors:
    @pytest.mark.asyncio
    async def test_init_details_are_exposed(self):
        init = {
            "initSession": {
                **VOICE_INIT["initSession"],
                "contactContext": {"channel": "VOICE"},
                "history": [{"messageId": "h", "role": "ROLE_USER", "parts": [{"text": "hi"}]}],
            }
        }
        serializer, _ = await make(init)

        assert serializer.instance_arn == "arn:instance"
        assert serializer.contact_context == {"channel": "VOICE"}
        assert serializer.history[0]["messageId"] == "h"


class TestInboundEdgeCases:
    @pytest.mark.asyncio
    async def test_interruption_and_error_events_reach_their_handlers(self):
        serializer, _ = await make(VOICE_INIT)
        seen = []

        @serializer.event_handler("on_interruption")
        async def on_interruption(_, interruption):
            seen.append(("interruption", interruption["type"]))

        @serializer.event_handler("on_error")
        async def on_error(_, error):
            seen.append(("error", error["error"]["errorCode"]))

        await first(
            serializer,
            request("INTERRUPTION", {"interruption": {"type": "DTMF_INPUT", "reason": "keypress"}}),
        )
        await first(
            serializer, request("ERROR", {"error": {"errorCode": 408, "errorCategory": "TIMEOUT"}})
        )
        await asyncio.sleep(0.05)

        assert sorted(seen) == [("error", 408), ("interruption", "DTMF_INPUT")]

    @pytest.mark.asyncio
    async def test_a_json_value_that_is_not_an_object_gets_a_parse_error(self):
        serializer, _ = await make(CHAT_INIT)
        reply = json.loads(raw(await first(serializer, "[1, 2]")))
        assert reply["error"]["code"] == -32700

    @pytest.mark.asyncio
    async def test_a_json_rpc_error_from_connect_is_not_answered(self):
        serializer, _ = await make(CHAT_INIT)
        error = json.dumps({"jsonrpc": "2.0", "id": "1", "error": {"code": -1, "message": "x"}})
        assert await first(serializer, error) is None

    @pytest.mark.asyncio
    async def test_a_message_without_content_is_ignored(self):
        serializer, _ = await make(CHAT_INIT)
        assert await first(serializer, request(None, parts=[{"mediaType": "x"}])) is None

    @pytest.mark.asyncio
    async def test_empty_caller_audio_produces_no_frame(self):
        serializer, _ = await make(VOICE_INIT)
        empty = request(None, parts=[{"raw": "", "mediaType": "audio/lpcm"}])
        assert await first(serializer, empty) is None

    @pytest.mark.asyncio
    async def test_take_raw_reply_ignores_other_frames(self):
        assert ConnectA2ASerializer.take_raw_reply([]) is None
        assert ConnectA2ASerializer.take_raw_reply([InterruptionFrame()]) is None


class TestOutboundEdgeCases:
    @pytest.mark.asyncio
    async def test_unrelated_transport_messages_produce_nothing(self):
        serializer, _ = await make(VOICE_INIT)
        await ready(serializer)
        assert await send(serializer, OutputTransportMessageFrame(message={"x": 1})) == []
        assert await send(serializer, OutputTransportMessageFrame(message="text")) == []

    @pytest.mark.asyncio
    async def test_protocol_replies_pass_through_even_after_a_finish(self):
        serializer, _ = await make(VOICE_INIT)
        await ready(serializer)
        await send(serializer, finish_message("COMPLETE", "done"))
        reply = OutputTransportMessageFrame(message={"connect_a2a_raw": "{}"})
        assert await serializer.serialize(reply) == ["{}"]

    @pytest.mark.asyncio
    async def test_a_frame_that_becomes_several_messages_returns_them_in_order(self):
        serializer, _ = await make(VOICE_INIT)
        await ready(serializer)
        payloads = await serializer.serialize(audio(20000))
        assert isinstance(payloads, list) and len(payloads) > 1

    @pytest.mark.asyncio
    async def test_silent_audio_after_a_resample_to_nothing_is_dropped(self):
        serializer, _ = await make(VOICE_INIT)
        await ready(serializer)
        assert await send(serializer, OutputAudioRawFrame(b"", 16000, 1)) == []

    @pytest.mark.asyncio
    async def test_other_frames_are_ignored(self):
        serializer, _ = await make(VOICE_INIT)
        assert await send(serializer, InputAudioRawFrame(b"\x00\x00", 16000, 1)) == []


def statuses(out):
    return [r["statusUpdate"]["status"]["state"] for r in out if "statusUpdate" in r]


def error_reason(frames):
    reply = json.loads(ConnectA2ASerializer.take_raw_reply(frames))
    return reply["error"]["data"][0]["reason"]


class TestReviewFindings:
    @pytest.mark.parametrize("size", [0, -2, 3])
    def test_the_audio_chunk_limit_must_be_a_positive_even_number(self, size):
        with pytest.raises(ValidationError):
            ConnectA2ASerializer.InputParams(max_audio_chunk_bytes=size)

    @pytest.mark.asyncio
    async def test_a_split_audio_write_keeps_its_order(self):
        serializer, _ = await make(VOICE_INIT, max_audio_chunk_bytes=4)
        await ready(serializer)
        pcm = bytes(range(1, 17))
        out = await send(serializer, OutputAudioRawFrame(pcm, 16000, 1))
        chunks = [r["artifactUpdate"] for r in out]
        assert chunks[0]["append"] is False
        assert all(chunk["append"] for chunk in chunks[1:])
        decoded = [base64.b64decode(chunk["artifact"]["parts"][0]["raw"]) for chunk in chunks]
        assert all(len(part) == 4 for part in decoded)
        assert b"".join(decoded) == pcm

    @pytest.mark.asyncio
    async def test_sessions_do_not_share_negotiated_rates(self):
        params = ConnectA2ASerializer.InputParams()
        first, second = ConnectA2ASerializer(params), ConnectA2ASerializer(params)
        await first.deserialize(request("INIT_SESSION", VOICE_INIT))
        other = {"initSession": {**VOICE_INIT["initSession"]}}
        other["initSession"]["audioInputConfiguration"] = audio_config(16000)
        await second.deserialize(request("INIT_SESSION", other))
        assert first.audio_in_sample_rate == 8000
        assert second.audio_in_sample_rate == 16000
        assert params.audio_in_sample_rate is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "result_kwargs",
        [
            {"result": None},
            {"result": "ok", "properties": FunctionCallResultProperties(run_llm=False)},
        ],
    )
    async def test_a_chat_response_closes_when_the_tool_result_runs_no_inference(
        self, result_kwargs
    ):
        serializer, _ = await make(CHAT_INIT)
        await ready(serializer)
        out = await send(
            serializer,
            LLMFullResponseStartFrame(),
            LLMTextFrame("Checking."),
            FunctionCallsStartedFrame(
                function_calls=[
                    FunctionCallFromLLM(
                        function_name="lookup", tool_call_id="c1", arguments={}, context=None
                    )
                ]
            ),
            FunctionCallInProgressFrame("lookup", "c1", {}),
            LLMFullResponseEndFrame(),
            FunctionCallResultFrame("lookup", "c1", {}, **result_kwargs),
        )
        assert statuses(out) == ["TASK_STATE_COMPLETED"]

    @pytest.mark.asyncio
    async def test_silence_after_a_tool_turn_has_no_transcript(self):
        serializer, _ = await make(CHAT_INIT)
        await ready(serializer)
        await send(serializer, user_turn("order status?"))
        await send(serializer, LLMTextFrame("Checking."), *tool_frames(result=None))
        await send(serializer, LLMFullResponseEndFrame())
        await first(
            serializer,
            request(None, parts=[{"text": "<EMPTY_USER_INPUT>", "mediaType": "text/plain"}]),
        )
        out = await send(serializer, LLMTextFrame("Still there?"), LLMFullResponseEndFrame())
        assert trace_contents(out)[0] == "(no transcript)"

    @pytest.mark.asyncio
    async def test_a_late_barge_in_interrupts_audio_still_queued_for_playback(self, monkeypatch):
        now = [1000.0]
        monkeypatch.setattr("pipecat.serializers.amazon_connect.time.monotonic", lambda: now[0])
        serializer, _ = await make(VOICE_INIT)
        await ready(serializer)
        await send(serializer, audio(32000), TTSStoppedFrame())  # 2 s of audio, sent at once
        now[0] += 1.5  # Past a fixed one-second window, before the audio has played.
        out = await send(serializer, InterruptionFrame())
        assert [event_of(r) for r in out] == ["INTERRUPTION"]
        await send(serializer, audio(32000), TTSStoppedFrame())
        now[0] += 2.5  # The audio has finished playing.
        assert await send(serializer, InterruptionFrame()) == []

    @pytest.mark.asyncio
    async def test_a_malformed_request_is_answered_and_the_next_one_is_handled(self):
        serializer, _ = await make(CHAT_INIT)
        await ready(serializer)
        bad = '{"jsonrpc": "2.0", "id": 3, "method": "SendMessage", "params": [1]}'
        assert error_reason(await serializer.deserialize(bad)) == "INVALID_PARAMS"
        frame = await first(serializer, request(None, parts=[{"text": "hi"}]))
        assert frame.messages[0]["content"] == "hi"

    @pytest.mark.asyncio
    async def test_a_new_input_rate_after_reinitialization_converts_audio(self):
        serializer, _ = await make(VOICE_INIT, sample_rate=16000)
        pcm = base64.b64encode(b"\x00\x00" * 160).decode()
        chunk = request(None, parts=[{"raw": pcm, "mediaType": "audio/lpcm"}])
        assert await serializer.deserialize(chunk)
        other = {"initSession": {**VOICE_INIT["initSession"]}}
        other["initSession"]["audioInputConfiguration"] = audio_config(24000)
        await serializer.deserialize(request("INIT_SESSION", other))
        assert await serializer.deserialize(chunk)

    @pytest.mark.asyncio
    async def test_a_reassembled_request_is_checked_like_a_direct_one(self):
        serializer, _ = await make(CHAT_INIT)
        inner = json.dumps({"jsonrpc": "2.0", "id": 5, "method": "GetTask", "params": {}})
        payload = base64.b64encode(inner.encode()).decode()
        fragment = request(
            "FRAGMENT",
            {"fragment": {"fragmentId": "f", "partNumber": 0, "totalParts": 1, "payload": payload}},
        )
        assert error_reason(await serializer.deserialize(fragment)) == "METHOD_NOT_FOUND"
        broken = request(
            "FRAGMENT",
            {"fragment": {"fragmentId": "g", "partNumber": 0, "totalParts": 1, "payload": "***"}},
        )
        assert error_reason(await serializer.deserialize(broken)) == "PARSE_ERROR"

    @pytest.mark.asyncio
    async def test_a_request_id_of_zero_is_echoed(self):
        serializer = ConnectA2ASerializer()
        reply = await first(serializer, request("INIT_SESSION", CHAT_INIT, rpc_id=0))
        assert json.loads(raw(reply))["id"] == 0

    @pytest.mark.asyncio
    async def test_malformed_audio_padding_is_answered_with_invalid_params(self):
        serializer, _ = await make(VOICE_INIT)
        await ready(serializer)
        bad = request(None, parts=[{"raw": "abc", "mediaType": "audio/lpcm"}])
        assert error_reason(await serializer.deserialize(bad)) == "INVALID_PARAMS"

    @pytest.mark.asyncio
    async def test_non_ascii_audio_is_answered_with_invalid_params_and_the_next_frame_works(self):
        serializer, _ = await make(VOICE_INIT)
        await ready(serializer)
        bad = request(None, parts=[{"raw": "é", "mediaType": "audio/lpcm"}])
        assert error_reason(await serializer.deserialize(bad)) == "INVALID_PARAMS"
        pcm = base64.b64encode(b"\x00\x00" * 160).decode()
        good = request(None, parts=[{"raw": pcm, "mediaType": "audio/lpcm"}])
        assert isinstance(await first(serializer, good), InputAudioRawFrame)

    @pytest.mark.asyncio
    async def test_a_withdrawn_eager_turn_is_not_reported_as_the_customer_input(self):
        serializer, _ = await make(CHAT_INIT)
        await ready(serializer)
        await send(serializer, user_turn("speculative words"), UserTurnResponseCancelFrame())
        out = await send(serializer, LLMTextFrame("Still there?"), LLMFullResponseEndFrame())
        assert trace_contents(out)[0] == "(no transcript)"

    @pytest.mark.asyncio
    async def test_an_eager_turn_written_after_its_cancel_is_not_reported(self):
        serializer, _ = await make(CHAT_INIT)
        await ready(serializer)
        # The cancel overtakes the eager turn that waits in the output queue.
        eager = LLMContextUserTurnFrame(
            text="speculative words", timestamp="2026-01-01T00:00:00Z", speculation=True
        )
        cancel = UserTurnResponseCancelFrame()
        await send(serializer, cancel, eager)
        out = await send(serializer, LLMTextFrame("Still there?"), LLMFullResponseEndFrame())
        assert trace_contents(out)[0] == "(no transcript)"

        # A turn that follows the cancel is reported.
        newer = LLMContextUserTurnFrame(
            text="real words", timestamp="2026-01-01T00:00:00Z", speculation=True
        )
        await send(serializer, newer)
        out = await send(serializer, LLMTextFrame("Hello"), LLMFullResponseEndFrame())
        assert trace_contents(out)[0] == "real words"

    @pytest.mark.asyncio
    async def test_an_interrupted_response_trace_keeps_the_customer_input(self):
        serializer, _ = await make(VOICE_INIT)
        await ready(serializer)
        await send(serializer, user_turn("my bill"), audio())
        out = await send(serializer, InterruptionFrame())
        assert trace_contents(out)[0] == "my bill"
        # The input belongs to the interrupted turn only.
        await send(serializer, audio())
        out = await send(serializer, InterruptionFrame())
        assert trace_contents(out)[0] == "(no transcript)"

    @pytest.mark.asyncio
    async def test_a_chat_turn_of_tool_calls_without_text_gets_a_trace_and_status(self):
        serializer, _ = await make(CHAT_INIT)
        await ready(serializer)
        out = await send(
            serializer,
            user_turn("hang up"),
            LLMFullResponseStartFrame(),
            FunctionCallsStartedFrame([call("end_call", "c1")]),
            FunctionCallInProgressFrame("end_call", "c1", {}),
            LLMFullResponseEndFrame(),
            FunctionCallResultFrame("end_call", "c1", {}, "ok", run_llm=False),
        )
        assert [event_of(r) for r in out] == ["TRACING_SPAN", "TASK_STATE_COMPLETED"]
        assert spans_of(out)[1]["name"] == "execute_tool end_call"
