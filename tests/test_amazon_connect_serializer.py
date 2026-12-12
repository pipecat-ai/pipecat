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

from pipecat.frames.frames import (
    FunctionCallCancelFrame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallResultProperties,
    FunctionCallsStartedFrame,
    InputAudioRawFrame,
    InputTransportMessageFrame,
    InterruptionFrame,
    LLMContextUserTurnFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    OutputAudioRawFrame,
    OutputTransportMessageFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.serializers.amazon_connect import (
    EXTENSION_URI,
    TEXT_INPUT_MESSAGE_TYPE,
    ConnectA2ASerializer,
    error_message,
    finish_message,
)
from pipecat.services.llm_service import FunctionCallFromLLM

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


async def make(init, sample_rate=16000, **params):
    serializer = ConnectA2ASerializer(ConnectA2ASerializer.InputParams(**params))
    serializer._sample_rate = sample_rate
    reply = await serializer.deserialize(request("INIT_SESSION", init))
    return serializer, reply


async def ready(serializer):
    await serializer.deserialize(request("CHANNEL_STATE", {"channelState": {"state": "READY"}}))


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
        message = json.loads(serializer.take_raw_reply(reply))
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
        response = json.loads(serializer.take_raw_reply(reply))["result"]["message"]["parts"][0][
            "data"
        ]["initSessionResponse"]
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
        await serializer.deserialize(request("INIT_SESSION", VOICE_INIT))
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
        frame = await serializer.deserialize(
            request(
                None, parts=[{"raw": base64.b64encode(pcm).decode(), "mediaType": "audio/lpcm"}]
            )
        )
        assert isinstance(frame, InputAudioRawFrame)
        assert frame.sample_rate == 16000
        assert len(frame.audio) == pytest.approx(640, abs=64)

    @pytest.mark.asyncio
    async def test_chat_message_becomes_an_input_transport_message(self):
        serializer, _ = await make(CHAT_INIT)
        frame = await serializer.deserialize(
            request(None, parts=[{"text": "my bill", "mediaType": "text/plain"}])
        )
        assert isinstance(frame, InputTransportMessageFrame)
        assert frame.message == {
            "type": TEXT_INPUT_MESSAGE_TYPE,
            "text": "my bill",
            "silence": False,
        }

    @pytest.mark.asyncio
    async def test_silence_marker_is_flagged(self):
        serializer, _ = await make(CHAT_INIT)
        frame = await serializer.deserialize(
            request(None, parts=[{"text": "<EMPTY_USER_INPUT>", "mediaType": "text/plain"}])
        )
        assert frame.message["silence"] is True

    @pytest.mark.asyncio
    async def test_dtmf_is_delivered_to_the_event_handler(self):
        serializer, _ = await make(VOICE_INIT)
        digits = []

        @serializer.event_handler("on_dtmf")
        async def on_dtmf(_, value):
            digits.append(value)

        await serializer.deserialize(
            request(
                "DTMF_INPUT_COMPLETE",
                {
                    "dtmfInputComplete": {
                        "inputString": "1234",
                        "terminationReason": "END_CHARACTER",
                    }
                },
            )
        )
        await asyncio.sleep(0.05)
        assert digits == ["1234"]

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

        assert await serializer.deserialize(fragment(1)) is None
        frame = await serializer.deserialize(fragment(0))
        assert frame.message["text"] == "split across frames"

    @pytest.mark.asyncio
    async def test_malformed_frame_gets_a_json_rpc_error(self):
        serializer, _ = await make(CHAT_INIT)
        reply = json.loads(serializer.take_raw_reply(await serializer.deserialize("not json")))
        assert reply["error"]["code"] == -32700
        assert reply["error"]["data"][0]["domain"] == "a2a-protocol.org"

    @pytest.mark.asyncio
    async def test_unknown_method_gets_a_json_rpc_error(self):
        serializer, _ = await make(CHAT_INIT)
        frame = await serializer.deserialize(
            json.dumps({"jsonrpc": "2.0", "id": "9", "method": "GetTask"})
        )
        reply = json.loads(serializer.take_raw_reply(frame))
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
    async def test_interruption_flushes_audio_still_playing_after_the_task_closed(self):
        serializer, _ = await make(VOICE_INIT)
        await ready(serializer)
        await send(serializer, audio(), TTSStoppedFrame())
        out = await send(serializer, InterruptionFrame())
        assert [event_of(r) for r in out] == ["INTERRUPTION"]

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
        await serializer.deserialize(
            request(None, parts=[{"text": "why", "mediaType": "text/plain"}])
        )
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
        await serializer.deserialize(
            request(None, parts=[{"text": "<EMPTY_USER_INPUT>", "mediaType": "text/plain"}])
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
            request("DTMF_INPUT_COMPLETE", {"dtmfInputComplete": {"inputString": "1234"}})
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
            LLMTextFrame("Hello there."),
            audio(),
            TTSTextFrame("Hello", "t"),
            TTSStoppedFrame(),
            TTSTextFrame("there.", "t"),
        )
        assert trace_contents(first)[1] == "Hello there."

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
        frame = await serializer.deserialize(request(None, parts=[{"text": "12345"}]))

        assert isinstance(frame, InputTransportMessageFrame)
        assert frame.message["text"] == "12345"

    @pytest.mark.asyncio
    async def test_finish_is_not_sent(self):
        serializer, _ = await make(DELEGATE_INIT)
        assert await send(serializer, finish_message("COMPLETE", "done")) == []

    @pytest.mark.asyncio
    async def test_a_new_init_session_changes_the_mode(self):
        serializer, _ = await make(DELEGATE_INIT)
        await serializer.deserialize(request("INIT_SESSION", {"initSession": {}}))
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

        await serializer.deserialize(
            request("INTERRUPTION", {"interruption": {"type": "DTMF_INPUT", "reason": "keypress"}})
        )
        await serializer.deserialize(
            request("ERROR", {"error": {"errorCode": 408, "errorCategory": "TIMEOUT"}})
        )
        await asyncio.sleep(0.05)

        assert sorted(seen) == [("error", 408), ("interruption", "DTMF_INPUT")]

    @pytest.mark.asyncio
    async def test_a_json_value_that_is_not_an_object_gets_a_parse_error(self):
        serializer, _ = await make(CHAT_INIT)
        reply = json.loads(serializer.take_raw_reply(await serializer.deserialize("[1, 2]")))
        assert reply["error"]["code"] == -32700

    @pytest.mark.asyncio
    async def test_a_json_rpc_error_from_connect_is_not_answered(self):
        serializer, _ = await make(CHAT_INIT)
        error = json.dumps({"jsonrpc": "2.0", "id": "1", "error": {"code": -1, "message": "x"}})
        assert await serializer.deserialize(error) is None

    @pytest.mark.asyncio
    async def test_a_message_without_content_is_ignored(self):
        serializer, _ = await make(CHAT_INIT)
        assert await serializer.deserialize(request(None, parts=[{"mediaType": "x"}])) is None

    @pytest.mark.asyncio
    async def test_empty_caller_audio_produces_no_frame(self):
        serializer, _ = await make(VOICE_INIT)
        empty = request(None, parts=[{"raw": "", "mediaType": "audio/lpcm"}])
        assert await serializer.deserialize(empty) is None

    @pytest.mark.asyncio
    async def test_take_raw_reply_ignores_other_frames(self):
        assert ConnectA2ASerializer.take_raw_reply(None) is None
        assert ConnectA2ASerializer.take_raw_reply(InterruptionFrame()) is None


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
