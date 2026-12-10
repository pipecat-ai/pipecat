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
    InputAudioRawFrame,
    InputTransportMessageFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMTextFrame,
    OutputAudioRawFrame,
    OutputTransportMessageFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.serializers.amazon_connect import (
    EXTENSION_URI,
    TEXT_INPUT_MESSAGE_TYPE,
    ConnectA2ASerializer,
    ConnectA2ATurnProcessor,
    error_message,
    finish_message,
)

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


class Wire:
    """Collects the frames the serializer writes on the socket."""

    def __init__(self):
        self.sent = []

    async def send(self, text):
        self.sent.append(json.loads(text))

    @property
    def results(self):
        return [m["result"] for m in self.sent]


async def make(init, sample_rate=16000, **params):
    serializer = ConnectA2ASerializer(ConnectA2ASerializer.InputParams(**params))
    serializer._sample_rate = sample_rate
    wire = Wire()
    serializer.attach_sender(wire.send)
    reply = await serializer.deserialize(request("INIT_SESSION", init))
    return serializer, wire, reply


async def ready(serializer):
    await serializer.deserialize(request("CHANNEL_STATE", {"channelState": {"state": "READY"}}))


async def send(serializer, wire, frame):
    """Serialize a frame and return everything written on the wire, in order."""
    last = await serializer.serialize(frame)
    if last:
        await wire.send(last)
    sent, wire.sent = wire.sent, []
    return [m["result"] for m in sent]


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
        serializer, _, reply = await make(VOICE_INIT)
        message = json.loads(serializer.take_raw_reply(reply))
        assert message["id"] == "1"
        body = message["result"]["message"]
        assert body["metadata"][EVENT] == "INIT_SESSION_RESPONSE"
        assert body["extensions"] == [EXTENSION_URI]
        assert body["parts"][0]["data"]["initSessionResponse"] == {"statusCode": "200"}

    @pytest.mark.asyncio
    async def test_init_records_session_details(self):
        serializer, _, _ = await make(VOICE_INIT)
        assert serializer.context_id == "ctx-1"
        assert serializer.contact_arn == "arn:contact"
        assert serializer.supported_finish_types == ["COMPLETE", "ESCALATE"]
        assert serializer.is_audio_session

    @pytest.mark.asyncio
    async def test_audio_rates_are_taken_from_the_proposal(self):
        serializer, _, _ = await make(VOICE_INIT)
        assert serializer.audio_in_sample_rate == 8000
        assert serializer.audio_out_sample_rate == 16000

    @pytest.mark.asyncio
    async def test_preferred_output_rate_counter_proposes_the_full_config(self):
        serializer, _, reply = await make(VOICE_INIT, preferred_output_rate=24000)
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
        serializer, _, _ = await make(CHAT_INIT)
        assert not serializer.is_audio_session
        assert serializer.history[0]["parts"][0]["text"] == "hi"

    @pytest.mark.asyncio
    async def test_reinit_resets_readiness(self):
        serializer, _, _ = await make(VOICE_INIT)
        await ready(serializer)
        assert serializer.is_ready
        await serializer.deserialize(request("INIT_SESSION", VOICE_INIT))
        assert not serializer.is_ready

    @pytest.mark.asyncio
    async def test_ready_event_handler_fires(self):
        serializer, _, _ = await make(VOICE_INIT)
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
        serializer, _, _ = await make(VOICE_INIT, sample_rate=16000)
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
        serializer, _, _ = await make(CHAT_INIT)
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
        serializer, _, _ = await make(CHAT_INIT)
        frame = await serializer.deserialize(
            request(None, parts=[{"text": "<EMPTY_USER_INPUT>", "mediaType": "text/plain"}])
        )
        assert frame.message["silence"] is True

    @pytest.mark.asyncio
    async def test_dtmf_is_delivered_to_the_event_handler(self):
        serializer, _, _ = await make(VOICE_INIT)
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
        serializer, _, _ = await make(CHAT_INIT)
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
        serializer, _, _ = await make(CHAT_INIT)
        reply = json.loads(serializer.take_raw_reply(await serializer.deserialize("not json")))
        assert reply["error"]["code"] == -32700
        assert reply["error"]["data"][0]["domain"] == "a2a-protocol.org"

    @pytest.mark.asyncio
    async def test_unknown_method_gets_a_json_rpc_error(self):
        serializer, _, _ = await make(CHAT_INIT)
        frame = await serializer.deserialize(
            json.dumps({"jsonrpc": "2.0", "id": "9", "method": "GetTask"})
        )
        reply = json.loads(serializer.take_raw_reply(frame))
        assert reply["id"] == "9"
        assert reply["error"]["code"] == -32601


class TestVoiceOutput:
    @pytest.mark.asyncio
    async def test_audio_is_held_until_the_channel_is_ready(self):
        serializer, wire, _ = await make(VOICE_INIT)
        assert await send(serializer, wire, OutputAudioRawFrame(b"\x00\x00" * 320, 16000, 1)) == []

    @pytest.mark.asyncio
    async def test_response_is_one_artifact_then_trace_then_status(self):
        serializer, wire, _ = await make(VOICE_INIT)
        await ready(serializer)
        out = await send(serializer, wire, OutputAudioRawFrame(b"\x01\x00" * 320, 16000, 1))
        out += await send(serializer, wire, OutputAudioRawFrame(b"\x01\x00" * 320, 16000, 1))
        out += await send(
            serializer,
            wire,
            OutputTransportMessageFrame(
                message={"connect_a2a_turn_end": {"user": "hello", "agent": "hi there"}}
            ),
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

    @pytest.mark.asyncio
    async def test_output_audio_is_resampled_to_the_wire_rate(self):
        serializer, wire, _ = await make(VOICE_INIT, preferred_output_rate=8000)
        await ready(serializer)
        out = await send(serializer, wire, OutputAudioRawFrame(b"\x01\x00" * 640, 16000, 1))
        raw = base64.b64decode(out[0]["artifactUpdate"]["artifact"]["parts"][0]["raw"])
        assert len(raw) == pytest.approx(640, abs=64)

    @pytest.mark.asyncio
    async def test_large_audio_is_split_into_independent_chunks(self):
        serializer, wire, _ = await make(VOICE_INIT, max_audio_chunk_bytes=1000)
        await ready(serializer)
        out = await send(serializer, wire, OutputAudioRawFrame(b"\x01\x00" * 1500, 16000, 1))
        sizes = [
            len(base64.b64decode(r["artifactUpdate"]["artifact"]["parts"][0]["raw"])) for r in out
        ]
        assert max(sizes) <= 1000 and len(sizes) >= 3

    @pytest.mark.asyncio
    async def test_trace_carries_required_fields(self):
        serializer, wire, _ = await make(VOICE_INIT, agent_name="bot", model="m")
        serializer.set_trace_context("00-550e8400e29b41d4a716446655440000-6ba7b8109dad11d1-01")
        await ready(serializer)
        out = await send(serializer, wire, OutputAudioRawFrame(b"\x01\x00" * 320, 16000, 1))
        out += await send(
            serializer,
            wire,
            OutputTransportMessageFrame(
                message={"connect_a2a_turn_end": {"user": "q", "agent": "a"}}
            ),
        )
        trace = next(r for r in out if "artifactUpdate" in r and event_of(r) == "TRACING_SPAN")
        assert trace["artifactUpdate"]["taskId"] == out[0]["artifactUpdate"]["taskId"]
        span = trace["artifactUpdate"]["artifact"]["parts"][0]["data"]["tracingSpan"]["otlp"][
            "resourceSpans"
        ][0]["scopeSpans"][0]["spans"][0]
        assert span["traceId"] == "550e8400e29b41d4a716446655440000"
        assert span["parentSpanId"] == "6ba7b8109dad11d1"
        assert span["name"] == "invoke_agent bot"
        assert int(span["endTimeUnixNano"]) >= int(span["startTimeUnixNano"]) > 0
        contents = [
            a["value"]["stringValue"]
            for e in span["events"]
            for a in e["attributes"]
            if a["key"] == "aws.connect.span.message.content"
        ]
        assert contents == ["q", "a"]

    @pytest.mark.asyncio
    async def test_interruption_flushes_playback_and_closes_the_task_without_last_chunk(self):
        serializer, wire, _ = await make(VOICE_INIT)
        await ready(serializer)
        await send(serializer, wire, OutputAudioRawFrame(b"\x01\x00" * 320, 16000, 1))
        out = await send(serializer, wire, InterruptionFrame())
        assert [event_of(r) for r in out] == [
            "INTERRUPTION",
            "TRACING_SPAN",
            "TASK_STATE_COMPLETED",
        ]
        assert not any(r.get("artifactUpdate", {}).get("lastChunk") is False for r in out[:1])

    @pytest.mark.asyncio
    async def test_interruption_flushes_audio_still_playing_after_the_task_closed(self):
        serializer, wire, _ = await make(VOICE_INIT)
        await ready(serializer)
        await send(serializer, wire, OutputAudioRawFrame(b"\x01\x00" * 320, 16000, 1))
        await send(
            serializer,
            wire,
            OutputTransportMessageFrame(message={"connect_a2a_turn_end": {}}),
        )
        out = await send(serializer, wire, InterruptionFrame())
        assert [event_of(r) for r in out] == ["INTERRUPTION"]

    @pytest.mark.asyncio
    async def test_idle_interruption_sends_nothing(self):
        serializer, wire, _ = await make(VOICE_INIT)
        await ready(serializer)
        assert await send(serializer, wire, InterruptionFrame()) == []


class TestChatOutput:
    @pytest.mark.asyncio
    async def test_text_response_marks_only_the_final_chunk_last(self):
        serializer, wire, _ = await make(CHAT_INIT)
        await ready(serializer)
        out = []
        for piece in ["Your bill ", "went up ", "by $4."]:
            out += await send(
                serializer,
                wire,
                OutputTransportMessageFrame(message={"connect_a2a_text_chunk": piece}),
            )
        out += await send(
            serializer,
            wire,
            OutputTransportMessageFrame(
                message={
                    "connect_a2a_text_end": {"user": "why", "agent": "Your bill went up by $4."}
                }
            ),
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

    @pytest.mark.asyncio
    async def test_text_is_held_until_the_channel_is_ready(self):
        serializer, wire, _ = await make(CHAT_INIT)
        out = await send(
            serializer, wire, OutputTransportMessageFrame(message={"connect_a2a_text_chunk": "hi"})
        )
        assert out == []

    @pytest.mark.asyncio
    async def test_audio_frames_are_ignored_in_a_chat_session(self):
        serializer, wire, _ = await make(CHAT_INIT)
        await ready(serializer)
        assert await send(serializer, wire, OutputAudioRawFrame(b"\x00\x00" * 320, 16000, 1)) == []


class TestFinishAndFailure:
    @pytest.mark.asyncio
    async def test_finish_carries_type_and_reason_then_silences_the_session(self):
        serializer, wire, _ = await make(VOICE_INIT)
        await ready(serializer)
        out = await send(serializer, wire, finish_message("ESCALATE", "wants a person"))
        message = out[-1]["statusUpdate"]["status"]["message"]
        assert out[-1]["statusUpdate"]["status"]["state"] == "TASK_STATE_COMPLETED"
        assert message["metadata"][EVENT] == "FINISH"
        assert message["parts"][0]["data"]["finish"] == {
            "type": "ESCALATE",
            "reason": "wants a person",
        }
        assert await send(serializer, wire, OutputAudioRawFrame(b"\x01\x00" * 320, 16000, 1)) == []

    @pytest.mark.asyncio
    async def test_finish_type_must_be_supported(self):
        serializer, wire, _ = await make(CHAT_INIT)  # supports COMPLETE only
        await ready(serializer)
        assert await send(serializer, wire, finish_message("ESCALATE", "x")) == []

    @pytest.mark.asyncio
    async def test_finish_closes_an_open_response_first(self):
        serializer, wire, _ = await make(VOICE_INIT)
        await ready(serializer)
        await send(serializer, wire, OutputAudioRawFrame(b"\x01\x00" * 320, 16000, 1))
        out = await send(serializer, wire, finish_message("COMPLETE", "done"))
        assert [event_of(r) for r in out] == [
            "AUDIO_RESPONSE_CHUNK",
            "TRACING_SPAN",
            "TASK_STATE_COMPLETED",
            "TASK_STATE_COMPLETED",
        ]

    @pytest.mark.asyncio
    async def test_failure_sends_a_structured_error_and_ends_the_session(self):
        serializer, wire, _ = await make(VOICE_INIT)
        await ready(serializer)
        out = await send(
            serializer, wire, error_message(424, "lookup timed out", "DEPENDENCY_FAILURE")
        )
        status = out[0]["statusUpdate"]["status"]
        assert status["state"] == "TASK_STATE_FAILED"
        assert status["message"]["parts"][0]["data"]["error"] == {
            "errorCode": 424,
            "errorReason": "lookup timed out",
            "errorCategory": "DEPENDENCY_FAILURE",
        }
        assert await send(serializer, wire, OutputAudioRawFrame(b"\x01\x00" * 320, 16000, 1)) == []


class TestTurnProcessor:
    async def run(self, frames):
        processor = ConnectA2ATurnProcessor()
        pushed = []

        async def capture(frame, direction=FrameDirection.DOWNSTREAM):
            pushed.append(frame)

        processor.push_frame = capture
        for frame in frames:
            await processor.process_frame(frame, FrameDirection.DOWNSTREAM)
        return pushed

    @pytest.mark.asyncio
    async def test_voice_response_closes_when_the_speech_stops(self):
        pushed = await self.run(
            [TTSTextFrame("Hello", "t"), TTSTextFrame("there", "t"), TTSStoppedFrame()]
        )
        message = pushed[-1].message
        assert message["connect_a2a_turn_end"]["agent"] == "Hello there"

    @pytest.mark.asyncio
    async def test_chat_response_streams_text_and_closes_at_the_end_of_the_response(self):
        pushed = await self.run(
            [
                InputTransportMessageFrame(
                    message={"type": TEXT_INPUT_MESSAGE_TYPE, "text": "hi", "silence": False}
                ),
                LLMTextFrame("Hel"),
                LLMTextFrame("lo"),
                LLMFullResponseEndFrame(),
            ]
        )
        chunks = [
            f.message["connect_a2a_text_chunk"]
            for f in pushed
            if isinstance(f, OutputTransportMessageFrame) and "connect_a2a_text_chunk" in f.message
        ]
        assert chunks == ["Hel", "lo"]
        assert pushed[-1].message["connect_a2a_text_end"] == {
            "user": "hi",
            "agent": "Hello",
            "tools": [],
        }

    @pytest.mark.asyncio
    async def test_voice_response_does_not_close_on_the_end_of_the_llm_response(self):
        pushed = await self.run([TTSTextFrame("Hi", "t"), LLMFullResponseEndFrame()])
        assert not any(
            isinstance(f, OutputTransportMessageFrame) and "connect_a2a_text_end" in f.message
            for f in pushed
        )


def tool_call(name="lookup", tool_id="call-1", arguments=None, result="ok", error=None):
    return {
        "id": tool_id,
        "name": name,
        "arguments": arguments or {"order": 7},
        "result": result,
        "error": error,
        "start_ns": 1_000,
        "end_ns": 5_000,
    }


def spans_of(out):
    trace = next(r for r in out if "artifactUpdate" in r and event_of(r) == "TRACING_SPAN")
    data = trace["artifactUpdate"]["artifact"]["parts"][0]["data"]["tracingSpan"]
    return data["otlp"]["resourceSpans"][0]["scopeSpans"][0]["spans"]


def attrs(item):
    return {a["key"]: a["value"]["stringValue"] for a in item["attributes"]}


class TestToolSpans:
    async def respond(self, tools, init=VOICE_INIT):
        serializer, wire, _ = await make(init)
        await ready(serializer)
        out = await send(serializer, wire, OutputAudioRawFrame(b"\x01\x00" * 320, 16000, 1))
        out += await send(
            serializer,
            wire,
            OutputTransportMessageFrame(
                message={"connect_a2a_turn_end": {"user": "q", "agent": "a", "tools": tools}}
            ),
        )
        return out

    @pytest.mark.asyncio
    async def test_each_tool_call_is_a_child_span_with_input_and_result(self):
        spans = spans_of(await self.respond([tool_call()]))

        root, tool = spans
        assert tool["name"] == "execute_tool lookup"
        assert tool["parentSpanId"] == root["spanId"]
        assert tool["traceId"] == root["traceId"]
        assert (tool["startTimeUnixNano"], tool["endTimeUnixNano"]) == ("1000", "5000")
        assert attrs(tool)["aws.connect.span.message.tool_id"] == "call-1"
        assert attrs(tool)["gen_ai.tool.name"] == "lookup"
        assert tool["status"] == {"code": 1}
        roles = {attrs(e)["aws.connect.span.message.role"]: e for e in tool["events"]}
        assert json.loads(attrs(roles["input"])["aws.connect.span.message.content"]) == {"order": 7}
        assert attrs(roles["output"])["aws.connect.span.message.content"] == "ok"

    @pytest.mark.asyncio
    async def test_a_failed_tool_call_marks_its_span_as_an_error(self):
        spans = spans_of(await self.respond([tool_call(error="timed out")]))

        assert spans[1]["status"] == {"code": 2, "message": "timed out"}
        assert attrs(spans[1])["aws.connect.error.type"] == "TOOL_ERROR"

    @pytest.mark.asyncio
    async def test_a_response_without_tool_calls_has_only_the_root_span(self):
        assert len(spans_of(await self.respond([]))) == 1

    @pytest.mark.asyncio
    async def test_chat_responses_carry_tool_spans_too(self):
        serializer, wire, _ = await make(CHAT_INIT)
        await ready(serializer)
        out = await send(
            serializer, wire, OutputTransportMessageFrame(message={"connect_a2a_text_chunk": "hi"})
        )
        out += await send(
            serializer,
            wire,
            OutputTransportMessageFrame(
                message={
                    "connect_a2a_text_end": {"user": "q", "agent": "hi", "tools": [tool_call()]}
                }
            ),
        )
        assert len(spans_of(out)) == 2

    @pytest.mark.asyncio
    async def test_finish_is_traced_before_its_status(self):
        serializer, wire, _ = await make(VOICE_INIT)
        await ready(serializer)
        frame = finish_message("COMPLETE", "done")
        frame.message["connect_a2a_finish"]["trace"] = {
            "user": "bye",
            "agent": "",
            "tools": [tool_call(name="end_call")],
        }
        out = await send(serializer, wire, frame)

        assert [event_of(r) for r in out] == ["TRACING_SPAN", "TASK_STATE_COMPLETED"]
        assert out[0]["artifactUpdate"]["taskId"] == out[1]["statusUpdate"]["taskId"]
        assert spans_of(out)[1]["name"] == "execute_tool end_call"

    @pytest.mark.asyncio
    async def test_processor_records_tool_calls_for_the_response(self):
        from pipecat.frames.frames import (
            FunctionCallInProgressFrame,
            FunctionCallResultFrame,
        )

        processor = ConnectA2ATurnProcessor()
        pushed = []

        async def capture(frame, direction=FrameDirection.DOWNSTREAM):
            pushed.append(frame)

        processor.push_frame = capture
        for frame in [
            FunctionCallInProgressFrame("lookup", "c1", {"order": 7}),
            FunctionCallResultFrame("lookup", "c1", {"order": 7}, "shipped"),
            TTSTextFrame("It shipped.", "t"),
            TTSStoppedFrame(),
        ]:
            await processor.process_frame(frame, FrameDirection.DOWNSTREAM)

        (tool,) = pushed[-1].message["connect_a2a_turn_end"]["tools"]
        assert (tool["name"], tool["arguments"], tool["result"]) == (
            "lookup",
            {"order": 7},
            "shipped",
        )
        assert tool["end_ns"] >= tool["start_ns"] > 0

    @pytest.mark.asyncio
    async def test_processor_attaches_the_trace_to_a_finish(self):
        from pipecat.frames.frames import FunctionCallInProgressFrame, FunctionCallResultFrame

        processor = ConnectA2ATurnProcessor()
        pushed = []

        async def capture(frame, direction=FrameDirection.DOWNSTREAM):
            pushed.append(frame)

        processor.push_frame = capture
        for frame in [
            FunctionCallInProgressFrame("end_call", "c9", {}),
            FunctionCallResultFrame("end_call", "c9", {}, {"status": "handing back"}),
            finish_message("COMPLETE", "done"),
        ]:
            await processor.process_frame(frame, FrameDirection.DOWNSTREAM)

        trace = pushed[-1].message["connect_a2a_finish"]["trace"]
        assert [t["name"] for t in trace["tools"]] == ["end_call"]


def call(name, tool_id):
    from pipecat.services.llm_service import FunctionCallFromLLM

    return FunctionCallFromLLM(context=None, tool_call_id=tool_id, function_name=name, arguments={})


class TestToolCallFollowUp:
    async def run(self, frames):
        processor = ConnectA2ATurnProcessor()
        pushed = []

        async def capture(frame, direction=FrameDirection.DOWNSTREAM):
            pushed.append(frame)

        processor.push_frame = capture
        for frame in frames:
            await processor.process_frame(frame, FrameDirection.DOWNSTREAM)
        return pushed

    def closes(self, pushed):
        return [
            f.message
            for f in pushed
            if isinstance(f, OutputTransportMessageFrame) and "connect_a2a_text_end" in f.message
        ]

    @pytest.mark.asyncio
    async def test_chat_response_stays_open_for_the_answer_after_a_tool_call(self):
        from pipecat.frames.frames import (
            FunctionCallInProgressFrame,
            FunctionCallResultFrame,
            FunctionCallsStartedFrame,
            LLMFullResponseStartFrame,
        )

        pushed = await self.run(
            [
                LLMFullResponseStartFrame(),
                LLMTextFrame("Checking."),
                FunctionCallsStartedFrame([call("weather", "c1")]),
                FunctionCallInProgressFrame("weather", "c1", {"city": "Seattle"}),
                LLMFullResponseEndFrame(),
                FunctionCallResultFrame(
                    "weather", "c1", {"city": "Seattle"}, "sunny", run_llm=True
                ),
                LLMFullResponseStartFrame(),
                LLMTextFrame("It is sunny."),
                LLMFullResponseEndFrame(),
            ]
        )

        (close,) = self.closes(pushed)
        assert close["connect_a2a_text_end"]["agent"] == "Checking. It is sunny."
        assert [t["name"] for t in close["connect_a2a_text_end"]["tools"]] == ["weather"]

    @pytest.mark.asyncio
    async def test_chat_response_closes_when_the_tool_result_needs_no_answer(self):
        from pipecat.frames.frames import (
            FunctionCallInProgressFrame,
            FunctionCallResultFrame,
            FunctionCallsStartedFrame,
        )

        pushed = await self.run(
            [
                LLMTextFrame("Bye."),
                FunctionCallsStartedFrame([call("end_call", "c1")]),
                FunctionCallInProgressFrame("end_call", "c1", {}),
                LLMFullResponseEndFrame(),
                FunctionCallResultFrame("end_call", "c1", {}, "ok", run_llm=False),
            ]
        )

        (close,) = self.closes(pushed)
        assert close["connect_a2a_text_end"]["agent"] == "Bye. "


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
        serializer, _, _ = await make(init)

        assert serializer.instance_arn == "arn:instance"
        assert serializer.contact_context == {"channel": "VOICE"}
        assert serializer.history[0]["messageId"] == "h"


class TestInboundEdgeCases:
    @pytest.mark.asyncio
    async def test_interruption_and_error_events_reach_their_handlers(self):
        serializer, _, _ = await make(VOICE_INIT)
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
        serializer, _, _ = await make(CHAT_INIT)
        reply = json.loads(serializer.take_raw_reply(await serializer.deserialize("[1, 2]")))
        assert reply["error"]["code"] == -32700

    @pytest.mark.asyncio
    async def test_a_json_rpc_error_from_connect_is_not_answered(self):
        serializer, _, _ = await make(CHAT_INIT)
        error = json.dumps({"jsonrpc": "2.0", "id": "1", "error": {"code": -1, "message": "x"}})
        assert await serializer.deserialize(error) is None

    @pytest.mark.asyncio
    async def test_a_message_without_content_is_ignored(self):
        serializer, _, _ = await make(CHAT_INIT)
        assert await serializer.deserialize(request(None, parts=[{"mediaType": "x"}])) is None

    @pytest.mark.asyncio
    async def test_empty_caller_audio_produces_no_frame(self):
        serializer, _, _ = await make(VOICE_INIT)
        empty = request(None, parts=[{"raw": "", "mediaType": "audio/lpcm"}])
        assert await serializer.deserialize(empty) is None

    @pytest.mark.asyncio
    async def test_take_raw_reply_ignores_other_frames(self):
        assert ConnectA2ASerializer.take_raw_reply(None) is None
        assert ConnectA2ASerializer.take_raw_reply(InterruptionFrame()) is None


class TestOutboundEdgeCases:
    @pytest.mark.asyncio
    async def test_unrelated_transport_messages_produce_nothing(self):
        serializer, wire, _ = await make(VOICE_INIT)
        await ready(serializer)
        assert await send(serializer, wire, OutputTransportMessageFrame(message={"x": 1})) == []
        assert await send(serializer, wire, OutputTransportMessageFrame(message="text")) == []

    @pytest.mark.asyncio
    async def test_a_turn_end_with_no_open_response_sends_nothing(self):
        serializer, wire, _ = await make(VOICE_INIT)
        await ready(serializer)
        end = OutputTransportMessageFrame(message={"connect_a2a_turn_end": {}})
        assert await send(serializer, wire, end) == []

    @pytest.mark.asyncio
    async def test_protocol_replies_pass_through_even_after_a_finish(self):
        serializer, wire, _ = await make(VOICE_INIT)
        await ready(serializer)
        await send(serializer, wire, finish_message("COMPLETE", "done"))
        reply = OutputTransportMessageFrame(message={"connect_a2a_raw": "{}"})
        assert await serializer.serialize(reply) == "{}"

    @pytest.mark.asyncio
    async def test_frames_are_dropped_without_a_sender(self):
        serializer = ConnectA2ASerializer()
        serializer._sample_rate = 16000
        await serializer.deserialize(request("INIT_SESSION", VOICE_INIT))
        await ready(serializer)
        big = OutputAudioRawFrame(b"\x01\x00" * 20000, 16000, 1)  # several chunks, one sender-less
        assert await serializer.serialize(big)  # the last chunk is still returned

    @pytest.mark.asyncio
    async def test_silent_audio_after_a_resample_to_nothing_is_dropped(self):
        serializer, wire, _ = await make(VOICE_INIT)
        await ready(serializer)
        assert await send(serializer, wire, OutputAudioRawFrame(b"", 16000, 1)) == []

    @pytest.mark.asyncio
    async def test_other_frames_are_ignored(self):
        serializer, wire, _ = await make(VOICE_INIT)
        assert await send(serializer, wire, InputAudioRawFrame(b"\x00\x00", 16000, 1)) == []


class TestProcessorEdgeCases:
    async def run(self, frames):
        processor = ConnectA2ATurnProcessor()
        pushed = []

        async def capture(frame, direction=FrameDirection.DOWNSTREAM):
            pushed.append(frame)

        processor.push_frame = capture
        for frame in frames:
            await processor.process_frame(frame, FrameDirection.DOWNSTREAM)
        return pushed

    @pytest.mark.asyncio
    async def test_caller_transcripts_go_into_the_trace(self):
        from pipecat.frames.frames import TranscriptionFrame

        pushed = await self.run(
            [
                TranscriptionFrame("what is my balance", "user", "2026-01-01T00:00:00Z"),
                TTSTextFrame("It is ten dollars.", "t"),
                TTSStoppedFrame(),
            ]
        )
        assert pushed[-1].message["connect_a2a_turn_end"]["user"] == "what is my balance"

    @pytest.mark.asyncio
    async def test_a_cancelled_tool_call_is_not_traced(self):
        from pipecat.frames.frames import (
            FunctionCallCancelFrame,
            FunctionCallInProgressFrame,
        )

        pushed = await self.run(
            [
                FunctionCallInProgressFrame("slow", "c1", {}),
                FunctionCallCancelFrame("slow", "c1"),
                TTSTextFrame("Never mind.", "t"),
                TTSStoppedFrame(),
            ]
        )
        assert pushed[-1].message["connect_a2a_turn_end"]["tools"] == []

    @pytest.mark.asyncio
    async def test_an_intermediate_async_result_is_not_a_finished_call(self):
        from pipecat.frames.frames import (
            FunctionCallInProgressFrame,
            FunctionCallResultFrame,
            FunctionCallResultProperties,
        )

        pushed = await self.run(
            [
                FunctionCallInProgressFrame("slow", "c1", {}),
                FunctionCallResultFrame(
                    "slow",
                    "c1",
                    {},
                    "working",
                    properties=FunctionCallResultProperties(is_final=False),
                ),
                TTSTextFrame("One moment.", "t"),
                TTSStoppedFrame(),
            ]
        )
        assert pushed[-1].message["connect_a2a_turn_end"]["tools"] == []


class TestUserTextFromContext:
    async def close(self, processor, frames):
        pushed = []

        async def capture(frame, direction=FrameDirection.DOWNSTREAM):
            pushed.append(frame)

        processor.push_frame = capture
        for frame in frames:
            await processor.process_frame(frame, FrameDirection.DOWNSTREAM)
        return pushed[-1].message["connect_a2a_turn_end"]

    @pytest.mark.asyncio
    async def test_the_trace_records_the_latest_user_message_from_the_context(self):
        from pipecat.processors.aggregators.llm_context import LLMContext

        context = LLMContext([{"role": "user", "content": "what is my balance"}])
        processor = ConnectA2ATurnProcessor(context)
        end = await self.close(processor, [TTSTextFrame("Ten dollars.", "t"), TTSStoppedFrame()])
        assert end["user"] == "what is my balance"

    @pytest.mark.asyncio
    async def test_a_message_is_reported_once(self):
        from pipecat.processors.aggregators.llm_context import LLMContext

        context = LLMContext([{"role": "user", "content": "hello"}])
        processor = ConnectA2ATurnProcessor(context)
        await self.close(processor, [TTSTextFrame("Hi.", "t"), TTSStoppedFrame()])
        end = await self.close(processor, [TTSTextFrame("Anything else?", "t"), TTSStoppedFrame()])
        assert end["user"] == ""

    @pytest.mark.asyncio
    async def test_a_new_user_message_is_reported_on_the_next_turn(self):
        from pipecat.processors.aggregators.llm_context import LLMContext

        context = LLMContext([{"role": "user", "content": "first"}])
        processor = ConnectA2ATurnProcessor(context)
        await self.close(processor, [TTSTextFrame("One.", "t"), TTSStoppedFrame()])
        context.add_message({"role": "assistant", "content": "One."})
        context.add_message({"role": "user", "content": "second"})
        end = await self.close(processor, [TTSTextFrame("Two.", "t"), TTSStoppedFrame()])
        assert end["user"] == "second"

    @pytest.mark.asyncio
    async def test_message_parts_are_joined_and_no_context_gives_no_text(self):
        from pipecat.processors.aggregators.llm_context import LLMContext

        context = LLMContext([{"role": "user", "content": [{"type": "text", "text": "two parts"}]}])
        end = await self.close(
            ConnectA2ATurnProcessor(context), [TTSTextFrame("Ok.", "t"), TTSStoppedFrame()]
        )
        assert end["user"] == "two parts"
        end = await self.close(
            ConnectA2ATurnProcessor(), [TTSTextFrame("Ok.", "t"), TTSStoppedFrame()]
        )
        assert end["user"] == ""
