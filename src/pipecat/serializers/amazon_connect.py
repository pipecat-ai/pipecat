#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Amazon Connect agent-to-agent (A2A) serializer for Pipecat.

This module lets a Pipecat pipeline act as an external AI agent that Amazon Connect
hands a contact to, using Connect's A2A protocol over a secure WebSocket. It supports
voice contacts with audio streaming and chat contacts.

Amazon Connect opens the WebSocket to the agent's server and exchanges A2A JSON-RPC
frames over it. On voice, caller audio arrives as base64 linear PCM and the agent streams
its spoken response back as audio artifacts. On chat, Connect opens a new connection for
each customer message, re-sends the conversation history in ``INIT_SESSION``, and the agent
replies with text artifacts. Every response is a task: an artifact, a tracing span, then a
terminal status update.

Usage:
    - Run a WebSocket server (for example FastAPI). Reject the upgrade unless the bearer token
      Connect sends matches your API key, and echo the ``A2A-Extensions`` header on accept.
    - Create a ``ConnectA2ASerializer``, give it the socket's send function with
      :meth:`ConnectA2ASerializer.attach_sender`, and feed it the first frame
      (``INIT_SESSION``). ``is_audio_session`` then tells you whether to build a voice or a
      chat pipeline.
    - Pass the serializer to a WebSocket transport and place a
      :class:`ConnectA2ATurnProcessor` after the TTS service (voice) or the LLM (chat).
    - On voice, set ``audio_out_auto_silence=False`` on the transport: its silence filler would
      otherwise open response tasks that never close. Connect also requires cumulative audio
      to be delivered at or ahead of realtime, so send audio faster than the transport's
      realtime pacing (for example at twice realtime).
    - To end the conversation, push :func:`finish_message` (``COMPLETE`` or ``ESCALATE``); to
      fail it, push :func:`error_message`. Close the socket with code 1012 when restarting the
      server so Connect reconnects a voice session once, and never close it mid-session to end a
      conversation.

Protocol Reference:
- https://docs.aws.amazon.com/connect/latest/devguide/a2a-developer-guide.html
- https://docs.aws.amazon.com/connect/latest/adminguide/a2a-external-server.html

Audio Format:
- Linear PCM, 16-bit, mono, at 8, 16 or 24 kHz. The rates are negotiated in
  ``INIT_SESSION`` and the serializer resamples to and from the pipeline's rates.
"""

import base64
import json
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from loguru import logger

from pipecat.frames.frames import (
    Frame,
    FunctionCallCancelFrame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallsStartedFrame,
    InputAudioRawFrame,
    InputTransportMessageFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    OutputAudioRawFrame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
    TranscriptionFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.serializers.base_serializer import FrameSerializer

EXTENSION_URI = "https://docs.aws.amazon.com/connect/a2a/ext/v1"
"""Value of the ``A2A-Extensions`` header; echo it on the WebSocket upgrade."""

TEXT_INPUT_MESSAGE_TYPE = "connect_a2a_text"
"""``type`` of the ``InputTransportMessageFrame`` message that carries a chat customer message."""

_EVENT_TYPE = f"{EXTENSION_URI}/eventType"
_SUPPORTED_RATES = (8000, 16000, 24000)
_EMPTY_USER_INPUT = "<EMPTY_USER_INPUT>"

# Keys of transport messages that carry serializer commands through the pipeline.
_RAW = "connect_a2a_raw"
_TURN_END = "connect_a2a_turn_end"
_TEXT = "connect_a2a_text_chunk"
_TEXT_END = "connect_a2a_text_end"
_FINISH = "connect_a2a_finish"
_FAIL = "connect_a2a_fail"

# Audio that left the pipeline this recently may still be playing for the caller.
_PLAYBACK_TAIL_SECS = 1.0


def finish_message(finish_type: str = "COMPLETE", reason: str = "") -> OutputTransportMessageFrame:
    """Build a frame that hands the conversation back to the orchestrating Connect AI agent.

    Push the returned frame downstream to the transport output. ``finish_type`` must be one of
    the serializer's ``supported_finish_types``, typically ``COMPLETE`` or ``ESCALATE``. The
    serializer sends nothing else on the session afterwards.

    Args:
        finish_type: ``COMPLETE`` when the request is fulfilled, ``ESCALATE`` when a human is needed.
        reason: Why the agent is finishing. The orchestrator uses it to continue the contact.
    """
    return OutputTransportMessageFrame(message={_FINISH: {"type": finish_type, "reason": reason}})


def error_message(
    code: int = 500, reason: str = "", category: str = "INTERNAL_ERROR"
) -> OutputTransportMessageFrame:
    """Build a frame that fails the current task with a structured error.

    A failed task ends the collaboration, and the contact returns to the error branch of the
    contact flow.

    Args:
        code: HTTP-style code: 408 timeout, 424 dependency failure, 400 bad request, 500 internal.
        reason: Human-readable reason.
        category: ``DEPENDENCY_FAILURE``, ``INTERNAL_ERROR``, ``TIMEOUT`` or ``BAD_REQUEST``.
    """
    return OutputTransportMessageFrame(
        message={_FAIL: {"errorCode": code, "errorReason": reason, "errorCategory": category}}
    )


def _attr(key: str, value: str) -> dict:
    return {"key": key, "value": {"stringValue": value}}


def _json_text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, default=str)


class ConnectA2ASerializer(FrameSerializer):
    """Serializer for Amazon Connect's A2A protocol, for voice (audio streaming) and chat.

    Handles session initialization and audio-format negotiation, holds output until Connect
    reports the channel ready, converts audio in both directions, closes interrupted and
    completed responses, and emits the tracing span that Connect requires for each response,
    with a child span for every tool call the response made.

    Event handlers available:

    - on_init_session(serializer, init): Connect sent ``INIT_SESSION``; ``init`` is its payload
    - on_ready(serializer): the customer channel is live and the agent may start speaking
    - on_interruption(serializer, interruption): Connect reported a barge-in or keypress
    - on_dtmf(serializer, digits): the caller entered ``digits`` on the keypad
    - on_error(serializer, error): Connect sent an informational error

    Example::

        serializer = ConnectA2ASerializer()
        serializer.attach_sender(websocket.send_text)
        reply = await serializer.deserialize(await websocket.receive_text())  # INIT_SESSION
        await websocket.send_text(serializer.take_raw_reply(reply))
        pipeline = build_voice_pipeline() if serializer.is_audio_session else build_chat_pipeline()
    """

    class InputParams(FrameSerializer.InputParams):
        """Configuration parameters for ConnectA2ASerializer.

        Parameters:
            agent_name: Agent name reported in tracing spans.
            model: Model name reported in tracing spans, if any.
            preferred_output_rate: Counter-propose this sample rate (8000, 16000 or 24000 Hz)
                for the audio sent to Connect. ``None`` accepts the rate Connect proposes.
            max_audio_chunk_bytes: Largest audio payload per frame. Audio is not fragmented,
                so each chunk must fit one WebSocket frame.
        """

        agent_name: str = "pipecat-agent"
        model: str | None = None
        preferred_output_rate: int | None = None
        max_audio_chunk_bytes: int = 8000

    def __init__(self, params: InputParams | None = None, **kwargs):
        """Initialize the ConnectA2ASerializer.

        Args:
            params: Configuration parameters.
            **kwargs: Additional arguments passed to BaseObject (e.g., name).
        """
        params = params or ConnectA2ASerializer.InputParams()
        super().__init__(params, **kwargs)
        self._params: ConnectA2ASerializer.InputParams = params

        self._context_id: str | None = None
        self._instance_arn: str | None = None
        self._contact_arn: str | None = None
        self._supported_finish_types: list[str] = []
        self._contact_context: dict[str, Any] | None = None
        self._history: list[dict[str, Any]] = []
        self._audio_session = False
        self._ready = False
        self._finished = False
        self._traceparent: str | None = None
        self._send: Callable[[str], Awaitable[None]] | None = None

        self._task_id: str | None = None
        self._artifact_id: str | None = None
        self._artifact_started = False
        self._turn_started_ns = 0
        self._pending_text: str | None = None
        self._last_audio_time = 0.0
        self._fragments: dict[str, dict[int, str]] = {}

        self._register_event_handler("on_init_session")
        self._register_event_handler("on_ready")
        self._register_event_handler("on_interruption")
        self._register_event_handler("on_dtmf")
        self._register_event_handler("on_error")

    @property
    def context_id(self) -> str | None:
        """The A2A session (context) ID, set by ``INIT_SESSION``."""
        return self._context_id

    @property
    def instance_arn(self) -> str | None:
        """ARN of the Connect instance the session belongs to."""
        return self._instance_arn

    @property
    def contact_arn(self) -> str | None:
        """ARN of the Connect contact the session belongs to."""
        return self._contact_arn

    @property
    def contact_context(self) -> dict[str, Any] | None:
        """Customer address, system address and channel, when Connect shares them."""
        return self._contact_context

    @property
    def history(self) -> list[dict[str, Any]]:
        """Prior conversation turns sent in ``INIT_SESSION``, oldest first, as A2A messages."""
        return self._history

    @property
    def supported_finish_types(self) -> list[str]:
        """The finish types the orchestrator can route on."""
        return self._supported_finish_types

    @property
    def is_audio_session(self) -> bool:
        """Whether Connect negotiated audio streaming (voice) rather than text (chat)."""
        return self._audio_session

    @property
    def is_ready(self) -> bool:
        """Whether Connect reported the customer channel live."""
        return self._ready

    def attach_sender(self, send_text: Callable[[str], Awaitable[None]]) -> None:
        """Set the function used to send a text frame on the WebSocket.

        A single Pipecat frame can produce several A2A frames (for example the end of a
        response is an artifact close, a tracing span and a status update), so the
        serializer writes the extra frames itself.

        Args:
            send_text: Coroutine function that sends one text frame to Connect.
        """
        self._send = send_text

    def set_trace_context(self, traceparent: str | None) -> None:
        """Set the W3C ``traceparent`` header Connect sent on the WebSocket upgrade.

        Args:
            traceparent: The header value, or None to generate trace IDs locally.
        """
        self._traceparent = traceparent

    @staticmethod
    def take_raw_reply(frame: Frame | None) -> str | None:
        """Extract the JSON text of a protocol reply returned by :meth:`deserialize`.

        ``deserialize`` answers ``INIT_SESSION`` with an urgent transport message. When the
        application feeds the first frame itself, it sends this text on the socket directly.

        Args:
            frame: The frame returned by ``deserialize``.

        Returns:
            The reply text, or None if the frame is not a protocol reply.
        """
        if isinstance(frame, OutputTransportMessageUrgentFrame) and isinstance(frame.message, dict):
            return frame.message.get(_RAW)
        return None

    # ------------------------------------------------------------------ outbound

    async def serialize(self, frame: Frame) -> str | bytes | None:
        """Serialize a Pipecat frame to an A2A JSON-RPC frame.

        Args:
            frame: The frame to serialize.

        Returns:
            The JSON frame to send, or None if the frame produces no output.
        """
        if isinstance(frame, (OutputTransportMessageFrame, OutputTransportMessageUrgentFrame)):
            message = frame.message
            if not isinstance(message, dict):
                return None
            if _RAW in message:
                return message[_RAW]
            if self._finished:
                return None
            if _FAIL in message:
                return await self._fail(message[_FAIL])
            if _FINISH in message:
                return await self._finish(message[_FINISH])
            if _TEXT in message:
                return await self._serialize_text(message[_TEXT])
            if _TEXT_END in message and not self._audio_session:
                return await self._end_turn(message[_TEXT_END])
            if _TURN_END in message and self._audio_session:
                return await self._end_turn(message[_TURN_END])
            return None

        if self._finished:
            return None
        if isinstance(frame, OutputAudioRawFrame):
            return await self._serialize_audio(frame)
        if isinstance(frame, InterruptionFrame) and self._audio_session:
            await self._reset_audio_out()
            return await self._interrupt()
        return None

    async def _serialize_audio(self, frame: OutputAudioRawFrame) -> str | None:
        if not self._ready or not self._audio_session:
            return None
        data = await self._resample_audio_out(frame)
        if not data:
            return None
        self._open_turn("audio")
        self._last_audio_time = time.monotonic()
        size = self._params.max_audio_chunk_bytes
        chunks = [data[i : i + size] for i in range(0, len(data), size)]
        for chunk in chunks[:-1]:
            await self._emit(self._audio_chunk(chunk))
        return self._audio_chunk(chunks[-1])

    async def _serialize_text(self, text: str) -> str | None:
        if not self._ready or self._audio_session or not text:
            return None
        self._open_turn("text")
        # Hold the newest chunk back so the final one can carry lastChunk without being empty.
        previous, self._pending_text = self._pending_text, text
        return self._text_chunk(previous, last=False) if previous is not None else None

    def _open_turn(self, kind: str) -> None:
        if self._task_id is None:
            self._task_id = f"task-{uuid.uuid4().hex[:8]}"
            self._artifact_id = f"resp-{uuid.uuid4().hex[:8]}-{kind}"
            self._artifact_started = False
            self._turn_started_ns = time.time_ns()

    def _audio_chunk(self, pcm: bytes) -> str:
        append = self._artifact_started
        self._artifact_started = True
        return self._artifact(
            [{"raw": base64.b64encode(pcm).decode(), "mediaType": "audio/lpcm"}],
            "AUDIO_RESPONSE_CHUNK",
            append=append,
            last=False,
        )

    def _text_chunk(self, text: str, last: bool) -> str:
        append = self._artifact_started
        self._artifact_started = True
        return self._artifact(
            [{"text": text, "mediaType": "text/plain"}],
            "TEXT_RESPONSE_CHUNK",
            append=append,
            last=last,
        )

    async def _end_turn(self, transcripts: dict[str, Any]) -> str | None:
        if self._task_id is None:
            return None
        if self._audio_session:
            await self._emit(
                self._artifact(
                    [{"raw": "", "mediaType": "audio/lpcm"}],
                    "AUDIO_RESPONSE_CHUNK",
                    append=True,
                    last=True,
                )
            )
        elif self._pending_text is not None:
            await self._emit(self._text_chunk(self._pending_text, last=True))
        self._pending_text = None
        # Traces follow the response and precede the terminal status.
        await self._emit(
            self._trace(
                transcripts.get("user", ""),
                transcripts.get("agent", ""),
                self._turn_started_ns,
                transcripts.get("tools", []),
            )
        )
        status = self._status("TASK_STATE_COMPLETED")
        self._task_id = None
        return status

    async def _interrupt(self) -> str | None:
        playing = time.monotonic() - self._last_audio_time < _PLAYBACK_TAIL_SECS
        if self._task_id is None and not playing:
            return None
        # Connect flushes buffered playback on this event, including audio from a response
        # whose task already closed.
        await self._emit(
            self._rpc_result(
                {
                    "message": self._message(
                        {"interruption": {"type": "USER_AUDIO_INPUT", "reason": "user_speech"}},
                        "INTERRUPTION",
                    )
                }
            )
        )
        self._last_audio_time = 0.0
        if self._task_id is None:
            return None
        # The interrupted artifact is left without a final chunk, as the protocol requires.
        await self._emit(self._trace("", "", self._turn_started_ns))
        status = self._status("TASK_STATE_COMPLETED")
        self._task_id = None
        self._pending_text = None
        return status

    async def _finish(self, spec: dict[str, Any]) -> str | None:
        finish_type = spec["type"]
        if self._supported_finish_types and finish_type not in self._supported_finish_types:
            logger.warning(
                f"{self}: FINISH {finish_type} is not in supported types "
                f"{self._supported_finish_types}"
            )
            return None
        transcripts = spec.get("trace") or {}
        if self._task_id is not None:
            closing_status = await self._end_turn(transcripts)
            if closing_status:
                await self._emit(closing_status)
        else:
            # The finishing turn is traced like any other.
            self._open_turn("finish")
            await self._emit(
                self._trace(
                    transcripts.get("user", ""),
                    transcripts.get("agent", ""),
                    self._turn_started_ns,
                    transcripts.get("tools", []),
                )
            )
        self._open_turn("finish")
        status = self._status(
            "TASK_STATE_COMPLETED", finish={"type": finish_type, "reason": spec["reason"]}
        )
        self._task_id = None
        self._finished = True  # No further messages after FINISH.
        return status

    async def _fail(self, error: dict[str, Any]) -> str:
        self._open_turn("error")
        status = self._status("TASK_STATE_FAILED", error=error)
        self._task_id = None
        self._finished = True  # A failed task ends the collaboration.
        return status

    # ------------------------------------------------------------------- inbound

    async def deserialize(self, data: str | bytes) -> Frame | None:
        """Deserialize an A2A JSON-RPC frame from Connect.

        Args:
            data: The WebSocket text frame.

        Returns:
            An audio frame for caller audio, an input transport message for a chat customer
            message, an urgent transport message carrying a protocol reply, or None for events
            handled internally.
        """
        try:
            request = json.loads(data)
            if not isinstance(request, dict):
                raise ValueError("not an object")
        except (json.JSONDecodeError, TypeError, ValueError):
            return self._error_reply(None, -32700, "PARSE_ERROR", "Frame is not a JSON object")
        if "method" in request and request["method"] != "SendMessage":
            return self._error_reply(
                request.get("id"), -32601, "METHOD_NOT_FOUND", f"Unknown method {request['method']}"
            )
        return await self._handle(request)

    async def _handle(self, request: dict[str, Any]) -> Frame | None:
        message = (request.get("params") or {}).get("message")
        if message is None:
            if "error" in request:
                logger.error(f"{self}: JSON-RPC error from Connect: {request['error']}")
            return None
        if message.get("contextId"):
            self._context_id = message["contextId"]
        event = (message.get("metadata") or {}).get(_EVENT_TYPE)
        part = (message.get("parts") or [{}])[0]

        if event == "FRAGMENT":
            return await self._handle_fragment(part["data"]["fragment"])
        if event == "INIT_SESSION":
            return await self._handle_init(part["data"]["initSession"], request.get("id"))
        if event == "CHANNEL_STATE":
            if part["data"]["channelState"].get("state") == "READY":
                self._ready = True
                await self._call_event_handler("on_ready")
            return None
        if event == "INTERRUPTION":
            await self._call_event_handler("on_interruption", part["data"]["interruption"])
            return None
        if event == "DTMF_INPUT_COMPLETE":
            digits = part["data"]["dtmfInputComplete"]["inputString"]
            await self._call_event_handler("on_dtmf", digits)
            return None
        if event == "ERROR":
            logger.warning(f"{self}: informational error from Connect: {part.get('data')}")
            await self._call_event_handler("on_error", part.get("data"))
            return None
        if "raw" in part and part.get("mediaType", "").startswith("audio/"):
            audio = await self._resample_audio_in(base64.b64decode(part["raw"]))
            if audio:
                return InputAudioRawFrame(
                    audio=audio, sample_rate=self._sample_rate, num_channels=1
                )
            return None
        if "text" in part:
            return InputTransportMessageFrame(
                message={
                    "type": TEXT_INPUT_MESSAGE_TYPE,
                    "text": part["text"],
                    "silence": part["text"] == _EMPTY_USER_INPUT,
                }
            )
        return None

    async def _handle_init(self, init: dict[str, Any], rpc_id: str | None) -> Frame:
        self._instance_arn = init.get("instanceArn")
        self._contact_arn = init.get("contactArn")
        self._supported_finish_types = init.get("supportedFinishTypes", [])
        self._contact_context = init.get("contactContext")
        self._history = init.get("history", [])
        # A reconnect re-initializes the session and is followed by a new READY.
        self._ready = False

        response: dict[str, Any] = {"statusCode": "200"}
        input_config = init.get("audioInputConfiguration")
        output_config = init.get("audioOutputConfiguration")
        self._audio_session = bool(input_config or output_config)
        if input_config:
            self._params.audio_in_sample_rate = input_config["sampleRateHertz"]
        if output_config:
            rate = self._params.preferred_output_rate or output_config["sampleRateHertz"]
            if rate not in _SUPPORTED_RATES:
                raise ValueError(
                    f"Unsupported audio sample rate {rate}; use one of {_SUPPORTED_RATES}"
                )
            self._params.audio_out_sample_rate = rate
            if rate != output_config["sampleRateHertz"]:
                # A counter-proposal re-declares the whole configuration.
                response["audioOutputConfiguration"] = {**output_config, "sampleRateHertz": rate}

        await self._call_event_handler("on_init_session", init)
        reply = self._rpc_result(
            {"message": self._message({"initSessionResponse": response}, "INIT_SESSION_RESPONSE")},
            rpc_id,
        )
        return OutputTransportMessageUrgentFrame(message={_RAW: reply})

    async def _handle_fragment(self, fragment: dict[str, Any]) -> Frame | None:
        parts = self._fragments.setdefault(fragment["fragmentId"], {})
        parts[fragment["partNumber"]] = fragment["payload"]
        if len(parts) < fragment["totalParts"]:
            return None
        del self._fragments[fragment["fragmentId"]]
        payload = "".join(parts[i] for i in range(fragment["totalParts"]))
        return await self._handle(json.loads(base64.b64decode(payload)))

    def _error_reply(
        self, rpc_id: str | None, code: int, reason: str, message: str
    ) -> OutputTransportMessageUrgentFrame:
        reply = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": rpc_id,
                "error": {
                    "code": code,
                    "message": message,
                    "data": [
                        {
                            "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                            "reason": reason,
                            "domain": "a2a-protocol.org",
                        }
                    ],
                },
            }
        )
        return OutputTransportMessageUrgentFrame(message={_RAW: reply})

    # ------------------------------------------------------------- frame builders

    async def _emit(self, payload: str) -> None:
        if self._send is None:
            logger.warning(f"{self}: no sender attached, dropping an A2A frame")
            return
        await self._send(payload)

    def _rpc_result(self, result: dict[str, Any], rpc_id: str | None = None) -> str:
        return json.dumps(
            {"jsonrpc": "2.0", "id": rpc_id or uuid.uuid4().hex[:8], "result": result}
        )

    def _message(self, data: dict[str, Any], event_type: str) -> dict[str, Any]:
        return {
            "messageId": f"m-{uuid.uuid4().hex[:8]}",
            "contextId": self._context_id,
            "role": "ROLE_AGENT",
            "parts": [{"data": data, "mediaType": "application/json"}],
            "extensions": [EXTENSION_URI],
            "metadata": {_EVENT_TYPE: event_type},
        }

    def _artifact(
        self,
        parts: list[dict],
        event_type: str,
        append: bool,
        last: bool,
        artifact_id: str | None = None,
    ) -> str:
        return self._rpc_result(
            {
                "artifactUpdate": {
                    "taskId": self._task_id,
                    "contextId": self._context_id,
                    "artifact": {
                        "artifactId": artifact_id or self._artifact_id,
                        "parts": parts,
                        "metadata": {_EVENT_TYPE: event_type},
                    },
                    "append": append,
                    "lastChunk": last,
                }
            }
        )

    def _status(
        self,
        state: str,
        finish: dict[str, str] | None = None,
        error: dict[str, Any] | None = None,
    ) -> str:
        status: dict[str, Any] = {
            "state": state,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())
            + f".{int(time.time() * 1000) % 1000:03d}Z",
        }
        if finish or error:
            data, event_type = (
                ({"finish": finish}, "FINISH") if finish else ({"error": error}, "ERROR")
            )
            status["message"] = {
                "messageId": f"m-{uuid.uuid4().hex[:8]}",
                "role": "ROLE_AGENT",
                "parts": [{"data": data, "mediaType": "application/json"}],
                "metadata": {_EVENT_TYPE: event_type},
            }
        return self._rpc_result(
            {
                "statusUpdate": {
                    "taskId": self._task_id,
                    "contextId": self._context_id,
                    "status": status,
                }
            }
        )

    def _tool_span(
        self, tool: dict[str, Any], trace_id: str, parent_span_id: str, message_event
    ) -> dict[str, Any]:
        """A child span for one tool call, carrying its input and its result."""
        name, tool_id = tool["name"], tool["id"]

        def event(role: str, message_type: str, participant: str, content: Any, timestamp: int):
            built = message_event(role, participant, _json_text(content), timestamp)
            built["attributes"][1]["value"]["stringValue"] = message_type
            built["attributes"].append(_attr("aws.connect.span.message.tool_id", tool_id))
            return built

        error = tool.get("error")
        attributes = [
            _attr("gen_ai.operation.name", "execute_tool"),
            _attr("gen_ai.tool.name", name),
            _attr("aws.connect.span.message.tool_id", tool_id),
            _attr("aws.connect.span.message.tool_type", "function"),
        ]
        status: dict[str, Any] = {"code": 1}
        if error:
            attributes.append(_attr("aws.connect.error.type", "TOOL_ERROR"))
            status = {"code": 2, "message": error}
        return {
            "traceId": trace_id,
            "spanId": uuid.uuid4().hex[:16],
            "parentSpanId": parent_span_id,
            "name": f"execute_tool {name}",
            "kind": 3,
            "startTimeUnixNano": str(tool["start_ns"]),
            "endTimeUnixNano": str(tool["end_ns"]),
            "attributes": attributes,
            "events": [
                event("input", "TOOL_USE", "assistant", tool["arguments"], tool["start_ns"]),
                event("output", "TOOL_RESULT", "tool", tool["result"], tool["end_ns"]),
            ],
            "status": status,
        }

    def _trace(
        self,
        user_text: str,
        agent_text: str,
        start_ns: int,
        tools: list[dict[str, Any]] | None = None,
    ) -> str:
        end_ns = time.time_ns()
        trace_id, parent_span_id = uuid.uuid4().hex, None
        if self._traceparent:
            fields = self._traceparent.split("-")
            if len(fields) >= 3:
                trace_id, parent_span_id = fields[1], fields[2]

        def message_event(role: str, participant: str, text: str, timestamp: int) -> dict:
            return {
                "name": "aws.connect.span.message",
                "timeUnixNano": str(timestamp),
                "attributes": [
                    _attr("aws.connect.span.message.role", role),
                    _attr("aws.connect.span.message.type", "TEXT_MESSAGE"),
                    _attr("aws.connect.span.message.participant", participant),
                    _attr("aws.connect.span.message.content", text or "(no transcript)"),
                ],
            }

        attributes = [
            _attr("gen_ai.agent.name", self._params.agent_name),
            _attr("gen_ai.operation.name", "invoke_agent"),
        ]
        if self._params.model:
            attributes.append(_attr("gen_ai.request.model", self._params.model))
        span: dict[str, Any] = {
            "traceId": trace_id,
            "spanId": uuid.uuid4().hex[:16],
            "name": f"invoke_agent {self._params.agent_name}",
            "kind": 2,
            "startTimeUnixNano": str(start_ns),
            "endTimeUnixNano": str(end_ns),
            "attributes": attributes,
            "events": [
                message_event("input", "user", user_text, start_ns),
                message_event("output", "assistant", agent_text, end_ns),
            ],
            "status": {"code": 1},
        }
        if parent_span_id:
            span["parentSpanId"] = parent_span_id
        spans = [span] + [
            self._tool_span(tool, trace_id, span["spanId"], message_event) for tool in tools or []
        ]
        tracing_span = {
            "otlp": {
                "resourceSpans": [
                    {
                        "resource": {
                            "attributes": [_attr("service.name", self._params.agent_name)]
                        },
                        "scopeSpans": [
                            {
                                "scope": {"name": "pipecat.amazon_connect", "version": "1"},
                                "spans": spans,
                            }
                        ],
                    }
                ]
            }
        }
        return self._artifact(
            [{"data": {"tracingSpan": tracing_span}, "mediaType": "application/json"}],
            "TRACING_SPAN",
            append=False,
            last=True,
            artifact_id=f"trace-{uuid.uuid4().hex[:6]}",
        )


class ConnectA2ATurnProcessor(FrameProcessor):
    """Closes each response for :class:`ConnectA2ASerializer`.

    On voice, place it between the TTS service and the transport output. On chat, place it
    between the LLM and the transport output. It converts LLM text into text chunks (chat),
    and, when the response ends, sends an in-order transport message that makes the serializer
    close the artifact, send the tracing span and end the task. It also collects the customer
    and agent text that the span records.
    """

    def __init__(self, context: LLMContext | None = None, **kwargs):
        """Initialize the ConnectA2ATurnProcessor.

        Args:
            context: The LLM context of the conversation. The trace records the customer's
                latest message from it, since transcripts don't reach a processor placed after
                the LLM.
            **kwargs: Additional arguments passed to the parent FrameProcessor.
        """
        super().__init__(**kwargs)
        self._context = context
        self._reported_user_text = ""
        self._user_text: list[str] = []
        self._llm_text: list[str] = []
        self._tts_text: list[str] = []
        self._running_tools: dict[str, dict[str, Any]] = {}
        self._tools: list[dict[str, Any]] = []
        self._pending_calls: set[str] = set()
        self._followup_expected = False
        self._end_deferred = False

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Forward the frame and close the response when it ends.

        Args:
            frame: The frame to process.
            direction: The direction of frame flow in the pipeline.
        """
        await super().process_frame(frame, direction)
        if isinstance(frame, TranscriptionFrame):
            self._user_text.append(frame.text)
        elif isinstance(frame, InputTransportMessageFrame):
            message = frame.message
            if isinstance(message, dict) and message.get("type") == TEXT_INPUT_MESSAGE_TYPE:
                self._user_text.append(message["text"])

        self._track_tool_call(frame)
        if (
            isinstance(frame, OutputTransportMessageFrame)
            and isinstance(frame.message, dict)
            and _FINISH in frame.message
        ):
            # Hand-back ends a turn too, so it carries the turn's transcripts and tool calls.
            frame.message[_FINISH]["trace"] = self._take_transcripts(
                " ".join(self._tts_text) or "".join(self._llm_text)
            )

        await self.push_frame(frame, direction)

        if isinstance(frame, TTSTextFrame):
            self._tts_text.append(frame.text)
        elif isinstance(frame, LLMTextFrame):
            self._llm_text.append(frame.text)
            await self.push_frame(OutputTransportMessageFrame(message={_TEXT: frame.text}))
        elif isinstance(frame, TTSStoppedFrame):
            await self._close_response(_TURN_END, " ".join(self._tts_text))
        elif isinstance(frame, FunctionCallsStartedFrame):
            self._pending_calls.update(call.tool_call_id for call in frame.function_calls)
        elif isinstance(frame, LLMFullResponseStartFrame):
            self._followup_expected = self._end_deferred = False
        elif isinstance(frame, LLMFullResponseEndFrame) and not self._tts_text:
            # With a TTS service the response closes when the speech ends instead.
            if self._pending_calls or self._followup_expected:
                # The LLM answers again once its tool calls return, and that answer belongs to
                # this response: Connect ends the conversation turn when the response closes.
                self._end_deferred = True
                if self._llm_text:
                    self._llm_text.append(" ")
                    await self.push_frame(OutputTransportMessageFrame(message={_TEXT: " "}))
                return
            await self._close_response(_TEXT_END, "".join(self._llm_text))
        elif isinstance(frame, FunctionCallResultFrame) and self._end_deferred:
            # The response ended while its tool calls ran, and no answer follows them.
            if not self._pending_calls and not self._followup_expected:
                self._end_deferred = False
                await self._close_response(_TEXT_END, "".join(self._llm_text))

    def _track_tool_call(self, frame: Frame):
        """Record each tool call's input, result and timing for the response's trace."""
        if isinstance(frame, FunctionCallInProgressFrame):
            self._running_tools[frame.tool_call_id] = {
                "id": frame.tool_call_id,
                "name": frame.function_name,
                "arguments": frame.arguments,
                "start_ns": time.time_ns(),
            }
        elif isinstance(frame, FunctionCallCancelFrame):
            self._running_tools.pop(frame.tool_call_id, None)
        elif isinstance(frame, FunctionCallResultFrame):
            if not getattr(frame.properties, "is_final", True):
                return  # An intermediate update of an asynchronous call.
            now = time.time_ns()
            tool = self._running_tools.pop(frame.tool_call_id, None) or {
                "id": frame.tool_call_id,
                "name": frame.function_name,
                "arguments": frame.arguments,
                "start_ns": now,
            }
            tool.update(result=frame.result, error=frame.error, end_ns=now)
            self._tools.append(tool)
            self._pending_calls.discard(frame.tool_call_id)
            self._followup_expected = self._followup_expected or frame.run_llm is not False

    def _new_user_text_from_context(self) -> str:
        """The customer's latest message, unless an earlier trace already reported it."""
        if self._context is None:
            return ""
        text = ""
        for message in reversed(self._context.messages):
            if isinstance(message, dict) and message.get("role") == "user":
                content = message.get("content")
                if isinstance(content, list):
                    content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
                text = content if isinstance(content, str) else ""
                break
        if text == self._reported_user_text:
            return ""
        self._reported_user_text = text
        return text

    def _take_transcripts(self, agent_text: str) -> dict[str, Any]:
        transcripts = {
            "user": " ".join(self._user_text) or self._new_user_text_from_context(),
            "agent": agent_text,
            "tools": self._tools,
        }
        self._user_text, self._llm_text, self._tts_text, self._tools = [], [], [], []
        return transcripts

    async def _close_response(self, key: str, agent_text: str):
        transcripts = self._take_transcripts(agent_text)
        await self.push_frame(OutputTransportMessageFrame(message={key: transcripts}))
