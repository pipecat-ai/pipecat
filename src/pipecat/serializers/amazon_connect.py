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

An agent can also work for Connect's own AI agent instead of talking to the customer
(``interaction_mode`` ``"DELEGATE"``): Connect sends one text request, with no readiness event,
and the agent's reply is the result it returns to the orchestrator.

Usage:
    - Run a WebSocket server (for example FastAPI). Reject the upgrade unless the bearer token
      Connect sends matches your API key, and echo the ``A2A-Extensions`` header on accept.
    - Create a ``ConnectA2ASerializer`` and feed it the first frame (``INIT_SESSION``).
      ``is_audio_session`` then tells you whether to build a voice or a chat pipeline.
    - Pass the serializer to a WebSocket transport. It follows the response from the frames
      the transport writes, so the pipeline needs no extra processor. Give it the conversation's
      ``LLMContext`` with :meth:`ConnectA2ASerializer.set_context` so voice traces can record
      the customer's words.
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
from pipecat.serializers.base_serializer import FrameSerializer

EXTENSION_URI = "https://docs.aws.amazon.com/connect/a2a/ext/v1"
"""Value of the ``A2A-Extensions`` header; echo it on the WebSocket upgrade."""

TEXT_INPUT_MESSAGE_TYPE = "connect_a2a_text"
"""``type`` of the ``InputTransportMessageFrame`` message that carries a chat customer message."""

_EVENT_TYPE = f"{EXTENSION_URI}/eventType"
_SUPPORTED_RATES = (8000, 16000, 24000)
_EMPTY_USER_INPUT = "<EMPTY_USER_INPUT>"
_HANDOFF = "HANDOFF"
_DELEGATE = "DELEGATE"

# Keys of transport messages that carry serializer commands through the pipeline.
_RAW = "connect_a2a_raw"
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
        self._interaction_mode = _HANDOFF
        self._contact_context: dict[str, Any] | None = None
        self._history: list[dict[str, Any]] = []
        self._audio_session = False
        self._ready = False
        self._finished = False
        self._traceparent: str | None = None
        self._context: LLMContext | None = None
        self._reported_user_text = ""
        self._last_user_text = ""
        self._followup_after_tools = False
        self._user_text: list[str] = []
        self._llm_text: list[str] = []
        self._tts_text: list[str] = []
        self._running_tools: dict[str, dict[str, Any]] = {}
        self._tools: list[dict[str, Any]] = []
        self._pending_calls: set[str] = set()
        self._followup_expected = False
        self._end_deferred = False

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
    def interaction_mode(self) -> str:
        """``"HANDOFF"`` when the agent talks to the customer, ``"DELEGATE"`` when it works for the orchestrator."""
        return self._interaction_mode

    @property
    def is_delegated(self) -> bool:
        """Whether the agent handles actions behind the scenes for Connect's own AI agent.

        The customer then never reaches the agent: each request is one text message, and the
        reply is the result returned to the orchestrator.
        """
        return self._interaction_mode == _DELEGATE

    @property
    def is_audio_session(self) -> bool:
        """Whether Connect negotiated audio streaming (voice) rather than text (chat)."""
        return self._audio_session

    @property
    def is_ready(self) -> bool:
        """Whether Connect reported the customer channel live."""
        return self._ready

    def set_context(self, context: LLMContext | None) -> None:
        """Set the conversation's LLM context.

        Voice traces record the customer's latest message from it, since transcripts don't
        reach the output transport.

        Args:
            context: The LLM context of the conversation.
        """
        self._context = context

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

    async def serialize(self, frame: Frame) -> list[str | bytes]:
        """Serialize a Pipecat frame to A2A JSON-RPC frames.

        The serializer follows each response from the frames the transport writes: it opens a
        task with the first audio or text, closes it when the speech or the LLM response ends,
        and adds the tracing span and the terminal status. One frame can produce several
        A2A frames.

        Args:
            frame: The frame to serialize.

        Returns:
            The JSON frames to send, in order; empty if the frame produces no output.
        """
        self._observe(frame)
        out: list[str | bytes] = []
        await self._serialize(frame, out)
        return out

    async def _serialize(self, frame: Frame, out: list[str | bytes]) -> None:
        if isinstance(frame, (OutputTransportMessageFrame, OutputTransportMessageUrgentFrame)):
            message = frame.message
            if not isinstance(message, dict):
                return
            if _RAW in message:
                out.append(message[_RAW])
            elif self._finished:
                return
            elif _FAIL in message:
                self._fail(message[_FAIL], out)
            elif _FINISH in message:
                self._finish(message[_FINISH], out)
            return

        if self._finished:
            return
        if isinstance(frame, OutputAudioRawFrame):
            await self._serialize_audio(frame, out)
        elif isinstance(frame, InterruptionFrame) and self._audio_session:
            await self._reset_audio_out()
            self._interrupt(out)
        elif isinstance(frame, TTSTextFrame):
            self._tts_text.append(frame.text)
        elif isinstance(frame, LLMTextFrame):
            self._llm_text.append(frame.text)
            if not self._audio_session:
                self._text(frame.text, out)
        elif isinstance(frame, TTSStoppedFrame) and self._audio_session:
            self._end_turn(out)
        elif isinstance(frame, FunctionCallsStartedFrame):
            self._pending_calls.update(call.tool_call_id for call in frame.function_calls)
        elif isinstance(frame, LLMFullResponseStartFrame):
            self._followup_expected = self._end_deferred = False
        elif isinstance(frame, LLMFullResponseEndFrame) and not self._audio_session:
            self._end_text_response(out)
        elif isinstance(frame, FunctionCallResultFrame) and self._end_deferred:
            # The response ended while its tool calls ran, and no answer follows them.
            if not self._pending_calls and not self._followup_expected:
                self._end_deferred = False
                self._end_turn(out)

    def _end_text_response(self, out: list[str | bytes]) -> None:
        if self._pending_calls or self._followup_expected:
            # The LLM answers again once its tool calls return, and that answer belongs to
            # this response: Connect ends the conversation turn when the response closes.
            self._end_deferred = True
            if self._llm_text:
                self._llm_text.append(" ")
                self._text(" ", out)
            return
        self._end_turn(out)

    def _observe(self, frame: Frame) -> None:
        """Record the customer's words and the tool calls that the response's trace reports."""
        if isinstance(frame, TranscriptionFrame):
            self._user_text.append(frame.text)
        elif isinstance(frame, FunctionCallInProgressFrame):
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

    def _take_transcripts(self) -> dict[str, Any]:
        agent = " ".join(self._tts_text) if self._tts_text else "".join(self._llm_text)
        user = " ".join(self._user_text) or self._new_user_text_from_context()
        if user:
            self._last_user_text = user
        elif self._followup_after_tools:
            # The LLM's answer to a tool result has no new customer message; it answers the
            # customer's last one.
            user = self._last_user_text
        self._followup_after_tools = bool(self._tools)
        transcripts = {
            "user": user,
            "agent": agent,
            "tools": self._tools,
        }
        self._user_text, self._llm_text, self._tts_text, self._tools = [], [], [], []
        return transcripts

    async def _serialize_audio(self, frame: OutputAudioRawFrame, out: list[str | bytes]) -> None:
        if not self._ready or not self._audio_session:
            return
        data = await self._resample_audio_out(frame)
        if not data:
            return
        self._open_turn("audio")
        self._last_audio_time = time.monotonic()
        size = self._params.max_audio_chunk_bytes
        out.extend(self._audio_chunk(data[i : i + size]) for i in range(0, len(data), size))

    def _text(self, text: str, out: list[str | bytes]) -> None:
        if not self._ready or not text:
            return
        self._open_turn("text")
        # Hold the newest chunk back so the final one can carry lastChunk without being empty.
        previous, self._pending_text = self._pending_text, text
        if previous is not None:
            out.append(self._text_chunk(previous, last=False))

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

    def _end_turn(self, out: list[str | bytes], transcripts: dict[str, Any] | None = None) -> None:
        transcripts = transcripts if transcripts is not None else self._take_transcripts()
        if self._task_id is None:
            return
        if self._audio_session:
            out.append(
                self._artifact(
                    [{"raw": "", "mediaType": "audio/lpcm"}],
                    "AUDIO_RESPONSE_CHUNK",
                    append=True,
                    last=True,
                )
            )
        elif self._pending_text is not None:
            out.append(self._text_chunk(self._pending_text, last=True))
        self._pending_text = None
        # Traces follow the response and precede the terminal status.
        out.append(
            self._trace(
                transcripts.get("user", ""),
                transcripts.get("agent", ""),
                self._turn_started_ns,
                transcripts.get("tools", []),
            )
        )
        out.append(self._status("TASK_STATE_COMPLETED"))
        self._task_id = None

    def _interrupt(self, out: list[str | bytes]) -> None:
        playing = time.monotonic() - self._last_audio_time < _PLAYBACK_TAIL_SECS
        if self._task_id is None and not playing:
            return
        # Connect flushes buffered playback on this event, including audio from a response
        # whose task already closed.
        out.append(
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
        self._tts_text, self._llm_text = [], []
        if self._task_id is None:
            return
        # The interrupted artifact is left without a final chunk, as the protocol requires.
        out.append(self._trace("", "", self._turn_started_ns))
        out.append(self._status("TASK_STATE_COMPLETED"))
        self._task_id = None
        self._pending_text = None

    def _finish(self, spec: dict[str, Any], out: list[str | bytes]) -> None:
        finish_type = spec["type"]
        if self.is_delegated:
            logger.warning(f"{self}: FINISH is not used when handling actions behind the scenes")
            return
        if self._supported_finish_types and finish_type not in self._supported_finish_types:
            logger.warning(
                f"{self}: FINISH {finish_type} is not in supported types "
                f"{self._supported_finish_types}"
            )
            return
        transcripts = self._take_transcripts()
        if self._task_id is not None:
            self._end_turn(out, transcripts)
        else:
            # The finishing turn is traced like any other.
            self._open_turn("finish")
            out.append(
                self._trace(
                    transcripts["user"],
                    transcripts["agent"],
                    self._turn_started_ns,
                    transcripts["tools"],
                )
            )
        self._open_turn("finish")
        out.append(
            self._status(
                "TASK_STATE_COMPLETED", finish={"type": finish_type, "reason": spec["reason"]}
            )
        )
        self._task_id = None
        self._finished = True  # No further messages after FINISH.

    def _fail(self, error: dict[str, Any], out: list[str | bytes]) -> None:
        transcripts = self._take_transcripts()
        self._open_turn("error")
        # A failed turn is traced like any other, with the error on its span.
        out.append(
            self._trace(
                transcripts["user"],
                transcripts["agent"],
                self._turn_started_ns,
                transcripts["tools"],
                error=error,
            )
        )
        out.append(self._status("TASK_STATE_FAILED", error=error))
        self._task_id = None
        self._finished = True  # A failed task ends the collaboration.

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
            if part["text"] != _EMPTY_USER_INPUT:
                self._user_text.append(part["text"])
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
        self._interaction_mode = init.get("interactionMode", _HANDOFF)
        # A reconnect re-initializes the session and is followed by a new READY. A delegated
        # session has no customer channel, so Connect never sends one.
        self._ready = self.is_delegated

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
        error: dict[str, Any] | None = None,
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
        status: dict[str, Any] = {"code": 1}
        if error:
            attributes.append(_attr("aws.connect.error.type", str(error.get("errorCategory"))))
            status = {"code": 2, "message": str(error.get("errorReason"))}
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
            "status": status,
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
