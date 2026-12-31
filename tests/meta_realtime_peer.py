#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A local Muse Realtime Voice peer, and a pipeline to talk to it through.

The peer speaks the service's protocol: the handshake, then enveloped events
both ways. It detects speech by audio energy, "transcribes" a turn as a
description of its length, and replies with a tone and a transcript. It runs
both turn modes and both delegation modes, refuses ``response.create`` while a
reply runs or right after a reply, and can be told to refuse handshakes, close
sessions, or keep sending audio after a cancel.

Like the live server, it fails the session over a commit with no speech since
the last one, refuses an item over 1,024 tokens of text (counted here as four
characters a token) or an empty delegation result, and names no event in the error refusing a
``response.cancel``. With RESPONSES delegation it reports each handoff with
``conversation.delegation.created``, ends a step that called functions with
``delegation.response.done``, and gives a call still unanswered when the next
step runs a placeholder result.
"""

import asyncio
import base64
import contextlib
import itertools
import json
import math
import struct
import uuid
from collections.abc import Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from websockets.asyncio.server import Server, ServerConnection, serve
from websockets.exceptions import ConnectionClosed

from pipecat.frames.frames import (
    EndFrame,
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    LLMFullResponseEndFrame,
    TTSTextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.meta.realtime.llm import MetaRealtimeLLMService
from pipecat.utils.types import NOT_GIVEN
from pipecat.workers.base_worker import BaseWorker
from pipecat.workers.runner import WorkerRunner

RATE = 24000
CHUNK_MS = 20
CHUNK_BYTES = RATE * CHUNK_MS // 1000 * 2
SPEECH_RMS = 500.0
SILENCE_MS_TO_END_TURN = 300
BRIDGE = "Let me check that for you."
MAX_ITEM_TOKENS = 1024
PENDING_OUTPUT = "tool result is pending"

_ids = itertools.count(1)

# The items a client may add. Like the launch server, the peer takes no user or
# assistant text items: it refuses them, so a test shows the service never sends one.
_ITEM_TYPES = {
    ("developer", "instruction"),
    ("delegation_output", "commentary"),
}


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def pcm16_tone(seconds: float, rate: int, amplitude: int = 8000, freq: float = 300.0) -> bytes:
    n = int(seconds * rate)
    return struct.pack(
        f"<{n}h", *(int(amplitude * math.sin(2 * math.pi * freq * i / rate)) for i in range(n))
    )


def pcm16_silence(seconds: float, rate: int) -> bytes:
    return b"\x00\x00" * int(seconds * rate)


@dataclass
class PeerOptions:
    expected_api_key: str | None = None  # None: any bare token (a "Bearer ..." one is refused)
    delegation_turns: set[int] = field(default_factory=lambda: {1})  # user turns that delegate
    tool_args: dict[str, Any] | None = None  # default: "test" for every parameter
    reply_chunks: int = 10  # 20 ms audio chunks per reply
    chunk_delay: float = 0.005
    response_delay: float = 0.02  # time to the first audio
    done_delay: float = 0.0  # between a reply's last audio and its response.done
    session_max_seconds: float | None = None  # then close 1008
    crash_next_sessions: int = 0  # close this many sessions with 1011 right after opening
    reject_sessions: int = 0  # refuse this many handshakes with a server error
    close_handshakes_with: int | None = None  # close handshakes with this code, no error event
    voices: set[str] | None = None  # None: any voice
    reject_empty_turns: bool = True  # refuse response.create right after a reply
    reject_next_response_creates: int = 0
    audio_after_cancel: int = 0  # audio chunks still sent after a cancel
    # Like the live server: a commit is transcribed before it counts, and a response.create
    # that arrives meanwhile is ignored, with no error.
    transcription_delay: float = 0.1
    final_transcript_delay: float = 0.0  # holds back a turn's final transcript
    fail_transcription: bool = False  # send transcription.failed instead of the transcript
    session_created_delay: float = 0.0  # between the handshake and session.created
    created_delay: float = 0.0  # between response.create and response.created
    calls_per_step: int = 1  # RESPONSES function calls in a delegation's step
    call_spacing: float = 0.0  # between a step's delegation.tool_call events


@dataclass(eq=False)
class _Session:
    ws: ServerConnection
    handshake: dict[str, Any]
    send_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    items: list[dict[str, Any]] = field(default_factory=list)
    pending: bytearray = field(default_factory=bytearray)
    buffer_ms: int = 0
    audio_ms: int = 0
    speaking: bool = False
    speech_item_id: str | None = None
    speech_ms: int = 0
    silence_ms: int = 0
    user_turns: int = 0
    response_task: asyncio.Task | None = None
    reply_finished: bool = False
    response_queued: bool = False
    transcribing: bool = False
    queued_text: str | None = None
    result_since_response: bool = False
    response_created: bool = False
    delegations: dict[str, dict[str, Any]] = field(default_factory=dict)
    call_owners: dict[str, str] = field(default_factory=dict)  # every call sent, to its delegation
    answered_calls: set[str] = field(default_factory=set)
    new_outputs: list[str] = field(default_factory=list)  # since the last delegation step

    @property
    def session(self) -> dict[str, Any]:
        return self.handshake.get("session") or {}

    @property
    def turn_detection(self) -> dict[str, Any]:
        return ((self.session.get("audio") or {}).get("input") or {}).get("turn_detection") or {}

    @property
    def vad_type(self) -> str:
        return (self.turn_detection.get("vad_settings") or {}).get("type", "native_vad")

    @property
    def delegation(self) -> dict[str, Any]:
        return self.session.get("delegation") or {}

    @property
    def generating(self) -> bool:
        task = self.response_task
        return bool(task and not task.done() and not self.reply_finished and self.response_created)


class Peer:
    def __init__(self, options: PeerOptions | None = None):
        self.options = options or PeerOptions()
        self.handshakes: list[dict[str, Any]] = []
        self.handshake_times: list[float] = []
        self.received: list[dict[str, Any]] = []  # client events, audio summarized
        self.errors: list[dict[str, Any]] = []  # errors sent
        self.connections: list[dict[str, Any]] = []
        self.audio_bytes_received = 0
        self.audio_received = bytearray()
        self.placeholder_outputs = 0  # unanswered calls a delegation step went ahead without
        self.url = ""
        self._server: Server | None = None
        self._live: set[ServerConnection] = set()
        self._sessions: list[_Session] = []

    async def start(self) -> str:
        self._server = await serve(self._handle, "127.0.0.1", 0, max_size=None)
        port = next(iter(self._server.sockets)).getsockname()[1]
        self.url = f"ws://127.0.0.1:{port}/v1/voice/realtime"
        return self.url

    async def stop(self):
        if self._server:
            self._server.close()
            await self._server.wait_closed()

    async def crash_all(self):
        """Close every open session with 1011."""
        for ws in list(self._live):
            with contextlib.suppress(ConnectionClosed):
                await ws.close(1011, "Session failed")

    async def send_raw(self, frame: str):
        """Send a frame, as given, to every open session."""
        for ws in list(self._live):
            with contextlib.suppress(ConnectionClosed):
                await ws.send(frame)

    def events(self, kind: str) -> list[dict[str, Any]]:
        """The messages of the client events of one type."""
        return [e["message"] for e in self.received if e["type"] == kind]

    def instructions_sent(self) -> list[str]:
        return [
            e["item"]["content"][0]["text"]
            for e in self.events("conversation.item.create")
            if e["item"].get("role") == "developer"
        ]

    async def call_function(self, delegation_id: str, call_id: str, name: str):
        """Have the latest session's Responses backend call a function in a delegation's step."""
        sess = self._sessions[-1]
        delegation = sess.delegations.setdefault(delegation_id, {"mode": "RESPONSES", "calls": {}})
        delegation["calls"][call_id] = None
        sess.call_owners[call_id] = delegation_id
        await self._send(
            sess,
            "delegation.tool_call",
            delegation_id=delegation_id,
            call_id=call_id,
            name=name,
            arguments="{}",
        )

    async def end_step(self, delegation_id: str, status: str = "completed"):
        """End a delegation's step in the latest session; any other status ends the delegation."""
        sess = self._sessions[-1]
        if status != "completed":
            sess.delegations.pop(delegation_id, None)
        await self._send(
            sess,
            "delegation.response.done",
            delegation_id=delegation_id,
            status=status,
            usage={"total_tokens": 7},
        )

    # -- connection --------------------------------------------------------

    async def _handle(self, ws: ServerConnection):
        self.connections.append(
            {"path": ws.request.path, "user_agent": ws.request.headers.get("User-Agent", "")}
        )
        try:
            first = await asyncio.wait_for(ws.recv(), 10)
        except (TimeoutError, ConnectionClosed):
            with contextlib.suppress(ConnectionClosed):
                await ws.close(1008, "Handshake timeout")
            return
        handshake = json.loads(first)
        self.handshakes.append(handshake)
        self.handshake_times.append(asyncio.get_running_loop().time())
        if self.options.close_handshakes_with is not None:
            with contextlib.suppress(ConnectionClosed):
                await ws.close(self.options.close_handshakes_with, "Handshake refused")
            return
        refusal = self._refusal(handshake)
        if refusal:
            await self._refuse(ws, *refusal)
            return

        sess = _Session(ws=ws, handshake=handshake)
        self._sessions.append(sess)
        self._live.add(ws)
        for entry in sess.session.get("preseeded_history") or []:
            sess.items.append({"id": _id("item"), "role": entry["role"], "_text": entry["text"]})
        timer = (
            asyncio.create_task(self._session_timer(sess))
            if self.options.session_max_seconds
            else None
        )
        try:
            await asyncio.sleep(self.options.session_created_delay)
            await self._send(sess, "session.created", session=sess.session)
            if self.options.crash_next_sessions > 0:
                self.options.crash_next_sessions -= 1
                await self._error(sess, "server_error", "Session failed")
                await ws.close(1011, "Session failed")
                return
            async for raw in ws:
                envelope = json.loads(raw)
                message = envelope["message"]
                kind = message["type"]
                if kind == "input_audio_buffer.append":
                    audio = base64.b64decode(message["audio"])
                    self.audio_bytes_received += len(audio)
                    self.audio_received.extend(audio)
                    self.received.append({"type": kind, "message": {"bytes": len(audio)}})
                    await self._on_audio(sess, audio)
                else:
                    self.received.append({"type": kind, "message": message})
                    await self._on_event(sess, kind, message, envelope["event_id"])
        except ConnectionClosed:
            pass
        finally:
            self._live.discard(ws)
            if timer:
                timer.cancel()
            if sess.response_task:
                sess.response_task.cancel()

    def _refusal(self, handshake: dict[str, Any]) -> tuple[str, str, str | None, int] | None:
        token = (handshake.get("authorization") or {}).get("access_token", "")
        expected = self.options.expected_api_key
        if not token or token.startswith("Bearer ") or (expected and token != expected):
            return "invalid_request_error", "Invalid API key", "authorization.access_token", 1008
        if self.options.reject_sessions > 0:
            self.options.reject_sessions -= 1
            return "server_error", "The session couldn't start", None, 1011
        session = handshake.get("session") or {}
        voice = ((session.get("audio") or {}).get("output") or {}).get("voice")
        if (
            self.options.voices is not None
            and voice is not None
            and voice not in self.options.voices
        ):
            return "server_error", "The session couldn't start", None, 1011
        if session.get("preseeded_history") and not session.get("instructions"):
            return "server_error", "The session couldn't start", None, 1011
        return None

    async def _refuse(self, ws: ServerConnection, kind: str, message: str, param, code: int):
        error: dict[str, Any] = {"type": kind, "message": message}
        if param:
            error["param"] = param
        self.errors.append(error)
        envelope = {"event_id": "", "type": "error", "message": {"type": "error", "error": error}}
        with contextlib.suppress(ConnectionClosed):
            await ws.send(json.dumps(envelope))
            await ws.close(code, "Handshake refused")

    async def _session_timer(self, sess: _Session):
        await asyncio.sleep(self.options.session_max_seconds or 0)
        with contextlib.suppress(ConnectionClosed):
            await sess.ws.close(1008, "Max session duration reached")

    async def _send(self, sess: _Session, kind: str, **payload: Any):
        envelope = {
            "event_id": f"event_{next(_ids)}",
            "type": kind,
            "message": {"type": kind, **payload},
        }
        async with sess.send_lock:
            await sess.ws.send(json.dumps(envelope))

    async def _error(self, sess: _Session, kind: str, message: str, *, event_id=None, param=None):
        error: dict[str, Any] = {"type": kind, "message": message}
        if event_id is not None:
            error["event_id"] = event_id
        if param is not None:
            error["param"] = param
        self.errors.append(error)
        await self._send(sess, "error", error=error)

    # -- client events -----------------------------------------------------

    async def _on_event(self, sess: _Session, kind: str, m: dict[str, Any], event_id: str):
        if kind == "input_audio_buffer.commit":
            if sess.vad_type != "manual_endpointing":
                await self._error(
                    sess,
                    "invalid_request_error",
                    "commit needs manual_endpointing",
                    event_id=event_id,
                )
                return
            if sess.speech_ms == 0:
                # Like the live server, which fails the session over it.
                await self._error(
                    sess, "session_dead", "Received input_audio_buffer.commit with no open turn"
                )
                await self._error(sess, "server_error", "The session failed")
                await sess.ws.close(1011, "Session failed")
                return
            sess.transcribing = True
            item_id = sess.speech_item_id or _id("item")

            async def commit_after_transcribing():
                await asyncio.sleep(self.options.transcription_delay)
                sess.transcribing = False
                await self._commit(sess, item_id)

            asyncio.create_task(commit_after_transcribing())
        elif kind == "conversation.item.create":
            item = dict(m["item"])
            if (item.get("role"), item.get("type")) not in _ITEM_TYPES:
                await self._error(
                    sess, "invalid_request_error", "unsupported item", event_id=event_id
                )
                return
            text = "".join(c.get("text") or "" for c in item.get("content") or [])
            tokens = -(-len(text) // 4)
            if tokens > MAX_ITEM_TOKENS:
                await self._error(
                    sess,
                    "invalid_request_error",
                    "Invalid 'item.content[0].text': string too long. Expected a string with maximum "
                    f"length {MAX_ITEM_TOKENS} tokens, but got a string with length {tokens} tokens instead.",
                    event_id=event_id,
                    param="item.content",
                )
                return
            if item["role"] == "delegation_output" and sess.delegation.get("type") != "CLIENT":
                await self._error(
                    sess,
                    "invalid_request_error",
                    "A delegation_output item needs CLIENT delegation",
                    event_id=event_id,
                    param="item.role",
                )
                return
            if item["role"] == "delegation_output" and not text:
                await self._error(
                    sess,
                    "invalid_request_error",
                    "A delegation_output takes one input_text content part",
                    event_id=event_id,
                    param="item.content",
                )
                return
            if item["role"] == "delegation_output":
                delegation = sess.delegations.get(item.get("delegation_id") or "")
                if delegation is None or delegation["mode"] != "CLIENT":
                    await self._error(
                        sess, "invalid_request_error", "no such delegation", event_id=event_id
                    )
                    return
                sess.result_since_response = True
            item.setdefault("id", _id("item"))
            item["_text"] = " ".join(c.get("text") or "" for c in item.get("content") or [])
            sess.items.append(item)
            public = {k: v for k, v in item.items() if not k.startswith("_")}
            await self._send(sess, "conversation.item.added", item=public)
            await self._send(sess, "conversation.item.done", item=public)
        elif kind == "response.create":
            if sess.transcribing:
                return  # ignored while a committed turn is transcribed
            if sess.generating:
                if sess.result_since_response:
                    # Taken even mid-reply, right after a delegation's result.
                    sess.response_queued = True
                    sess.queued_text = self._reply_text(sess)
                    return
                await self._error(
                    sess, "invalid_request_error", "A reply is being generated", event_id=event_id
                )
                return
            if self.options.reject_next_response_creates > 0:
                self.options.reject_next_response_creates -= 1
                await self._error(
                    sess, "invalid_request_error", "Refused by the test", event_id=event_id
                )
                return
            if (
                self.options.reject_empty_turns
                and sess.items
                and sess.items[-1].get("role") == "assistant"
            ):
                await self._error(
                    sess,
                    "invalid_request_error",
                    "An assistant turn needs a user turn or non-thinking context since the "
                    "previous assistant turn",
                    event_id=event_id,
                )
                return
            self._start_response(sess, self._reply_text(sess))
        elif kind == "response.cancel":
            if not sess.generating:
                await self._error(sess, "server_error", "No active response to cancel")
                return
            await self._cancel_response(sess, "client_cancelled")
        elif kind == "delegation.item.create":
            item = m["item"]
            call_id = item.get("call_id")
            owner = sess.call_owners.get(call_id or "")
            if owner is None or call_id in sess.answered_calls:
                await self._error(
                    sess, "invalid_request_error", f"No function call {call_id}", event_id=event_id
                )
                return
            sess.answered_calls.add(call_id)
            sess.new_outputs.append(call_id)
            delegation = sess.delegations.get(owner)
            if delegation is not None:
                delegation["calls"][call_id] = item["output"]["value"]
            await self._send(sess, "delegation.item.created", item=item)
        elif kind == "delegation.response.create":
            await self._delegation_step(sess, event_id)
        else:
            await self._error(
                sess, "invalid_request_error", f"unsupported event {kind}", event_id=event_id
            )

    # -- input audio -------------------------------------------------------

    async def _on_audio(self, sess: _Session, data: bytes):
        sess.pending.extend(data)
        while len(sess.pending) >= CHUNK_BYTES:
            chunk = bytes(sess.pending[:CHUNK_BYTES])
            del sess.pending[:CHUNK_BYTES]
            await self._on_chunk(sess, chunk)

    async def _on_chunk(self, sess: _Session, chunk: bytes):
        samples = struct.unpack(f"<{len(chunk) // 2}h", chunk)
        loud = math.sqrt(sum(s * s for s in samples) / len(samples)) >= SPEECH_RMS
        sess.audio_ms += CHUNK_MS
        sess.buffer_ms += CHUNK_MS
        if loud and not sess.speaking:
            sess.speaking = True
            sess.speech_ms = 0
            sess.speech_item_id = _id("item")
            await self._send(
                sess,
                "input_audio_buffer.speech_started",
                audio_start_ms=sess.audio_ms - CHUNK_MS,
                item_id=sess.speech_item_id,
            )
            await self._cancel_response(sess, "turn_detected")
        if loud:
            sess.silence_ms = 0
            sess.speech_ms += CHUNK_MS
        elif sess.speaking:
            sess.silence_ms += CHUNK_MS
            if sess.silence_ms >= SILENCE_MS_TO_END_TURN:
                sess.speaking = False
                await self._send(
                    sess,
                    "input_audio_buffer.speech_stopped",
                    audio_end_ms=sess.audio_ms,
                    item_id=sess.speech_item_id,
                )
                if sess.vad_type == "native_vad":
                    await self._commit(sess, sess.speech_item_id or _id("item"))

    async def _commit(self, sess: _Session, item_id: str):
        speech_ms = sess.speech_ms or sess.buffer_ms
        sess.buffer_ms = 0
        sess.speech_item_id = None
        sess.speech_ms = 0
        sess.user_turns += 1
        turn = sess.user_turns
        transcript = f"user turn {turn} ({speech_ms} ms of speech)"
        await self._send(sess, "input_audio_buffer.committed", item_id=item_id)
        item = {
            "id": item_id,
            "type": "message",
            "role": "user",
            "content": [{"type": "input_audio"}],
        }
        sess.items.append({**item, "_text": transcript})
        await self._send(sess, "conversation.item.added", item=item)
        head = " ".join(transcript.split()[:3]) + " "
        for delta in (head, transcript[len(head) :]):
            await self._send(
                sess,
                "conversation.item.input_audio_transcription.delta",
                item_id=item_id,
                delta=delta,
            )
        if self.options.fail_transcription:
            await self._send(
                sess,
                "conversation.item.input_audio_transcription.failed",
                item_id=item_id,
                content_index=0,
                error={"type": "server_error", "message": "Transcription failed"},
            )
        elif self.options.final_transcript_delay:

            async def send_final_transcript():
                await asyncio.sleep(self.options.final_transcript_delay)
                await self._send(
                    sess,
                    "conversation.item.input_audio_transcription.completed",
                    item_id=item_id,
                    transcript=f" {transcript} ",
                )

            asyncio.create_task(send_final_transcript())
        else:
            # Final transcripts come padded with spaces.
            await self._send(
                sess,
                "conversation.item.input_audio_transcription.completed",
                item_id=item_id,
                transcript=f" {transcript} ",
            )
        if not sess.turn_detection.get("create_response", True):
            return
        mode = sess.delegation.get("type")
        tools = (sess.delegation.get("responses") or {}).get("tools") or []
        if turn in self.options.delegation_turns and (
            mode == "CLIENT" or (mode == "RESPONSES" and tools)
        ):
            self._start_response(sess, BRIDGE, delegate=(mode, tools))
        else:
            self._start_response(sess, f"You said: {transcript}.")

    # -- delegation --------------------------------------------------------

    async def _start_delegation(self, sess: _Session, mode: str, tools: list[dict[str, Any]]):
        delegation_id = _id("dlg")
        if mode == "CLIENT":
            sess.delegations[delegation_id] = {"mode": "CLIENT"}
            await self._send(sess, "conversation.delegation.created", delegation_id=delegation_id)
            return
        # Information only: the backend takes the request.
        await self._send(sess, "conversation.delegation.created", delegation_id=delegation_id)
        delegation: dict[str, Any] = {"mode": "RESPONSES", "calls": {}}
        sess.delegations[delegation_id] = delegation
        for i in range(self.options.calls_per_step):
            tool = tools[i % len(tools)]
            args = self.options.tool_args
            if args is None:
                args = {k: "test" for k in (tool.get("parameters") or {}).get("properties") or {}}
            call_id = _id("call")
            delegation["calls"][call_id] = None
            sess.call_owners[call_id] = delegation_id
            if i:
                await asyncio.sleep(self.options.call_spacing)
            await self._send(
                sess,
                "delegation.tool_call",
                delegation_id=delegation_id,
                call_id=call_id,
                name=tool["name"],
                arguments=json.dumps(args),
            )
        await asyncio.sleep(self.options.call_spacing)
        # The step called functions rather than answering.
        await self._send(
            sess,
            "delegation.response.done",
            delegation_id=delegation_id,
            status="completed",
            usage={"total_tokens": 7},
        )

    async def _delegation_step(self, sess: _Session, event_id: str):
        """Step each delegation with an output since the last step, as the server does."""
        call_ids, sess.new_outputs = sess.new_outputs, []
        owners = list(dict.fromkeys(sess.call_owners[c] for c in call_ids))
        if not owners:
            await self._error(
                sess,
                "invalid_request_error",
                "No tool outputs since the last step, and no open delegation",
                event_id=event_id,
            )
            return
        for delegation_id in owners:
            delegation = sess.delegations.pop(delegation_id, None)
            if delegation is None:
                await self._send(
                    sess,
                    "delegation.response.done",
                    delegation_id=delegation_id,
                    status="failed",
                    error={
                        "type": "server_error",
                        "message": f"No open delegation {delegation_id}",
                    },
                )
                continue
            outputs = list(delegation["calls"].values())
            self.placeholder_outputs += outputs.count(None)
            text = f"The tool returned {'; '.join(o or PENDING_OUTPUT for o in outputs)}."
            await self._send(
                sess,
                "delegation.response.done",
                delegation_id=delegation_id,
                status="completed",
                output_text=text,
                usage={"total_tokens": 12},
            )
            if sess.generating:
                sess.response_queued = True
                sess.queued_text = text
            else:
                self._start_response(sess, text)

    def _reply_text(self, sess: _Session) -> str:
        last = sess.items[-1] if sess.items else {}
        if last.get("role") == "delegation_output":
            return f"The tool returned {last.get('_text', '')}."
        if last.get("role") == "developer":
            return f"Following instructions: {last.get('_text', '')}"
        if last.get("role") == "user" and last.get("_text"):
            return f"You said: {last['_text']}."
        return "Hello from the peer."

    # -- replies -----------------------------------------------------------

    def _start_response(self, sess: _Session, text: str, delegate: tuple | None = None):
        sess.result_since_response = False
        sess.reply_finished = False
        sess.response_created = False
        sess.response_task = asyncio.create_task(self._run_response(sess, text, delegate))

    async def _cancel_response(self, sess: _Session, reason: str):
        task = sess.response_task
        if task and sess.generating:
            sess.response_queued = False
            task.cancel(reason)
            with contextlib.suppress(asyncio.CancelledError):
                await task

    def _audio_delta(self, i: int) -> str:
        n = RATE * CHUNK_MS // 1000
        pcm = struct.pack(
            f"<{n}h",
            *(int(8000 * math.sin(2 * math.pi * 440 * (i * n + k) / RATE)) for k in range(n)),
        )
        return base64.b64encode(pcm).decode()

    async def _run_response(self, sess: _Session, text: str, delegate: tuple | None):
        rid = _id("resp")
        item = {"id": _id("item"), "type": "message", "role": "assistant", "content": []}
        response: dict[str, Any] = {"id": rid, "status": "in_progress"}
        where = {"response_id": rid, "item_id": item["id"]}
        try:
            await asyncio.sleep(self.options.created_delay)
            await self._send(sess, "response.created", response=response)
            sess.response_created = True
            await self._send(sess, "conversation.item.added", item=item)
            await asyncio.sleep(self.options.response_delay)
            words, sent = text.split(" "), 0
            for i in range(self.options.reply_chunks):
                await self._send(
                    sess, "response.output_audio.delta", **where, delta=self._audio_delta(i)
                )
                target = math.ceil(len(words) * (i + 1) / self.options.reply_chunks)
                if target > sent:
                    delta = (" " if sent else "") + " ".join(words[sent:target])
                    await self._send(
                        sess, "response.output_audio_transcript.delta", **where, delta=delta
                    )
                    sent = target
                if i == 0 and delegate:
                    await self._start_delegation(sess, *delegate)
                await asyncio.sleep(self.options.chunk_delay)
            sess.items.append({**item, "_text": text})
            sess.reply_finished = True
            await asyncio.sleep(self.options.done_delay)
            response.update(status="completed", usage={"total_tokens": 60, "output_tokens": 40})
            await self._send(sess, "response.done", response=response)
        except asyncio.CancelledError as e:
            reason = (e.args[0] if e.args else None) or "client_cancelled"
            with contextlib.suppress(ConnectionClosed):
                for i in range(self.options.audio_after_cancel):
                    await self._send(
                        sess, "response.output_audio.delta", **where, delta=self._audio_delta(i)
                    )
                    await self._send(
                        sess, "response.output_audio_transcript.delta", **where, delta=" late"
                    )
                response.update(
                    status="cancelled", status_details={"type": "cancelled", "reason": reason}
                )
                await self._send(sess, "response.done", response=response)
            raise
        except ConnectionClosed:
            return
        if sess.response_queued:
            sess.response_queued = False
            queued, sess.queued_text = sess.queued_text, None
            self._start_response(sess, queued or self._reply_text(sess))


@asynccontextmanager
async def running_peer(**options):
    peer = Peer(PeerOptions(**options))
    await peer.start()
    try:
        yield peer
    finally:
        await peer.stop()


def service(
    peer: Peer, *, delegation: Any = NOT_GIVEN, turn_detection: Any = "native_vad", **settings
) -> MetaRealtimeLLMService:
    return MetaRealtimeLLMService(
        api_key="test-key",
        url=peer.url,
        settings=MetaRealtimeLLMService.Settings(**settings) if settings else None,
        delegation=delegation,
        turn_detection=turn_detection,
    )


class Recorder(FrameProcessor):
    def __init__(self, direction: FrameDirection):
        super().__init__()
        self.direction = direction
        self.frames: list[Frame] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if direction == self.direction:
            self.frames.append(frame)
        await self.push_frame(frame, direction)

    def of(self, cls) -> list:
        return [f for f in self.frames if isinstance(f, cls)]


class Conversation:
    """The service between the context aggregators, in a running pipeline.

    ``workers`` run beside it under the same runner, such as a backend for
    client delegation.
    """

    INPUT_RATE = 16000  # a typical transport rate, which the service resamples

    def __init__(
        self, llm: MetaRealtimeLLMService, context: LLMContext, workers: Sequence[BaseWorker] = ()
    ):
        self.llm = llm
        self._workers = workers
        self.context = context
        user, assistant = LLMContextAggregatorPair(context)
        self.up = Recorder(FrameDirection.UPSTREAM)
        self.down = Recorder(FrameDirection.DOWNSTREAM)
        self.worker = PipelineWorker(
            Pipeline([user, self.up, llm, self.down, assistant]),
            enable_rtvi=False,
            cancel_on_idle_timeout=False,
        )
        self._started = asyncio.Event()
        self._run: asyncio.Task | None = None

        @self.worker.event_handler("on_pipeline_started")
        async def on_started(worker, frame):
            self._started.set()

    async def __aenter__(self) -> "Conversation":
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(self.worker, *self._workers)
        self._run = asyncio.create_task(runner.run())
        await asyncio.wait_for(self._started.wait(), 5)
        return self

    async def __aexit__(self, *exc):
        await self.worker.queue_frame(EndFrame())
        for worker in self._workers:
            await worker.end()
        assert self._run is not None
        await asyncio.wait_for(self._run, 10)

    async def send(self, *frames: Frame):
        for frame in frames:
            await self.worker.queue_frame(frame)

    async def speak(self, seconds: float = 0.4, silence: float = 0.5):
        pcm = pcm16_tone(seconds, self.INPUT_RATE) + pcm16_silence(silence, self.INPUT_RATE)
        step = self.INPUT_RATE // 50 * 2  # 20 ms
        for i in range(0, len(pcm), step):
            await self.worker.queue_frame(InputAudioRawFrame(pcm[i : i + step], self.INPUT_RATE, 1))
            await asyncio.sleep(0.002)

    async def wait(self, condition, timeout: float = 8.0):
        async with asyncio.timeout(timeout):
            while not condition():
                await asyncio.sleep(0.01)

    def replies(self) -> int:
        return len(self.down.of(LLMFullResponseEndFrame))

    def bot_text(self) -> str:
        return "".join(f.text for f in self.down.of(TTSTextFrame))

    def errors(self) -> list[ErrorFrame]:
        return self.up.of(ErrorFrame)

    def messages(self) -> list[tuple[str, Any]]:
        return [
            (m.get("role"), m.get("content"))
            for m in self.context.get_messages()
            if isinstance(m, dict)
        ]
