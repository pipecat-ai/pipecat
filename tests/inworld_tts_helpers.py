#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A fake Inworld WebSocket TTS connection for the Inworld TTS tests."""

import asyncio
import base64
import json

from websockets.protocol import State


class FakeInworldWebsocket:
    """Open connection that records what is sent and, if asked, answers like Inworld.

    Without answers it receives nothing until closed, so every context the
    service opens stays open on the server.
    """

    def __init__(
        self,
        sent: list[dict],
        *,
        answer: bool,
        word_alignment: dict | None,
        latency: float,
        complete_each_text: bool,
    ):
        self.state = State.OPEN
        self._sent = sent
        self._answer = answer
        self._word_alignment = word_alignment
        self._latency = latency
        self._complete_each_text = complete_each_text
        self._received: asyncio.Queue[str | None] = asyncio.Queue()

    async def send(self, message):
        message = json.loads(message)
        self._sent.append(message)
        if self._answer and self._latency:
            asyncio.get_running_loop().call_later(self._latency, self._reply, message)
        elif self._answer:
            self._reply(message)

    async def close(self):
        self.state = State.CLOSED
        self._received.put_nowait(None)

    def __aiter__(self):
        return self

    async def __anext__(self):
        message = await self._received.get()
        if message is None:
            raise StopAsyncIteration
        return message

    def _reply(self, message: dict):
        context_id = message.get("contextId")
        if "create" in message:
            self._result(context_id, contextCreated={})
        elif "send_text" in message and message["send_text"]["text"]:
            chunk: dict = {"audioContent": base64.b64encode(b"\x00\x00" * 480).decode()}
            if self._word_alignment:
                chunk["timestampInfo"] = {"wordAlignment": self._word_alignment}
            self._result(context_id, audioChunk=chunk)
            if self._complete_each_text:
                self._result(context_id, flushCompleted={})
        elif "flush_context" in message:
            self._result(context_id, flushCompleted={})
        elif "close_context" in message:
            self._result(context_id, contextClosed={})

    def _result(self, context_id: str | None, **result):
        self._received.put_nowait(json.dumps({"result": {"contextId": context_id, **result}}))


def fake_inworld(
    monkeypatch,
    *,
    answer: bool = True,
    word_alignment: dict | None = None,
    latency: float = 0.0,
    complete_each_text: bool = False,
):
    """Connect Inworld services to fake connections and return what they are sent.

    Args:
        monkeypatch: The test's monkeypatch fixture.
        answer: Whether the fake server answers the messages it is sent.
        word_alignment: Word timestamps to send with every audio chunk.
        latency: Seconds the server takes to answer each message.
        complete_each_text: Whether every text is a generation of its own, which
            completes without a flush, as in auto mode.

    Returns:
        Every message sent, decoded, across all connections.
    """
    sent: list[dict] = []

    async def connect(uri, **kwargs):
        return FakeInworldWebsocket(
            sent,
            answer=answer,
            word_alignment=word_alignment,
            latency=latency,
            complete_each_text=complete_each_text,
        )

    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", connect)
    return sent


def message_kinds(sent: list[dict]) -> list[str]:
    """The kind of every message sent, such as ``create`` or ``send_text``."""
    return [next(k for k in m if k != "contextId") for m in sent]
