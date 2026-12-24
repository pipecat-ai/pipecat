#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A fake server for the realtime LLM services that speak the OpenAI Realtime protocol.

The OpenAI, Azure, xAI and Inworld realtime services connect through the
``websocket_connect`` their module imports. The fake server stands in for it,
records every client event the service sends and lets a test send server
events, either from a pipeline (:class:`ServerEventFrame`) or when the service
sends a given client event (``answers``).
"""

import asyncio
import itertools
import json
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any
from unittest.mock import patch

from websockets.protocol import State

from pipecat.frames.frames import DataFrame, Frame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.tests.utils import run_test

OPENAI_REALTIME = "pipecat.services.openai.realtime.llm"
XAI_REALTIME = "pipecat.services.xai.realtime.llm"
INWORLD_REALTIME = "pipecat.services.inworld.realtime.llm"

SESSION_CREATED = {"type": "session.created", "session": {}}
SESSION_UPDATED = {"type": "session.updated", "session": {}}


class FakeRealtimeConnection:
    """One websocket connection to the fake server."""

    def __init__(self, server: "FakeRealtimeServer", uri: str, headers: dict[str, str]):
        self.server = server
        self.uri = uri
        self.headers = headers
        self.state = State.OPEN
        self.messages: asyncio.Queue[str | Exception | None] = asyncio.Queue()

    async def send(self, message: str):
        event = json.loads(message)
        self.server.sent.append(event)
        for answer in self.server.answers.get(event["type"], []):
            self.receive(answer)

    def receive(self, event: dict[str, Any]):
        """Queue a server event for the service to receive."""
        self.messages.put_nowait(json.dumps({"event_id": self.server.next_event_id(), **event}))

    async def close(self):
        self.state = State.CLOSED
        self.messages.put_nowait(None)

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        message = await self.messages.get()
        if message is None:
            raise StopAsyncIteration
        if isinstance(message, Exception):
            raise message
        return message


class FakeRealtimeServer:
    """A fake realtime API server.

    Args:
        module: The service module whose ``websocket_connect`` is replaced.
        greeting: Server events sent as soon as a service connects.
        answers: Server events to send when the service sends a client
            event, by client event type.
    """

    def __init__(
        self,
        module: str = OPENAI_REALTIME,
        *,
        greeting: Sequence[dict[str, Any]] = (),
        answers: dict[str, list[dict[str, Any]]] | None = None,
    ):
        self.module = module
        self.greeting = list(greeting)
        self.answers = answers or {}
        self.connections: list[FakeRealtimeConnection] = []
        self.sent: list[dict[str, Any]] = []
        self._event_ids = itertools.count()

    async def connect(self, uri: str, additional_headers: dict[str, str] | None = None, **kwargs):
        connection = FakeRealtimeConnection(self, uri, additional_headers or {})
        self.connections.append(connection)
        for event in self.greeting:
            connection.receive(event)
        return connection

    def next_event_id(self) -> str:
        return f"evt_{next(self._event_ids)}"

    def receive(self, event: dict[str, Any]):
        """Send a server event on the latest connection."""
        self.connections[-1].receive(event)

    def sent_types(self, *types: str) -> list[str]:
        """The type of every client event sent, only those given when any are."""
        return [e["type"] for e in self.sent if not types or e["type"] in types]

    def events(self, event_type: str) -> list[dict[str, Any]]:
        """Every client event of a type sent."""
        return [e for e in self.sent if e["type"] == event_type]

    @contextmanager
    def serving(self):
        with patch(f"{self.module}.websocket_connect", self.connect):
            yield self


@dataclass
class ServerEventFrame(DataFrame):
    """A server event for the fake server to send to the service."""

    event: dict[str, Any]


class ServerEventSender(FrameProcessor):
    """Has the server send each ServerEventFrame's event once the service passes it on.

    Placed after the service, so the service has handled every earlier frame
    by then.
    """

    def __init__(self, server: FakeRealtimeServer):
        super().__init__(enable_direct_mode=True)
        self.server = server

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, ServerEventFrame):
            self.server.receive(frame.event)
        else:
            await self.push_frame(frame, direction)


async def run_realtime(
    service: FrameProcessor,
    server: FakeRealtimeServer,
    frames: Sequence[Frame],
    *,
    pipeline_params: PipelineParams | None = None,
) -> tuple[list[Frame], list[Frame]]:
    """Run frames through a realtime service connected to the fake server.

    Returns the frames that came out downstream and upstream.
    """
    with server.serving():
        down, up = await run_test(
            Pipeline([service, ServerEventSender(server)]),
            frames_to_send=list(frames),
            pipeline_params=pipeline_params,
        )
    return list(down), list(up)
