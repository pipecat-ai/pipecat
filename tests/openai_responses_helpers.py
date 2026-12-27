#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Fakes and frame readers for testing the OpenAI Responses API services."""

import asyncio
import json
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from websockets.protocol import State

from pipecat.frames.frames import (
    ErrorFrame,
    FunctionCallsStartedFrame,
    LLMTextFrame,
    MetricsFrame,
)
from pipecat.metrics.metrics import LLMTokenUsage, LLMUsageMetricsData
from pipecat.pipeline.worker import PipelineParams
from pipecat.services.llm_service import FunctionCallFromLLM


class FakeEventStream:
    """A streamed Responses API reply that yields the given events."""

    def __init__(self, events):
        self.events = list(events)
        self.closed = False

    async def __aiter__(self):
        for event in self.events:
            yield event

    async def close(self):
        self.closed = True


class FakeResponsesClient:
    """Stands in for the ``AsyncOpenAI`` client a Responses service creates.

    Each ``responses.create()`` call is recorded and answered with the next
    reply: a list of events is streamed back, an exception is raised, an async
    function is awaited with the request, and anything else is returned as is.
    """

    def __init__(self, *replies):
        self.requests: list[dict] = []
        self.replies = list(replies)
        self.closed = False
        self.responses = SimpleNamespace(create=self.create_response)

    async def create_response(self, **params):
        self.requests.append(params)
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        if isinstance(reply, list):
            return FakeEventStream(reply)
        if callable(reply):
            return await reply(**params)
        return reply

    async def close(self):
        self.closed = True


@contextmanager
def fake_responses_client(*replies) -> Iterator[FakeResponsesClient]:
    """Have the Responses services created inside the block use a fake client."""
    client = FakeResponsesClient(*replies)
    with patch("pipecat.services.openai.responses.llm.AsyncOpenAI", return_value=client):
        yield client


class FakeResponsesWebsocket:
    """A Responses API WebSocket connection that answers with scripted events.

    Each ``response.create`` sent is answered with the next reply, a list whose
    items are delivered by ``recv()`` in order: a dict is sent as a server
    event, a number stalls for that many seconds and an exception is raised.
    An event goes on the lane (``stream_id``) the request named unless it
    names a lane of its own. With no reply left, ``recv()`` waits forever.
    """

    def __init__(self, *replies: list[Any]):
        self.state = State.OPEN
        self.uri: str | None = None
        self.headers: dict | None = None
        self.sent: list[dict] = []
        self.replies = list(replies)
        self.incoming: asyncio.Queue = asyncio.Queue()

    @property
    def closed(self) -> bool:
        """Whether the service closed this connection."""
        return self.state is State.CLOSED

    @property
    def requests(self) -> list[dict]:
        """The ``response.create`` requests sent over this connection."""
        return [message for message in self.sent if message.get("type") == "response.create"]

    async def send(self, message: str):
        request = json.loads(message)
        self.sent.append(request)
        if request.get("type") == "response.create" and self.replies:
            lane = request.get("stream_id")
            for item in self.replies.pop(0):
                if isinstance(item, dict) and lane and "stream_id" not in item:
                    item = {**item, "stream_id": lane}
                self.incoming.put_nowait(item)

    async def recv(self) -> str:
        while True:
            item = await self.incoming.get()
            if isinstance(item, BaseException):
                raise item
            if isinstance(item, (int, float)):
                await asyncio.sleep(item)
                continue
            return json.dumps(item)

    async def ping(self):
        pass

    async def close(self):
        self.state = State.CLOSED


@contextmanager
def fake_responses_websocket(
    *connections: FakeResponsesWebsocket | Exception,
) -> Iterator[list[FakeResponsesWebsocket]]:
    """Answer the WebSocket connections opened inside the block with fakes.

    Each connection opened is the next one given, then a new one with no
    replies. An exception given in their place fails that attempt to connect.

    Yields:
        The connections opened, in order.
    """
    pending = list(connections)
    opened: list[FakeResponsesWebsocket] = []

    async def connect(uri, **kwargs):
        connection = pending.pop(0) if pending else FakeResponsesWebsocket()
        if isinstance(connection, Exception):
            raise connection
        connection.uri = uri
        connection.headers = kwargs.get("additional_headers")
        opened.append(connection)
        return connection

    with patch("pipecat.services.websocket_service.websocket_connect", side_effect=connect):
        yield opened


def usage_metrics_params() -> PipelineParams:
    """Pipeline params that report the token usage of each response."""
    return PipelineParams(enable_metrics=True, enable_usage_metrics=True)


def token_usage(frames) -> list[LLMTokenUsage]:
    """The token usage reported in the given frames' metrics."""
    return [
        data.value
        for frame in frames
        if isinstance(frame, MetricsFrame)
        for data in frame.data
        if isinstance(data, LLMUsageMetricsData)
    ]


def errors(frames) -> list[str]:
    """The errors among the given frames."""
    return [frame.error for frame in frames if isinstance(frame, ErrorFrame)]


def texts(frames) -> list[str]:
    """The text the LLM produced among the given frames."""
    return [frame.text for frame in frames if isinstance(frame, LLMTextFrame)]


def function_calls(frames) -> list[FunctionCallFromLLM]:
    """The function calls the LLM started among the given frames."""
    return [
        call
        for frame in frames
        if isinstance(frame, FunctionCallsStartedFrame)
        for call in frame.function_calls
    ]
