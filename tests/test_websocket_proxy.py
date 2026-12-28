#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The WebSocket proxies forward bus messages between a local and a remote worker.

Each proxy runs on a real bus. Its connection is a fake that records what the
proxy sends and plays back what the remote side sends, and a recorder on the
bus collects what the proxy puts on it.
"""

import asyncio
import contextlib
from collections.abc import AsyncIterator
from unittest.mock import MagicMock, patch

import pytest
from starlette.websockets import WebSocketDisconnect, WebSocketState

from pipecat.bus import AsyncQueueBus, BusAddWorkerMessage, BusDataMessage, BusMessage
from pipecat.bus.serializers import JSONMessageSerializer
from pipecat.bus.subscriber import BusSubscriber
from pipecat.registry import WorkerRegistry
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.workers.base_worker import BaseWorker
from pipecat.workers.proxy.websocket.client import WebSocketProxyClient
from pipecat.workers.proxy.websocket.server import WebSocketProxyServer
from pipecat.workers.runner import WorkerRunner
from tests.websocket_transport_helpers import wait_until

SERIALIZER = JSONMessageSerializer()


class FakeClientConnection:
    """Stands in for the ``websockets`` connection the client proxy opens."""

    def __init__(self):
        self.sent: list[bytes] = []
        self.closed = False
        self.incoming: asyncio.Queue[bytes | None] = asyncio.Queue()

    def deliver(self, message: BusMessage):
        """Send ``message`` to the proxy, as the remote side would."""
        self.incoming.put_nowait(SERIALIZER.serialize(message))

    async def send(self, data: bytes):
        self.sent.append(data)

    async def close(self):
        self.closed = True
        self.incoming.put_nowait(None)

    def __aiter__(self):
        return self

    async def __anext__(self) -> bytes:
        data = await self.incoming.get()
        if data is None:
            raise StopAsyncIteration
        return data


class FakeServerConnection:
    """Stands in for the accepted Starlette ``WebSocket`` the server proxy is given."""

    def __init__(self):
        self.sent: list[bytes] = []
        self.client_state = WebSocketState.CONNECTED
        self.incoming: asyncio.Queue[bytes | None] = asyncio.Queue()

    def deliver(self, message: BusMessage):
        """Send ``message`` to the proxy, as the remote client would."""
        self.incoming.put_nowait(SERIALIZER.serialize(message))

    @property
    def closed(self) -> bool:
        return self.client_state == WebSocketState.DISCONNECTED

    async def send_bytes(self, data: bytes):
        self.sent.append(data)

    async def receive_bytes(self) -> bytes:
        data = await self.incoming.get()
        if data is None:
            raise WebSocketDisconnect()
        return data

    async def close(self):
        self.client_state = WebSocketState.DISCONNECTED
        self.incoming.put_nowait(None)


class BusRecorder(BusSubscriber):
    """Records the plain data messages put on the bus."""

    def __init__(self):
        self.messages: list[BusMessage] = []

    @property
    def name(self) -> str:
        return "recorder"

    async def on_bus_message(self, message: BusMessage):
        if type(message) is BusDataMessage:
            self.messages.append(message)


def _addressing(messages: list[BusMessage]) -> list[tuple[str, str, str | None]]:
    return [(type(m).__name__, m.source, m.target) for m in messages]


def _sent(connection: FakeClientConnection | FakeServerConnection) -> list[tuple]:
    return _addressing([SERIALIZER.deserialize(data) for data in connection.sent])


@contextlib.asynccontextmanager
async def _running(worker: BaseWorker) -> AsyncIterator[tuple[AsyncQueueBus, BusRecorder]]:
    """Run ``worker`` on a started bus, with a recorder subscribed."""
    task_manager = TaskManager()
    bus = AsyncQueueBus()
    await bus.setup(task_manager)
    recorder = BusRecorder()
    await bus.subscribe(recorder)
    runner = WorkerRunner(bus=bus, handle_sigint=False)
    registry = WorkerRegistry(runner_name="test-runner")
    await worker.attach(registry=registry, bus=bus, worker_runner=runner)
    await worker.setup(task_manager)
    await bus.start()
    await worker.start()
    try:
        yield bus, recorder
    finally:
        await worker.stop()
        await bus.stop()


@contextlib.asynccontextmanager
async def _client_proxy() -> AsyncIterator[tuple[FakeClientConnection, AsyncQueueBus, BusRecorder]]:
    """A client proxy for remote worker "worker" and local worker "voice"."""
    connection = FakeClientConnection()
    connects = []

    async def connect(url, **kwargs):
        connects.append((url, kwargs))
        return connection

    worker = WebSocketProxyClient(
        "proxy",
        url="ws://fake",
        remote_worker_name="worker",
        local_worker_name="voice",
        serializer=SERIALIZER,
        active=True,
    )
    with patch("pipecat.workers.proxy.websocket.client.connect", connect):
        async with _running(worker) as (bus, recorder):
            assert connects == [("ws://fake", {"additional_headers": {}})]
            yield connection, bus, recorder
    assert connection.closed


@contextlib.asynccontextmanager
async def _server_proxy() -> AsyncIterator[tuple[FakeServerConnection, AsyncQueueBus, BusRecorder]]:
    """A server proxy for local worker "worker" and remote worker "voice"."""
    connection = FakeServerConnection()
    worker = WebSocketProxyServer(
        "gateway",
        websocket=connection,  # pyright: ignore[reportArgumentType]
        worker_name="worker",
        remote_worker_name="voice",
        serializer=SERIALIZER,
    )
    async with _running(worker) as (bus, recorder):
        yield connection, bus, recorder
    assert connection.closed


def _add_worker_message(source: str, target: str) -> BusAddWorkerMessage:
    stub = MagicMock(spec=BaseWorker)
    stub.name = "child"
    return BusAddWorkerMessage(source=source, target=target, worker=stub)


@pytest.mark.asyncio
async def test_client_forwards_messages_targeted_at_the_remote_worker():
    async with _client_proxy() as (connection, bus, recorder):
        await bus.send(BusDataMessage(source="voice", target="worker"))

        await wait_until(lambda: connection.sent, "the message to be forwarded")

    assert _sent(connection) == [("BusDataMessage", "voice", "worker")]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "skipped",
    [
        BusDataMessage(source="voice", target="other_task"),
        BusDataMessage(source="voice"),
        _add_worker_message("parent", "worker"),
    ],
    ids=["other-target", "broadcast", "local"],
)
async def test_client_forwards_nothing_else(skipped):
    async with _client_proxy() as (connection, bus, recorder):
        await bus.send(skipped)
        # Delivered after the skipped message, so once it is forwarded the
        # skipped one has been handled.
        await bus.send(BusDataMessage(source="voice", target="worker"))

        await wait_until(lambda: connection.sent, "the next message to be forwarded")

    assert _sent(connection) == [("BusDataMessage", "voice", "worker")]


@pytest.mark.asyncio
async def test_client_puts_inbound_messages_for_the_local_worker_on_the_bus():
    async with _client_proxy() as (connection, bus, recorder):
        connection.deliver(BusDataMessage(source="worker", target="voice"))

        await wait_until(lambda: recorder.messages, "the message on the bus")

    assert _addressing(recorder.messages) == [("BusDataMessage", "worker", "voice")]
    assert connection.sent == []


@pytest.mark.asyncio
async def test_client_drops_inbound_messages_for_other_workers():
    async with _client_proxy() as (connection, bus, recorder):
        connection.deliver(BusDataMessage(source="worker", target="other_task"))
        connection.deliver(BusDataMessage(source="worker", target="voice"))

        await wait_until(lambda: recorder.messages, "the next message on the bus")

    assert _addressing(recorder.messages) == [("BusDataMessage", "worker", "voice")]


@pytest.mark.asyncio
async def test_server_forwards_messages_from_the_local_worker():
    async with _server_proxy() as (connection, bus, recorder):
        await bus.send(BusDataMessage(source="worker", target="voice"))

        await wait_until(lambda: connection.sent, "the message to be forwarded")

    assert _sent(connection) == [("BusDataMessage", "worker", "voice")]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "skipped",
    [
        BusDataMessage(source="other_task", target="voice"),
        BusDataMessage(source="worker", target="other_task"),
        _add_worker_message("worker", "voice"),
    ],
    ids=["other-source", "other-target", "local"],
)
async def test_server_forwards_nothing_else(skipped):
    async with _server_proxy() as (connection, bus, recorder):
        await bus.send(skipped)
        # Delivered after the skipped message, so once it is forwarded the
        # skipped one has been handled.
        await bus.send(BusDataMessage(source="worker", target="voice"))

        await wait_until(lambda: connection.sent, "the next message to be forwarded")

    assert _sent(connection) == [("BusDataMessage", "worker", "voice")]


@pytest.mark.asyncio
async def test_server_puts_inbound_messages_for_the_local_worker_on_the_bus():
    async with _server_proxy() as (connection, bus, recorder):
        connection.deliver(BusDataMessage(source="voice", target="worker"))

        await wait_until(lambda: recorder.messages, "the message on the bus")

    assert _addressing(recorder.messages) == [("BusDataMessage", "voice", "worker")]
    assert connection.sent == []


@pytest.mark.asyncio
async def test_server_drops_inbound_messages_for_other_workers():
    async with _server_proxy() as (connection, bus, recorder):
        connection.deliver(BusDataMessage(source="voice", target="other_task"))
        connection.deliver(BusDataMessage(source="voice", target="worker"))

        await wait_until(lambda: recorder.messages, "the next message on the bus")

    assert _addressing(recorder.messages) == [("BusDataMessage", "voice", "worker")]
