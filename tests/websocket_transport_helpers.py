#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Fakes for running the WebSocket transports without a network peer.

``PacingClock`` stands in for the clock a WebSocket output transport paces its
audio with. ``FakeWebSocket`` stands in for the Starlette ``WebSocket`` a
``FastAPIWebsocketTransport`` is built on, and ``FastAPICall`` runs such a
transport in a pipeline, recording the frames its input pushes and the events
it emits.
"""

import asyncio
import contextlib
import types
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any
from unittest.mock import patch

from starlette.websockets import WebSocketState

from pipecat.frames.frames import EndFrame, Frame, PipelineFlushFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker, WorkerParams
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams, FastAPIWebsocketTransport
from pipecat.utils.asyncio.task_manager import TaskManager

WAIT_TIMEOUT_SECS = 5

DISCONNECT = {"type": "websocket.disconnect"}


async def wait_until(predicate: Callable[[], Any], what: str):
    """Wait for ``predicate`` to hold, failing the test if it doesn't in time."""
    try:
        async with asyncio.timeout(WAIT_TIMEOUT_SECS):
            while not predicate():
                await asyncio.sleep(0.01)
    except TimeoutError:
        raise AssertionError(f"timed out waiting for {what}") from None


class PacingClock:
    """A fake clock for the audio pacing of a WebSocket output transport.

    ``patching()`` replaces the transport module's ``time`` and ``asyncio``, so
    every sleep in that module is recorded and moves the clock forward at once.
    """

    def __init__(self):
        self.now = 0.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    async def sleep(self, delay: float, *args, **kwargs):
        self.sleeps.append(delay)
        self.now += delay
        await asyncio.sleep(0)

    @contextlib.contextmanager
    def patching(self, module: str) -> Iterator["PacingClock"]:
        """Make the transport module ``module`` keep time on this clock."""
        fake_asyncio = types.SimpleNamespace(**vars(asyncio))
        fake_asyncio.sleep = self.sleep
        with (
            patch(f"{module}.time", types.SimpleNamespace(monotonic=self.monotonic)),
            patch(f"{module}.asyncio", fake_asyncio),
        ):
            yield self


def binary(data: bytes) -> dict:
    """A Starlette receive message carrying ``data`` as bytes."""
    return {"type": "websocket.receive", "bytes": data, "text": None}


def text(data: str) -> dict:
    """A Starlette receive message carrying ``data`` as text."""
    return {"type": "websocket.receive", "bytes": None, "text": data}


class FakeWebSocket:
    """Stands in for Starlette's ``WebSocket`` on an accepted connection.

    It hands out the messages given to ``deliver()`` and records what is sent.
    Its state follows Starlette's: reading the peer's disconnect marks the
    client side disconnected, and a failed send or a close marks the
    application side disconnected.

    Args:
        send_error: Exception every send raises, after marking the application
            side disconnected; when None sends succeed.
        close_error: Exception ``close()`` raises; when None it succeeds.
        hold_close: Whether ``close()`` waits until ``release_close()``, like a
            peer that never acknowledges the close handshake.
    """

    def __init__(
        self,
        *,
        send_error: Exception | None = None,
        close_error: Exception | None = None,
        hold_close: bool = False,
    ):
        self.headers: dict[str, str] = {}
        self.client_state = WebSocketState.CONNECTED
        self.application_state = WebSocketState.CONNECTED
        self.send_error = send_error
        self.close_error = close_error
        self.close_released = asyncio.Event()
        if not hold_close:
            self.close_released.set()
        self.inbox: asyncio.Queue[dict] = asyncio.Queue()
        self.sent: list[str | bytes] = []
        self.send_attempts = 0
        self.close_calls = 0
        self.closed = asyncio.Event()

    def deliver(self, *messages: dict):
        """Queue messages for the transport to receive."""
        for message in messages:
            self.inbox.put_nowait(message)

    def release_close(self):
        """Let a held ``close()`` complete."""
        self.close_released.set()

    async def receive(self) -> dict:
        message = await self.inbox.get()
        if message["type"] == "websocket.disconnect":
            self.client_state = WebSocketState.DISCONNECTED
        return message

    async def send_bytes(self, data: bytes):
        await self.send(data)

    async def send_text(self, data: str):
        await self.send(data)

    async def send(self, data: str | bytes):
        self.send_attempts += 1
        if self.application_state == WebSocketState.DISCONNECTED:
            raise RuntimeError('Cannot call "send" once a close message has been sent.')
        if self.send_error:
            self.application_state = WebSocketState.DISCONNECTED
            raise self.send_error
        self.sent.append(data)

    async def close(self, code: int = 1000):
        self.close_calls += 1
        try:
            await self.close_released.wait()
            self.application_state = WebSocketState.DISCONNECTED
            if self.close_error:
                raise self.close_error
        finally:
            self.closed.set()


class FrameCollector(FrameProcessor):
    """Records the frames that pass through it downstream, but flush probes."""

    def __init__(self):
        super().__init__()
        self.frames: list[Frame] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM and not isinstance(frame, PipelineFlushFrame):
            self.frames.append(frame)
        await self.push_frame(frame, direction)

    def of_type(self, frame_type: type[Frame]) -> list[Frame]:
        return [f for f in self.frames if isinstance(f, frame_type)]


class FastAPICall:
    """Runs a ``FastAPIWebsocketTransport`` on a ``FakeWebSocket`` in a pipeline.

    The pipeline is the transport's input, a collector of the frames it pushes
    downstream and the transport's output.

    Args:
        websocket: The connection the transport is built on.
        audio_in_sample_rate: The pipeline's input sample rate.
        **params: ``FastAPIWebsocketParams`` fields.
    """

    def __init__(
        self,
        websocket: FakeWebSocket | None = None,
        *,
        audio_in_sample_rate: int = 16000,
        **params,
    ):
        self.websocket = websocket or FakeWebSocket()
        self.transport = FastAPIWebsocketTransport(
            self.websocket,  # pyright: ignore[reportArgumentType]
            FastAPIWebsocketParams(**params),
        )
        self.downstream = FrameCollector()
        self.worker = PipelineWorker(
            Pipeline([self.transport.input(), self.downstream, self.transport.output()]),
            params=PipelineParams(audio_in_sample_rate=audio_in_sample_rate),
            enable_rtvi=False,
            cancel_on_idle_timeout=False,
        )
        self.events: list[str] = []
        self.run_task: asyncio.Task | None = None

        for name in ("on_client_connected", "on_client_disconnected"):

            async def handler(transport, websocket, name=name):
                self.events.append(name)

            self.transport.add_event_handler(name, handler)

    async def send(self, *frames: Frame):
        """Queue frames and wait until the pipeline has processed them."""
        for frame in frames:
            await self.worker.queue_frame(frame)
        assert await self.worker.flush_pipeline(), "the pipeline did not drain"

    async def wait_for_disconnect(self):
        """Wait until the transport reports the client disconnected."""
        await wait_until(
            lambda: "on_client_disconnected" in self.events, "the client to disconnect"
        )

    async def end(self):
        """End the pipeline and wait for it to finish."""
        assert self.run_task
        await self.worker.queue_frame(EndFrame())
        await asyncio.wait_for(self.run_task, WAIT_TIMEOUT_SECS)

    @contextlib.asynccontextmanager
    async def running(self) -> AsyncIterator["FastAPICall"]:
        """Run the pipeline in the background, cancelling it on the way out."""
        started = asyncio.Event()

        @self.worker.event_handler("on_pipeline_started")
        async def on_pipeline_started(worker, frame):
            started.set()

        self.run_task = asyncio.create_task(
            self.worker.run(WorkerParams(task_manager=TaskManager()))
        )
        try:
            await asyncio.wait_for(started.wait(), WAIT_TIMEOUT_SECS)
            yield self
        finally:
            if not self.run_task.done():
                await self.worker.cancel()
            await self.run_task
