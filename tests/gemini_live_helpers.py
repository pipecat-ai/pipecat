#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A fake Gemini Live API for running GeminiLiveLLMService without the network.

``FakeLiveAPI`` stands in for google-genai's ``client.aio.live``: each connect
records its config and opens a ``FakeLiveSession``, which records what the
service sends and delivers the server messages a test gives it. ``LivePipeline``
runs the service in a pipeline between two frame collectors.
"""

import asyncio
import contextlib
from collections.abc import AsyncIterator, Callable
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from google.genai import errors
from google.genai.types import (
    Blob,
    Content,
    LiveConnectConfig,
    LiveServerContent,
    LiveServerMessage,
    Part,
)
from websockets.exceptions import ConnectionClosedError
from websockets.frames import Close

from pipecat.frames.frames import Frame, PipelineFlushFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker, WorkerParams
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.google.gemini_live.llm import GeminiLiveLLMService
from pipecat.utils.asyncio.task_manager import TaskManager

WAIT_TIMEOUT_SECS = 5

# A short chunk of bot audio, which starts a bot reply (TTSStartedFrame).
BOT_AUDIO = LiveServerMessage(
    server_content=LiveServerContent(
        model_turn=Content(
            parts=[Part(inline_data=Blob(data=b"\0\0" * 2400, mime_type="audio/pcm;rate=24000"))]
        )
    )
)


def api_error(code: int, reason: str) -> errors.APIError:
    """What google-genai raises when the Live socket closes with ``code``."""
    try:
        errors.APIError.raise_error(code, reason, None)
    except errors.APIError as e:
        return e
    raise AssertionError("APIError.raise_error did not raise")


def connection_dropped() -> errors.APIError:
    """What google-genai raises when the server ends a session with an error."""
    return api_error(1011, "Internal error encountered.")


def connection_closed() -> ConnectionClosedError:
    """What websockets raises when sending on a socket the server closed."""
    return ConnectionClosedError(Close(1011, "internal error"), None)


async def wait_until(predicate: Callable[[], bool], what: str):
    """Wait for ``predicate`` to hold, failing the test if it doesn't in time."""
    try:
        async with asyncio.timeout(WAIT_TIMEOUT_SECS):
            while not predicate():
                await asyncio.sleep(0.01)
    except TimeoutError:
        raise AssertionError(f"timed out waiting for {what}") from None


@contextlib.contextmanager
def shortened_sleeps(seconds: float, to: float):
    """Make every ``asyncio.sleep(seconds)`` inside the block last ``to`` instead."""
    sleep = asyncio.sleep

    async def short_sleep(delay, *args, **kwargs):
        return await sleep(to if delay == seconds else delay, *args, **kwargs)

    with patch("asyncio.sleep", short_sleep):
        yield


class FakeLiveSession:
    """A Live session that records sends and delivers the messages it is given.

    Args:
        send_error: Exception every send raises; when None sends succeed.
        hold_sends: Whether a send waits until the session is closed and then
            raises, like a send in flight on a socket that goes away.
    """

    def __init__(self, *, send_error: Exception | None = None, hold_sends: bool = False):
        self.sent: list[tuple[str, dict[str, Any]]] = []
        self.receiving = asyncio.Event()
        self.closed = asyncio.Event()
        self.send_error = send_error
        self.hold_sends = hold_sends
        self.inbox: asyncio.Queue[LiveServerMessage | Exception] = asyncio.Queue()
        self.waiting = asyncio.Event()

    def deliver(self, *items: LiveServerMessage | Exception):
        """Queue server messages; an exception ends the session with that error."""
        self.waiting.clear()
        for item in items:
            self.inbox.put_nowait(item)

    async def handled(self):
        """Wait until the service has handled every message delivered so far."""
        try:
            await asyncio.wait_for(self.waiting.wait(), WAIT_TIMEOUT_SECS)
        except TimeoutError:
            raise AssertionError("timed out waiting for server messages to be handled") from None

    def realtime_inputs(self) -> list[dict[str, Any]]:
        return [kwargs for kind, kwargs in self.sent if kind == "realtime_input"]

    def client_contents(self) -> list[dict[str, Any]]:
        return [kwargs for kind, kwargs in self.sent if kind == "client_content"]

    def context_updates(self) -> list[dict[str, Any]]:
        return [kwargs for kind, kwargs in self.sent if kind == "context_update"]

    async def receive(self):
        self.receiving.set()
        while True:
            if self.inbox.empty():
                self.waiting.set()
            item = await self.inbox.get()
            if isinstance(item, Exception):
                raise item
            yield item

    async def send_client_content(self, **kwargs):
        await self.record("client_content", kwargs)

    async def send_realtime_input(self, **kwargs):
        await self.record("realtime_input", kwargs)

    async def send_tool_response(self, **kwargs):
        await self.record("tool_response", kwargs)

    async def send_context_update(self, **kwargs):
        await self.record("context_update", kwargs)

    async def record(self, kind: str, kwargs: dict[str, Any]):
        self.sent.append((kind, kwargs))
        if self.hold_sends:
            await self.closed.wait()
            raise connection_closed()
        if self.send_error:
            raise self.send_error

    async def close(self):
        self.closed.set()


class FakeLiveAPI:
    """Stands in for google-genai's ``client.aio.live``.

    Args:
        script: Called for each connect attempt (starting at 1), returns the
            session to open or the exception opening it raises. Every attempt
            opens a new ``FakeLiveSession`` when not given.
    """

    def __init__(self, script: Callable[[int], FakeLiveSession | Exception] | None = None):
        self.script = script
        self.attempts = 0
        self.configs: list[LiveConnectConfig] = []
        self.sessions: list[FakeLiveSession] = []

    @property
    def session(self) -> FakeLiveSession:
        """The session opened last."""
        return self.sessions[-1]

    def service(self, **kwargs) -> GeminiLiveLLMService:
        """A service whose client connects to this fake."""
        client = SimpleNamespace(aio=SimpleNamespace(live=self))
        with patch("pipecat.services.google.gemini_live.llm.Client", return_value=client):
            return GeminiLiveLLMService(api_key="test-key", **kwargs)

    async def connected(self, attempts: int = 1):
        """Wait until the service is receiving on the session of connect ``attempts``."""
        await wait_until(
            lambda: (
                len(self.sessions) >= attempts and self.sessions[attempts - 1].receiving.is_set()
            ),
            f"connect {attempts} to open",
        )

    @contextlib.asynccontextmanager
    async def connect(self, *, model: str, config: LiveConnectConfig):
        self.attempts += 1
        self.configs.append(config)
        step = self.script(self.attempts) if self.script else FakeLiveSession()
        if isinstance(step, Exception):
            raise step
        self.sessions.append(step)
        yield step


class FrameCollector(FrameProcessor):
    """Records the frames that pass through it in one direction, but flush probes."""

    def __init__(self, direction: FrameDirection):
        super().__init__()
        self.direction = direction
        self.frames: list[Frame] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if direction == self.direction and not isinstance(frame, PipelineFlushFrame):
            self.frames.append(frame)
        await self.push_frame(frame, direction)

    def of_type(self, frame_type: type[Frame]) -> list[Frame]:
        return [f for f in self.frames if isinstance(f, frame_type)]

    def count(self, frame_type: type[Frame]) -> int:
        return len(self.of_type(frame_type))


class LivePipeline:
    """Runs a service in a pipeline, recording the frames it pushes both ways.

    Args:
        service: The service to run.
        processors: Processors to place after the service.
        **kwargs: Arguments for the ``PipelineWorker``.
    """

    def __init__(
        self,
        service: GeminiLiveLLMService,
        processors: list[FrameProcessor] | None = None,
        **kwargs,
    ):
        self.upstream = FrameCollector(FrameDirection.UPSTREAM)
        self.downstream = FrameCollector(FrameDirection.DOWNSTREAM)
        kwargs.setdefault("cancel_on_idle_timeout", False)
        kwargs.setdefault("enable_rtvi", False)
        self.worker = PipelineWorker(
            Pipeline([self.upstream, service, *(processors or []), self.downstream]), **kwargs
        )

    async def run(self):
        """Run the worker until it ends."""
        await self.worker.run(WorkerParams(task_manager=TaskManager()))

    @contextlib.asynccontextmanager
    async def running(self) -> AsyncIterator["LivePipeline"]:
        """Run the worker in the background, cancelling it on the way out."""
        started = asyncio.Event()

        @self.worker.event_handler("on_pipeline_started")
        async def on_pipeline_started(worker, frame):
            started.set()

        run = asyncio.create_task(self.run())
        try:
            await asyncio.wait_for(started.wait(), WAIT_TIMEOUT_SECS)
            yield self
        finally:
            if not run.done():
                await self.worker.cancel()
            await run

    async def send(self, *frames: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        """Queue frames and wait until the pipeline has processed them.

        Args:
            *frames: The frames to queue.
            direction: The direction the frames travel. Upstream frames enter at
                the end of the pipeline, as frames from an assistant aggregator do.
        """
        for frame in frames:
            await self.worker.queue_frame(frame, direction)
        assert await self.worker.flush_pipeline(), "the pipeline did not drain"
