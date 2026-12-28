#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A fake daily-python call client for running DailyTransport without a room.

``FakeCallClient`` stands in for daily-python's ``CallClient``: it records every
call the transport makes, completes each one from another thread with a result
the test can choose, and fires Daily's events from another thread, as
daily-python does. ``DailyCall`` runs a ``DailyTransport`` built on it in a
pipeline, recording the frames the transport pushes and the events it emits.
"""

import asyncio
import contextlib
import copy
import threading
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import patch

from pipecat.frames.frames import EndFrame, ErrorFrame, Frame, PipelineFlushFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker, WorkerParams
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.transports.daily.transport import DailyParams, DailyTransport
from pipecat.utils.asyncio.task_manager import TaskManager

ROOM_URL = "https://mock.daily.co/mock"

WAIT_TIMEOUT_SECS = 5

# What daily-python's join completes with.
JOIN_DATA = {"participants": {"local": {"id": "bot-id"}}, "meetingSession": {"id": "meeting"}}


async def wait_until(predicate: Callable[[], bool], what: str):
    """Wait for ``predicate`` to hold, failing the test if it doesn't in time."""
    try:
        async with asyncio.timeout(WAIT_TIMEOUT_SECS):
            while not predicate():
                await asyncio.sleep(0.01)
    except TimeoutError:
        raise AssertionError(f"timed out waiting for {what}") from None


@dataclass
class Call:
    """A call the transport made on the call client."""

    name: str
    args: tuple
    kwargs: dict


@dataclass
class FakeCallClient:
    """Stands in for daily-python's ``CallClient``.

    Any method the transport calls is recorded. A call that takes a completion
    is completed from another thread with the next result given to
    ``respond()``, or else with a success. A blocked method never completes,
    and events set with ``fire_during()`` are fired before its completion.

    Parameters:
        event_handler: The transport's Daily event handler.
    """

    event_handler: Any
    calls: list[Call] = field(default_factory=list)
    blocked: set[str] = field(default_factory=set)
    results: dict[str, list[tuple]] = field(default_factory=dict)
    events: dict[str, list[tuple]] = field(default_factory=dict)

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)

        def call(*args, completion=None, **kwargs):
            # A copy, since the transport may change a list it passed later on.
            self.calls.append(Call(name, copy.deepcopy(args), kwargs))
            if completion and name not in self.blocked:
                events = self.events.pop(name, [])
                result = self.next_result(name)
                threading.Thread(target=self.complete, args=(events, completion, result)).start()

        return call

    def calls_to(self, name: str) -> list[Call]:
        """The calls the transport made to ``name``, in order."""
        return [call for call in self.calls if call.name == name]

    def sent_messages(self) -> list[Any]:
        """The app messages the transport sent."""
        return [call.args[0] for call in self.calls_to("send_app_message")]

    def respond(self, name: str, *results: tuple):
        """Complete the next calls to ``name`` with ``results``, one each."""
        self.results.setdefault(name, []).extend(results)

    def fire_during(self, name: str, event: str, *args):
        """Fire ``event`` while the next call to ``name`` completes."""
        self.events.setdefault(name, []).append((event, *args))

    async def fire(self, event: str, *args):
        """Fire a Daily event, from another thread as daily-python does."""
        await asyncio.to_thread(getattr(self.event_handler, event), *args)

    def next_result(self, name: str) -> tuple:
        """The arguments the next call to ``name`` completes with."""
        if self.results.get(name):
            return self.results[name].pop(0)
        if name == "join":
            return (JOIN_DATA, None)
        return (None,)

    def complete(self, events: list[tuple], completion: Callable, result: tuple):
        """Fire ``events``, then complete a call with ``result``."""
        for event, *args in events:
            getattr(self.event_handler, event)(*args)
        completion(*result)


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


class DailyCall:
    """Runs a ``DailyTransport`` on a ``FakeCallClient`` in a pipeline.

    The pipeline is the transport's input, a collector of the frames it pushes
    downstream, ``processors`` and the transport's output, behind a collector of
    the frames pushed upstream.

    Args:
        processors: Processors to place between the input and the output.
        worker_kwargs: Arguments for the ``PipelineWorker``.
        **params: ``DailyParams`` fields.
    """

    def __init__(
        self,
        *,
        processors: list[FrameProcessor] | None = None,
        worker_kwargs: dict | None = None,
        **params,
    ):
        self.client: FakeCallClient | None = None
        with (
            patch("pipecat.transports.daily.transport.Daily"),
            patch("pipecat.transports.daily.transport.CallClient", side_effect=self.create_client),
        ):
            self.transport = DailyTransport(ROOM_URL, "token", "bot", params=DailyParams(**params))
        self.upstream = FrameCollector(FrameDirection.UPSTREAM)
        self.downstream = FrameCollector(FrameDirection.DOWNSTREAM)
        worker_kwargs = {
            "enable_rtvi": False,
            "cancel_on_idle_timeout": False,
            **(worker_kwargs or {}),
        }
        self.worker = PipelineWorker(
            Pipeline(
                [
                    self.upstream,
                    self.transport.input(),
                    self.downstream,
                    *(processors or []),
                    self.transport.output(),
                ]
            ),
            **worker_kwargs,
        )
        self.events: list[tuple[str, tuple]] = []
        self.settled: set[str] = set()
        self.run_task: asyncio.Task | None = None

        @self.transport.event_handler("on_recording_stopped")
        async def on_recording_stopped(transport, stream_id):
            self.settled.add(stream_id)

    @property
    def call_client(self) -> FakeCallClient:
        assert self.client
        return self.client

    def create_client(self, event_handler) -> FakeCallClient:
        self.client = FakeCallClient(event_handler)
        return self.client

    def record(self, *names: str):
        """Record the transport's ``names`` events, with their arguments, in ``events``."""
        for name in names:

            async def handler(transport, *args, name=name):
                self.events.append((name, args))

            self.transport.add_event_handler(name, handler)

    def recorded(self, name: str) -> list[tuple]:
        """The arguments of each recorded ``name`` event."""
        return [args for event, args in self.events if event == name]

    def errors(self) -> list[str]:
        """The errors pushed upstream."""
        return [frame.error for frame in self.upstream.of_type(ErrorFrame)]

    async def fire(self, event: str, *args):
        """Fire a Daily event on the transport's call client."""
        await self.call_client.fire(event, *args)

    async def settle(self):
        """Wait until the transport has handled every Daily event fired so far."""
        marker = f"settle-{len(self.settled)}"
        await self.fire("on_recording_stopped", marker)
        await wait_until(lambda: marker in self.settled, "the Daily events to be handled")

    async def send(self, *frames: Frame):
        """Queue frames and wait until the pipeline has processed them."""
        for frame in frames:
            await self.worker.queue_frame(frame)
        assert await self.worker.flush_pipeline(), "the pipeline did not drain"

    async def end(self):
        """End the pipeline, which leaves the room, and wait for it to finish."""
        assert self.run_task
        await self.worker.queue_frame(EndFrame())
        await asyncio.wait_for(self.run_task, WAIT_TIMEOUT_SECS)

    @contextlib.asynccontextmanager
    async def running(self) -> AsyncIterator["DailyCall"]:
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
