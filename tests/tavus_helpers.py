#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Fakes for running Tavus's transport client without Tavus or a Daily room.

``tavus_fakes()`` patches in ``FakeTavusApi`` for the Tavus API and
``FakeDailyClient`` for the Daily transport client the Tavus client joins the
room with, recording what each is asked to do. ``PipelineRun`` runs processors
in a real pipeline and records the frames that leave it.
"""

import asyncio
import base64
import contextlib
import time
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass
from typing import Any
from unittest.mock import patch

from pipecat.frames.frames import (
    EndFrame,
    Frame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
    PipelineFlushFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker, WorkerParams
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.utils.asyncio.task_manager import TaskManager

ROOM_URL = "https://example.daily.co/room"

CONVERSATION_ID = "conversation"

PERSONA_NAME = "Replica"

OUT_SAMPLE_RATE = 24000

WAIT_TIMEOUT_SECS = 5


async def wait_until(predicate: Callable[[], Any], what: str):
    """Wait for ``predicate`` to hold, failing the test if it doesn't in time."""
    try:
        async with asyncio.timeout(WAIT_TIMEOUT_SECS):
            while not predicate():
                await asyncio.sleep(0.01)
    except TimeoutError:
        raise AssertionError(f"timed out waiting for {what}") from None


@dataclass
class SentMessage:
    """An app message frame the Daily client sent, and the ``time.monotonic()`` it was sent at."""

    frame: OutputTransportMessageFrame | OutputTransportMessageUrgentFrame
    sent_at: float

    @property
    def message(self) -> dict:
        """The message the frame carries."""
        return self.frame.message


class FakeDailyClient:
    """Stands in for the ``DailyTransportClient`` the Tavus client joins the room with.

    Args:
        room_url: The room to join.
        token: The meeting token.
        bot_name: The bot's name in the room.
        params: The Daily parameters.
        callbacks: The Daily event callbacks.
        transport_name: The transport's name.
    """

    def __init__(self, room_url, token, bot_name, params, callbacks, transport_name):
        self.room_url = room_url
        self.bot_name = bot_name
        self.callbacks = callbacks
        self.calls: list[str] = []
        self.sent: list[SentMessage] = []
        self.out_sample_rate = OUT_SAMPLE_RATE
        self.in_sample_rate = 16000

    async def setup(self, setup):
        self.calls.append("setup")

    async def join(self):
        self.calls.append("join")

    async def leave(self):
        self.calls.append("leave")

    async def cleanup(self):
        self.calls.append("cleanup")

    async def send_message(self, frame):
        self.sent.append(SentMessage(frame, time.monotonic()))

    def messages(self, event_type: str) -> list[SentMessage]:
        """The app messages sent with ``event_type``."""
        return [sent for sent in self.sent if sent.message["event_type"] == event_type]

    def emotions(self) -> list[str]:
        """The emotions the replica was set to, in order."""
        return [
            sent.message["properties"]["emotion"]
            for sent in self.messages("conversation.set_emotion")
        ]

    def echoes(self) -> list[dict]:
        """The properties of each ``conversation.echo`` message, its audio decoded."""
        return [
            {
                **sent.message["properties"],
                "audio": base64.b64decode(sent.message["properties"]["audio"]),
            }
            for sent in self.messages("conversation.echo")
        ]


class FakeTavusApi:
    """Stands in for ``TavusApi``, recording the conversations it creates and ends.

    Args:
        api_key: The Tavus API key.
        session: The HTTP session.
    """

    def __init__(self, api_key, session):
        self.created: list[tuple[str, str]] = []
        self.ended: list[str] = []

    async def create_conversation(self, replica_id: str, persona_id: str) -> dict:
        # A real request yields, so concurrent callers interleave here.
        await asyncio.sleep(0)
        self.created.append((replica_id, persona_id))
        return {"conversation_id": CONVERSATION_ID, "conversation_url": ROOM_URL}

    async def end_conversation(self, conversation_id: str):
        self.ended.append(conversation_id)

    async def get_persona_name(self, persona_id: str) -> str:
        return PERSONA_NAME


class TavusFakes:
    """The fake Tavus APIs and Daily clients built while ``tavus_fakes()`` is active."""

    def __init__(self):
        self.apis: list[FakeTavusApi] = []
        self.daily_clients: list[FakeDailyClient] = []

    @property
    def api(self) -> FakeTavusApi:
        """The only Tavus API built."""
        (api,) = self.apis
        return api

    @property
    def daily(self) -> FakeDailyClient:
        """The only Daily client built."""
        (daily,) = self.daily_clients
        return daily

    def create_api(self, *args, **kwargs) -> FakeTavusApi:
        api = FakeTavusApi(*args, **kwargs)
        self.apis.append(api)
        return api

    def create_daily(self, *args, **kwargs) -> FakeDailyClient:
        daily = FakeDailyClient(*args, **kwargs)
        self.daily_clients.append(daily)
        return daily


@contextlib.contextmanager
def tavus_fakes() -> Iterator[TavusFakes]:
    """Build Tavus clients on a fake Tavus API and a fake Daily client.

    An utterance ends only when the client is told it has, never on the
    fallback timeout.
    """
    fakes = TavusFakes()
    with (
        patch("pipecat.transports.tavus.transport.BOT_VAD_STOP_FALLBACK_SECS", 60),
        patch("pipecat.transports.tavus.transport.TavusApi", new=fakes.create_api),
        patch("pipecat.transports.tavus.transport.DailyTransportClient", new=fakes.create_daily),
    ):
        yield fakes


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


class PipelineRun:
    """Runs processors in a pipeline, recording the frames that leave each end.

    Args:
        *processors: The processors, in pipeline order.
    """

    def __init__(self, *processors: FrameProcessor):
        self.upstream = FrameCollector(FrameDirection.UPSTREAM)
        self.downstream = FrameCollector(FrameDirection.DOWNSTREAM)
        self.worker = PipelineWorker(
            Pipeline([self.upstream, *processors, self.downstream]),
            enable_rtvi=False,
            cancel_on_idle_timeout=False,
        )
        self.run_task: asyncio.Task | None = None

    async def send(self, *frames: Frame):
        """Queue frames and wait until the pipeline has processed them."""
        for frame in frames:
            await self.worker.queue_frame(frame)
        assert await self.worker.flush_pipeline(), "the pipeline did not drain"

    async def end(self):
        """End the pipeline and wait for it to finish."""
        assert self.run_task
        await self.worker.queue_frame(EndFrame())
        await asyncio.wait_for(self.run_task, WAIT_TIMEOUT_SECS)

    @contextlib.asynccontextmanager
    async def running(self) -> AsyncIterator["PipelineRun"]:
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
