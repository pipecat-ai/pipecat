#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import itertools
import unittest
from unittest.mock import patch

from pipecat.bus import (
    BusAddWorkerMessage,
    BusDataMessage,
    BusEndMessage,
    BusFrameMessage,
    BusJobRequestMessage,
    BusSubscriber,
)
from pipecat.bus.serializers import JSONMessageSerializer
from pipecat.frames.frames import TextFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.workers.base_worker import BaseWorker

try:
    from pipecat.bus.network.redis import RedisBus
except Exception:
    raise unittest.SkipTest('redis extra not installed (`uv add "pipecat-ai[redis]"`)')

_sub_counter = itertools.count()


def _make_sub(received: list) -> BusSubscriber:
    """Create a BusSubscriber that appends messages to the given list."""
    sub_name = f"test_sub_{next(_sub_counter)}"

    class _Sub(BusSubscriber):
        @property
        def name(self) -> str:
            return sub_name

        async def on_bus_message(self, message):
            received.append(message)

    return _Sub()


class FakePubSub:
    """In-memory fake Redis pub/sub for testing."""

    def __init__(self):
        self._subscriptions: dict[str, asyncio.Queue] = {}
        self.closed = False

    @property
    def channels(self) -> list[str]:
        return list(self._subscriptions)

    async def subscribe(self, channel: str):
        self._subscriptions[channel] = asyncio.Queue()

    async def unsubscribe(self, channel: str):
        self._subscriptions.pop(channel, None)

    async def close(self):
        self.closed = True

    async def listen(self):
        """Yield messages from the subscription queue."""
        # We only support one channel in tests
        channel = next(iter(self._subscriptions))
        queue = self._subscriptions[channel]
        while True:
            msg = await queue.get()
            yield msg

    def inject(self, channel: str, data: bytes):
        """Inject a raw message into the fake pub/sub."""
        if channel in self._subscriptions:
            self._subscriptions[channel].put_nowait(
                {"type": "message", "data": data, "channel": channel}
            )


class FakeRedis:
    """In-memory fake Redis client for testing."""

    def __init__(self):
        self.pubsubs: list[FakePubSub] = []
        self.published: list[tuple[str, bytes]] = []

    def pubsub(self):
        ps = FakePubSub()
        self.pubsubs.append(ps)
        return ps

    async def publish(self, channel: str, data: bytes):
        self.published.append((channel, data))
        # Fan out to all pubsub instances
        for ps in self.pubsubs:
            ps.inject(channel, data)


async def create_test_redis_bus():
    """Create a RedisBus with fake Redis and TaskManager for testing."""
    redis = FakeRedis()
    serializer = JSONMessageSerializer()
    bus = RedisBus(redis=redis, serializer=serializer, channel="test:bus")
    tm = TaskManager()
    await bus.setup(tm)
    return bus, redis, serializer


class TestRedisBus(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.bus, self.redis, self.serializer = await create_test_redis_bus()

    async def test_start_is_idempotent(self):
        """Repeated start keeps one subscription and reader until stop."""
        self.addAsyncCleanup(self.bus.stop)
        received = []
        await self.bus.subscribe(_make_sub(received))
        await self.bus.start()
        reader = self.bus._reader_task
        self.addAsyncCleanup(self.bus.cancel_task, reader)
        await self.bus.start()

        await self.bus.send(BusEndMessage(source="task_a", reason="done"))
        await asyncio.sleep(0.1)
        self.assertEqual(len(received), 1)
        self.assertEqual(len(self.redis._pubsubs), 1)
        self.assertIs(self.bus._reader_task, reader)

        await self.bus.stop()
        self.assertTrue(reader.done())
        self.assertTrue(self.redis._pubsubs[0]._closed)
        self.assertIsNone(self.bus._pubsub)
        self.assertIsNone(self.bus._reader_task)
        self.assertFalse(self.bus.task_manager.current_tasks())

    async def test_concurrent_start_waits_for_initialization(self):
        """Concurrent callers return with the same active subscription and reader."""
        self.addAsyncCleanup(self.bus.stop)

        async def start_and_check():
            await self.bus.start()
            self.assertTrue(self.bus._running)
            self.assertIsNotNone(self.bus._pubsub)
            self.assertIn("test:bus", self.bus._pubsub._subscriptions)
            self.assertIsNotNone(self.bus._reader_task)
            self.assertFalse(self.bus._reader_task.done())
            return self.bus._reader_task

        reader_a, reader_b = await asyncio.gather(start_and_check(), start_and_check())
        self.assertIs(reader_a, reader_b)
        self.assertEqual(len(self.redis._pubsubs), 1)
        self.assertEqual(self.bus.task_manager.current_tasks(), [reader_a])

    async def test_start_rolls_back_on_base_start_cancellation(self):
        """Cancellation during dispatch startup stops the dispatch tasks and permits a retry."""
        self.addAsyncCleanup(self.bus.stop)
        await self.bus.subscribe(_make_sub([]))
        start_task = asyncio.create_task(self.bus.start())
        await asyncio.sleep(0)
        self.assertTrue(self.bus._running)
        start_task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await start_task

        self.assertFalse(self.bus._running)
        self.assertFalse(self.redis._pubsubs)
        self.assertIsNone(self.bus._reader_task)
        self.assertFalse(self.bus.task_manager.current_tasks())

        await self.bus.start()
        self.assertFalse(self.bus._reader_task.done())

    async def test_start_rolls_back_on_subscribe_failure(self):
        """A failed subscribe closes the pubsub and permits a retry."""
        self.addAsyncCleanup(self.bus.stop)
        await self.bus.subscribe(_make_sub([]))
        with (
            patch.object(FakePubSub, "subscribe", side_effect=RuntimeError("subscribe failed")),
            patch.object(FakePubSub, "unsubscribe") as unsubscribe,
        ):
            with self.assertRaisesRegex(RuntimeError, "subscribe failed"):
                await self.bus.start()
            unsubscribe.assert_not_called()

        self.assertTrue(self.redis._pubsubs[0]._closed)
        self.assertFalse(self.bus._running)
        self.assertIsNone(self.bus._pubsub)
        self.assertIsNone(self.bus._reader_task)
        self.assertFalse(self.bus.task_manager.current_tasks())

        await self.bus.start()
        self.assertTrue(self.bus._running)
        self.assertIs(self.bus._pubsub, self.redis._pubsubs[1])
        self.assertFalse(self.bus._reader_task.done())

    async def test_start_rolls_back_on_reader_creation_failure(self):
        """A failed reader creation closes the subscribed pubsub."""
        self.addAsyncCleanup(self.bus.stop)

        def fail_create_task(coroutine):
            coroutine.close()
            raise RuntimeError("reader creation failed")

        with patch.object(self.bus, "create_task", side_effect=fail_create_task):
            with self.assertRaisesRegex(RuntimeError, "reader creation failed"):
                await self.bus.start()

        self.assertTrue(self.redis._pubsubs[0]._closed)
        self.assertFalse(self.bus._running)
        self.assertIsNone(self.bus._pubsub)
        self.assertIsNone(self.bus._reader_task)

        await self.bus.start()
        self.assertFalse(self.bus._reader_task.done())

    async def test_send_publishes_to_redis(self):
        """send() serializes and publishes to the Redis channel."""
        msg = BusDataMessage(source="task_a", target="task_b")
        await self.bus.send(msg)

        self.assertEqual(len(self.redis.published), 1)
        channel, data = self.redis.published[0]
        self.assertEqual(channel, "test:bus")
        self.assertIsInstance(data, bytes)

        # Verify it deserializes back
        restored = self.serializer.deserialize(data)
        self.assertEqual(restored.source, "task_a")
        self.assertEqual(restored.target, "task_b")

    async def test_local_mixin_delivered_locally_not_to_redis(self):
        """BusLocalMessage messages are delivered to local subscribers but not published to Redis."""
        received = []
        await self.bus.subscribe(_make_sub(received))
        await self.bus.start()

        worker = BaseWorker("test")
        msg = BusAddWorkerMessage(source="parent", worker=worker)
        await self.bus.send(msg)

        await asyncio.sleep(0.05)
        await self.bus.stop()

        # Not published to Redis
        self.assertEqual(len(self.redis.published), 0)
        # But delivered locally
        self.assertEqual(len(received), 1)
        self.assertIsInstance(received[0], BusAddWorkerMessage)
        self.assertIs(received[0].worker, worker)

    async def test_round_trip_via_subscriber(self):
        """Messages published are received by subscribers."""
        received = []
        await self.bus.subscribe(_make_sub(received))
        await self.bus.start()

        msg = BusEndMessage(source="task_a", reason="done")
        await self.bus.send(msg)

        # Give the reader worker time to process
        await asyncio.sleep(0.1)
        await self.bus.stop()

        self.assertEqual(len(received), 1)
        self.assertIsInstance(received[0], BusEndMessage)
        self.assertEqual(received[0].source, "task_a")
        self.assertEqual(received[0].reason, "done")

    async def test_multiple_subscribers_receive(self):
        """Multiple subscribers each receive every message."""
        received_a = []
        received_b = []
        await self.bus.subscribe(_make_sub(received_a))
        await self.bus.subscribe(_make_sub(received_b))
        await self.bus.start()

        msg = BusDataMessage(source="x")
        await self.bus.send(msg)

        await asyncio.sleep(0.1)
        await self.bus.stop()

        self.assertEqual(len(received_a), 1)
        self.assertEqual(len(received_b), 1)

    async def test_frame_message_round_trip(self):
        """BusFrameMessage with a frame adapter round-trips through Redis."""
        received = []
        await self.bus.subscribe(_make_sub(received))
        await self.bus.start()

        msg = BusFrameMessage(
            source="task_a",
            frame=TextFrame(text="hello"),
            direction=FrameDirection.DOWNSTREAM,
        )
        await self.bus.send(msg)

        await asyncio.sleep(0.1)
        await self.bus.stop()

        self.assertEqual(len(received), 1)
        restored = received[0]
        self.assertIsInstance(restored, BusFrameMessage)
        self.assertIsInstance(restored.frame, TextFrame)
        self.assertEqual(restored.frame.text, "hello")
        self.assertEqual(restored.direction, FrameDirection.DOWNSTREAM)

    async def test_job_request_round_trip(self):
        """BusJobRequestMessage round-trips through Redis."""
        received = []
        await self.bus.subscribe(_make_sub(received))
        await self.bus.start()

        msg = BusJobRequestMessage(
            source="parent",
            target="worker",
            job_id="t-1",
            payload={"key": "value"},
        )
        await self.bus.send(msg)

        await asyncio.sleep(0.1)
        await self.bus.stop()

        self.assertEqual(len(received), 1)
        restored = received[0]
        self.assertIsInstance(restored, BusJobRequestMessage)
        self.assertEqual(restored.job_id, "t-1")
        self.assertEqual(restored.payload, {"key": "value"})

    async def test_custom_channel(self):
        """Messages are published to the configured channel."""
        bus = RedisBus(
            redis=self.redis,
            serializer=self.serializer,
            channel="custom:channel",
        )
        await bus.send(BusDataMessage(source="a"))
        self.assertEqual(self.redis.published[0][0], "custom:channel")

    async def test_stop_cleans_up(self):
        """stop() cancels the reader worker and unsubscribes from Redis."""
        await self.bus.start()
        (pubsub,) = self.redis.pubsubs
        self.assertEqual(pubsub.channels, ["test:bus"])
        self.assertTrue(self.bus.task_manager.current_tasks())

        await self.bus.stop()
        self.assertEqual(pubsub.channels, [])
        self.assertTrue(pubsub.closed)
        self.assertFalse(self.bus.task_manager.current_tasks())


if __name__ == "__main__":
    unittest.main()
