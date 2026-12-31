#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A fake moq library and clock for running MOQTransport without a relay.

``fake_moq()`` replaces the transport module's ``moq``, ``time`` and ``asyncio``
for the duration of a test. ``FakeMoq`` stands in for the moq library: it
records the origins, broadcasts, tracks, dials and servers the transport creates,
and plays the peer through ``FakePeer`` broadcasts announced on a session.
``FakeClock`` keeps the transport module's time: its ``time.monotonic()``, sleeps
and timeouts only move when a test advances the clock or runs it until something
happens. ``MoqCall`` runs a ``MOQTransport`` in a pipeline, recording the frames
it pushes and the events it emits.
"""

import asyncio
import contextlib
import functools
import itertools
from collections import deque
from collections.abc import AsyncIterator, Callable, Iterable
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import moq

from pipecat.frames.frames import (
    EndFrame,
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    InputTransportMessageFrame,
    PipelineFlushFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker, WorkerParams
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.transports.moq.transport import MOQParams, MOQTransport
from pipecat.utils.asyncio.task_manager import TaskManager

WAIT_TIMEOUT_SECS = 5

# Real time the clock lets pass for the transport to act before it moves on.
SETTLE_SECS = 0.003

# A track or announcement that stays open until the test ends it.
OPEN = "open"
# A track that has finished.
DONE = "done"

# The transport's events, in the order MoqCall records them.
EVENTS = (
    "on_connected",
    "on_disconnected",
    "on_client_connected",
    "on_client_disconnected",
    "on_track_subscribed",
    "on_error",
)

# The audio track's non-write events.
RESET_EPOCH = "reset_epoch"
FINISH = "finish"

SESSION_ENDING = {"label": "moq-transport", "type": "session-ending"}


async def wait_until(predicate: Callable[[], Any], what: str):
    """Wait in real time for ``predicate`` to hold, failing the test if it doesn't."""
    try:
        async with asyncio.timeout(WAIT_TIMEOUT_SECS):
            while not predicate():
                await asyncio.sleep(0.005)
    except TimeoutError:
        raise AssertionError(f"timed out waiting for {what}") from None


def record(type_: str, seq: int | None = None, epoch: str = "peer", **fields) -> dict:
    """An RTVI record as a peer publishes it on its transcript track."""
    message = {"label": "rtvi-ai", "type": type_, **fields}
    if seq is not None:
        message.update(seq=seq, epoch=epoch)
    return message


def goodbye(seq: int | None = None, epoch: str = "peer") -> dict:
    """The peer's session-ending marker."""
    marker = dict(SESSION_ENDING)
    if seq is not None:
        marker.update(seq=seq, epoch=epoch)
    return marker


def audio_catalog(channels: int = 1, codec: str = "opus", name: str = "mic") -> SimpleNamespace:
    """A peer catalog advertising one audio track."""
    audio = SimpleNamespace(codec=codec, channel_count=channels, sample_rate=48000)
    return SimpleNamespace(audio={name: audio}, video={})


class Signal:
    """Wakes every task waiting on it."""

    def __init__(self):
        self.waiters: list[asyncio.Future] = []

    async def wait(self):
        future = asyncio.get_running_loop().create_future()
        self.waiters.append(future)
        try:
            await future
        finally:
            if future in self.waiters:
                self.waiters.remove(future)

    def notify(self):
        for future in self.waiters:
            if not future.done():
                future.set_result(None)
        self.waiters.clear()


class Gate:
    """Holds the transport's sleeps of one length until released."""

    def __init__(self):
        self.held = 0
        self.released = asyncio.Event()

    async def pass_through(self):
        self.held += 1
        await self.released.wait()

    def release(self):
        self.released.set()


class FakeClock:
    """Virtual time for the transport module.

    Time moves only through ``advance()``, ``run_until()`` and ``run_for()``. A
    sleep or timeout ends once the clock reaches its deadline. Every sleep the
    transport asks for is recorded in ``sleeps``.

    Args:
        start: The clock's first reading.
    """

    def __init__(self, start: float = 1000.0):
        self.now = start
        self.sleeps: list[float] = []
        self.activity = 0
        self.timers: list[tuple[float, asyncio.Future]] = []
        self.gates: dict[float, Gate] = {}

    def monotonic(self) -> float:
        return self.now

    def touch(self):
        """Note that the transport did something, so time waits for it to settle."""
        self.activity += 1

    @property
    def sleeping(self) -> int:
        """How many sleeps and timeouts are waiting for the clock."""
        return sum(1 for _, future in self.timers if not future.done())

    def hold(self, delay: float) -> Gate:
        """Hold the transport's sleeps of ``delay`` until the returned gate is released."""
        gate = Gate()
        self.gates[delay] = gate
        return gate

    async def sleep(self, delay: float, result=None):
        """The transport's ``asyncio.sleep()``."""
        self.sleeps.append(delay)
        gate = self.gates.get(delay)
        if gate:
            await gate.pass_through()
        await self.elapse(delay)
        return result

    async def elapse(self, delay: float):
        """Wait until the clock has moved ``delay`` seconds on."""
        self.touch()
        if delay <= 0:
            await asyncio.sleep(0)
            return
        timer = (self.now + delay, asyncio.get_running_loop().create_future())
        self.timers.append(timer)
        try:
            await timer[1]
        finally:
            self.timers.remove(timer)
            self.touch()

    def next_deadline(self) -> float | None:
        deadlines = [deadline for deadline, future in self.timers if not future.done()]
        return min(deadlines, default=None)

    def advance_to(self, when: float):
        """Move the clock to ``when``, ending the sleeps and timeouts due by then."""
        self.now = max(self.now, when)
        for deadline, future in sorted(self.timers, key=lambda timer: timer[0]):
            if deadline <= self.now and not future.done():
                future.set_result(None)

    def advance(self, seconds: float):
        self.advance_to(self.now + seconds)

    async def settle(self):
        """Let the transport act on what is due, in real time."""
        while True:
            before = self.activity
            await asyncio.sleep(SETTLE_SECS)
            if self.activity == before:
                return

    async def run_until(self, predicate: Callable[[], Any], what: str):
        """Move from deadline to deadline until ``predicate`` holds."""
        try:
            async with asyncio.timeout(WAIT_TIMEOUT_SECS):
                while True:
                    await self.settle()
                    if predicate():
                        return
                    deadline = self.next_deadline()
                    if deadline is not None:
                        self.advance_to(deadline)
        except TimeoutError:
            raise AssertionError(f"timed out waiting for {what}") from None

    async def run_for(self, seconds: float):
        """Move from deadline to deadline until ``seconds`` have passed."""
        target = self.now + seconds
        while True:
            await self.settle()
            deadline = self.next_deadline()
            if deadline is None or deadline > target:
                self.advance_to(target)
                await self.settle()
                return
            self.advance_to(deadline)


class VirtualTimeout:
    """``asyncio.timeout()`` on a ``FakeClock``."""

    def __init__(self, clock: FakeClock, delay: float | None):
        self.clock = clock
        self.delay = delay
        self.timeout = asyncio.timeout(None)
        self.watcher: asyncio.Task | None = None

    async def __aenter__(self):
        await self.timeout.__aenter__()
        if self.delay is not None:
            self.watcher = asyncio.ensure_future(self.expire(self.delay))
        return self

    async def __aexit__(self, *exc_info):
        if self.watcher:
            self.watcher.cancel()
        return await self.timeout.__aexit__(*exc_info)

    async def expire(self, delay: float):
        await self.clock.elapse(delay)
        self.timeout.reschedule(asyncio.get_running_loop().time())


class TransportAsyncio:
    """The transport module's ``asyncio``, with its time kept by a ``FakeClock``."""

    def __init__(self, clock: FakeClock):
        self.clock = clock

    def __getattr__(self, name: str):
        return getattr(asyncio, name)

    async def sleep(self, delay: float, result=None):
        return await self.clock.sleep(delay, result)

    def timeout(self, delay: float | None) -> VirtualTimeout:
        return VirtualTimeout(self.clock, delay)

    async def wait_for(self, awaitable, timeout: float | None):
        async with VirtualTimeout(self.clock, timeout):
            return await awaitable

    async def wait(self, tasks, *, timeout: float | None = None, return_when=asyncio.ALL_COMPLETED):
        if timeout is None:
            return await asyncio.wait(tasks, return_when=return_when)
        tasks = set(tasks)
        timer = asyncio.ensure_future(self.clock.elapse(timeout))
        try:
            while not timer.done():
                done = {task for task in tasks if task.done()}
                if done == tasks or (done and return_when != asyncio.ALL_COMPLETED):
                    break
                await asyncio.wait((tasks - done) | {timer}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            timer.cancel()
        done = {task for task in tasks if task.done()}
        return done, tasks - done


class FakeTrack:
    """A track the transport reads: yields its items, then ends as told.

    An item that is an exception is raised in its turn. ``end`` is ``OPEN`` to
    wait for more items, ``DONE`` to finish, or an exception to raise.
    """

    def __init__(self, clock: FakeClock, items: Iterable = (), end: Any = OPEN):
        self.clock = clock
        self.items = deque(items)
        self.end = end
        self.cancelled = False
        self.changed = Signal()

    def __aiter__(self):
        return self

    async def __anext__(self):
        while True:
            self.clock.touch()
            if self.cancelled:
                raise StopAsyncIteration
            if self.items:
                item = self.items.popleft()
                if isinstance(item, BaseException):
                    raise item
                return item
            if self.end == DONE:
                raise StopAsyncIteration
            if isinstance(self.end, BaseException):
                raise self.end
            await self.changed.wait()

    def push(self, item):
        self.items.append(item)
        self.changed.notify()

    def finish(self, end: Any = DONE):
        self.end = end
        self.changed.notify()

    def cancel(self):
        self.cancelled = True
        self.changed.notify()


class FakePeer:
    """The peer's broadcast as the transport consumes it (a moq ``BroadcastConsumer``).

    Args:
        clock: The test's clock.
        path: The broadcast path the peer publishes on.
        records: Records on its transcript track.
        audio: PCM chunks on its audio track.
        catalogs: The catalogs it publishes, by default one with an audio track.
        channels: The audio track's channel count in the default catalog.
        end: How every track ends after its items: ``OPEN``, ``DONE`` or an
            exception.
        transcript_end: How the transcript track ends, if not as ``end``.
        audio_end: How the audio track ends, if not as ``end``.
        catalog_error: Raised by the catalog subscription.
        audio_error: Raised by the audio subscription.
        transcript_error: Raised by the transcript subscription.
    """

    def __init__(
        self,
        clock: FakeClock,
        *,
        path: str = "pipecat/request",
        records: Iterable[dict] = (),
        audio: Iterable[bytes | BaseException] = (),
        catalogs: Iterable[Any] | None = None,
        channels: int = 1,
        end: Any = OPEN,
        transcript_end: Any = None,
        audio_end: Any = None,
        catalog_error: BaseException | None = None,
        audio_error: BaseException | None = None,
        transcript_error: BaseException | None = None,
    ):
        self.path = path
        catalogs = [audio_catalog(channels)] if catalogs is None else list(catalogs)
        self.catalog = FakeTrack(clock, catalogs, end)
        self.audio = FakeTrack(
            clock,
            [
                item if isinstance(item, BaseException) else SimpleNamespace(data=item)
                for item in audio
            ],
            end if audio_end is None else audio_end,
        )
        self.transcript = FakeTrack(
            clock, records, end if transcript_end is None else transcript_end
        )
        self.catalog_error = catalog_error
        self.audio_error = audio_error
        self.transcript_error = transcript_error
        self.subscriptions: list[str] = []
        self.decoder_outputs: list[Any] = []

    @property
    def cancelled(self) -> bool:
        """Whether the transport cancelled any of the peer's tracks."""
        return any(track.cancelled for track in (self.catalog, self.audio, self.transcript))

    async def subscribe_catalog(self):
        self.subscriptions.append("catalog")
        if self.catalog_error:
            raise self.catalog_error
        return self.catalog

    async def decode_audio(self, name: str, audio, output):
        self.subscriptions.append(name)
        self.decoder_outputs.append(output)
        if self.audio_error:
            raise self.audio_error
        return self.audio

    async def subscribe_json_stream(self, name: str, compression: bool):
        self.subscriptions.append(name)
        if self.transcript_error:
            raise self.transcript_error
        return self.transcript

    def say(self, message: dict):
        self.transcript.push(message)

    def speak(self, pcm: bytes):
        self.audio.push(SimpleNamespace(data=pcm))

    def leave(self, end: Any = DONE):
        """End the peer's tracks, by default without its session-ending marker."""
        for track in (self.catalog, self.audio, self.transcript):
            track.finish(end)

    def hang_up(self):
        """Publish the session-ending marker and end the peer's tracks."""
        self.say(goodbye())
        self.leave()


class FakeAnnounced:
    """A wait for the peer's broadcast to be announced (a moq ``AnnouncedBroadcast``)."""

    def __init__(self, origin: "FakeOrigin", path: str, index: int):
        self.origin = origin
        self.path = path
        self.index = index
        self.cancelled = False

    async def available(self) -> FakePeer:
        while True:
            self.origin.clock.touch()
            peers = [peer for peer in self.origin.peers if peer.path == self.path]
            if self.origin.fake.live and len(peers) > self.index:
                return peers[self.index]
            if self.cancelled:
                raise StopAsyncIteration
            await self.origin.changed.wait()

    def cancel(self):
        self.cancelled = True
        self.origin.changed.notify()


class FakeJsonStream:
    """A JSON stream track the transport publishes on."""

    def __init__(self, name: str, compression: bool):
        self.name = name
        self.compression = compression
        self.records: list[dict] = []
        self.finished = False

    def append(self, record: dict):
        self.records.append(record)

    def finish(self):
        self.finished = True

    def messages(self) -> list[dict]:
        """The records, without the transport's seq and epoch fields."""
        return [{k: v for k, v in r.items() if k not in ("seq", "epoch")} for r in self.records]


class FakeAudioProducer:
    """The bot's audio track: records resets, writes and the clock time of each write."""

    def __init__(self, clock: FakeClock, name: str, encoder_input, encoder_output):
        self.clock = clock
        self.name = name
        self.encoder_input = encoder_input
        self.encoder_output = encoder_output
        self.events: list[Any] = []
        self.write_times: list[float] = []

    def write(self, frame):
        self.events.append(frame)
        self.write_times.append(self.clock.now)

    def reset_epoch(self):
        self.events.append(RESET_EPOCH)

    def finish(self):
        self.events.append(FINISH)

    @property
    def writes(self) -> list[Any]:
        return [event for event in self.events if not isinstance(event, str)]

    @property
    def data(self) -> list[bytes]:
        return [frame.data for frame in self.writes]

    @property
    def timestamps(self) -> list[int]:
        return [frame.timestamp_us for frame in self.writes]

    @property
    def resets(self) -> int:
        return sum(1 for event in self.events if event is RESET_EPOCH)

    @property
    def finished(self) -> bool:
        return any(event is FINISH for event in self.events)

    @property
    def log(self) -> list[Any]:
        """The events, with each write as its data."""
        return [event if isinstance(event, str) else event.data for event in self.events]


class FakeBroadcast:
    """A broadcast the transport publishes (a moq ``BroadcastProducer``)."""

    def __init__(self, clock: FakeClock, path: str):
        self.clock = clock
        self.path = path
        self.events: list[str] = []
        self.transcript: FakeJsonStream | None = None
        self.audio: FakeAudioProducer | None = None
        self.finished_at: float | None = None

    def publish_json_stream(self, name: str, compression: bool) -> FakeJsonStream:
        self.events.append("publish_json_stream")
        self.transcript = FakeJsonStream(name, compression)
        return self.transcript

    def encode_audio(self, name: str, encoder_input, encoder_output) -> FakeAudioProducer:
        self.events.append("encode_audio")
        self.audio = FakeAudioProducer(self.clock, name, encoder_input, encoder_output)
        return self.audio

    def announce(self):
        self.events.append("announce")

    def finish(self):
        self.events.append("finish")
        self.finished_at = self.clock.now


class FakeOrigin:
    """A moq ``OriginProducer``: where broadcasts are created and peers announced."""

    def __init__(self, fake: "FakeMoq"):
        self.clock = fake.clock
        self.fake = fake
        self.broadcasts: list[FakeBroadcast] = []
        self.peers: list[FakePeer] = []
        self.requests: list[str] = []
        self.changed = Signal()

    def create_broadcast(self, path: str) -> FakeBroadcast:
        broadcast = FakeBroadcast(self.clock, path)
        self.broadcasts.append(broadcast)
        self.fake.broadcasts.append(broadcast)
        return broadcast

    def consume(self) -> "FakeOrigin":
        return self

    def announced_broadcast(self, path: str) -> FakeAnnounced:
        index = self.requests.count(path)
        self.requests.append(path)
        return FakeAnnounced(self, path, index)

    def announce(self, *peers: FakePeer):
        self.peers.extend(peers)
        self.changed.notify()


class FakeSession:
    """A session with the relay.

    Args:
        clock: The test's clock.
        peers: Peer broadcasts announced on the session once it is up.
        traffic: ``"flowing"`` for an inbound byte counter that moves,
            ``"frozen"`` for one that doesn't, ``None`` for no counters.
        closed: Whether the session closes as soon as it is up.
    """

    def __init__(
        self,
        clock: FakeClock,
        *,
        peers: Iterable[FakePeer] = (),
        traffic: str | None = "flowing",
        closed: bool = False,
    ):
        self.clock = clock
        self.peers = list(peers)
        self.traffic = traffic
        self.counter = itertools.count(1)
        self.error: BaseException | None = None
        self.ended = asyncio.Event()
        if closed:
            self.ended.set()

    async def closed(self):
        await self.ended.wait()
        if self.error is not None:
            raise self.error

    def drop(self, error: BaseException | None = None):
        """Close the session, raising ``error`` from ``closed()`` if given."""
        self.error = error
        self.ended.set()
        self.clock.touch()

    def stats(self):
        if self.traffic == "flowing":
            return SimpleNamespace(bytes_received=next(self.counter))
        if self.traffic == "frozen":
            return SimpleNamespace(bytes_received=1000)
        return SimpleNamespace(bytes_received=None)


class FakeClient:
    """A moq ``Client``: each dial takes the next outcome from the fake's script."""

    def __init__(self, fake: "FakeMoq", url: str, **kwargs):
        self.fake = fake
        self.url = url
        self.kwargs = kwargs
        self.publish: FakeOrigin = kwargs["publish"]
        self.subscribe: FakeOrigin = kwargs["subscribe"]
        self.session: FakeSession | None = None
        fake.clients.append(self)

    async def __aenter__(self):
        self.fake.dials.append(self.fake.clock.now)
        self.fake.clock.touch()
        outcome = self.fake.next_dial()
        if isinstance(outcome, BaseException):
            raise outcome
        self.session = outcome
        self.subscribe.announce(*outcome.peers)
        return self

    async def __aexit__(self, *exc_info):
        return None


class FakeServer:
    """A moq ``Server`` bound on ``bind``."""

    def __init__(self, fake: "FakeMoq", bind: str, **kwargs):
        self.fake = fake
        self.bind = bind
        self.kwargs = kwargs
        self.publish: FakeOrigin = kwargs["publish"]
        self.subscribe: FakeOrigin = kwargs["subscribe"]
        self.local_addr = bind
        fake.servers.append(self)

    async def __aenter__(self):
        self.fake.clock.touch()
        if self.fake.serve_error:
            raise self.fake.serve_error
        self.subscribe.announce(*self.fake.serve_peers)
        return self

    async def __aexit__(self, *exc_info):
        return None

    def cert_fingerprints(self) -> list[str]:
        return list(self.fake.fingerprints)

    async def serve(self):
        await Signal().wait()


class FakeMoq:
    """Stands in for the moq library; anything it doesn't fake is the real library's.

    Dials take their outcomes from ``script`` in order: a ``FakeSession`` the
    dial yields, or an exception it raises. Past the script, ``on_dial`` makes
    the outcome, by default a session that stays up with no peer.
    """

    def __init__(self, clock: FakeClock):
        self.clock = clock
        self.origins: list[FakeOrigin] = []
        self.broadcasts: list[FakeBroadcast] = []
        self.clients: list[FakeClient] = []
        self.servers: list[FakeServer] = []
        self.dials: list[float] = []
        self.script: list[FakeSession | BaseException] = []
        self.on_dial: Callable[[], FakeSession | BaseException] = self.session
        self.serve_peers: list[FakePeer] = []
        self.serve_error: BaseException | None = None
        self.fingerprints = ["ab" * 32]
        self.live = False
        self.OriginProducer = self.origin
        self.Client = functools.partial(FakeClient, self)
        self.Server = functools.partial(FakeServer, self)

    def __getattr__(self, name: str):
        return getattr(moq, name)

    def origin(self) -> FakeOrigin:
        origin = FakeOrigin(self)
        self.origins.append(origin)
        return origin

    def peer(self, **kwargs) -> FakePeer:
        return FakePeer(self.clock, **kwargs)

    def session(self, **kwargs) -> FakeSession:
        return FakeSession(self.clock, **kwargs)

    def next_dial(self) -> FakeSession | BaseException:
        return self.script.pop(0) if self.script else self.on_dial()

    def go_live(self):
        """Let announced peers be seen; until then the pipeline isn't ready for them."""
        self.live = True
        for origin in self.origins:
            origin.changed.notify()

    def announce(self, *peers: FakePeer):
        """Announce peer broadcasts on the latest session."""
        host = self.servers[-1] if self.servers else self.clients[-1]
        host.subscribe.announce(*peers)

    @property
    def broadcast(self) -> FakeBroadcast:
        """The broadcast the transport publishes on now."""
        return self.broadcasts[-1]


@contextlib.contextmanager
def fake_moq():
    """Run the MoQ transport module on a ``FakeMoq`` and a ``FakeClock``."""
    clock = FakeClock()
    fake = FakeMoq(clock)
    with (
        patch("pipecat.transports.moq.transport.moq", fake),
        patch("pipecat.transports.moq.transport.time", SimpleNamespace(monotonic=clock.monotonic)),
        patch("pipecat.transports.moq.transport.asyncio", TransportAsyncio(clock)),
    ):
        yield fake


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

    def of_type(self, frame_type: type[Frame]) -> list[Any]:
        return [f for f in self.frames if isinstance(f, frame_type)]


class MoqCall:
    """Runs a ``MOQTransport`` on a ``FakeMoq`` in a pipeline.

    The pipeline is a collector of the frames pushed upstream, the transport's
    input, a collector of the frames it pushes downstream and the transport's
    output. Every transport event is recorded in ``events``.

    Args:
        fake: The fake moq library the transport runs on.
        transport: The transport to run, instead of one built from ``params``.
        host: The relay host the transport is built with.
        port: The relay port the transport is built with.
        worker_kwargs: Arguments for the ``PipelineWorker``.
        **params: ``MOQParams`` fields; audio in and out default to on.
    """

    def __init__(
        self,
        fake: FakeMoq,
        *,
        transport: MOQTransport | None = None,
        host: str = "localhost",
        port: int = 4080,
        worker_kwargs: dict | None = None,
        **params,
    ):
        self.fake = fake
        self.clock = fake.clock
        if transport is None:
            params.setdefault("audio_in_enabled", True)
            params.setdefault("audio_out_enabled", True)
            transport = MOQTransport(MOQParams(**params), host=host, port=port)
        self.transport = transport
        self.upstream = FrameCollector(FrameDirection.UPSTREAM)
        self.downstream = FrameCollector(FrameDirection.DOWNSTREAM)
        self.task_manager = TaskManager()
        worker_kwargs = {
            "enable_rtvi": False,
            "cancel_on_idle_timeout": False,
            **(worker_kwargs or {}),
        }
        self.worker = PipelineWorker(
            Pipeline([self.upstream, transport.input(), self.downstream, transport.output()]),
            **worker_kwargs,
        )
        self.events: list[tuple[str, tuple, float]] = []
        self.run_task: asyncio.Task | None = None
        for name in EVENTS:
            self.record(name)

    def record(self, name: str):
        async def handler(transport, *args):
            self.events.append((name, args, self.clock.now))

        self.transport.add_event_handler(name, handler)

    def recorded(self, name: str) -> list[tuple]:
        """The arguments of each recorded ``name`` event."""
        return [args for event, args, _ in self.events if event == name]

    def count(self, name: str) -> int:
        return len(self.recorded(name))

    def time_of(self, name: str) -> float:
        """The clock time of the first recorded ``name`` event."""
        return next(when for event, _, when in self.events if event == name)

    def errors(self) -> list[ErrorFrame]:
        """The errors pushed upstream."""
        return self.upstream.of_type(ErrorFrame)

    def messages(self) -> list[dict]:
        """The peer's messages, as pushed upstream."""
        return [frame.message for frame in self.upstream.of_type(InputTransportMessageFrame)]

    def audio_in(self) -> list[InputAudioRawFrame]:
        """The peer's audio, as pushed downstream."""
        return self.downstream.of_type(InputAudioRawFrame)

    async def queue(self, *frames: Frame):
        for frame in frames:
            await self.worker.queue_frame(frame)

    async def send(self, *frames: Frame):
        """Queue frames and wait until the pipeline has processed them."""
        await self.queue(*frames)
        assert await self.worker.flush_pipeline(), "the pipeline did not drain"

    async def end(self):
        """End the pipeline and wait for it to finish."""
        assert self.run_task
        await self.worker.queue_frame(EndFrame())
        await self.clock.run_until(self.run_task.done, "the pipeline to end")
        await self.run_task

    async def until(self, predicate: Callable[[], Any], what: str):
        """Run the clock until ``predicate`` holds."""
        await self.clock.run_until(predicate, what)

    async def until_event(self, name: str, count: int = 1):
        await self.until(lambda: self.count(name) >= count, f"{name} x{count}")

    @contextlib.asynccontextmanager
    async def running(self) -> AsyncIterator["MoqCall"]:
        """Run the pipeline in the background, cancelling it on the way out."""
        started = asyncio.Event()

        @self.worker.event_handler("on_pipeline_started")
        async def on_pipeline_started(worker, frame):
            started.set()

        self.run_task = asyncio.create_task(
            self.worker.run(WorkerParams(task_manager=self.task_manager))
        )
        try:
            await wait_until(started.is_set, "the pipeline to start")
            self.fake.go_live()
            yield self
        finally:
            if not self.run_task.done():
                cancel = asyncio.create_task(self.worker.cancel())
                await self.clock.run_until(
                    lambda: self.run_task.done() and cancel.done(), "the pipeline to stop"
                )
            await self.run_task
