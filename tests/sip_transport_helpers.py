#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A fake baresip binding for running SIPConnection and SIPTransport without a SIP stack.

``FakeBaresip`` replaces the binding's ``Runtime``, ``UserAgent`` and ``Account``
where :mod:`pipecat.transports.sip.connection` imports them. It records what
the connection asks of the stack, and its calls (``FakeCall``) fire the stack's
events on the event loop, as the binding does. ``SIPCall`` runs a
``SIPTransport`` on it in a pipeline, recording the frames the transport pushes,
the audio and video it writes, and the events it emits. ``TransportClock``
keeps the transport module's sleeps and timers on virtual time.
"""

import asyncio
import contextlib
import itertools
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import patch

from baresip import (
    Account,
    AudioBridged,
    AudioInfo,
    AudioNotActive,
    AudioWarning,
    CallFailed,
    DigitEvent,
    Event,
    InfoEvent,
    StackEvent,
    VideoFrame,
    VideoNotActive,
)

from pipecat.frames.frames import (
    EndFrame,
    ErrorFrame,
    Frame,
    PipelineFlushFrame,
    TextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker, WorkerParams
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.transports.sip.connection import SIPConnection
from pipecat.transports.sip.transport import SIPParams, SIPTransport
from pipecat.utils.asyncio.task_manager import TaskManager

WAIT_TIMEOUT_SECS = 5

# The content type of the SIP INFO requests SIPCall.settle() sends as markers.
SETTLE_CONTENT_TYPE = "application/x-settle"


async def wait_until(predicate: Callable[[], Any], what: str):
    """Wait for ``predicate`` to hold, failing the test if it doesn't in time."""
    try:
        async with asyncio.timeout(WAIT_TIMEOUT_SECS):
            while not predicate():
                await asyncio.sleep(0.01)
    except TimeoutError:
        raise AssertionError(f"timed out waiting for {what}") from None


@dataclass
class Request:
    """A request the connection made of the fake stack."""

    name: str
    args: tuple
    kwargs: dict


class Failures:
    """Errors to raise from the next requests of a given name."""

    def __init__(self):
        self.errors: dict[str, list[BaseException]] = {}

    def fail_next(self, name: str, error: BaseException):
        """Raise ``error`` from the next request named ``name``."""
        self.errors.setdefault(name, []).append(error)

    def check(self, name: str):
        """Raise the error queued for ``name``, if any."""
        if self.errors.get(name):
            raise self.errors[name].pop(0)


@dataclass
class FakeAudio:
    """A call's audio taps: received PCM to read, written PCM, and stream info.

    ``accepts`` holds how many bytes the next writes take; a write takes all of
    its bytes once the list is empty. With ``tx_holds_writes`` the bytes written
    stay in ``tx_buffered``, as if the transmit clock had stopped. While the
    call is ``bridged`` to another, reads return nothing and writes and flushes
    are refused, as the binding does; ``bridged_writes`` counts the refused writes.
    """

    active: bool = True
    tx_ready: bool = True
    tx_sample_rate: int = 8000
    tx_channels: int = 1
    tx_buffered: int = 0
    tx_holds_writes: bool = False
    bridged: bool = False
    bridged_writes: int = 0
    rx_sample_rate: int = 8000
    rx_channels: int = 1
    accepts: list[int] = field(default_factory=list)
    read_error: Exception | None = None
    received: bytearray = field(default_factory=bytearray)
    reads: list[int] = field(default_factory=list)
    writes: list[bytes] = field(default_factory=list)
    flushes: int = 0

    @property
    def written(self) -> bytes:
        """Every byte the call took for transmission, in order."""
        return b"".join(self.writes)

    def receive(self, pcm: bytes):
        """Make ``pcm`` available to the next reads."""
        self.received.extend(pcm)

    def info(self) -> AudioInfo:
        self.check_active()
        return AudioInfo(
            tx_ready=self.tx_ready,
            rx_ready=True,
            tx_sample_rate=self.tx_sample_rate,
            tx_channels=self.tx_channels,
            tx_ptime_ms=20,
            rx_sample_rate=self.rx_sample_rate,
            rx_channels=self.rx_channels,
            tx_buffered=self.tx_buffered,
            rx_buffered=len(self.received),
            tx_capacity=65536,
            rx_capacity=65536,
        )

    def read(self, max_bytes: int) -> bytes:
        self.check_active()
        if self.read_error:
            raise self.read_error
        self.reads.append(max_bytes)
        if self.bridged:
            return b""
        pcm = bytes(self.received[:max_bytes])
        del self.received[:max_bytes]
        return pcm

    def write(self, pcm: bytes) -> int:
        self.check_active()
        if self.bridged:
            self.bridged_writes += 1
            raise AudioBridged("the call's audio is bridged to another call")
        accepted = self.accepts.pop(0) if self.accepts else len(pcm)
        if accepted:
            self.writes.append(bytes(pcm[:accepted]))
        if self.tx_holds_writes:
            self.tx_buffered += accepted
        return accepted

    def flush_tx(self):
        self.check_active()
        if self.bridged:
            raise AudioBridged("the call's audio is bridged to another call")
        self.flushes += 1

    def check_active(self):
        if not self.active:
            raise AudioNotActive("audio is not active")


@dataclass
class FakeVideo:
    """A call's video taps: decoded frames to read, written frames, keyframe requests."""

    active: bool = True
    write_error: Exception | None = None
    read_error: Exception | None = None
    frames: list[VideoFrame] = field(default_factory=list)
    writes: list[bytes] = field(default_factory=list)
    keyframe_requests: int = 0

    def receive(self, frame: VideoFrame):
        """Make ``frame`` the next one read."""
        self.frames.append(frame)

    def read_frame(self) -> VideoFrame | None:
        self.check_active()
        if self.read_error:
            raise self.read_error
        return self.frames.pop(0) if self.frames else None

    def write_frame(self, i420: bytes) -> bool:
        self.check_active()
        if self.write_error:
            raise self.write_error
        self.writes.append(i420)
        return True

    async def request_keyframe(self):
        self.check_active()
        self.keyframe_requests += 1

    def check_active(self):
        if not self.active:
            raise VideoNotActive("video is not active")


class FakeCall:
    """Stands in for the binding's ``Call``.

    Records every request the connection makes of it and fires the stack's
    events to the listeners the connection registered.

    Args:
        handle: The call's handle; its string form is the session id.
        peer: The far end's URI.
        headers: The SIP headers the call arrived with.
    """

    def __init__(self, handle: int, peer: str, headers: dict | None = None):
        self.handle = handle
        self.peer = peer
        self.call_id = f"call-id-{handle}"
        self.headers = headers or {}
        self.final_stats = None
        self.close_cause = None
        self.media_encrypted = False
        self.bridged_with: FakeCall | None = None
        self.audio = FakeAudio()
        self.video = FakeVideo()
        self.requests: list[Request] = []
        self.failures = Failures()
        self.actions: dict[str, Callable[[], Awaitable[None]]] = {}
        self.listeners: list[Callable] = []
        self.dtmf_listeners: list[Callable] = []
        self.info_listeners: list[Callable] = []
        self.warning_listeners: list[Callable] = []
        self.established: asyncio.Future | None = None

    @property
    def session_id(self) -> str:
        return str(self.handle)

    def requests_to(self, name: str) -> list[Request]:
        """The requests named ``name`` the connection made, in order."""
        return [r for r in self.requests if r.name == name]

    def fail_next(self, name: str, error: BaseException):
        """Raise ``error`` from the connection's next ``name`` request."""
        self.failures.fail_next(name, error)

    def on_request(self, name: str, action: Callable[[], Awaitable[None]]):
        """Run ``action`` while each of the connection's ``name`` requests is in progress."""
        self.actions[name] = action

    # Stack events.

    def fire(self, event: Event, text: str | None = None):
        """Fire a stack event for this call."""
        stack_event = StackEvent(event=event, call=self.handle, text=text)
        for listener in list(self.listeners):
            listener(stack_event)

    def connect_media(self):
        """Report the far end's answer and the first audio RTP."""
        self.fire(Event.CALL_ANSWERED)
        self.fire(Event.CALL_RTPESTAB, "audio")

    def close(self, reason: str = "hangup", cause=None):
        """Close the call with ``reason`` and the binding's ``CloseCause``, ending its bridge."""
        self.close_cause = cause
        self.join(None)
        self.fire(Event.CALL_CLOSED, reason)

    def establish(self):
        """Complete the call's SIP establishment."""
        self.establishment().set_result(None)

    def refuse(self, error: BaseException):
        """Fail the call's SIP establishment with ``error``."""
        self.establishment().set_exception(error)

    def press(self, digit: str):
        """Send a DTMF digit from the far end."""
        for listener in list(self.dtmf_listeners):
            listener(DigitEvent(digit=digit, duration_ms=80))

    def send_info(self, content_type: str, body: bytes):
        """Send a SIP INFO request from the far end."""
        for listener in list(self.info_listeners):
            listener(InfoEvent(content_type=content_type, body=body))

    def warn(self, direction: str, message: str):
        """Report an audio warning on the call."""
        for listener in list(self.warning_listeners):
            listener(AudioWarning(direction=direction, message=message))

    # The binding's Call API.

    def on(self, listener):
        self.listeners.append(listener)

    def off(self, listener):
        self.listeners.remove(listener)

    def on_dtmf(self, listener):
        self.dtmf_listeners.append(listener)

    def off_dtmf(self, listener):
        self.dtmf_listeners.remove(listener)

    def on_info(self, listener):
        self.info_listeners.append(listener)

    def off_info(self, listener):
        self.info_listeners.remove(listener)

    def on_audio_warning(self, listener):
        self.warning_listeners.append(listener)

    def off_audio_warning(self, listener):
        self.warning_listeners.remove(listener)

    async def wait_established(self, *args, **kwargs):
        await self.request("wait_established", args, kwargs)
        await asyncio.shield(self.establishment())

    async def hangup(self, *args, **kwargs):
        await self.request("hangup", args, kwargs)
        # Hanging up a call that is still ringing ends its establishment.
        if not self.establishment().done():
            self.refuse(CallFailed("hangup"))

    async def answer(self, *args, **kwargs):
        await self.request("answer", args, kwargs)

    async def reject(self, *args, **kwargs):
        await self.request("reject", args, kwargs)

    async def set_hangup_headers(self, *args, **kwargs):
        await self.request("set_hangup_headers", args, kwargs)

    async def send_dtmf(self, *args, **kwargs):
        await self.request("send_dtmf", args, kwargs)

    async def hold(self, *args, **kwargs):
        await self.request("hold", args, kwargs)

    async def resume(self, *args, **kwargs):
        await self.request("resume", args, kwargs)

    async def transfer(self, *args, **kwargs):
        await self.request("transfer", args, kwargs)

    async def attended_transfer(self, *args, **kwargs):
        await self.request("attended_transfer", args, kwargs)

    async def set_video_direction(self, *args, **kwargs):
        await self.request("set_video_direction", args, kwargs)

    async def bridge(self, other: "FakeCall"):
        await self.request("bridge", (other,), {})
        self.join(other)

    async def unbridge(self):
        await self.request("unbridge", (), {})
        self.join(None)

    async def reject_transfer(self, *args, **kwargs):
        await self.request("reject_transfer", args, kwargs)

    def join(self, other: "FakeCall | None"):
        """Bridge this call with ``other``, or end its bridge when None."""
        for call in (self.bridged_with, other):
            if call is not None:
                call.bridged_with = None
                call.audio.bridged = False
        self.bridged_with = other
        self.audio.bridged = other is not None
        if other is not None:
            other.bridged_with = self
            other.audio.bridged = True

    async def request(self, name: str, args: tuple, kwargs: dict):
        """Record a request, run its action, then raise the error queued for it, if any."""
        self.requests.append(Request(name, args, kwargs))
        if name in self.actions:
            await self.actions[name]()
        self.failures.check(name)

    def establishment(self) -> asyncio.Future:
        """The future the call's establishment completes."""
        if self.established is None:
            self.established = asyncio.get_running_loop().create_future()
            # Read its error here too, so a refusal nobody awaits stays quiet.
            self.established.add_done_callback(lambda f: f.cancelled() or f.exception())
        return self.established


class FakeRuntime:
    """Stands in for the binding's ``Runtime``: records its start config and close."""

    def __init__(self):
        self.config = None
        self.closed = False

    async def start(self, config):
        self.config = config

    async def close(self):
        self.closed = True


class FakeUserAgent:
    """Stands in for the binding's ``UserAgent`` of one account."""

    def __init__(self, baresip: "FakeBaresip", account: Account):
        self.baresip = baresip
        self.account = account
        self.route: Callable[[FakeCall], None] | None = None

    @property
    def aor(self) -> str:
        return f"sip:{self.account.user}@{self.account.domain}"

    def on_incoming(self, route: Callable[[FakeCall], None]):
        self.route = route

    async def register(self):
        await self.baresip.register(self)

    async def unregister(self, timeout: float):
        await self.baresip.unregister(self)

    async def dial(
        self, uri: str, headers: dict | None = None, video: bool | str = False, **kwargs
    ):
        return self.baresip.dial(uri, headers=headers, video=video, **kwargs)


class FakeBaresip:
    """Replaces the baresip binding where the SIP connection imports it.

    It records the runtimes started, the accounts built, the registrations and
    the dials, and makes the calls. ``fail_next()`` makes the stack refuse a
    ``"create"``, ``"register"``, ``"unregister"`` or ``"dial"`` request, and
    ``on_register`` and ``on_dial`` run during a registration and a dial. A
    test calls ``close()`` when it ends.

    Args:
        monkeypatch: The test's ``monkeypatch`` fixture.
    """

    def __init__(self, monkeypatch):
        self.runtimes: list[FakeRuntime] = []
        self.accounts: list[Account] = []
        self.user_agents: list[FakeUserAgent] = []
        self.registrations: list[str] = []
        self.unregistrations: list[str] = []
        self.dials: list[Request] = []
        self.calls: list[FakeCall] = []
        self.connections: list[SIPConnection] = []
        self.failures = Failures()
        self.on_register: Callable[[], Awaitable[None]] | None = None
        self.on_dial: Callable[[FakeCall], None] | None = None
        self.handles = itertools.count(1)

        fake_user_agent = type("UserAgent", (), {"create": staticmethod(self.create_user_agent)})
        monkeypatch.setattr("pipecat.transports.sip.connection.Runtime", self.create_runtime)
        monkeypatch.setattr("pipecat.transports.sip.connection.UserAgent", fake_user_agent)
        monkeypatch.setattr("pipecat.transports.sip.connection.Account", self.create_account)

    @property
    def runtime(self) -> FakeRuntime:
        """The only runtime started."""
        (runtime,) = self.runtimes
        return runtime

    def connection(self, **kwargs) -> SIPConnection:
        """A connection on ``sip:1001@example.com``, disconnected when the test ends."""
        args: dict[str, Any] = dict(user="1001", domain="example.com", password="secret")
        args.update(kwargs)
        return self.track(SIPConnection(**args))

    def track(self, connection: SIPConnection) -> SIPConnection:
        """Disconnect ``connection`` when the test ends."""
        self.connections.append(connection)
        return connection

    def fail_next(self, name: str, error: BaseException):
        """Make the stack refuse the next ``name`` request with ``error``."""
        self.failures.fail_next(name, error)

    def make_call(
        self, peer: str = "sip:2002@example.com", headers: dict | None = None
    ) -> FakeCall:
        """A new call from or to ``peer``."""
        call = FakeCall(next(self.handles), peer, headers)
        self.calls.append(call)
        return call

    def ring(self, call: FakeCall | None = None, **kwargs) -> FakeCall:
        """Deliver an inbound call to the account's user agent.

        Args:
            call: The call to deliver; a new one, made with ``kwargs``, when None.
            **kwargs: ``make_call()`` arguments.
        """
        (user_agent,) = self.user_agents
        call = call or self.make_call(**kwargs)
        assert user_agent.route
        user_agent.route(call)
        return call

    async def close(self):
        """Disconnect every tracked connection and check the stack was shut down."""
        for connection in self.connections:
            # The transport's input and output each own the connection.
            for _ in range(2):
                await connection.disconnect()
        assert all(runtime.closed for runtime in self.runtimes), "a SIP runtime was left running"

    def create_runtime(self) -> FakeRuntime:
        runtime = FakeRuntime()
        self.runtimes.append(runtime)
        return runtime

    def create_account(self, **kwargs) -> Account:
        account = Account(**kwargs)
        self.accounts.append(account)
        return account

    async def create_user_agent(self, runtime: FakeRuntime, account: Account) -> FakeUserAgent:
        self.failures.check("create")
        user_agent = FakeUserAgent(self, account)
        self.user_agents.append(user_agent)
        return user_agent

    async def register(self, user_agent: FakeUserAgent):
        self.registrations.append(user_agent.aor)
        if self.on_register:
            await self.on_register()
        self.failures.check("register")

    async def unregister(self, user_agent: FakeUserAgent):
        self.user_agents.remove(user_agent)
        self.unregistrations.append(user_agent.aor)
        self.failures.check("unregister")

    def dial(self, uri: str, **kwargs) -> FakeCall:
        self.dials.append(Request("dial", (uri,), kwargs))
        self.failures.check("dial")
        call = self.make_call(uri)
        if self.on_dial:
            self.on_dial(call)
        return call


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


class SIPCall:
    """Runs a ``SIPTransport`` on a ``FakeBaresip`` in a pipeline.

    The pipeline is the transport's input, a collector of the frames it pushes
    downstream, the transport's output and a collector of the frames the output
    passes on, behind a collector of the frames pushed upstream.

    Args:
        baresip: The fake binding.
        connection: The connection to run; a new one when None.
        **params: ``SIPParams`` fields; audio in and out are enabled by default.
    """

    def __init__(self, baresip: FakeBaresip, connection: SIPConnection | None = None, **params):
        self.baresip = baresip
        self.connection = connection or baresip.connection()
        params = {"audio_in_enabled": True, "audio_out_enabled": True, **params}
        self.params = SIPParams(**params)
        self.transport = SIPTransport(self.connection, self.params)
        self.upstream = FrameCollector(FrameDirection.UPSTREAM)
        self.downstream = FrameCollector(FrameDirection.DOWNSTREAM)
        self.played = FrameCollector(FrameDirection.DOWNSTREAM)
        self.worker = PipelineWorker(
            Pipeline(
                [
                    self.upstream,
                    self.transport.input(),
                    self.downstream,
                    self.transport.output(),
                    self.played,
                ]
            ),
            enable_rtvi=False,
            cancel_on_idle_timeout=False,
        )
        self.events: list[tuple[str, tuple]] = []
        self.settled: set[str] = set()
        self.markers = itertools.count()
        self.run_task: asyncio.Task | None = None
        self.connected_calls = 0

        @self.transport.event_handler("on_client_connected")
        async def on_client_connected(transport, participant):
            self.connected_calls += 1

        @self.transport.event_handler("on_sip_info")
        async def on_sip_info(transport, data):
            if data["contentType"] == SETTLE_CONTENT_TYPE:
                self.settled.add(data["body"].decode())

    @property
    def call(self) -> FakeCall:
        """The last call made or received."""
        return self.baresip.calls[-1]

    def record(self, *names: str):
        """Record the transport's ``names`` events, with their arguments, in ``events``."""
        for name in names:

            async def handler(transport, *args, name=name):
                if name == "on_sip_info" and args[0]["contentType"] == SETTLE_CONTENT_TYPE:
                    return
                self.events.append((name, args))

            self.transport.add_event_handler(name, handler)

    def recorded(self, name: str) -> list[tuple]:
        """The arguments of each recorded ``name`` event."""
        return [args for event, args in self.events if event == name]

    def errors(self) -> list[str]:
        """The errors pushed upstream."""
        return [frame.error for frame in self.upstream.of_type(ErrorFrame)]

    async def dial_out(self, uri: str = "sip:9196@example.com") -> FakeCall:
        """Start a dial-out the far end answers, and wait until it's connected."""
        connected = self.connected_calls + 1
        _, error = await self.transport.start_dialout({"sipUri": uri})
        assert error is None
        self.call.connect_media()
        await wait_until(lambda: self.connected_calls == connected, "the call to connect")
        return self.call

    async def dial_in(self, **kwargs) -> FakeCall:
        """Receive a call, and wait until it's answered and connected."""
        connected = self.connected_calls + 1
        call = self.baresip.ring(**kwargs)
        await wait_until(lambda: call.requests_to("answer"), "the call to be answered")
        call.fire(Event.CALL_RTPESTAB, "audio")
        await wait_until(lambda: self.connected_calls == connected, "the call to connect")
        return call

    async def settle(self):
        """Wait until the transport has handled every call event fired so far.

        A SIP INFO marker travels through the same events as the rest, so it
        needs the transport's call to be active; without one, only the pipeline
        is flushed. A pipeline that has finished is not flushed.
        """
        if self.connection.has_active_call:
            marker = f"settle-{next(self.markers)}"
            (call,) = [c for c in self.baresip.calls if c.session_id == self.connection.session_id]
            call.send_info(SETTLE_CONTENT_TYPE, marker.encode())
            await wait_until(lambda: marker in self.settled, "the call events to be handled")
        if not (self.run_task and self.run_task.done()):
            await self.send()

    async def send(self, *frames: Frame):
        """Queue frames and wait until the pipeline has processed them."""
        for frame in frames:
            await self.worker.queue_frame(frame)
        assert await self.worker.flush_pipeline(), "the pipeline did not drain"

    async def play(self, *frames: Frame):
        """Queue frames and wait until the output has written them to the call.

        A text frame queued behind them leaves the output only once the audio
        before it has been written.
        """
        marker = TextFrame(f"played-{next(self.markers)}")
        for frame in (*frames, marker):
            await self.worker.queue_frame(frame)
        await wait_until(lambda: marker in self.played.frames, "the output to write the frames")

    async def end(self):
        """End the pipeline, which disconnects the call, and wait for it to finish."""
        assert self.run_task
        await self.worker.queue_frame(EndFrame())
        await asyncio.wait_for(self.run_task, WAIT_TIMEOUT_SECS)

    @contextlib.asynccontextmanager
    async def running(self) -> AsyncIterator["SIPCall"]:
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


@dataclass
class ClockTimer:
    """A sleep or a ``call_later()`` timer waiting for a ``TransportClock`` to reach it."""

    kind: str
    delay: float
    deadline: float
    action: Callable[[], Any]
    done: bool = False

    def cancel(self):
        """Drop the timer, as ``asyncio.TimerHandle.cancel()`` does."""
        self.done = True


class TransportClock:
    """Virtual time for the SIP transport module.

    Patched in as the module's ``asyncio``: its sleeps, and the ``call_later()``
    timers of the running loop it hands out, wait for this clock. Time moves
    only through ``advance()``, ``run_until()`` and ``run_for()``.
    """

    def __init__(self):
        self.now = 0.0
        self.timers: list[ClockTimer] = []

    def pending(self, kind: str | None = None) -> list[ClockTimer]:
        """The sleeps (``"sleep"``) and timers (``"timer"``) still waiting."""
        return [t for t in self.timers if not t.done and (kind is None or t.kind == kind)]

    async def sleep(self, delay: float, result=None):
        if delay <= 0:
            await asyncio.sleep(0)
            return result
        woken = asyncio.get_running_loop().create_future()
        timer = self.schedule("sleep", delay, lambda: woken.done() or woken.set_result(None))
        try:
            await woken
        finally:
            timer.cancel()
        return result

    def call_later(self, delay: float, callback: Callable, *args) -> ClockTimer:
        return self.schedule("timer", delay, lambda: callback(*args))

    def schedule(self, kind: str, delay: float, action: Callable[[], Any]) -> ClockTimer:
        timer = ClockTimer(kind, delay, self.now + delay, action)
        self.timers.append(timer)
        return timer

    def advance(self, seconds: float):
        """Move the clock on, running the sleeps and timers due by then."""
        self.now += seconds
        for timer in sorted(self.pending(), key=lambda t: t.deadline):
            if not timer.done and timer.deadline <= self.now:
                timer.done = True
                timer.action()
        self.timers = self.pending()

    async def run_until(self, predicate: Callable[[], Any], what: str):
        """Move from sleep to sleep until ``predicate`` holds."""
        try:
            async with asyncio.timeout(WAIT_TIMEOUT_SECS):
                while not predicate():
                    sleeps = self.pending("sleep")
                    if sleeps:
                        self.advance(min(t.deadline for t in sleeps) - self.now)
                    await asyncio.sleep(0.001)
        except TimeoutError:
            raise AssertionError(f"timed out waiting for {what}") from None

    async def run_for(self, seconds: float):
        """Move from sleep to sleep for ``seconds``."""
        until = self.now + seconds
        await self.run_until(lambda: self.now >= until, f"{seconds} s to pass")

    @contextlib.contextmanager
    def patching(self) -> Iterator["TransportClock"]:
        """Make the SIP transport module keep time on this clock."""
        with patch("pipecat.transports.sip.transport.asyncio", ClockAsyncio(self)):
            yield self


class ClockLoop:
    """The running loop, with its ``call_later()`` timers kept by a ``TransportClock``."""

    def __init__(self, clock: TransportClock, loop: asyncio.AbstractEventLoop):
        self.clock = clock
        self.loop = loop

    def __getattr__(self, name: str):
        return getattr(self.loop, name)

    def call_later(self, delay: float, callback: Callable, *args) -> ClockTimer:
        return self.clock.call_later(delay, callback, *args)


class ClockAsyncio:
    """The SIP transport module's ``asyncio``, keeping time on a ``TransportClock``."""

    def __init__(self, clock: TransportClock):
        self.clock = clock

    def __getattr__(self, name: str):
        return getattr(asyncio, name)

    async def sleep(self, delay: float, result=None):
        return await self.clock.sleep(delay, result)

    def get_running_loop(self) -> ClockLoop:
        return ClockLoop(self.clock, asyncio.get_running_loop())
