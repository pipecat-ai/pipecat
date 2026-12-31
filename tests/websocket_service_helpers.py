#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A local websocket server, a fake clock and test services for WebsocketService.

``WebsocketServer`` is a real ``websockets`` server on 127.0.0.1 that a test
scripts: it refuses handshakes with an HTTP status, and the test acts on each
connection it accepts (send, close with a code, drop without a close frame,
stop reading). It records the handshakes and how each connection ended.

``FakeClock`` keeps the time of ``pipecat.services.websocket_service``: its
``time.monotonic()``, sleeps and timeouts only move when a test advances it.

``EchoSTTService`` and ``EchoTTSService`` are built on the websocket service
bases the way providers are: the STT service turns every text message the
server sends into a transcription, and the TTS service sends the text it is
given to speak. ``BareClient`` uses ``WebsocketService`` outside a pipeline.
``ServiceRun`` runs a service in a pipeline, recording the frames it pushes,
the errors it reports and the events it emits.

``ConnectRecorder`` stands in for the module's ``websocket_connect``, recording
each connect, and ``LogRecorder`` records what is logged.
"""

import asyncio
import contextlib
import threading
import time
from collections import deque
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Iterator
from dataclasses import dataclass
from typing import Any
from unittest.mock import patch

from loguru import logger
from websockets.asyncio.client import connect as websocket_connect
from websockets.asyncio.server import ServerConnection, serve
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Request, Response
from websockets.protocol import State

from pipecat.frames.frames import (
    EndFrame,
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    PipelineFlushFrame,
    TranscriptionFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker, WorkerParams
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.settings import STTSettings, TTSSettings
from pipecat.services.stt_service import WebsocketSTTService
from pipecat.services.tts_service import WebsocketTTSService
from pipecat.services.websocket_service import WebsocketService
from pipecat.utils.asyncio.task_manager import TaskManager

WAIT_TIMEOUT_SECS = 5

SAMPLE_RATE = 16000

# The clock's first reading.
START = 1000.0

# Failed handshakes in a row after which a websocket service stops connecting.
MAX_CONNECT_FAILURES = 6

# The message an EchoSTTService fails to handle, raising the text after it.
FAIL_PREFIX = "error:"

# The message an EchoSTTService sends before it closes, when it says goodbye.
GOODBYE = "bye"


async def wait_until(predicate: Callable[[], Any], what: str):
    """Wait in real time for ``predicate`` to hold, failing the test if it doesn't."""
    try:
        async with asyncio.timeout(WAIT_TIMEOUT_SECS):
            while not predicate():
                await asyncio.sleep(0.005)
    except TimeoutError:
        raise AssertionError(f"timed out waiting for {what}") from None


def audio(size: int = 640) -> InputAudioRawFrame:
    """An audio frame of ``size`` bytes of silence."""
    return InputAudioRawFrame(audio=b"\0" * size, sample_rate=SAMPLE_RATE, num_channels=1)


# ---------------------------------------------------------------------------
# Fake clock
# ---------------------------------------------------------------------------


@dataclass
class Timer:
    """A sleep or timeout waiting for the clock to reach its deadline."""

    kind: str
    delay: float
    deadline: float
    future: asyncio.Future


class FakeClock:
    """Virtual time for the websocket service module.

    Time moves only through ``advance()`` and ``run_until()``. The delay of
    every sleep and timeout the module asks for is recorded in ``sleeps`` and
    ``timeouts``. Every random number the module draws falls ``jitter`` of the
    way into its range, from 0 to 1, so a backoff has no jitter by default.
    """

    def __init__(self):
        self.jitter = 0.0
        self.now = START
        self.sleeps: list[float] = []
        self.timeouts: list[float] = []
        self.timers: list[Timer] = []

    def monotonic(self) -> float:
        return self.now

    def uniform(self, low: float, high: float) -> float:
        """The module's ``random.uniform()``."""
        return low + (high - low) * self.jitter

    async def sleep(self, delay: float, result=None):
        """The module's ``asyncio.sleep()``."""
        self.sleeps.append(delay)
        await self.elapse("sleep", delay)
        return result

    async def elapse(self, kind: str, delay: float):
        """Wait until the clock has moved ``delay`` seconds on."""
        if delay <= 0:
            await asyncio.sleep(0)
            return
        timer = Timer(kind, delay, self.now + delay, asyncio.get_running_loop().create_future())
        self.timers.append(timer)
        try:
            await timer.future
        finally:
            self.timers.remove(timer)

    def pending(self, kind: str | None = None) -> list[Timer]:
        """The sleeps and timeouts still waiting, of ``kind`` if given."""
        return [
            timer
            for timer in self.timers
            if not timer.future.done() and (kind is None or timer.kind == kind)
        ]

    async def wait_for(self, kind: str) -> Timer:
        """Wait until the module waits on a sleep or timeout of ``kind``, and return it."""
        await wait_until(lambda: self.pending(kind), f"a {kind}")
        return self.pending(kind)[0]

    def advance(self, seconds: float):
        """Move the clock on, ending the sleeps and timeouts due by then."""
        self.advance_to(self.now + seconds)

    def wake_early(self, timer: Timer, by: float):
        """End ``timer`` ``by`` seconds before its deadline, as asyncio's timers may."""
        self.now = max(self.now, timer.deadline - by)
        timer.future.set_result(None)

    def advance_to(self, when: float):
        self.now = max(self.now, when)
        for timer in self.pending():
            if timer.deadline <= self.now:
                timer.future.set_result(None)

    async def run_until(self, predicate: Callable[[], Any], what: str):
        """Move from sleep to sleep until ``predicate`` holds."""
        try:
            async with asyncio.timeout(WAIT_TIMEOUT_SECS):
                while not predicate():
                    sleeps = self.pending("sleep")
                    if sleeps:
                        self.advance_to(min(timer.deadline for timer in sleeps))
                    await asyncio.sleep(0.005)
        except TimeoutError:
            raise AssertionError(f"timed out waiting for {what}") from None

    @contextlib.contextmanager
    def patching(self) -> Iterator["FakeClock"]:
        """Make the websocket service module keep time on this clock."""
        module = "pipecat.services.websocket_service"
        with (
            patch(f"{module}.time", ModuleTime(self)),
            patch(f"{module}.asyncio", ModuleAsyncio(self)),
            patch(f"{module}.random.uniform", self.uniform),
        ):
            yield self


class ModuleTime:
    """The module's ``time``, read from a ``FakeClock``."""

    def __init__(self, clock: FakeClock):
        self.clock = clock

    def __getattr__(self, name: str):
        return getattr(time, name)

    def monotonic(self) -> float:
        return self.clock.monotonic()


class VirtualTimeout:
    """``asyncio.timeout()`` on a ``FakeClock``."""

    def __init__(self, clock: FakeClock, delay: float | None):
        self.clock = clock
        self.delay = delay
        self.timeout = asyncio.timeout(None)
        self.watcher: asyncio.Future | None = None

    async def __aenter__(self):
        await self.timeout.__aenter__()
        if self.delay is not None:
            self.clock.timeouts.append(self.delay)
            self.watcher = asyncio.ensure_future(self.expire(self.delay))
        return self

    async def __aexit__(self, *exc_info):
        if self.watcher:
            self.watcher.cancel()
        return await self.timeout.__aexit__(*exc_info)

    def expired(self) -> bool:
        return self.timeout.expired()

    async def expire(self, delay: float):
        await self.clock.elapse("timeout", delay)
        self.timeout.reschedule(asyncio.get_running_loop().time())


class ModuleAsyncio:
    """The module's ``asyncio``, with its sleeps and timeouts kept by a ``FakeClock``."""

    def __init__(self, clock: FakeClock):
        self.clock = clock

    def __getattr__(self, name: str):
        return getattr(asyncio, name)

    async def sleep(self, delay: float, result=None):
        return await self.clock.sleep(delay, result)

    def timeout(self, delay: float | None) -> VirtualTimeout:
        return VirtualTimeout(self.clock, delay)


# ---------------------------------------------------------------------------
# Log recorder
# ---------------------------------------------------------------------------


class LogRecorder:
    """Records the messages logged while it is installed."""

    def __init__(self):
        self.messages: list[str] = []

    def write(self, message):
        self.messages.append(str(message).rstrip("\n"))

    def matching(self, text: str) -> list[str]:
        """The messages that contain ``text``."""
        return [message for message in self.messages if text in message]

    async def wait_for(self, text: str, count: int = 1):
        """Wait until ``count`` messages contain ``text``."""
        await wait_until(lambda: len(self.matching(text)) >= count, f"a log with {text!r}")

    @contextlib.contextmanager
    def installed(self) -> Iterator["LogRecorder"]:
        handler_id = logger.add(self.write, level="DEBUG", format="{message}")
        try:
            yield self
        finally:
            logger.remove(handler_id)


# ---------------------------------------------------------------------------
# Websocket server
# ---------------------------------------------------------------------------


@dataclass
class Refusal:
    """An HTTP response refusing a handshake."""

    status: int = 429
    retry_after: str | None = None


@dataclass
class Handshake:
    """A handshake the server received, and the status it was refused with, if any."""

    path: str
    headers: Headers
    time: float
    refused: int | None


class PeerConnection:
    """One connection as the server sees it."""

    def __init__(self, websocket: ServerConnection):
        self.websocket = websocket
        self.received: list[str | bytes] = []
        self.ended = asyncio.Event()
        self.close_code: int | None = None

    @property
    def open(self) -> bool:
        return not self.ended.is_set()

    async def send(self, message: str | bytes):
        await self.websocket.send(message)

    async def close(self, code: int = 1000, reason: str = ""):
        """Close the connection with a closing handshake."""
        await self.websocket.close(code, reason)

    def drop(self):
        """Drop the connection without a closing handshake."""
        self.websocket.transport.abort()

    def stop_reading(self):
        """Stop reading, as a peer that has stalled does."""
        self.websocket.transport.pause_reading()

    def resume_reading(self):
        self.websocket.transport.resume_reading()

    async def wait_ended(self) -> int | None:
        """Wait until the connection has ended, and return its close code."""
        try:
            await asyncio.wait_for(self.ended.wait(), WAIT_TIMEOUT_SECS)
        except TimeoutError:
            raise AssertionError("timed out waiting for the connection to end") from None
        return self.close_code

    async def wait_received(self, count: int):
        await wait_until(lambda: len(self.received) >= count, f"{count} messages")


class WebsocketServer:
    """A local websocket server, scripted by the test.

    Handshakes are refused with the queued refusals first, then with
    ``refuse_every`` if set. Each accepted connection is sent ``greeting``,
    then handed to ``on_connect``, then read until it ends.

    Args:
        now: The clock handshake times are read from.
    """

    def __init__(self, now: Callable[[], float] = time.monotonic):
        self.now = now
        self.handshakes: list[Handshake] = []
        self.connections: list[PeerConnection] = []
        self.refusals: deque[Refusal] = deque()
        self.refuse_every: Refusal | None = None
        self.greeting: list[str] = []
        self.on_connect: Callable[[PeerConnection], Awaitable[None]] | None = None
        self.port = 0

    @property
    def uri(self) -> str:
        return f"ws://127.0.0.1:{self.port}/listen"

    @property
    def host(self) -> str:
        return f"127.0.0.1:{self.port}"

    def refuse(self, *refusals: Refusal):
        """Refuse the next handshakes, one per refusal."""
        self.refusals.extend(refusals)

    @property
    def handshake_times(self) -> list[float]:
        return [handshake.time for handshake in self.handshakes]

    async def wait_handshakes(self, count: int):
        await wait_until(lambda: len(self.handshakes) >= count, f"{count} handshakes")

    async def connection(self, index: int) -> PeerConnection:
        """Wait for the connection at ``index`` and return it."""
        await wait_until(lambda: len(self.connections) > index, f"connection {index}")
        return self.connections[index]

    @contextlib.asynccontextmanager
    async def serving(self) -> AsyncIterator["WebsocketServer"]:
        async with serve(
            self.handle, "127.0.0.1", 0, process_request=self.process_request
        ) as server:
            self.port = server.sockets[0].getsockname()[1]
            self._listener = server.server
            try:
                yield self
            finally:
                for connection in self.connections:
                    if connection.open:
                        connection.drop()

    def stop_listening(self):
        """Refuse new connections, and keep the open ones."""
        self._listener.close()

    def process_request(self, websocket: ServerConnection, request: Request) -> Response | None:
        refusal = self.refusals.popleft() if self.refusals else self.refuse_every
        self.handshakes.append(
            Handshake(
                path=request.path,
                headers=request.headers,
                time=self.now(),
                refused=refusal.status if refusal else None,
            )
        )
        if not refusal:
            return None
        response = websocket.respond(refusal.status, "Refused\n")
        if refusal.retry_after is not None:
            response.headers["Retry-After"] = refusal.retry_after
        return response

    async def handle(self, websocket: ServerConnection):
        connection = PeerConnection(websocket)
        self.connections.append(connection)
        try:
            for message in self.greeting:
                await websocket.send(message)
            if self.on_connect:
                await self.on_connect(connection)
            async for message in websocket:
                connection.received.append(message)
        except ConnectionClosed:
            pass
        finally:
            await websocket.wait_closed()
            connection.close_code = websocket.close_code
            connection.ended.set()


@contextlib.contextmanager
def serving_in_a_thread() -> Iterator[str]:
    """Run a quiet server on an event loop of its own, and yield its URI.

    It keeps answering pings while the test's event loop is blocked.
    """

    async def read(websocket: ServerConnection):
        async for _ in websocket:
            pass

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever)
    thread.start()

    async def start():
        return await serve(read, "127.0.0.1", 0)

    async def stop(server):
        server.close()
        await server.wait_closed()

    try:
        server = asyncio.run_coroutine_threadsafe(start(), loop).result(WAIT_TIMEOUT_SECS)
        yield f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        asyncio.run_coroutine_threadsafe(stop(server), loop).result(WAIT_TIMEOUT_SECS)
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join()
        loop.close()


class ConnectRecorder:
    """Stands in for the module's ``websocket_connect``, recording each connect.

    It connects with ``connect``, by default the real ``websockets`` one, and
    records the arguments of every connect and the connections it opened.
    """

    def __init__(self, connect: Callable[..., Any] = websocket_connect):
        self.connect = connect
        self.calls: list[tuple[str, dict]] = []
        self.connections: list[Any] = []

    async def __call__(self, uri: str, **kwargs):
        self.calls.append((uri, kwargs))
        connection = await self.connect(uri, **kwargs)
        self.connections.append(connection)
        return connection

    @contextlib.contextmanager
    def patching(self) -> Iterator["ConnectRecorder"]:
        with patch("pipecat.services.websocket_service.websocket_connect", self):
            yield self


# ---------------------------------------------------------------------------
# Test services
# ---------------------------------------------------------------------------


class EchoSTTService(WebsocketSTTService):
    """Transcribes by echoing: each text message from the server is a transcription.

    It connects at start and runs the receive loop, which reconnects when the
    connection drops. A message starting with ``FAIL_PREFIX`` fails to be
    handled. A change of settings reconnects.

    Args:
        uri: The server to connect to.
        connect_kwargs: Arguments for every connect.
        raise_connect_errors: Whether a failed connect raises, rather than
            reporting the error and leaving no connection.
        read_with_recv: Read with ``recv()``, which raises when the server
            closes normally, rather than iterating, which ends.
        confirmation: A message the server confirms each connection with. The
            messages before it are interim transcriptions.
        confirmation_timeout: How long to wait for the confirmation.
        goodbye: Send ``GOODBYE`` on disconnect and wait for the server to close
            the connection.
        switch_on_settings: Change settings by opening a new connection before
            dropping the old one, rather than disconnecting and connecting.
        send_with_retry: Send audio with the deprecated ``send_with_retry``.
        **kwargs: Arguments for ``WebsocketSTTService``.
    """

    def __init__(
        self,
        uri: str,
        *,
        connect_kwargs: dict | None = None,
        raise_connect_errors: bool = True,
        read_with_recv: bool = False,
        confirmation: str | None = None,
        confirmation_timeout: float = 10.0,
        goodbye: bool = False,
        switch_on_settings: bool = False,
        send_with_retry: bool = False,
        **kwargs,
    ):
        super().__init__(
            sample_rate=SAMPLE_RATE, settings=STTSettings(model="echo", language=None), **kwargs
        )
        self._uri = uri
        self._connect_kwargs = connect_kwargs or {}
        self._raise_connect_errors = raise_connect_errors
        self._read_with_recv = read_with_recv
        self._confirmation = confirmation
        self._confirmation_timeout = confirmation_timeout
        self._goodbye = goodbye
        self._switch_on_settings = switch_on_settings
        self._send_with_retry = send_with_retry
        self._confirmed = asyncio.Event()
        self._receive_task: asyncio.Task | None = None

    async def start(self, frame):
        await super().start(frame)
        await self._connect()

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        if self._send_with_retry:
            await self.send_with_retry(audio, self._report_error)
        elif self._websocket and self._websocket.state is State.OPEN:
            try:
                await self._websocket.send(audio)
            except Exception as e:
                await self.push_error(error_msg=f"Error sending audio: {e}", exception=e)
        yield None

    async def _update_settings(self, delta: STTSettings) -> dict[str, Any]:
        changed = await super()._update_settings(delta)
        if changed and self._switch_on_settings:
            await self._switch_connection()
        elif changed:
            await self._disconnect()
            await self._connect()
        return changed

    async def _connect(self):
        await super()._connect()
        try:
            await self._connect_websocket()
        except Exception as e:
            await self.push_error(error_msg=f"Unable to connect: {e}", exception=e)
        self._start_receiving()

    async def _disconnect(self):
        await super()._disconnect()
        was_open = self._websocket is not None and self._websocket.state is State.OPEN
        await self._disconnect_websocket()
        # Closing the connection ends the receive loop on its own.
        if was_open and self._receive_task:
            await asyncio.wait({self._receive_task}, timeout=WAIT_TIMEOUT_SECS)
        if self._receive_task:
            await self.cancel_task(self._receive_task)
            self._receive_task = None

    async def _connect_websocket(self):
        self._confirmed.clear()
        try:
            self._websocket = await self._websocket_connect(self._uri, **self._connect_kwargs)
        except Exception as e:
            self._websocket = None
            if self._raise_connect_errors:
                raise
            await self.push_error(error_msg=f"Unable to connect: {e}", exception=e)
            return
        if not self._confirmation:
            await self._call_event_handler("on_connected")

    async def _disconnect_websocket(self):
        try:
            if self._websocket:
                if self._goodbye and self._websocket.state is State.OPEN:
                    await self._websocket.send(GOODBYE)
                    await self._websocket.wait_closed()
                await self._websocket.close()
        finally:
            self._websocket = None
            await self._call_event_handler("on_disconnected")

    async def _receive_messages(self):
        messages = aiter(self._get_websocket())
        if self._confirmation:
            if not await self._receive_until_confirmed(
                messages, self._confirmed, self._handle_message, self._confirmation_timeout
            ):
                return
            await self._call_event_handler("on_connected")
        if self._read_with_recv:
            while True:
                await self._handle_message(await self._get_websocket().recv())
        async for message in messages:
            await self._handle_message(message)

    def _get_websocket(self):
        if not self._websocket:
            raise ConnectionError("not connected")
        return self._websocket

    def _start_receiving(self):
        if not self._receive_task:
            self._receive_task = self.create_task(self._receive_task_handler(self._report_error))

    async def _switch_connection(self):
        websocket = await self._websocket_connect(self._uri, **self._connect_kwargs)
        if self._receive_task:
            await self.cancel_task(self._receive_task)
            self._receive_task = None
        self._websocket = websocket
        self._start_receiving()

    async def _handle_message(self, message: str | bytes):
        if isinstance(message, str) and message.startswith(FAIL_PREFIX):
            raise ValueError(message.removeprefix(FAIL_PREFIX))
        text = str(message)
        if self._confirmation and not self._confirmed.is_set():
            await self.push_frame(InterimTranscriptionFrame(text, "", ""))
            if message == self._confirmation:
                self._confirmed.set()
            return
        await self.push_frame(TranscriptionFrame(text, "", ""))


class EchoTTSService(WebsocketTTSService):
    """Speaks by sending the server the text, connecting at start.

    The base class connects again on demand, before the text gets here. A failed connect reports an error and leaves no connection. A change of
    settings or an interruption disconnects and connects, dropping what the
    server was synthesizing.

    Args:
        uri: The server to connect to.
        **kwargs: Arguments for ``WebsocketTTSService``.
    """

    def __init__(self, uri: str, **kwargs):
        super().__init__(
            sample_rate=SAMPLE_RATE,
            max_consecutive_zero_audio_contexts=0,
            settings=TTSSettings(model="echo", voice="echo", language=None),
            **kwargs,
        )
        self._uri = uri

    async def start(self, frame):
        await super().start(frame)
        await self._connect()

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        if self._websocket and self._connection_open():
            await self._websocket.send(text)
        yield None

    async def _update_settings(self, delta: TTSSettings) -> dict[str, Any]:
        changed = await super()._update_settings(delta)
        if changed:
            await self._disconnect()
            await self._connect()
        return changed

    async def _handle_interruption(self, frame: InterruptionFrame, direction: FrameDirection):
        await super()._handle_interruption(frame, direction)
        await self._disconnect()
        await self._connect()

    async def _connect(self):
        await super()._connect()
        await self._connect_websocket()
        if self._websocket:
            self._start_receive_task()

    async def _disconnect(self):
        await super()._disconnect()
        if self._receive_task:
            await self.cancel_task(self._receive_task)
            self._receive_task = None
        await self._disconnect_websocket()

    async def _connect_websocket(self):
        try:
            self._websocket = await self._websocket_connect(self._uri)
        except Exception as e:
            self._websocket = None
            await self.push_error(error_msg=f"Error connecting: {e}", exception=e)

    async def _disconnect_websocket(self):
        try:
            if self._websocket:
                await self._websocket.close()
        finally:
            self._websocket = None

    async def _receive_messages(self):
        if not self._websocket:
            raise ConnectionError("not connected")
        async for _ in self._websocket:
            pass


class BareClient(WebsocketService):
    """A websocket client that isn't a frame processor, collecting what the server sends.

    Args:
        uri: The server to connect to.
        **kwargs: Arguments for ``WebsocketService``.
    """

    def __init__(self, uri: str, **kwargs):
        super().__init__(**kwargs)
        self._uri = uri
        self._receive_task: asyncio.Task | None = None
        self.messages: list[str | bytes] = []

    async def open(self):
        """Connect and start receiving."""
        await self._connect()
        await self._connect_websocket()
        self._receive_task = asyncio.create_task(self._receive_task_handler(self._report_error))

    async def close(self):
        """Stop receiving and disconnect."""
        await self._disconnect()
        if self._receive_task:
            self._receive_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._receive_task
        await self._disconnect_websocket()

    async def _connect_websocket(self):
        self._websocket = await self._websocket_connect(self._uri)

    async def _disconnect_websocket(self):
        try:
            if self._websocket:
                await self._websocket.close()
        finally:
            self._websocket = None

    async def _receive_messages(self):
        if not self._websocket:
            raise ConnectionError("not connected")
        async for message in self._websocket:
            self.messages.append(message)


# ---------------------------------------------------------------------------
# Pipeline harness
# ---------------------------------------------------------------------------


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

    def of_type(self, *frame_types: type[Frame]) -> list[Frame]:
        return [f for f in self.frames if isinstance(f, frame_types)]


@dataclass
class ReportedError:
    """An error the service pushed, and whether it was still usable after it."""

    frame: ErrorFrame
    usable: bool

    @property
    def message(self) -> str:
        return self.frame.error


class ServiceRun:
    """Runs a websocket service in a pipeline, between two frame collectors.

    It records the errors the service pushes (with whether it was still usable
    after each), its connection errors, its usability changes and how many
    times it connected.

    Args:
        service: The service to run.
    """

    def __init__(self, service: FrameProcessor):
        self.service = service
        self.upstream = FrameCollector(FrameDirection.UPSTREAM)
        self.downstream = FrameCollector(FrameDirection.DOWNSTREAM)
        self.worker = PipelineWorker(
            Pipeline([self.upstream, service, self.downstream]),
            params=PipelineParams(audio_in_sample_rate=SAMPLE_RATE),
            enable_rtvi=False,
            cancel_on_idle_timeout=False,
        )
        self.errors: list[ReportedError] = []
        self.connection_errors: list[str] = []
        self.usable_changes: list[bool] = []
        self.connected = 0
        self.run_task: asyncio.Task | None = None

        @service.event_handler("on_error")
        def on_error(processor, error: ErrorFrame):
            self.errors.append(ReportedError(error, processor.is_usable))

        @service.event_handler("on_connection_error")
        async def on_connection_error(service, error: str):
            self.connection_errors.append(error)

        @service.event_handler("on_usable_changed")
        async def on_usable_changed(service, usable: bool):
            self.usable_changes.append(usable)

        @service.event_handler("on_connected")
        async def on_connected(service):
            self.connected += 1

    @property
    def error_messages(self) -> list[str]:
        return [error.message for error in self.errors]

    def transcripts(self) -> list[tuple[str, str]]:
        """The transcriptions pushed downstream: ``("interim" | "final", text)``."""
        return [
            ("interim" if isinstance(f, InterimTranscriptionFrame) else "final", f.text)
            for f in self.downstream.of_type(InterimTranscriptionFrame, TranscriptionFrame)
        ]

    async def wait_errors(self, count: int):
        await wait_until(lambda: len(self.errors) >= count, f"{count} errors")

    async def wait_connection_errors(self, count: int):
        await wait_until(lambda: len(self.connection_errors) >= count, f"{count} connection errors")

    async def wait_transcripts(self, count: int):
        await wait_until(lambda: len(self.transcripts()) >= count, f"{count} transcriptions")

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
    async def running(self) -> AsyncIterator["ServiceRun"]:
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
            await asyncio.wait_for(self.run_task, WAIT_TIMEOUT_SECS)


@contextlib.asynccontextmanager
async def running(
    server: WebsocketServer,
    make_service: Callable[[str], FrameProcessor],
    clock: FakeClock | None = None,
) -> AsyncIterator[ServiceRun]:
    """Serve, then run the service ``make_service`` builds for the server's URI.

    Args:
        server: The server to serve.
        make_service: Builds the service from the server's URI.
        clock: The clock the websocket service module keeps time on, if faked.
    """
    with clock.patching() if clock else contextlib.nullcontext():
        async with server.serving():
            run = ServiceRun(make_service(server.uri))
            async with run.running():
                yield run
