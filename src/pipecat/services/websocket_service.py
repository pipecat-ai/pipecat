#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Base websocket service with automatic reconnection and error handling."""

import asyncio
import contextlib
import random
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Protocol

from loguru import logger
from websockets.asyncio.client import ClientConnection
from websockets.asyncio.client import connect as websocket_connect
from websockets.exceptions import (
    ConnectionClosed,
    ConnectionClosedError,
    ConnectionClosedOK,
    InvalidStatus,
)
from websockets.protocol import State
from websockets.uri import parse_uri

from pipecat.frames.frames import ErrorFrame
from pipecat.utils.deprecation import deprecated
from pipecat.utils.network import QuickFailureTracker, exponential_backoff_time


class WebsocketConnectDeferredError(ConnectionError):
    """Raised instead of opening a connection while failed attempts hold it back.

    :meth:`WebsocketService._websocket_connect` raises it without a handshake,
    either during the wait that follows a failed one or once the service has
    given up connecting.
    """


class WebsocketConnection(Protocol):
    """The websocket connection API a websocket service uses.

    A ``websockets`` client connection provides it. A service can store anything
    else that does, such as a connection that reconnects on its own.
    """

    @property
    def state(self) -> State:
        """The connection's state."""
        ...

    async def send(self, message: str | bytes) -> None:
        """Send a message."""
        ...

    async def recv(self) -> str | bytes:
        """Receive the next message."""
        ...

    async def ping(self) -> Awaitable[float]:
        """Send a protocol ping, returning a future for its pong."""
        ...

    async def close(self) -> None:
        """Close the connection."""
        ...

    async def wait_closed(self) -> None:
        """Wait until the connection is closed."""
        ...

    def __aiter__(self) -> AsyncIterator[str | bytes]:
        """Iterate over received messages until the connection closes normally."""
        ...


class ReportErrorCallback(Protocol):
    """Reports an error a websocket service ran into.

    Implemented by the owning service, which usually pairs pushing the error
    frame with a connection-error event of its own.
    """

    async def __call__(self, error: ErrorFrame, force_treat_as_permanent: bool = False) -> None:
        """Report the error.

        Args:
            error: The error frame to report.
            force_treat_as_permanent: Whether to treat the error as one that will
                keep recurring, leaving the service unable to do any more
                work. Leaving it False doesn't keep the service usable, since
                the error's own category may cost it its usability.
        """
        ...


# Default ceiling, in seconds, on the websocket closing handshake. Disconnect
# runs while a service handles the EndFrame, before the frame continues
# downstream, so an unacknowledged close delays pipeline shutdown by this much.
# The websockets default of 10s is long enough to be noticeable once several
# websocket services tear down in sequence.
WS_CLOSE_TIMEOUT = 2.0

# Default ceiling, in seconds, on a single websocket send. A send only waits
# once the peer has stopped taking data and the write buffers are full, so on a
# working connection it returns immediately.
WS_SEND_TIMEOUT = 5.0

# Ceiling, in seconds, on opening a connection while reconnecting, from DNS lookup
# to the end of the websocket handshake. A stalled network costs each attempt this
# much, and a live conversation is silent meanwhile. A first connection gets the
# longer websockets default, since its server may still be starting up.
WS_RECONNECT_OPEN_TIMEOUT = 5.0

# Default ceiling, in seconds, on hearing nothing from an STT service's peer, not
# even the pong to a ping, before the connection is dropped. A peer that vanished
# without closing (a provider server that died, a NAT that forgot the connection) looks
# like one with nothing to transcribe. Without this, it is noticed once a send stalls for
# WS_SEND_TIMEOUT, which takes the longer the less audio is sent to fill the buffers, or
# when the websockets keepalive gives up after 20 to 40s. The user isn't heard meanwhile.
WS_LIVENESS_TIMEOUT = 6.0


class _BoundedConnection(ClientConnection):
    """Websocket connection with bounded sends that reports an unacknowledged close.

    ``websockets`` enforces ``close_timeout`` internally and absorbs the outcome:
    :meth:`close` returns normally whether the peer acknowledged the handshake or
    the deadline expired and the connection was dropped. Timing the call is the
    only way to tell those apart, which keeps a teardown that silently cost
    ``close_timeout`` from going unnoticed.

    ``websockets`` puts no bound on :meth:`send`: once the peer stops reading and
    the write buffer fills, the send waits until the connection drops, and TCP can
    take many minutes to notice. ``send_timeout`` bounds that wait.

    A peer that vanished without closing the connection takes data for a while and
    never answers. :meth:`watch_liveness` drops the connection once nothing has
    arrived for a given time.
    """

    send_timeout: float | None = None
    _liveness_task: asyncio.Task | None = None
    _last_received = 0.0

    def data_received(self, data: bytes) -> None:
        """Note that the peer is alive, then handle the data."""
        self._last_received = self.loop.time()
        super().data_received(data)

    def watch_liveness(self, uri: str, timeout: float) -> None:
        """Drop the connection once nothing has arrived for ``timeout`` seconds.

        Any data counts, so a peer that keeps sending isn't pinged. One that has been
        quiet for a third of ``timeout`` is, and has the rest of it to answer.
        While reading is paused, because messages wait to be handled, nothing can
        arrive and the time doesn't count.

        This starts once the peer has answered a first ping, sent after a third of
        ``timeout``. A peer that hasn't may be slow to start or not answer pings at
        all, and a new connection wouldn't help. Nor would it during a network outage,
        so if a new connection can't reach the peer either, this waits for the answer.

        Args:
            uri: The URI this connection was opened with.
            timeout: Time, in seconds, without hearing from the peer. One that goes
                silent while a ping is out can take a sixth longer to be noticed.
        """
        self._last_received = self.loop.time()
        self._liveness_task = self.loop.create_task(self._watch_liveness(uri, timeout))

    async def _watch_liveness(self, uri: str, timeout: float) -> None:
        quiet_before_ping = timeout / 3
        parsed = parse_uri(uri)
        host, port = parsed.host, parsed.port
        await asyncio.wait({self.connection_lost_waiter}, timeout=quiet_before_ping)
        await self._ping_and_wait()
        while self.state is State.OPEN:
            if not self.transport.is_reading():
                self._last_received = self.loop.time()
            last_received = self._last_received
            quiet = self.loop.time() - last_received
            if quiet < quiet_before_ping:
                await asyncio.wait({self.connection_lost_waiter}, timeout=quiet_before_ping - quiet)
                continue

            answer = self.loop.create_task(self._ping_and_wait())
            # The ping goes out before its answer is timed.
            await asyncio.wait({answer}, timeout=0)
            deadline = self.loop.time() + timeout - quiet_before_ping
            await asyncio.wait({answer}, timeout=quiet_before_ping / 2)
            if self._last_received == last_received and self.state is State.OPEN:
                if not await self._accepts_connections(host, port, quiet_before_ping):
                    # The network is down. TCP holds what was sent and delivers it if
                    # the connection outlives the outage.
                    await asyncio.wait({answer})
                await asyncio.wait({answer}, timeout=deadline - self.loop.time())
            answer.cancel()
            if self._last_received != last_received or self.state is not State.OPEN:
                continue

            # No closing handshake: there is nobody to complete it.
            self.transport.abort()
            logger.warning(
                f"Websocket peer {host}:{port} sent nothing for {timeout}s and did not answer a "
                f"ping, dropping the connection"
            )
            return

    async def _ping_and_wait(self) -> None:
        with contextlib.suppress(ConnectionClosed):
            pong = asyncio.ensure_future(await self.ping())
            # Unlike awaiting the pong, this leaves it alone when cancelled. Before
            # 14.2, websockets fails on a pong whose waiter was cancelled.
            await asyncio.wait({pong})

    async def _accepts_connections(self, host: str, port: int, timeout: float) -> bool:
        """Whether ``host`` accepts a new TCP connection within ``timeout``.

        This goes around any proxy, which would accept one whatever the network past
        it is like.
        """
        attempt = self.loop.create_task(self.loop.create_connection(asyncio.Protocol, host, port))
        await asyncio.wait({attempt}, timeout=timeout)
        if not attempt.done():
            attempt.cancel()
            return False
        if attempt.exception():
            return False
        transport, _ = attempt.result()
        transport.abort()
        return True

    async def send(self, *args, **kwargs) -> None:
        """Send a message, dropping the connection if the send stalls.

        The transport is aborted rather than closed: a closing handshake writes
        to the same full buffer and would wait just as long. The abort releases
        anything else waiting on the connection (such as the keepalive ping),
        and the send fails the way any dropped connection does, so callers'
        ``ConnectionClosed`` handling and the receive loop's reconnect take over.

        Args:
            *args: Positional arguments passed to ``send()``.
            **kwargs: Keyword arguments passed to ``send()``.

        Raises:
            ConnectionClosedError: If the send did not complete within
                ``send_timeout``.
        """
        if self.send_timeout is None:
            await super().send(*args, **kwargs)
            return

        try:
            async with asyncio.timeout(self.send_timeout) as timeout:
                await super().send(*args, **kwargs)
        except TimeoutError as e:
            if not timeout.expired():
                raise
            peer = self.request.headers["Host"] if self.request else self.remote_address
            logger.warning(
                f"Websocket send to {peer} did not complete within {self.send_timeout}s; "
                f"the peer has stopped reading, dropping the connection"
            )
            # The same steps websockets takes when one of its own sends fails.
            # abort() drops the connection along with its unsent data, and
            # connection_lost() then runs on the next loop iteration, marking
            # the connection CLOSED and setting close_exc (code 1006). The wait
            # is shielded because other tasks await the same future.
            self.transport.abort()
            await asyncio.shield(self.connection_lost_waiter)
            raise self.protocol.close_exc from e

    async def close(self, code: int = 1000, reason: str = "") -> None:
        """Close the connection, logging if the peer never acknowledged it.

        Args:
            code: WebSocket close code.
            reason: WebSocket close reason.
        """
        start = time.monotonic()
        try:
            await super().close(code, reason)
        finally:
            elapsed = time.monotonic() - start
            if self.close_timeout is not None and elapsed >= self.close_timeout:
                # Immediately follows the owning service's "Disconnecting from
                # ..." log, so the connection needs no further identification.
                logger.debug(
                    f"Peer did not acknowledge the websocket close within "
                    f"{self.close_timeout}s; connection dropped"
                )


class WebsocketService(ABC):
    """Base class for websocket-based services with automatic reconnection.

    Provides websocket connection management, automatic reconnection with
    exponential backoff, connection verification, and error handling.
    Subclasses implement service-specific connection and message handling logic.

    Reconnection gives up in two ways, both leaving the service unusable: the
    provider rejects the configuration, which no amount of retrying will fix,
    or the attempts are exhausted. Errors are reported through a
    ``report_error`` callback, which takes the same optional
    ``force_treat_as_permanent`` flag as
    :meth:`~pipecat.processors.frame_processor.FrameProcessor.push_error_frame`,
    so that giving up and saying so are the same act.

    Opening a connection is held back after failed handshakes, wherever the
    attempt comes from: a service that connects on demand, for example on each
    text to speak, doesn't make a new handshake each time. The first failure
    is retried on the next attempt, since a one-off failure shouldn't cost the
    next request. After a second failure in a row, :meth:`_websocket_connect`
    raises :class:`WebsocketConnectDeferredError` instead of connecting until
    the reconnect backoff has passed. A refused handshake's ``Retry-After`` can
    ask for a longer wait after any failure. After ``_connect_max_failures``
    failed handshakes in a row it reports the error as permanent and stops
    connecting until the service is made usable again. The receive loop's
    reconnects wait out their own backoff, so they aren't held back, but their
    failures count toward the same limit.
    """

    # Failed handshakes in a row after which the service stops connecting: a
    # first connect, then the five attempts to reconnect.
    _connect_max_failures = 6
    # The longest wait, in seconds, a refused handshake's ``Retry-After`` gets.
    _connect_max_retry_after = 30.0

    def __init__(
        self,
        *,
        reconnect_backoff_min_wait: float = 0.5,
        reconnect_backoff_max_wait: float = 10.0,
        reconnect_on_error: bool = True,
        ws_close_timeout: float = WS_CLOSE_TIMEOUT,
        ws_send_timeout: float | None = WS_SEND_TIMEOUT,
        ws_liveness_timeout: float | None = None,
        **kwargs,
    ):
        """Initialize the websocket service.

        Args:
            reconnect_backoff_min_wait: Time, in seconds, to wait after the first
                failed reconnection attempt. The wait doubles after each later
                one, and up to half of it is added at random so that sessions
                dropped together don't reconnect together.
            reconnect_backoff_max_wait: Maximum time, in seconds, to wait between
                reconnection attempts.
            reconnect_on_error: Whether to automatically reconnect on connection errors.
            ws_close_timeout: Maximum time, in seconds, to wait for the peer to
                acknowledge the websocket closing handshake before dropping the
                connection. Applied to connections opened through
                :meth:`_websocket_connect`. Increase it for peers that need
                longer to complete a graceful close.
            ws_send_timeout: Maximum time, in seconds, a single send may wait on
                a peer that has stopped reading before the connection is dropped
                and the send raises ``ConnectionClosedError``. Applied to
                connections opened through :meth:`_websocket_connect`. Pass
                ``None`` to wait indefinitely.
            ws_liveness_timeout: Time, in seconds, to hear nothing from the peer, not
                even an answer to a ping, before the connection is dropped and the
                receive loop reconnects. The ping goes out after a third of it. If
                the answer is late, one attempt to connect to the URI's host, around
                any proxy, tells whether the network is up. If that fails, or the peer
                never answered a ping, the connection is left to ``ws_send_timeout``
                and the ``websockets`` keepalive, which takes 20 to 40 seconds. So is
                everything with ``None``, the default except for STT services. Applied to connections opened through
                :meth:`_websocket_connect`, except those that pass their own
                ``ping_interval`` or ``ping_timeout``. Below about 4 seconds, a peer
                that goes silent right after connecting counts as a connection that
                failed at once.
            **kwargs: Additional arguments (unused, for compatibility).
        """
        self._reconnect_backoff_min_wait = reconnect_backoff_min_wait
        self._reconnect_backoff_max_wait = reconnect_backoff_max_wait
        self._reconnect_on_error = reconnect_on_error
        self._ws_close_timeout = ws_close_timeout
        self._ws_send_timeout = ws_send_timeout
        self._ws_liveness_timeout = ws_liveness_timeout
        self._reconnect_in_progress: bool = False
        # True while the receive loop runs. The loop owns the connection then:
        # a dropped one is the loop's to reopen.
        self._receive_loop_active: bool = False
        # Set when the receive loop finishes a reconnect or exits, and when the
        # connection is replaced.
        self._receive_loop_settled = asyncio.Event()
        self._disconnecting: bool = False
        # Rapid failure detection: when a server accepts the WebSocket handshake
        # but immediately closes the connection (e.g. invalid API key, policy
        # rejection), exponential backoff won't help because the handshake keeps
        # succeeding. We detect this by tracking how long the connection
        # survives after being established.
        self._quick_failure_tracker = QuickFailureTracker()
        self._last_connect_time: float = 0.0
        # Failed handshakes in a row, and the monotonic time before which no
        # other handshake starts.
        self._handshake_failures = 0
        self._handshake_not_before = 0.0

    # Class-level default so `_websocket` reads None before `__init__` runs:
    # some subclasses initialize their other bases first.
    __websocket_connection: WebsocketConnection | None = None

    @property
    def _websocket(self) -> WebsocketConnection | None:
        """The connection the service is using, if any.

        Replacing or clearing it aborts a ``websockets`` client connection it
        held unless that connection is already closed, so the service never
        loses track of an open connection. The abort is synchronous: a
        disconnect cancelled before its close completes still ends the
        connection when it clears the reference. Any other
        :class:`WebsocketConnection` is left for its owner to close.
        """
        return self.__websocket_connection

    @_websocket.setter
    def _websocket(self, websocket: WebsocketConnection | None):
        previous = self.__websocket_connection
        if (
            previous is not websocket
            and isinstance(previous, ClientConnection)
            and previous.state is not State.CLOSED
        ):
            logger.debug(f"{self}: dropping a websocket connection that is still open, aborting it")
            previous.transport.abort()
        self.__websocket_connection = websocket
        # Text waiting for the receive loop checks the new connection.
        settled = getattr(self, "_receive_loop_settled", None)
        if previous is not websocket and settled:
            settled.set()

    @property
    def _is_service_usable(self) -> bool:
        """Whether the service this is mixed into can still be given work.

        Always a
        :class:`~pipecat.processors.frame_processor.FrameProcessor` in practice,
        but this is a mixin and can't require it.
        """
        return getattr(self, "is_usable", True)

    async def _websocket_connect(self, uri: str, **kwargs):
        """Open a websocket connection with the service's timeouts applied.

        Wraps :func:`websockets.asyncio.client.connect`, defaulting
        ``close_timeout`` to ``ws_close_timeout``, bounding each send by
        ``ws_send_timeout`` and dropping a connection whose peer goes silent for
        ``ws_liveness_timeout``. A reconnect also defaults ``open_timeout`` to
        ``WS_RECONNECT_OPEN_TIMEOUT``. Pass ``close_timeout`` or
        ``open_timeout`` explicitly to override it for a service whose peer
        needs something different. Failed handshakes hold back the next ones,
        as the class describes.

        Args:
            uri: The websocket URI to connect to.
            **kwargs: Additional arguments passed to ``connect()``.

        Returns:
            The connected websocket.

        Raises:
            WebsocketConnectDeferredError: If failed handshakes hold this one
                back.
        """
        self._check_connect_allowed()
        kwargs.setdefault("close_timeout", self._ws_close_timeout)
        if self._reconnect_in_progress:
            kwargs.setdefault("open_timeout", WS_RECONNECT_OPEN_TIMEOUT)
        kwargs.setdefault("create_connection", _BoundedConnection)
        try:
            websocket = await websocket_connect(uri, **kwargs)
        except Exception as e:
            await self._record_connect_failure(e)
            raise
        self._handshake_failures = 0
        self._handshake_not_before = 0.0
        if isinstance(websocket, _BoundedConnection):
            websocket.send_timeout = self._ws_send_timeout
            # A connect that sets its own keepalive knows how its peer answers pings.
            own_keepalive = {"ping_interval", "ping_timeout"} & kwargs.keys()
            if self._ws_liveness_timeout is not None and not own_keepalive:
                websocket.watch_liveness(uri, self._ws_liveness_timeout)
        return websocket

    @property
    def _handshake_wait(self) -> float:
        """Seconds left before failed handshakes allow another, or 0."""
        return max(self._handshake_not_before - time.monotonic(), 0.0)

    @property
    def _connect_held_back(self) -> bool:
        """Whether failed handshakes hold back a new one.

        A service that connects on demand can check this to skip connecting
        quietly, rather than have :meth:`_websocket_connect` raise
        :class:`WebsocketConnectDeferredError`.
        """
        if self._handshake_failures >= self._connect_max_failures:
            return not self._is_service_usable
        return self._handshake_wait > 0

    def _check_connect_allowed(self):
        """Raise if failed handshakes hold back a new one."""
        if self._handshake_failures >= self._connect_max_failures:
            if not self._is_service_usable:
                raise WebsocketConnectDeferredError(
                    f"{self} not connecting: gave up after "
                    f"{self._handshake_failures} failed attempts"
                )
            # Made usable again since giving up, so the attempts start over.
            self._handshake_failures = 0
            self._handshake_not_before = 0.0
            return

        remaining = self._handshake_wait
        if remaining > 0 and not self._reconnect_in_progress:
            raise WebsocketConnectDeferredError(
                f"{self} not connecting for another {remaining:.1f}s after "
                f"{self._handshake_failures} failed attempts"
            )

    def _reconnect_backoff(self, failures: int) -> float:
        """The seconds to wait after ``failures`` failed attempts, before any jitter."""
        return exponential_backoff_time(
            failures,
            min_wait=self._reconnect_backoff_min_wait,
            max_wait=self._reconnect_backoff_max_wait,
            multiplier=self._reconnect_backoff_min_wait,
        )

    async def _record_connect_failure(self, error: Exception):
        """Count a failed handshake, then hold the next one back or give up.

        Args:
            error: The exception the handshake failed with.
        """
        self._handshake_failures += 1
        if self._handshake_failures >= self._connect_max_failures:
            msg = f"{self} failed to connect {self._handshake_failures} times in a row: {error}"
            await self._report_error(
                ErrorFrame(msg, exception=error), force_treat_as_permanent=True
            )
            return

        if self._handshake_failures == 1:
            wait = 0.0
        else:
            wait = self._reconnect_backoff(self._handshake_failures - 1)
        retry_after = _retry_after(error)
        if retry_after is not None:
            wait = max(wait, min(retry_after, self._connect_max_retry_after))
        self._handshake_not_before = time.monotonic() + wait
        logger.warning(
            f"{self} connection attempt {self._handshake_failures} failed, "
            f"next one in {wait:.1f}s: {error}"
        )

    async def _report_error(self, error: ErrorFrame, force_treat_as_permanent: bool = False):
        """Report a connection error.

        Services override this to push the error. This default only logs it.

        Args:
            error: The error to report.
            force_treat_as_permanent: Whether the error leaves the service unusable.
        """
        logger.error(f"{self} {error.error}")

    async def _verify_connection(self) -> bool:
        """Verify the websocket connection is active and responsive.

        Returns:
            True if connection is verified working, False otherwise.
        """
        try:
            if not self._websocket or self._websocket.state is State.CLOSED:
                return False
            await self._websocket.ping()
            return True
        except Exception as e:
            logger.error(f"{self} connection verification failed: {e}")
            return False

    async def _reconnect_websocket(self, attempt_number: int) -> bool:
        """Reconnect the websocket with the current attempt number.

        Waits first while failed handshakes still hold back a new one, as when a
        refused handshake's ``Retry-After`` asks for longer than the receive
        loop's own backoff.

        Args:
            attempt_number: Current retry attempt number for logging.

        Returns:
            True if reconnection and verification successful, False otherwise.
        """
        if wait := self._handshake_wait:
            logger.debug(f"{self} waiting {wait:.1f}s before reconnecting")
            await asyncio.sleep(wait)
        logger.warning(f"{self} reconnecting (attempt: {attempt_number})")
        await self._disconnect_websocket()
        await self._connect_websocket()
        if not await self._verify_connection():
            raise ConnectionError(f"{self} websocket reconnection failed verification")
        return True

    async def _try_reconnect(
        self,
        max_retries: int = 5,
        report_error: ReportErrorCallback | None = None,
    ) -> bool:
        # Prevent concurrent reconnection attempts
        if self._reconnect_in_progress:
            logger.warning(f"{self} reconnect attempt aborted: already in progress")
            return False

        # Reconnecting can't fix whatever made the service unusable.
        if not self._is_service_usable:
            logger.error(f"{self} not reconnecting: the service is no longer usable")
            return False

        self._reconnect_in_progress = True
        last_exception: Exception | None = None
        try:
            for attempt in range(1, max_retries + 1):
                try:
                    logger.warning(f"{self} reconnecting, attempt {attempt}")
                    if await self._reconnect_websocket(attempt):
                        logger.info(f"{self} reconnected successfully on attempt {attempt}")
                        self._last_connect_time = time.monotonic()
                        return True
                except Exception as e:
                    last_exception = e
                    logger.error(f"{self} reconnection attempt {attempt} failed: {e}")
                    if report_error:
                        await report_error(
                            ErrorFrame(
                                f"{self} reconnection attempt {attempt} failed: {e}", exception=e
                            )
                        )
                # A rejected attempt may have been rejected for a reason
                # reporting it identified as terminal.
                if not self._is_service_usable:
                    logger.error(f"{self} abandoning reconnection: the service is no longer usable")
                    return False
                if attempt < max_retries:
                    # Sessions dropped by the same outage spread out their attempts.
                    wait_time = self._reconnect_backoff(attempt) * random.uniform(1.0, 1.5)
                    await asyncio.sleep(min(wait_time, self._reconnect_backoff_max_wait))
            msg = f"{self} failed to reconnect after {max_retries} attempts"
            if last_exception:
                msg += f": {last_exception}"
            logger.error(msg)
            if report_error:
                await report_error(
                    ErrorFrame(msg, exception=last_exception), force_treat_as_permanent=True
                )
            return False
        finally:
            self._reconnect_in_progress = False
            self._receive_loop_settled.set()

    @deprecated(
        "`WebsocketService.send_with_retry` is deprecated since 1.14.0 and will be removed in "
        "2.0.0. No replacement."
    )
    async def send_with_retry(self, message, report_error: ReportErrorCallback):
        """Attempt to send a message, retrying after reconnect if necessary.

        .. deprecated:: 1.14.0
            No replacement. Will be removed in 2.0.0. Send on the websocket
            directly and leave reconnecting to the receive loop.
        """
        try:
            # If websocket isn't connected/present, treat as a send failure —
            # the broad `except Exception` below will trigger a reconnect
            # attempt.
            if self._websocket is None:
                raise ConnectionError(f"{self} no websocket connected")
            await self._websocket.send(message)
        except Exception as e:
            logger.error(f"{self} send failed: {e}, will try to reconnect")
            # Try to reconnect before retrying
            success = await self._try_reconnect(report_error=report_error)
            if success and self._websocket is not None:
                logger.info(f"{self} reconnected successfully, will retry send the message")
                # trying to send the message one more time
                await self._websocket.send(message)
            else:
                logger.error(f"{self} send failed; unable to reconnect")

    async def _maybe_try_reconnect(
        self,
        error_message: str,
        report_error: ReportErrorCallback,
        error: Exception | None = None,
    ) -> bool:
        """Check if reconnection should be attempted and try if appropriate.

        Args:
            error_message: Human-readable error message for logging.
            report_error: Callback function to report connection errors.
            error: The exception that occurred (optional, may be None for graceful closes).

        Returns:
            True if should continue the receive loop, False if should break.
        """
        # Don't reconnect if we're intentionally disconnecting
        if self._disconnecting:
            if error:
                logger.warning(f"{self} error during disconnect: {error}")
            else:
                logger.debug(f"{self} receive loop ended during disconnect")
            return False

        # Check if the connection died too quickly after being established. This
        # catches cases where the handshake succeeds but the server immediately
        # closes (e.g. invalid API key). Exponential backoff won't help here
        # because the handshake keeps succeeding — we need to stop the loop.
        if self._last_connect_time > 0:
            connection_duration = time.monotonic() - self._last_connect_time
            result = self._quick_failure_tracker.record(connection_duration)
            if result.is_quick_failure:
                logger.warning(
                    f"{self} connection lasted only {connection_duration:.1f}s "
                    f"({self._quick_failure_tracker.count}/"
                    f"{self._quick_failure_tracker.max_consecutive_failures} "
                    f"consecutive quick failures)"
                )
            if result.should_give_up:
                msg = (
                    f"{self} connection failed "
                    f"{self._quick_failure_tracker.max_consecutive_failures} "
                    f"times immediately after connecting"
                )
                logger.error(msg)
                await report_error(ErrorFrame(msg), force_treat_as_permanent=True)
                return False

        # Log the message
        logger.warning(error_message)

        # Try to reconnect if enabled
        if self._reconnect_on_error:
            success = await self._try_reconnect(report_error=report_error)
            return success
        else:
            # `reconnect_on_error` governs this loop only: services that turn it
            # off reconnect on demand in `send_with_retry` instead. Reporting
            # the drop as terminal would close that path too.
            await report_error(ErrorFrame(error_message, exception=error))
            return False

    async def _receive_until_confirmed(
        self,
        messages: AsyncIterator[str | bytes],
        confirmed: asyncio.Event,
        handle_message: Callable[[str | bytes], Awaitable[None]],
        timeout: float,
    ) -> bool:
        """Handle messages until the server confirms the connection.

        For services whose server confirms a connection with a message after
        the handshake. ``handle_message`` sets ``confirmed`` when that message
        arrives.

        Args:
            messages: The connection's message iterator, left positioned after
                the confirmation for the caller to keep reading.
            confirmed: Event set once the server confirms the connection.
            handle_message: Handles one message.
            timeout: Maximum time, in seconds, to wait for the confirmation.

        Returns:
            True once confirmed, False if the connection closed first.

        Raises:
            ConnectionError: If the confirmation doesn't arrive within ``timeout``.
        """
        try:
            async with asyncio.timeout(timeout):
                while not confirmed.is_set():
                    await handle_message(await anext(messages))
        except StopAsyncIteration:
            return False
        except TimeoutError:
            # The connection never carried a session, so it counts as failing
            # right after connecting, and the receive loop gives up after a
            # few in a row rather than retrying forever.
            self._last_connect_time = time.monotonic()
            raise ConnectionError(
                f"{self} did not confirm the connection within {timeout}s"
            ) from None
        return True

    async def _receive_task_handler(self, report_error: ReportErrorCallback):
        """Handle websocket message receiving with automatic retry logic.

        Continuously receives messages with automatic reconnection on errors.
        Uses exponential backoff between retry attempts and reports fatal errors
        after maximum retries are exhausted.

        Args:
            report_error: Callback function to report connection errors.
        """
        self._receive_loop_active = True
        try:
            while True:
                self._last_connect_time = time.monotonic()
                try:
                    await self._receive_messages()
                    # _receive_messages() returned normally. This happens when the websocket
                    # closes gracefully (server sent close frame). The async for loop over
                    # the websocket exits without raising an exception in this case.
                    # We must handle this to avoid an infinite loop.
                    message = f"{self} connection closed by server"
                    should_continue = await self._maybe_try_reconnect(message, report_error)
                    if not should_continue:
                        break
                except ConnectionClosedOK as e:
                    # Normal closure, don't retry
                    logger.debug(f"{self} connection closed normally: {e}")
                    break
                except ConnectionClosedError as e:
                    # Connection closed with error (e.g., no close frame received/sent)
                    # This often indicates network issues, server problems, or abrupt disconnection
                    message = f"{self} connection closed, but with an error: {e}"
                    should_continue = await self._maybe_try_reconnect(message, report_error, e)
                    if not should_continue:
                        break
                except Exception as e:
                    # General error during message receiving
                    message = f"{self} error receiving messages: {e}"
                    should_continue = await self._maybe_try_reconnect(message, report_error, e)
                    if not should_continue:
                        break
        finally:
            self._receive_loop_active = False
            self._receive_loop_settled.set()

    async def _connect(self):
        """Connect to the service and reset disconnecting flag.

        Manages the disconnecting flag to enable reconnection. Subclasses should
        call super()._connect() first, then implement their specific connection
        logic including websocket connection via _connect_websocket() and any
        additional setup required.
        """
        self._disconnecting = False
        self._quick_failure_tracker.reset()

    async def _disconnect(self):
        """Disconnect from the service and set disconnecting flag.

        Manages the disconnecting flag to prevent reconnection during intentional
        disconnect. Subclasses should call super()._disconnect() first, then
        implement their specific disconnection logic including websocket
        disconnection via _disconnect_websocket() and any cleanup required.
        """
        self._disconnecting = True

    @abstractmethod
    async def _connect_websocket(self):
        """Establish the websocket connection.

        Implement the low-level websocket connection logic specific to the service.
        Should only handle websocket connection, not additional service setup.
        """
        pass

    @abstractmethod
    async def _disconnect_websocket(self):
        """Close the websocket connection.

        Implement the low-level websocket disconnection logic specific to the service.
        Should only handle websocket disconnection, not additional service cleanup.
        """
        pass

    @abstractmethod
    async def _receive_messages(self):
        """Receive and process websocket messages.

        Implement service-specific logic for receiving and handling messages
        from the websocket connection. Called continuously by the receive task handler.
        """
        pass


def _retry_after(error: Exception) -> float | None:
    """The seconds a refused handshake's ``Retry-After`` header asks to wait, if any.

    A websocket handshake is an HTTP request, so a provider that refuses one
    (a ``429`` at its rate or concurrency limit, a ``503`` while it is down)
    answers with an HTTP response, and ``Retry-After`` is the standard HTTP
    header (RFC 9110) for saying how long to wait before trying again. It is
    read here for every provider since it is part of HTTP, not of any
    provider's protocol; providers that don't send it get the normal backoff.

    Only the delay-seconds form is read; an HTTP date is ignored.
    """
    if not isinstance(error, InvalidStatus):
        return None
    value = error.response.headers.get("Retry-After", "").strip()
    return float(value) if value.isdigit() else None
