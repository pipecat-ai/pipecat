#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""WebSocket server transport implementation for Pipecat.

This module provides WebSocket server transport functionality for real-time
audio and data streaming, including client connection management, session
handling, and frame serialization.
"""

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import cast

import websockets
from loguru import logger
from pydantic import BaseModel, Field
from websockets.asyncio.server import serve as websocket_serve
from websockets.protocol import State
from websockets.typing import Origin

from pipecat.audio.utils import pcm_to_wav
from pipecat.frames.frames import (
    CancelFrame,
    ClientConnectedFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InputTransportMessageFrame,
    InterruptionFrame,
    OutputAudioRawFrame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
    StartFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.serializers.base_serializer import FrameSerializer
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.utils.deprecation import deprecated
from pipecat.utils.security.allowed_origins import default_allowed_origins


class SingleClientWebsocketServerParams(TransportParams):
    """Configuration parameters for :class:`SingleClientWebsocketServerTransport`.

    Parameters:
        add_wav_header: Whether to add WAV headers to audio frames.
        serializer: Frame serializer for message encoding/decoding.
        session_timeout: Timeout in seconds for client sessions.
        allowed_origins: List of allowed origins. Empty list allows all
            origins. When set, connections with a missing or disallowed Origin header
            are rejected. Defaults to ``PIPECAT_ALLOWED_ORIGINS`` env var
            (comma-separated).
        adoption_gate: Optional async callable ``(websocket, message) -> bool``
            that decides when a newly connected client is adopted as the
            single active client. When ``None`` (the default), a client is
            adopted as soon as it connects and later connections are rejected
            while it is connected — the historical behavior. When set, new
            connections stay *pending*: they receive no events and no output
            until the gate returns ``True`` for one of their incoming
            messages. The validating message is then delivered like any other
            message, and any incumbent is displaced (its disconnected event
            fires before the new client's connected event). Pending
            connections that close before passing the gate exit silently. If
            the gate raises, that pending connection is closed and the error
            logged; the incumbent, if any, is unaffected.

            The proof the gate checks must be unguessable and bound to this
            attempt (for example a one-time token or a challenge-response).
            Anyone who can produce an accepted message can displace the
            legitimate client, so accepting a static string is a hijack
            recipe. The gate runs on *every* message a pending connection
            sends until one passes, so keep it cheap and account for replay
            and one-time-token consumption: a rejected attempt may already
            have consumed the token. The gate must not block — it runs
            inline in the connection handler, no timeout is applied to it,
            and a slow gate delays that connection's adoption. The client's
            remote address and ``Origin`` header are not proof of identity;
            ``allowed_origins`` only filters browser origins.
        pending_timeout: How long (in seconds) a pending connection may wait
            to pass ``adoption_gate`` before the server closes it. Only
            applies in gate mode. ``None`` disables expiry, leaving silent
            pendings open indefinitely. Defaults to 30 seconds.
    """

    add_wav_header: bool = False
    serializer: FrameSerializer | None = None
    session_timeout: int | None = None
    allowed_origins: list[str] = Field(default_factory=default_allowed_origins)
    adoption_gate: (
        Callable[  # pyright: ignore[reportAttributeAccessIssue]
            [websockets.WebSocketServerProtocol, str | bytes], Awaitable[bool]  # pyright: ignore[reportAttributeAccessIssue]
        ]
        | None
    ) = None
    pending_timeout: float | None = Field(default=30.0, ge=0.0)


class SingleClientWebsocketServerCallbacks(BaseModel):
    """Callback functions for WebSocket server events.

    Parameters:
        on_client_connected: Called when a client connects to the server.
        on_client_disconnected: Called when a client disconnects from the server.
        on_session_timeout: Called when a client session times out.
        on_websocket_ready: Called when the WebSocket server is ready to accept connections.
    """

    on_client_connected: Callable[
        [websockets.WebSocketServerProtocol],  # pyright: ignore[reportAttributeAccessIssue]
        Awaitable[None],
    ]
    on_client_disconnected: Callable[
        [websockets.WebSocketServerProtocol],  # pyright: ignore[reportAttributeAccessIssue]
        Awaitable[None],
    ]
    on_session_timeout: Callable[
        [websockets.WebSocketServerProtocol],  # pyright: ignore[reportAttributeAccessIssue]
        Awaitable[None],
    ]
    on_websocket_ready: Callable[[], Awaitable[None]]


class SingleClientWebsocketServerInputTransport(BaseInputTransport):
    """WebSocket server input transport for receiving client data.

    Handles incoming WebSocket connections, message processing, and client
    session management including timeout monitoring and connection lifecycle.
    """

    def __init__(
        self,
        transport: "SingleClientWebsocketServerTransport",
        host: str,
        port: int,
        params: SingleClientWebsocketServerParams,
        callbacks: SingleClientWebsocketServerCallbacks,
        **kwargs,
    ):
        """Initialize the WebSocket server input transport.

        Args:
            transport: The parent transport instance.
            host: Host address to bind the WebSocket server to.
            port: Port number to bind the WebSocket server to.
            params: WebSocket server configuration parameters.
            callbacks: Callback functions for WebSocket events.
            **kwargs: Additional arguments passed to parent class.
        """
        super().__init__(params, **kwargs)

        self._transport = transport
        self._host = host
        self._port = port
        self._params = params
        self._callbacks = callbacks

        self._websocket: websockets.WebSocketServerProtocol | None = None  # pyright: ignore[reportAttributeAccessIssue]

        # Connections waiting to be adopted (only used when an adoption gate
        # is configured). A pending socket is not the active client: it gets
        # no events, no output, and no session monitor.
        self._pending_websockets: set[websockets.WebSocketServerProtocol] = set()  # pyright: ignore[reportAttributeAccessIssue]

        # Per-pending expiry timers (gate mode with a pending timeout).
        # Cancelled when their owner is adopted or exits.
        self._pending_timeout_tasks: dict[websockets.WebSocketServerProtocol, asyncio.Task] = {}  # pyright: ignore[reportAttributeAccessIssue]

        self._server_task = None

        # This task monitors the adopted websocket for session timeout. It is
        # per-connection: created at adoption, cancelled when its owner
        # disconnects or is displaced, and re-armed for the next client.
        self._monitor_task = None
        self._monitor_owner: websockets.WebSocketServerProtocol | None = None  # pyright: ignore[reportAttributeAccessIssue]

        self._stop_server_event = asyncio.Event()

        # The server is shared by the input and output transports. It is drained
        # only once both sides have released it (see `release_server`), so output
        # still being flushed after the EndFrame passed the input — e.g. a
        # goodbye spoken by the TTS via Flows' `end_conversation` action — isn't
        # cut off. Mirrors the leave-counter used by the FastAPI/Daily transports.
        self._server_refs = 0

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the input transport with the frame processor setup.

        Args:
            setup: The frame processor setup configuration.
        """
        await super().setup(setup)

        if self._params.serializer:
            await self._params.serializer.setup(setup)

    async def start(self, frame: StartFrame):
        """Start the WebSocket server and initialize components.

        Args:
            frame: The start frame containing initialization parameters.
        """
        await super().start(frame)

        if not self._server_task:
            self._server_task = self.create_task(self._server_task_handler())

        # The input side now holds the server; the output side registers its own
        # hold in its start().
        self._server_refs += 1

        await self.set_transport_ready(frame)

    def acquire_server(self):
        """Register a hold on the shared WebSocket server.

        Called by the output transport when it starts, so the server stays up
        until both the input and output sides have released it.
        """
        self._server_refs += 1

    async def stop(self, frame: EndFrame):
        """Stop the input side and release its hold on the server.

        Args:
            frame: The end frame signaling transport shutdown.
        """
        await super().stop(frame)
        # Release our hold, but don't tear the server down while the output side
        # still holds it: it may have frames left to flush (e.g. a goodbye spoken
        # by the TTS after this EndFrame passed the input). Whichever side is last
        # drives the drain.
        await self.release_server()

    async def release_server(self):
        """Release one hold on the shared server, draining it once none remain.

        Called by the input transport when its EndFrame arrives and by the
        output transport once it has flushed all pending output. The last
        release drives the graceful drain.
        """
        self._server_refs -= 1
        if self._server_refs > 0:
            return
        # Signal the server loop to exit and drain it gracefully before
        # cancelling whatever is left.
        self._stop_server_event.set()
        if self._server_task:
            await self._server_task
            self._server_task = None
        await self._stop_tasks()

    async def cancel(self, frame: CancelFrame):
        """Cancel the WebSocket server and stop all processing.

        Args:
            frame: The cancel frame signaling immediate cancellation.
        """
        await super().cancel(frame)
        await self._stop_tasks()

    async def cleanup(self):
        """Release input transport resources at teardown."""
        await super().cleanup()
        await self._stop_tasks()
        await self._transport.cleanup()

    async def _stop_tasks(self):
        """Cancel the server and monitor tasks. Idempotent."""
        if self._pending_timeout_tasks:
            timers = list(self._pending_timeout_tasks.values())
            self._pending_timeout_tasks.clear()
            for timer in timers:
                await self.cancel_task(timer)
        if self._monitor_task:
            monitor_task = self._monitor_task
            self._monitor_task = None
            self._monitor_owner = None
            await self.cancel_task(monitor_task)
        if self._server_task:
            await self.cancel_task(self._server_task)
            self._server_task = None

    async def _server_task_handler(self):
        """Handle WebSocket server startup and client connections."""
        logger.info(f"Starting websocket server on {self._host}:{self._port}")
        # websockets types each origin as its own Origin alias over str.
        origins = cast("list[Origin] | None", self._params.allowed_origins or None)
        async with websocket_serve(self._client_handler, self._host, self._port, origins=origins):
            await self._callbacks.on_websocket_ready()
            await self._stop_server_event.wait()

    async def _process_message(
        self,
        websocket: websockets.WebSocketServerProtocol,  # pyright: ignore[reportAttributeAccessIssue]
        message: str | bytes,
    ):
        """Deserialize one incoming message and push the resulting frame.

        A frame whose socket was displaced while deserializing is dropped:
        it belongs to the previous client's session, not the successor's.
        """
        if not self._params.serializer:
            return

        frame = await self._params.serializer.deserialize(message)

        if self._websocket is not websocket:
            return

        if not frame:
            return

        if isinstance(frame, InputAudioRawFrame):
            await self.push_audio_frame(frame)
        elif isinstance(frame, InputTransportMessageFrame):
            await self.broadcast_frame(InputTransportMessageFrame, message=frame.message)
        else:
            await self.push_frame(frame)

    async def _disconnect_current(self, websocket: websockets.WebSocketServerProtocol):  # pyright: ignore[reportAttributeAccessIssue]
        """Tear down `websocket` if it is still the active client.

        The reference is cleared synchronously, before any await, so a
        successor adopted meanwhile is never clobbered by this teardown (and
        a displaced socket's own handler, running later, sees it is no
        longer current and stays silent instead of firing a second
        disconnected event).

        The disconnected callback fires before the monitor-cancel await:
        the transport only fires it while the output still holds this
        socket, so a successor adopted during that await would otherwise
        suppress this socket's event forever. The monitor cannot fire a
        session timeout meanwhile — it rechecks the already-cleared
        active reference before invoking its callback.
        """
        if self._websocket is not websocket:
            return
        self._websocket = None
        await self._callbacks.on_client_disconnected(websocket)
        await self._cancel_monitor_for(websocket)

    async def _finish_client(self, websocket: websockets.WebSocketServerProtocol):  # pyright: ignore[reportAttributeAccessIssue]
        """Run the identity-safe handler tail for `websocket`.

        Clears the active reference and fires disconnected only if this
        socket is still current (see `_disconnect_current`), then closes
        the socket. Called from each handler's ``finally`` so the teardown
        also runs when the handler is cancelled after adoption.
        """
        await self._disconnect_current(websocket)

        await websocket.close()

        logger.info(f"Client {websocket.remote_address} disconnected")

    async def _expire_pending(
        self,
        websocket: websockets.WebSocketServerProtocol,  # pyright: ignore[reportAttributeAccessIssue]
        timeout: float,
    ):
        """Close a pending socket that never passed the adoption gate."""
        await asyncio.sleep(timeout)
        if self._pending_timeout_tasks.get(websocket) is asyncio.current_task():
            del self._pending_timeout_tasks[websocket]
        if websocket not in self._pending_websockets:
            return
        self._pending_websockets.discard(websocket)
        logger.debug(
            f"{self}: closing pending client {websocket.remote_address} after "
            f"{timeout}s without passing the adoption gate"
        )
        self.create_task(websocket.close(), name="close_expired_pending_client")

    async def _client_handler(self, websocket: websockets.WebSocketServerProtocol):  # pyright: ignore[reportAttributeAccessIssue]
        """Handle individual client connections and message processing."""
        logger.info(f"New client connection from {websocket.remote_address}")

        if self._params.adoption_gate is not None:
            await self._client_handler_gated(websocket)
            return

        # This transport only serves a single client at a time. If we already
        # have a live connection, reject the new one and keep the existing
        # client. The current connection's reference is cleared when it
        # disconnects (or something goes wrong), so the next client can connect.
        # There is no await between this check and the assignment below, so
        # two simultaneous connections cannot both be adopted.
        if self._websocket and self._websocket.state is State.OPEN:
            logger.warning(
                f"Rejecting client {websocket.remote_address}: a client is already connected"
            )
            await websocket.close(code=1013, reason="Server already has a connected client")
            return

        self._websocket = websocket

        # The try covers the connected phase too: cancellation (or an
        # error) while blocked in on_client_connected must still run the
        # identity-safe teardown below instead of leaking the slot.
        try:
            # Notify
            await self._callbacks.on_client_connected(websocket)
            await self._start_monitor(websocket)

            # Handle incoming messages. The finally tail is identity-safe: it
            # only runs if this socket is still current. A successor may already
            # have replaced it (e.g. back-to-back evals on a kept-alive server);
            # we must not null out their connection, cancel their monitor, or
            # fire a disconnect for them.
            async for message in websocket:
                await self._process_message(websocket, message)
        except websockets.ConnectionClosed:
            # The client closed the connection (clean or abrupt). Normal end of a
            # session, not an error.
            logger.debug(f"{self}: client disconnected while receiving")
        except Exception as e:
            logger.error(f"{self} exception receiving data: {e.__class__.__name__} ({e})")
        finally:
            await self._finish_client(websocket)

    async def _client_handler_gated(self, websocket: websockets.WebSocketServerProtocol):  # pyright: ignore[reportAttributeAccessIssue]
        """Handle a connection under an adoption gate.

        The socket stays pending — no events, no output switch, no monitor —
        until the gate accepts one of its messages. Adoption swaps the active
        socket synchronously (no await between the check and the assignment),
        displaces any incumbent, and closes every other pending socket so a
        stale pending cannot later displace the adoptee. The validating
        message is then delivered through the normal deserialize/push path.
        """
        gate = self._params.adoption_gate
        if gate is None:
            return

        adopted = False
        try:
            self._pending_websockets.add(websocket)
            pending_timeout = self._params.pending_timeout
            if pending_timeout is not None:
                self._pending_timeout_tasks[websocket] = self.create_task(
                    self._expire_pending(websocket, pending_timeout),
                    name="pending_adoption_timeout",
                )
            async for message in websocket:
                if adopted:
                    if self._websocket is not websocket:
                        # Displaced by a newer adoptee; stop consuming.
                        break
                    await self._process_message(websocket, message)
                    continue

                try:
                    passed = await gate(websocket, message)
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    # Like a serializer error: close only this pending socket
                    # (in the finally below). The incumbent and other
                    # pendings are unaffected.
                    logger.error(
                        f"{self}: adoption gate raised for {websocket.remote_address}: "
                        f"{e.__class__.__name__} ({e}); closing pending client"
                    )
                    return

                if not passed:
                    continue

                # Synchronous swap: everything up to `adopted = True` runs
                # without an await, so no other handler can interleave
                # between the pending check and the assignment.
                if websocket not in self._pending_websockets:
                    # Another adoption already closed this socket as stale
                    # pending while the gate was evaluating.
                    return
                displaced = self._websocket
                self._websocket = websocket
                self._pending_websockets.discard(websocket)
                timer = self._pending_timeout_tasks.pop(websocket, None)
                if timer is not None:
                    timer.cancel()
                other_pending = list(self._pending_websockets)
                self._pending_websockets.clear()
                adopted = True

                for other in other_pending:
                    self.create_task(other.close(), name="close_stale_pending_client")

                if displaced is not None:
                    # Fire disconnected before any await that could let a
                    # newer adoption switch the output connection and
                    # thereby suppress this socket's event (see
                    # `_disconnect_current`).
                    await self._callbacks.on_client_disconnected(displaced)
                    await self._cancel_monitor_for(displaced)
                    # Never await a displaced socket's close inline: a slow
                    # half-open peer must not stall this adoption.
                    self.create_task(displaced.close(), name="close_displaced_client")

                # Every await above may have let a newer adoption displace
                # this socket. The callbacks guard themselves against that
                # (see `_on_client_connected` and `_start_monitor`); recheck
                # here before delivering anything into what may now be the
                # successor's session.
                await self._callbacks.on_client_connected(websocket)
                await self._start_monitor(websocket)

                if self._websocket is not websocket:
                    break

                # Deliver the validating message like any other message.
                await self._process_message(websocket, message)
        except websockets.ConnectionClosed:
            logger.debug(f"{self}: client disconnected while receiving")
        except Exception as e:
            logger.error(f"{self} exception receiving data: {e.__class__.__name__} ({e})")
        finally:
            self._pending_websockets.discard(websocket)
            timer = self._pending_timeout_tasks.pop(websocket, None)
            if timer is not None and timer is not asyncio.current_task():
                await self.cancel_task(timer)
            # Identity-safe teardown (no-op if displaced or never adopted).
            await self._finish_client(websocket)

    async def _start_monitor(self, websocket: websockets.WebSocketServerProtocol):  # pyright: ignore[reportAttributeAccessIssue]
        """Arm the session-timeout monitor for an adopted client.

        Replaces any monitor left over from a previous client, so every
        adoptee gets its own timeout window. A socket displaced while its
        adoption was still in flight (e.g. blocked in a slow connected
        handler) must not clobber its successor's monitor, so the identity
        is rechecked on entry and after every await.
        """
        if self._websocket is not websocket:
            return
        session_timeout = self._params.session_timeout
        if not session_timeout:
            return
        if self._monitor_task is not None and self._monitor_owner is websocket:
            return
        if self._monitor_task is not None and self._monitor_owner is not None:
            await self._cancel_monitor_for(self._monitor_owner)
            if self._websocket is not websocket:
                return
        self._monitor_owner = websocket
        self._monitor_task = self.create_task(
            self._monitor_websocket(websocket, session_timeout),
            name="monitor_websocket",
        )

    async def _cancel_monitor_for(self, websocket: websockets.WebSocketServerProtocol):  # pyright: ignore[reportAttributeAccessIssue]
        """Cancel the monitor only if it belongs to `websocket`."""
        if self._monitor_task is None or self._monitor_owner is not websocket:
            return
        monitor_task = self._monitor_task
        self._monitor_task = None
        self._monitor_owner = None
        await self.cancel_task(monitor_task)

    async def _monitor_websocket(
        self,
        websocket: websockets.WebSocketServerProtocol,  # pyright: ignore[reportAttributeAccessIssue]
        session_timeout: int,
    ):
        """Monitor WebSocket connection for session timeout."""
        try:
            await asyncio.sleep(session_timeout)
            # Only fire if this socket is still the active client. A
            # displaced or disconnected client's monitor is cancelled at
            # teardown, but check again in case cancellation raced this wakeup.
            if self._websocket is websocket and websocket.state is not State.CLOSED:
                await self._callbacks.on_session_timeout(websocket)
        except asyncio.CancelledError:
            logger.info(f"Monitoring task cancelled for: {websocket.remote_address}")
            raise
        finally:
            if self._monitor_owner is websocket:
                self._monitor_task = None
                self._monitor_owner = None


class SingleClientWebsocketServerOutputTransport(BaseOutputTransport):
    """WebSocket server output transport for sending data to clients.

    Handles outgoing frame serialization, audio streaming with timing control,
    and client connection management for WebSocket communication.
    """

    def __init__(
        self,
        transport: "SingleClientWebsocketServerTransport",
        params: SingleClientWebsocketServerParams,
        **kwargs,
    ):
        """Initialize the WebSocket server output transport.

        Args:
            transport: The parent transport instance.
            params: WebSocket server configuration parameters.
            **kwargs: Additional arguments passed to parent class.
        """
        super().__init__(params, **kwargs)

        self._transport = transport
        self._params = params

        self._websocket: websockets.WebSocketServerProtocol | None = None  # pyright: ignore[reportAttributeAccessIssue]

        # write_frame() is called quickly, as soon as we get audio
        # (e.g. from the TTS), and since this is just a network connection we
        # would be sending it to quickly. Instead, we want to block to emulate
        # an audio device, this is what the send interval is. It will be
        # computed during setup.
        self._send_interval = 0
        self._next_send_time = 0

    async def set_client_connection(
        self,
        websocket: websockets.WebSocketServerProtocol | None,  # pyright: ignore[reportAttributeAccessIssue]
    ):
        """Set the active client WebSocket connection.

        Replacing the active socket with a different one schedules the old
        socket's close in the background, so a slow half-open peer cannot
        stall adoption of the new client. Clearing the connection (``None``)
        never schedules a close: the disconnecting client's own handler
        tail owns closing its socket, and racing it here would double-close.

        The scheduled close needs a task manager. Before setup there is
        none, so the stale socket is closed inline instead of raising.

        Args:
            websocket: The WebSocket connection to set as active, or None to clear.
        """
        previous = self._websocket
        self._websocket = websocket
        if websocket is None or previous is None or previous is websocket:
            return
        if self._task_manager is None:
            await previous.close()
        else:
            self.create_task(previous.close(), name="close_stale_client_connection")

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the output transport with the frame processor setup.

        Args:
            setup: The frame processor setup configuration.
        """
        await super().setup(setup)

        bytes_per_second = self.sample_rate * self._params.audio_out_channels * 2
        self._send_interval = self.audio_chunk_size / bytes_per_second

        if self._params.serializer:
            await self._params.serializer.setup(setup)

    async def start(self, frame: StartFrame):
        """Start the output transport and initialize components.

        Args:
            frame: The start frame containing initialization parameters.
        """
        await super().start(frame)

        # Register the output side's hold on the shared server (owned by the
        # input transport), so it stays up until this side has flushed.
        self._transport.input().acquire_server()

        await self.set_transport_ready(frame)

    async def stop(self, frame: EndFrame):
        """Stop the output transport, flushing final output before releasing the server.

        Args:
            frame: The end frame signaling transport shutdown.
        """
        await super().stop(frame)
        await self._send_frame(frame)
        # All pending output has been written; release our hold on the shared
        # server. Since the input released its hold as soon as the EndFrame
        # passed it, this last release drives the graceful drain — the client
        # connection stays open until the goodbye has been sent.
        await self._transport.input().release_server()

    async def cancel(self, frame: CancelFrame):
        """Cancel the output transport and send cancellation frame.

        Args:
            frame: The cancel frame signaling immediate cancellation.
        """
        await super().cancel(frame)
        await self._send_frame(frame)

    async def cleanup(self):
        """Cleanup resources and parent transport."""
        await super().cleanup()
        await self._transport.cleanup()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process frames and handle interruption timing.

        Args:
            frame: The frame to process.
            direction: The direction of frame flow in the pipeline.
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, InterruptionFrame):
            await self._send_frame(frame)
            self._next_send_time = 0

    async def _send_message(
        self, frame: OutputTransportMessageFrame | OutputTransportMessageUrgentFrame
    ):
        """Send a transport message frame to the client.

        Args:
            frame: The transport message frame to send.
        """
        await self._send_frame(frame)

    async def write_frame(self, frame: Frame) -> bool:
        """Write audio frames and transport messages to the WebSocket client.

        Args:
            frame: The frame to write.

        Returns:
            Whether the transport took the frame.
        """
        written = False
        if isinstance(frame, OutputAudioRawFrame):
            written = await self._write_audio_frame(frame)
        elif isinstance(frame, (OutputTransportMessageFrame, OutputTransportMessageUrgentFrame)):
            await self._send_message(frame)
            written = True
        return written

    async def _write_audio_frame(self, frame: OutputAudioRawFrame) -> bool:
        """Write an audio frame to the WebSocket client with timing control.

        Args:
            frame: The output audio frame to write.

        Returns:
            True if the audio frame was written successfully, False otherwise.
        """
        if not self._websocket:
            return False

        frame = OutputAudioRawFrame(
            audio=frame.audio,
            sample_rate=self.sample_rate,
            num_channels=self._params.audio_out_channels,
        )

        if self._params.add_wav_header:
            frame = OutputAudioRawFrame(
                pcm_to_wav(frame.audio, frame.sample_rate, frame.num_channels),
                sample_rate=frame.sample_rate,
                num_channels=frame.num_channels,
            )

        if not await self._send_frame(frame):
            return False

        # Simulate audio playback with a sleep.
        await self._write_audio_sleep()

        return True

    async def _send_frame(self, frame: Frame) -> bool:
        """Serialize and send a frame to the WebSocket client.

        Returns:
            Whether the transport took the frame. A serializer that emits no
            payload has still taken it; see :meth:`FrameSerializer.serialize`.
        """
        if not self._params.serializer:
            return False

        success = True
        try:
            payload = await self._params.serializer.serialize(frame)
            if payload and self._websocket:
                await self._websocket.send(payload)
        except websockets.ConnectionClosed:
            # The client went away mid-send (a normal race on disconnect, e.g.
            # while still streaming TTS audio). Not an error.
            logger.debug(f"{self}: client disconnected while sending")
            success = False
        except Exception as e:
            logger.error(f"{self} exception sending data: {e.__class__.__name__} ({e})")
            success = False

        return success

    async def _write_audio_sleep(self):
        """Simulate audio device timing by sleeping between audio chunks."""
        # Simulate a clock.
        current_time = time.monotonic()
        sleep_duration = max(0, self._next_send_time - current_time)
        await asyncio.sleep(sleep_duration)
        if sleep_duration == 0:
            self._next_send_time = time.monotonic() + self._send_interval
        else:
            self._next_send_time += self._send_interval


class SingleClientWebsocketServerTransport(BaseTransport):
    """WebSocket server transport that serves a single client at a time.

    Provides a complete WebSocket server implementation with separate input and
    output transports, client connection management, and event handling for
    real-time audio and data streaming applications.

    Only one client can be connected at a time. While a client is connected, new
    connection attempts are rejected and the existing client is kept; once that
    client disconnects, the server accepts a new one. This makes it well suited
    for local development and single-session bots, but not for serving multiple
    concurrent clients.

    With an ``adoption_gate`` configured (see
    :class:`SingleClientWebsocketServerParams`), connections instead stay
    pending — no events, no output, no session monitor — until the gate
    accepts one of their messages, and a pending connection that never passes
    is closed after ``pending_timeout``. Adoption then displaces any
    incumbent: the incumbent's disconnected callback is invoked before the
    new client's connected callback. That is invocation order only — with the
    default asynchronous event handlers, handler bodies run as tasks, so
    completion order is not guaranteed. The message that passed the gate is
    delivered through the serializer like any other message, so it is dropped
    if it deserializes to ``None`` even though the adoption stands.

    Event handlers available:

    - on_client_connected(transport, websocket): Client WebSocket connected
    - on_client_disconnected(transport, websocket): Client WebSocket disconnected
    - on_session_timeout(transport, websocket): Session timed out
    - on_websocket_ready(transport): WebSocket server is ready to accept connections

    Example::

        @transport.event_handler("on_client_connected")
        async def on_client_connected(transport, websocket):
            ...
    """

    def __init__(
        self,
        params: SingleClientWebsocketServerParams,
        host: str = "localhost",
        port: int = 8765,
        input_name: str | None = None,
        output_name: str | None = None,
    ):
        """Initialize the WebSocket server transport.

        Args:
            params: WebSocket server configuration parameters.
            host: Host address to bind the server to. Defaults to "localhost".
            port: Port number to bind the server to. Defaults to 8765.
            input_name: Optional name for the input processor.
            output_name: Optional name for the output processor.
        """
        super().__init__(input_name=input_name, output_name=output_name)
        self._host = host
        self._port = port
        self._params = params

        self._callbacks = SingleClientWebsocketServerCallbacks(
            on_client_connected=self._on_client_connected,
            on_client_disconnected=self._on_client_disconnected,
            on_session_timeout=self._on_session_timeout,
            on_websocket_ready=self._on_websocket_ready,
        )
        self._input: SingleClientWebsocketServerInputTransport | None = None
        self._output: SingleClientWebsocketServerOutputTransport | None = None

        # Register supported handlers. The user will only be able to register
        # these handlers.
        self._register_event_handler("on_client_connected")
        self._register_event_handler("on_client_disconnected")
        self._register_event_handler("on_session_timeout")
        self._register_event_handler("on_websocket_ready")

    def input(self) -> SingleClientWebsocketServerInputTransport:
        """Get the input transport for receiving client data.

        Returns:
            The WebSocket server input transport instance.
        """
        if not self._input:
            self._input = SingleClientWebsocketServerInputTransport(
                self, self._host, self._port, self._params, self._callbacks, name=self._input_name
            )
        return self._input

    def output(self) -> SingleClientWebsocketServerOutputTransport:
        """Get the output transport for sending data to clients.

        Returns:
            The WebSocket server output transport instance.
        """
        if not self._output:
            self._output = SingleClientWebsocketServerOutputTransport(
                self, self._params, name=self._output_name
            )
        return self._output

    async def _on_client_connected(self, websocket):
        """Handle client connection events.

        Identity-guarded at every await: a successor may have displaced this
        socket while an earlier await (a subclass's pre-work, the output
        switch, or a slow user handler) was in flight, in which case this
        stale adoption must not rewind the output connection, fire a late
        connected event, or queue a stale ClientConnectedFrame.
        """
        if self._output:
            if self._input is not None and self._input._websocket is not websocket:
                return
            await self._output.set_client_connection(websocket)
            if self._input is not None and self._input._websocket is not websocket:
                return
            await self._call_event_handler("on_client_connected", websocket)
            if self._input is not None and self._input._websocket is not websocket:
                return
            if self._input:
                await self._input.push_frame(ClientConnectedFrame())
        else:
            logger.error("A SingleClientWebsocketServerTransport output is missing in the pipeline")

    async def _on_client_disconnected(self, websocket):
        """Handle client disconnection events.

        Identity-safe: the output connection is cleared (and the event
        fired) only when the output still holds this socket. A stale
        disconnect arriving after a successor was adopted must not clear
        the successor's connection or fire a spurious event. Subclasses
        that override :meth:`_emit_client_disconnected` keep their
        suppression semantics for current sockets; stale sockets never
        reach it.
        """
        if self._output:
            if self._output._websocket is websocket:
                await self._output.set_client_connection(None)
                await self._emit_client_disconnected(websocket)
            else:
                logger.debug(
                    "Ignoring stale client disconnect: output already holds a different client"
                )
        else:
            logger.error("A SingleClientWebsocketServerTransport output is missing in the pipeline")

    async def _emit_client_disconnected(self, websocket):
        """Fire the ``on_client_disconnected`` event.

        Split from the connection teardown above so subclasses can suppress the
        event without skipping that teardown.
        """
        await self._call_event_handler("on_client_disconnected", websocket)

    async def _on_session_timeout(self, websocket):
        """Handle client session timeout events."""
        await self._call_event_handler("on_session_timeout", websocket)

    async def _on_websocket_ready(self):
        """Handle WebSocket server ready events."""
        await self._call_event_handler("on_websocket_ready")


@deprecated(
    "`WebsocketServerParams` is deprecated since 1.4.0 and will be removed in 2.0.0. "
    "Use `SingleClientWebsocketServerParams` instead."
)
class WebsocketServerParams(SingleClientWebsocketServerParams):
    """Deprecated alias for :class:`SingleClientWebsocketServerParams`.

    .. deprecated:: 1.4.0
        Use :class:`SingleClientWebsocketServerParams` instead. Will be removed
        in 2.0.0.
    """

    pass


@deprecated(
    "`WebsocketServerCallbacks` is deprecated since 1.4.0 and will be removed in 2.0.0. "
    "Use `SingleClientWebsocketServerCallbacks` instead."
)
class WebsocketServerCallbacks(SingleClientWebsocketServerCallbacks):
    """Deprecated alias for :class:`SingleClientWebsocketServerCallbacks`.

    .. deprecated:: 1.4.0
        Use :class:`SingleClientWebsocketServerCallbacks` instead. Will be
        removed in 2.0.0.
    """

    pass


@deprecated(
    "`WebsocketServerInputTransport` is deprecated since 1.4.0 and will be removed in 2.0.0. "
    "Use `SingleClientWebsocketServerInputTransport` instead."
)
class WebsocketServerInputTransport(SingleClientWebsocketServerInputTransport):
    """Deprecated alias for :class:`SingleClientWebsocketServerInputTransport`.

    .. deprecated:: 1.4.0
        Use :class:`SingleClientWebsocketServerInputTransport` instead. Will be
        removed in 2.0.0.
    """

    pass


@deprecated(
    "`WebsocketServerOutputTransport` is deprecated since 1.4.0 and will be removed in 2.0.0. "
    "Use `SingleClientWebsocketServerOutputTransport` instead."
)
class WebsocketServerOutputTransport(SingleClientWebsocketServerOutputTransport):
    """Deprecated alias for :class:`SingleClientWebsocketServerOutputTransport`.

    .. deprecated:: 1.4.0
        Use :class:`SingleClientWebsocketServerOutputTransport` instead. Will be
        removed in 2.0.0.
    """

    pass


@deprecated(
    "`WebsocketServerTransport` is deprecated since 1.4.0 and will be removed in 2.0.0. "
    "Use `SingleClientWebsocketServerTransport` instead."
)
class WebsocketServerTransport(SingleClientWebsocketServerTransport):
    """Deprecated alias for :class:`SingleClientWebsocketServerTransport`.

    .. deprecated:: 1.4.0
        Use :class:`SingleClientWebsocketServerTransport` instead. The renamed
        class makes it explicit that the server handles a single client at a
        time. Will be removed in 2.0.0.
    """

    pass
