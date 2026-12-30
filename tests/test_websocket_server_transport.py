#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Behavioral tests for the single-client WebSocket server transport.

The contract under test: output written before an EndFrame (e.g. a farewell
spoken by the TTS via Flows' `end_conversation` action) must reach the client
before the server closes the shared connection, and the server must still be
torn down once the session ends.

These drive a real transport over a real WebSocket connection and assert on
what the client observes (bytes received, connection closed, server no longer
listening), not on the transport's internal teardown bookkeeping.
"""

import asyncio
import socket
import unittest
from unittest.mock import AsyncMock

import pytest
import websockets
from pydantic import ValidationError
from websockets.protocol import State

from pipecat.frames.frames import (
    ClientConnectedFrame,
    EndFrame,
    Frame,
    InputTransportMessageFrame,
    OutputAudioRawFrame,
    TextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.serializers.base_serializer import FrameSerializer
from pipecat.transports.websocket.server import (
    SingleClientWebsocketServerParams,
    SingleClientWebsocketServerTransport,
)
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.workers.runner import WorkerRunner
from tests.frame_processor_helpers import frame_processor_setup
from tests.websocket_transport_helpers import PacingClock

SERVER_MODULE = "pipecat.transports.websocket.server"

SAMPLE_RATE = 16000

# 0.2s of recognizable audio @ 16kHz mono s16 (multiple of the 20ms chunk size).
GOODBYE_AUDIO = b"\x01\x02\x03\x04" * 1600

END_MARKER = b"__END__"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("localhost", 0))
        return s.getsockname()[1]


class _RawAudioSerializer(FrameSerializer):
    """Serialize audio frames as their raw bytes and EndFrame as a marker."""

    async def serialize(self, frame: Frame) -> list[str | bytes]:
        if isinstance(frame, OutputAudioRawFrame):
            return [frame.audio]
        if isinstance(frame, EndFrame):
            return [END_MARKER]
        return []

    async def deserialize(self, data: str | bytes) -> list[Frame]:
        return []


def _params() -> SingleClientWebsocketServerParams:
    return SingleClientWebsocketServerParams(
        serializer=_RawAudioSerializer(),
        audio_out_enabled=True,
    )


class WebsocketServerTransportTest(unittest.IsolatedAsyncioTestCase):
    """Base with helpers to run a transport and connect a client to it."""

    async def _serve(self, transport, processors) -> tuple[PipelineWorker, asyncio.Task]:
        """Run `processors` on a worker, returning it and its run task."""
        self.client_connected = asyncio.Event()

        @transport.event_handler("on_client_connected")
        async def on_client_connected(transport, websocket):
            self.client_connected.set()

        worker = PipelineWorker(
            Pipeline(processors),
            cancel_on_idle_timeout=False,
            params=PipelineParams(audio_out_sample_rate=SAMPLE_RATE),
        )
        runner = WorkerRunner()
        await runner.add_workers(worker)
        run_task = asyncio.create_task(runner.run())
        self.addAsyncCleanup(runner.cancel)
        self.addCleanup(run_task.cancel)
        return worker, run_task

    async def _connect(self, port: int, served: bool = True):
        """Connect a client, retrying until the server is listening.

        With ``served``, wait until the transport reports the client connected,
        which it does only when it has an output.
        """
        for _ in range(50):
            try:
                client = await websockets.connect(f"ws://localhost:{port}")
                break
            except OSError:
                await asyncio.sleep(0.1)
        else:
            self.fail(f"could not connect to ws://localhost:{port}")
        if served:
            await asyncio.wait_for(self.client_connected.wait(), 5)
        return client

    async def _assert_not_listening(self, port: int):
        """Assert nothing accepts connections on `port` (server torn down)."""
        with self.assertRaises(OSError):
            await websockets.connect(f"ws://localhost:{port}")


class TestGoodbyeFlushedBeforeClose(WebsocketServerTransportTest):
    """Output queued before an EndFrame must reach the client before close."""

    async def test_output_queued_before_endframe_reaches_client_before_close(self):
        # The farewell scenario: audio (the goodbye) queued before the EndFrame,
        # exactly what Flows' end_conversation action produces. The input sees the
        # EndFrame first, so a premature teardown there would cut the goodbye off.
        port = _free_port()
        transport = SingleClientWebsocketServerTransport(
            params=_params(), host="localhost", port=port
        )
        worker, run_task = await self._serve(transport, [transport.input(), transport.output()])
        client = await self._connect(port)

        received: list[bytes] = []

        async def read_until_closed():
            try:
                async for message in client:
                    if isinstance(message, bytes):
                        received.append(message)
            except websockets.ConnectionClosed:
                pass

        reader_task = asyncio.create_task(read_until_closed())

        await worker.queue_frames(
            [
                OutputAudioRawFrame(audio=GOODBYE_AUDIO, sample_rate=SAMPLE_RATE, num_channels=1),
                EndFrame(),
            ]
        )

        # The session ends and, once the goodbye has been delivered, the server
        # closes the connection, so both the worker and the reader finish.
        await asyncio.wait_for(run_task, 10)
        await asyncio.wait_for(reader_task, 5)
        await client.close()

        # The output may pad trailing silence after the goodbye, so assert the
        # whole goodbye arrived, intact and first (a premature close would leave
        # a truncated prefix).
        audio_received = b"".join(m for m in received if m != END_MARKER)
        self.assertTrue(
            audio_received.startswith(GOODBYE_AUDIO),
            f"goodbye not delivered in full before close (received {len(audio_received)} bytes)",
        )


class TestServerTornDownAfterSession(WebsocketServerTransportTest):
    """The server is drained once the session ends (it must not leak)."""

    async def test_server_stops_listening_after_pipeline_ends(self):
        port = _free_port()
        transport = SingleClientWebsocketServerTransport(
            params=_params(), host="localhost", port=port
        )
        worker, run_task = await self._serve(transport, [transport.input(), transport.output()])
        client = await self._connect(port)

        await worker.queue_frames([EndFrame()])
        await asyncio.wait_for(run_task, 10)
        await client.close()

        await self._assert_not_listening(port)

    async def test_server_torn_down_without_output_transport(self):
        # With no output transport, the input is the only holder of the shared
        # server, so its EndFrame alone drives the teardown, with no separate backstop
        # needed.
        port = _free_port()
        transport = SingleClientWebsocketServerTransport(
            params=_params(), host="localhost", port=port
        )
        worker, run_task = await self._serve(transport, [transport.input()])
        client = await self._connect(port, served=False)

        await worker.queue_frames([EndFrame()])
        await asyncio.wait_for(run_task, 10)
        await client.close()

        await self._assert_not_listening(port)


class _CoalescingSerializer(FrameSerializer):
    """Emits one coalesced payload every third frame, buffering the two before it."""

    def __init__(self):
        super().__init__()
        self.seen = 0

    async def serialize(self, frame: Frame) -> list[str | bytes]:
        """Emit the accumulated block on every third audio frame."""
        if not isinstance(frame, OutputAudioRawFrame):
            return []
        self.seen += 1
        if self.seen % 3:
            return []
        return [frame.audio * 3]

    async def deserialize(self, data: str | bytes) -> list[Frame]:
        """Unused; only the output transport is exercised here."""
        return []


class _RecordingConnection:
    """A client connection that records what it is sent."""

    def __init__(self):
        self.sent: list[str | bytes] = []

    async def send(self, payload: str | bytes):
        self.sent.append(payload)

    async def close(self):
        pass


class TestWriteAudioFramePacesWrittenFrames(unittest.IsolatedAsyncioTestCase):
    """Tests for issue #5592.

    A serializer that buffers audio across calls emits no payload on most of
    them. Those frames have still been written, so pacing has to follow the
    frames taken rather than the payloads that go out.
    """

    async def _make_output(self, serializer):
        params = SingleClientWebsocketServerParams(serializer=serializer, audio_out_enabled=True)
        output = SingleClientWebsocketServerTransport(params=params).output()
        await output.setup(frame_processor_setup(TaskManager(), audio_out_sample_rate=SAMPLE_RATE))
        connection = _RecordingConnection()
        await output.set_client_connection(connection)
        return output, connection

    @staticmethod
    def _audio_frame():
        return OutputAudioRawFrame(audio=b"\x00" * 320, sample_rate=SAMPLE_RATE, num_channels=1)

    async def test_every_frame_is_paced_when_payloads_are_coalesced(self):
        """Pacing follows the frames taken, not the payloads that go out."""
        output, connection = await self._make_output(_CoalescingSerializer())
        interval = output.audio_chunk_size / (SAMPLE_RATE * 2)

        with PacingClock().patching(SERVER_MODULE) as clock:
            written = [await output.write_frame(self._audio_frame()) for _ in range(9)]

        self.assertEqual(written, [True] * 9)
        self.assertEqual(clock.sleeps, [0] + [pytest.approx(interval)] * 8)
        self.assertEqual(len(connection.sent), 3)

    async def test_every_payload_of_a_list_is_sent_in_order(self):
        serializer = _CoalescingSerializer()
        serializer.serialize = AsyncMock(return_value=["first", b"second"])
        output, connection = await self._make_output(serializer)

        self.assertTrue(await output.write_frame(TextFrame("hello")))

        self.assertEqual(connection.sent, ["first", b"second"])


class _HelloSerializer(FrameSerializer):
    """Audio out as raw bytes; `"hello"`/`"valid"` in as transport messages."""

    async def serialize(self, frame: Frame) -> list[str | bytes]:
        if isinstance(frame, OutputAudioRawFrame):
            return [frame.audio]
        if isinstance(frame, EndFrame):
            return [END_MARKER]
        return []

    async def deserialize(self, data: str | bytes) -> list[Frame]:
        text = data.decode() if isinstance(data, bytes) else data
        if text in ("hello", "valid", "invalid"):
            return [InputTransportMessageFrame(message={"type": text})]
        return []


def _valid_gate(valid: str):
    """Build an adoption gate accepting only the `valid` raw message."""

    async def gate(websocket, message) -> bool:
        text = message.decode() if isinstance(message, bytes) else message
        return text == valid

    return gate


def _burst_params(
    *, adoption_gate=None, session_timeout=None, pending_timeout: float | None = 30.0
) -> SingleClientWebsocketServerParams:
    return SingleClientWebsocketServerParams(
        serializer=_HelloSerializer(),
        audio_out_enabled=True,
        adoption_gate=adoption_gate,
        session_timeout=session_timeout,
        pending_timeout=pending_timeout,
    )


class _CaptureProcessor(FrameProcessor):
    """Downstream processor that records incoming transport messages."""

    def __init__(self):
        super().__init__()
        self.messages: list = []
        self.connected_frames = 0

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, InputTransportMessageFrame):
            self.messages.append(frame.message)
        elif isinstance(frame, ClientConnectedFrame):
            self.connected_frames += 1
        await self.push_frame(frame, direction)


class _FakeWebsocket:
    """Minimal stand-in for a server websocket for handler unit tests."""

    def __init__(self, *, block: bool = False):
        self.remote_address = ("localhost", 12345)
        self.state = State.OPEN
        self.close = AsyncMock()
        self._block = block

    def __aiter__(self):
        async def iterate():
            for message in ():
                yield message
            if self._block:
                await asyncio.Event().wait()

        return iterate()


class TestSingleClientBurstReconnect(WebsocketServerTransportTest):
    """Issue #5072: adoption gating and identity-safe teardown.

    A burst-reconnecting embedded client can leave a silent "ghost"
    connection holding the single-client slot. With an adoption gate, only a
    connection whose first valid protocol message passes the gate is
    adopted; socket-level churn must not clobber the current client.
    """

    async def _connect(self, port: int, served: bool = False):
        return await super()._connect(port, served=served)

    async def _wait_until(self, predicate, timeout: float = 5.0):
        async def poll():
            while not predicate():
                await asyncio.sleep(0.02)

        await asyncio.wait_for(poll(), timeout)

    async def _recv_audio(self, client, timeout: float = 5.0) -> bytes:
        async def collect() -> bytes:
            while True:
                message = await client.recv()
                if isinstance(message, bytes) and message and message != END_MARKER:
                    return message

        return await asyncio.wait_for(collect(), timeout)

    async def _queue_audio(self, worker):
        await worker.queue_frames(
            [OutputAudioRawFrame(audio=GOODBYE_AUDIO, sample_rate=SAMPLE_RATE, num_channels=1)]
        )

    async def _shutdown(self, worker, run_task, *clients):
        try:
            await worker.queue_frames([EndFrame()])
            await asyncio.wait_for(run_task, 10)
        except Exception:
            pass
        for client in clients:
            if client is not None:
                try:
                    await client.close()
                except Exception:
                    pass

    def _track_events(self, transport):
        connected: list = []
        disconnected: list = []
        timed_out: list = []

        @transport.event_handler("on_client_connected")
        async def on_client_connected(transport, websocket):
            connected.append(websocket)

        @transport.event_handler("on_client_disconnected")
        async def on_client_disconnected(transport, websocket):
            disconnected.append(websocket)

        @transport.event_handler("on_session_timeout")
        async def on_session_timeout(transport, websocket):
            timed_out.append(websocket)

        return connected, disconnected, timed_out

    @staticmethod
    def _make_sync(transport, *event_names: str):
        """Run the named event handlers inline instead of as spawned tasks.

        The transport registers its handlers with ``sync=False``; flipping
        the flag simulates a user handler that is awaited inside the
        adoption phase, which is where post-await identity checks matter.
        """
        for name in event_names:
            transport._event_handlers[name].is_sync = True

    async def test_gate_off_second_client_rejected_first_still_receives_audio(self):
        port = _free_port()
        transport = SingleClientWebsocketServerTransport(
            params=_burst_params(), host="localhost", port=port
        )
        connected, disconnected, _ = self._track_events(transport)
        worker, run_task = await self._serve(transport, [transport.input(), transport.output()])
        first = await self._connect(port)
        try:
            await self._wait_until(lambda: len(connected) == 1)

            for _ in range(3):
                second = await self._connect(port)
                await asyncio.wait_for(second.wait_closed(), 5)
                self.assertEqual(second.close_code, 1013)
                self.assertIsNone(first.close_code)

            await self._queue_audio(worker)
            audio = await self._recv_audio(first)
            self.assertTrue(audio.startswith(GOODBYE_AUDIO[: len(audio)]))
            self.assertEqual(len(connected), 1)
            self.assertEqual(disconnected, [])
        finally:
            await self._shutdown(worker, run_task, first)

    async def test_silent_ghost_pending_displaced_by_valid_hello(self):
        port = _free_port()
        transport = SingleClientWebsocketServerTransport(
            params=_burst_params(adoption_gate=_valid_gate("hello")), host="localhost", port=port
        )
        connected, disconnected, _ = self._track_events(transport)
        capture = _CaptureProcessor()
        worker, run_task = await self._serve(
            transport, [transport.input(), capture, transport.output()]
        )
        ghost = await self._connect(port)
        legit = None
        try:
            # Ghost holds a bare connection and sends nothing: it must stay
            # pending — no adoption, no events — however long it lingers.
            await asyncio.sleep(0.3)
            self.assertEqual(connected, [])

            legit = await self._connect(port)
            await legit.send("hello")

            await self._wait_until(lambda: len(connected) == 1)
            self.assertIsNone(legit.close_code)
            self.assertEqual(disconnected, [])
            # The validating message is delivered, not consumed.
            await self._wait_until(lambda: capture.messages == [{"type": "hello"}])

            # The ghost's socket is closed by the adoption.
            await asyncio.wait_for(ghost.wait_closed(), 5)
            self.assertIsNotNone(ghost.close_code)

            # Audio flows to the adoptee.
            await self._queue_audio(worker)
            audio = await self._recv_audio(legit)
            self.assertTrue(audio.startswith(GOODBYE_AUDIO[: len(audio)]))

            # The ghost's later hello cannot displace the adoptee: its
            # socket is already closed server-side.
            with self.assertRaises(websockets.ConnectionClosed):
                await ghost.send("hello")
            await asyncio.sleep(0.3)
            self.assertEqual(len(connected), 1)
            self.assertIsNone(legit.close_code)
            self.assertIs(transport.input()._websocket, connected[0])

            await self._queue_audio(worker)
            audio = await self._recv_audio(legit)
            self.assertTrue(audio.startswith(GOODBYE_AUDIO[: len(audio)]))
        finally:
            await self._shutdown(worker, run_task, ghost, legit)

    async def test_invalid_then_valid_message_adopts_on_valid(self):
        port = _free_port()
        transport = SingleClientWebsocketServerTransport(
            params=_burst_params(adoption_gate=_valid_gate("valid")), host="localhost", port=port
        )
        connected, disconnected, _ = self._track_events(transport)
        capture = _CaptureProcessor()
        worker, run_task = await self._serve(
            transport, [transport.input(), capture, transport.output()]
        )
        client = await self._connect(port)
        try:
            await client.send("invalid")
            await asyncio.sleep(0.3)
            self.assertEqual(connected, [])
            self.assertEqual(capture.messages, [])
            self.assertIsNone(client.close_code)

            await client.send("valid")
            await self._wait_until(lambda: len(connected) == 1)
            await self._wait_until(lambda: capture.messages == [{"type": "valid"}])
            self.assertIsNone(client.close_code)
            self.assertEqual(disconnected, [])
        finally:
            await self._shutdown(worker, run_task, client)

    async def test_never_valid_pending_closes_silently_incumbent_undisturbed(self):
        port = _free_port()
        transport = SingleClientWebsocketServerTransport(
            params=_burst_params(adoption_gate=_valid_gate("hello")), host="localhost", port=port
        )
        connected, disconnected, _ = self._track_events(transport)
        worker, run_task = await self._serve(transport, [transport.input(), transport.output()])
        incumbent = await self._connect(port)
        pending = None
        try:
            await incumbent.send("hello")
            await self._wait_until(lambda: len(connected) == 1)

            pending = await self._connect(port)
            await pending.send("junk")
            await pending.close()
            await asyncio.wait_for(pending.wait_closed(), 5)
            await asyncio.sleep(0.3)

            # Silent exit: no events for the pending socket, incumbent kept.
            self.assertEqual(len(connected), 1)
            self.assertEqual(disconnected, [])
            self.assertIsNone(incumbent.close_code)
            self.assertIs(transport.input()._websocket, connected[0])

            await self._queue_audio(worker)
            audio = await self._recv_audio(incumbent)
            self.assertTrue(audio.startswith(GOODBYE_AUDIO[: len(audio)]))
        finally:
            await self._shutdown(worker, run_task, incumbent, pending)

    async def test_gate_raises_closes_pending_incumbent_undisturbed(self):
        async def gate(websocket, message) -> bool:
            text = message.decode() if isinstance(message, bytes) else message
            if text == "boom":
                raise ValueError("gate exploded")
            return text == "hello"

        port = _free_port()
        transport = SingleClientWebsocketServerTransport(
            params=_burst_params(adoption_gate=gate), host="localhost", port=port
        )
        connected, disconnected, _ = self._track_events(transport)
        worker, run_task = await self._serve(transport, [transport.input(), transport.output()])
        incumbent = await self._connect(port)
        bad = None
        try:
            await incumbent.send("hello")
            await self._wait_until(lambda: len(connected) == 1)

            bad = await self._connect(port)
            await bad.send("boom")

            # Only the offending pending socket is closed.
            await asyncio.wait_for(bad.wait_closed(), 5)
            self.assertIsNotNone(bad.close_code)
            self.assertIsNone(incumbent.close_code)
            self.assertEqual(len(connected), 1)
            self.assertEqual(disconnected, [])
            self.assertIs(transport.input()._websocket, connected[0])

            await self._queue_audio(worker)
            audio = await self._recv_audio(incumbent)
            self.assertTrue(audio.startswith(GOODBYE_AUDIO[: len(audio)]))
        finally:
            await self._shutdown(worker, run_task, incumbent, bad)

    async def test_displaced_incumbent_disconnected_before_connected(self):
        port = _free_port()
        transport = SingleClientWebsocketServerTransport(
            params=_burst_params(adoption_gate=_valid_gate("hello")), host="localhost", port=port
        )
        # Sync handlers: appends happen inline in callback-invocation order.
        order: list = []

        @transport.event_handler("on_client_connected")
        async def on_connected(transport, websocket):
            order.append(("connected", websocket))

        @transport.event_handler("on_client_disconnected")
        async def on_disconnected(transport, websocket):
            order.append(("disconnected", websocket))

        self._make_sync(transport, "on_client_connected", "on_client_disconnected")
        worker, run_task = await self._serve(transport, [transport.input(), transport.output()])
        incumbent = await self._connect(port)
        second = None
        try:
            await incumbent.send("hello")
            await self._wait_until(lambda: len(order) == 1)
            incumbent_ws = order[0][1]
            self.assertEqual(order[0][0], "connected")

            second = await self._connect(port)
            await second.send("hello")
            await self._wait_until(lambda: len(order) == 3)

            # The displaced incumbent's disconnected fires before the new
            # client's connected.
            self.assertEqual(order[1], ("disconnected", incumbent_ws))
            self.assertEqual(order[2][0], "connected")
            self.assertIsNot(order[2][1], incumbent_ws)
            self.assertIs(transport.input()._websocket, order[2][1])

            await asyncio.wait_for(incumbent.wait_closed(), 5)
            self.assertIsNone(second.close_code)

            await self._queue_audio(worker)
            audio = await self._recv_audio(second)
            self.assertTrue(audio.startswith(GOODBYE_AUDIO[: len(audio)]))
        finally:
            await self._shutdown(worker, run_task, incumbent, second)

    async def test_two_pendings_pass_simultaneously_exactly_one_adopted(self):
        async def slow_gate(websocket, message) -> bool:
            # Widen the race: both pendings are inside the gate at once.
            await asyncio.sleep(0.1)
            text = message.decode() if isinstance(message, bytes) else message
            return text == "hello"

        port = _free_port()
        transport = SingleClientWebsocketServerTransport(
            params=_burst_params(adoption_gate=slow_gate), host="localhost", port=port
        )
        connected, disconnected, _ = self._track_events(transport)
        capture = _CaptureProcessor()
        worker, run_task = await self._serve(
            transport, [transport.input(), capture, transport.output()]
        )
        first = await self._connect(port)
        second = None
        try:
            second = await self._connect(port)
            await first.send("hello")
            await second.send("hello")

            await self._wait_until(lambda: len(connected) == 1)
            # Exactly one of the two sockets is closed as the loser.
            await self._wait_until(
                lambda: (first.close_code is None) != (second.close_code is None)
            )
            winner = first if first.close_code is None else second

            self.assertIs(transport.input()._websocket, connected[0])
            self.assertIs(transport.output()._websocket, connected[0])
            # Only the winner's validating message is delivered.
            await self._wait_until(lambda: capture.messages == [{"type": "hello"}])

            await asyncio.sleep(0.3)
            self.assertEqual(len(connected), 1)
            self.assertEqual(disconnected, [])

            await self._queue_audio(worker)
            audio = await self._recv_audio(winner)
            self.assertTrue(audio.startswith(GOODBYE_AUDIO[: len(audio)]))
        finally:
            await self._shutdown(worker, run_task, first, second)

    async def test_strict_single_attempt_after_abort_adopted(self):
        # No adoption-retry helper: one connect immediately after the abort
        # must be adopted. Determinism comes from waiting on the predecessor's
        # disconnected event (the slot is cleared before that callback fires),
        # not from sleeps or retries.
        port = _free_port()
        transport = SingleClientWebsocketServerTransport(
            params=_burst_params(), host="localhost", port=port
        )
        connected, disconnected, _ = self._track_events(transport)
        worker, run_task = await self._serve(transport, [transport.input(), transport.output()])
        second = None
        first = await self._connect(port)
        try:
            await self._wait_until(lambda: len(connected) == 1)
            first_ws = connected[0]

            abort = getattr(first.transport, "abort", None)
            if abort is not None:
                abort()
            else:
                await first.close()
            await asyncio.wait_for(first.wait_closed(), 5)
            await self._wait_until(lambda: disconnected.count(first_ws) == 1)

            second = await self._connect(port)
            await self._wait_until(lambda: len(connected) == 2)
            self.assertIsNone(second.close_code)
            self.assertIs(transport.input()._websocket, connected[1])

            await self._queue_audio(worker)
            audio = await self._recv_audio(second)
            self.assertTrue(audio.startswith(GOODBYE_AUDIO[: len(audio)]))
        finally:
            await self._shutdown(worker, run_task, first, second)

    async def test_silent_pending_expires_after_pending_timeout(self):
        port = _free_port()
        transport = SingleClientWebsocketServerTransport(
            params=_burst_params(adoption_gate=_valid_gate("hello"), pending_timeout=0.3),
            host="localhost",
            port=port,
        )
        connected, disconnected, _ = self._track_events(transport)
        worker, run_task = await self._serve(transport, [transport.input(), transport.output()])
        incumbent = await self._connect(port)
        silent = None
        try:
            await incumbent.send("hello")
            await self._wait_until(lambda: len(connected) == 1)

            silent = await self._connect(port)
            started = asyncio.get_running_loop().time()
            await asyncio.wait_for(silent.wait_closed(), 5)
            elapsed = asyncio.get_running_loop().time() - started

            # Closed by the ~0.3s pending expiry, not immediately and not
            # easily tolerated as "still pending".
            self.assertGreaterEqual(elapsed, 0.2)
            self.assertIsNotNone(silent.close_code)
            self.assertEqual(len(connected), 1)
            self.assertEqual(disconnected, [])
            self.assertIsNone(incumbent.close_code)
            self.assertIs(transport.input()._websocket, connected[0])

            await self._queue_audio(worker)
            audio = await self._recv_audio(incumbent)
            self.assertTrue(audio.startswith(GOODBYE_AUDIO[: len(audio)]))
        finally:
            await self._shutdown(worker, run_task, incumbent, silent)

    async def test_slow_connected_handler_second_adoption_not_rewound(self):
        # The first adoptee blocks inside a sync on_client_connected handler.
        # A second adoption completes meanwhile. When the slow handler finally
        # returns, the first adoption must not rewind the successor's output
        # connection, monitor, or validating-message delivery: exactly the
        # successor's adoption stands.
        async def gate(websocket, message) -> bool:
            text = message.decode() if isinstance(message, bytes) else message
            return text in ("hello", "valid")

        port = _free_port()
        transport = SingleClientWebsocketServerTransport(
            params=_burst_params(adoption_gate=gate, session_timeout=10),
            host="localhost",
            port=port,
        )
        entered = asyncio.Event()
        release = asyncio.Event()
        connected_calls: list = []
        disconnected: list = []

        @transport.event_handler("on_client_connected")
        async def slow_connected(transport, websocket):
            connected_calls.append(websocket)
            if len(connected_calls) == 1:
                entered.set()
                await release.wait()

        @transport.event_handler("on_client_disconnected")
        async def on_disconnected(transport, websocket):
            disconnected.append(websocket)

        self._make_sync(transport, "on_client_connected")
        capture = _CaptureProcessor()
        worker, run_task = await self._serve(
            transport, [transport.input(), capture, transport.output()]
        )
        first = await self._connect(port)
        second = None
        try:
            await first.send("hello")
            await asyncio.wait_for(entered.wait(), 5)
            first_ws = connected_calls[0]
            self.assertIs(transport.input()._websocket, first_ws)
            self.assertIs(transport.output()._websocket, first_ws)

            second = await self._connect(port)
            await second.send("valid")
            await self._wait_until(lambda: len(connected_calls) == 2)
            second_ws = connected_calls[1]
            await self._wait_until(lambda: capture.messages == [{"type": "valid"}])
            await self._wait_until(lambda: capture.connected_frames == 1)

            # Successor fully adopted while the first handler is still blocked.
            self.assertIs(transport.input()._websocket, second_ws)
            self.assertIs(transport.output()._websocket, second_ws)
            self.assertIs(transport.input()._monitor_owner, second_ws)

            release.set()
            await asyncio.wait_for(first.wait_closed(), 5)
            # Give the released handler its chance to (incorrectly) rewind.
            await asyncio.sleep(0.3)

            self.assertIs(transport.input()._websocket, second_ws)
            self.assertIs(transport.output()._websocket, second_ws)
            self.assertIs(transport.input()._monitor_owner, second_ws)
            # The first adoptee's validating message was dropped, not
            # delivered into the successor's session, and no stale
            # ClientConnectedFrame was queued for it.
            self.assertEqual(capture.messages, [{"type": "valid"}])
            self.assertEqual(capture.connected_frames, 1)
            self.assertEqual(disconnected.count(first_ws), 1)
            self.assertNotIn(second_ws, disconnected)

            await self._queue_audio(worker)
            audio = await self._recv_audio(second)
            self.assertTrue(audio.startswith(GOODBYE_AUDIO[: len(audio)]))
        finally:
            release.set()
            await self._shutdown(worker, run_task, first, second)

    async def test_session_monitor_rearms_for_next_client(self):
        port = _free_port()
        transport = SingleClientWebsocketServerTransport(
            params=_burst_params(session_timeout=2), host="localhost", port=port
        )
        connected, disconnected, timed_out = self._track_events(transport)
        worker, run_task = await self._serve(transport, [transport.input(), transport.output()])
        c1 = await self._connect(port)
        c2 = None
        try:
            await self._wait_until(lambda: len(connected) == 1)
            c1_ws = connected[0]
            await c1.close()
            await self._wait_until(lambda: disconnected.count(c1_ws) == 1)

            c2 = await self._connect(port)
            await self._wait_until(lambda: len(connected) == 2)
            c2_ws = connected[1]

            # The re-armed monitor fires for c2 (and never fired for c1,
            # which disconnected before its own window elapsed).
            await self._wait_until(lambda: c2_ws in timed_out, timeout=6)
            self.assertNotIn(c1_ws, timed_out)
        finally:
            await self._shutdown(worker, run_task, c1, c2)

    async def test_predecessor_disconnected_fires_despite_successor_adoption(self):
        # Round-3 race: the predecessor's teardown clears the active
        # reference, then awaits monitor cancellation. A successor adopted
        # during that await switches the output connection, and the
        # transport would then suppress the predecessor's disconnected
        # event (it only fires while the output still holds that socket).
        # The callback must fire before the monitor-cancel await.
        port = _free_port()
        transport = SingleClientWebsocketServerTransport(
            params=_burst_params(adoption_gate=_valid_gate("hello"), session_timeout=10),
            host="localhost",
            port=port,
        )
        connected, disconnected, _ = self._track_events(transport)
        worker, run_task = await self._serve(transport, [transport.input(), transport.output()])
        input_t = transport.input()
        predecessor = await self._connect(port)
        successor = None
        release = asyncio.Event()
        entered_cancel = asyncio.Event()
        try:
            await predecessor.send("hello")
            await self._wait_until(lambda: len(connected) == 1)
            predecessor_ws = connected[0]
            self.assertIs(input_t._monitor_owner, predecessor_ws)

            # Pending successor: connects early, validates only later.
            successor = await self._connect(port)

            orig_cancel = input_t._cancel_monitor_for

            async def slow_cancel(websocket):
                if websocket is predecessor_ws and not entered_cancel.is_set():
                    entered_cancel.set()
                    await release.wait()
                return await orig_cancel(websocket)

            input_t._cancel_monitor_for = slow_cancel

            await predecessor.close()
            # Predecessor teardown is suspended inside monitor
            # cancellation, with the active reference already cleared.
            await asyncio.wait_for(entered_cancel.wait(), 5)
            self.assertIsNone(input_t._websocket)

            # The successor adopts while that teardown is still suspended.
            await successor.send("hello")
            await self._wait_until(lambda: len(connected) == 2)
            successor_ws = connected[1]
            self.assertIs(transport.output()._websocket, successor_ws)

            release.set()
            await self._wait_until(lambda: disconnected.count(predecessor_ws) == 1)
            self.assertEqual(disconnected.count(predecessor_ws), 1)
            self.assertIs(transport.input()._websocket, successor_ws)
            self.assertIs(transport.output()._websocket, successor_ws)

            await self._queue_audio(worker)
            audio = await self._recv_audio(successor)
            self.assertTrue(audio.startswith(GOODBYE_AUDIO[: len(audio)]))
            self.assertEqual(disconnected.count(predecessor_ws), 1)
        finally:
            release.set()
            await self._shutdown(worker, run_task, predecessor, successor)

    async def test_cancel_in_connected_phase_clears_slot_unit(self):
        # A handler cancelled while blocked in on_client_connected must
        # still run the identity-safe teardown: slot cleared, disconnected
        # fired once, socket closed. (Previously the try/finally started
        # only after the connected phase, leaking the slot.)
        with self.assertRaises(ValidationError):
            SingleClientWebsocketServerParams(pending_timeout=-1.0)

        transport = SingleClientWebsocketServerTransport(params=_burst_params())
        input_t = transport.input()
        transport.output()
        entered = asyncio.Event()
        disconnected: list = []

        @transport.event_handler("on_client_connected")
        async def slow_connected(transport, websocket):
            entered.set()
            await asyncio.Event().wait()

        @transport.event_handler("on_client_disconnected")
        async def on_disconnected(transport, websocket):
            disconnected.append(websocket)

        self._make_sync(transport, "on_client_connected", "on_client_disconnected")

        ws = _FakeWebsocket()
        handler = asyncio.create_task(input_t._client_handler(ws))
        await asyncio.wait_for(entered.wait(), 5)
        self.assertIs(input_t._websocket, ws)

        handler.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await handler

        self.assertIsNone(input_t._websocket)
        self.assertEqual(disconnected, [ws])
        ws.close.assert_awaited_once()

        # Gated variant: cancelling a pending handler must clean up the
        # pending set and its expiry timer (registration is inside the
        # try whose finally performs that cleanup).
        gated = SingleClientWebsocketServerTransport(
            params=_burst_params(adoption_gate=_valid_gate("hello"), pending_timeout=30.0)
        )
        gated_input = gated.input()
        gated_input._task_manager = TaskManager()
        gated.output()

        gated_ws = _FakeWebsocket(block=True)
        pending_handler = asyncio.create_task(gated_input._client_handler(gated_ws))
        await self._wait_until(lambda: gated_ws in gated_input._pending_websockets)

        pending_handler.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await pending_handler

        self.assertEqual(gated_input._pending_websockets, set())
        self.assertEqual(gated_input._pending_timeout_tasks, {})
        gated_ws.close.assert_awaited_once()


class TestSetClientConnectionUnit(unittest.IsolatedAsyncioTestCase):
    """Unit tests for output ``set_client_connection`` and stale disconnects."""

    async def asyncSetUp(self):
        self.transport = SingleClientWebsocketServerTransport(params=_burst_params())
        self.output = self.transport.output()
        self.connected = []
        self.disconnected = []

        @self.transport.event_handler("on_client_connected")
        async def on_client_connected(transport, websocket):
            self.connected.append(websocket)

        @self.transport.event_handler("on_client_disconnected")
        async def on_client_disconnected(transport, websocket):
            self.disconnected.append(websocket)

    async def test_clearing_connection_does_not_close_or_raise_pre_setup(self):
        # No setup() => no task manager. Clearing must neither schedule a
        # close (the disconnecting handler's tail owns it) nor raise, and
        # replacing a socket pre-setup falls back to an inline close.
        ws = AsyncMock()
        await self.output.set_client_connection(ws)
        await self.output.set_client_connection(None)
        self.assertIsNone(self.output._websocket)
        ws.close.assert_not_awaited()

        old_ws = AsyncMock()
        new_ws = AsyncMock()
        await self.output.set_client_connection(old_ws)
        await self.output.set_client_connection(new_ws)
        self.assertIs(self.output._websocket, new_ws)
        old_ws.close.assert_awaited_once()

    async def test_stale_disconnect_does_not_clear_new_incumbent_unit(self):
        new_ws = AsyncMock()
        old_ws = AsyncMock()

        await self.output.set_client_connection(new_ws)
        # Stale disconnect for the OLD connection arrives after NEW adopted.
        await self.transport._on_client_disconnected(old_ws)

        self.assertIs(self.output._websocket, new_ws)
        new_ws.close.assert_not_awaited()
        old_ws.close.assert_not_awaited()
        self.assertEqual(self.disconnected, [])
        self.assertEqual(self.connected, [])

    async def test_slow_old_close_does_not_stall_adoption_unit(self):
        # The scheduled-close path needs a task manager. (The pre-setup
        # inline-close fallback is covered separately above.)
        self.output._task_manager = TaskManager()

        close_started = asyncio.Event()
        release_close = asyncio.Event()
        close_finished = asyncio.Event()

        async def slow_close():
            close_started.set()
            await release_close.wait()
            close_finished.set()

        old_ws = AsyncMock()
        old_ws.close = AsyncMock(side_effect=slow_close)
        new_ws = AsyncMock()

        await self.output.set_client_connection(old_ws)
        # Adoption must return promptly even though the old close hangs.
        await asyncio.wait_for(self.output.set_client_connection(new_ws), timeout=1)
        self.assertIs(self.output._websocket, new_ws)

        # The close was still scheduled in the background.
        await asyncio.wait_for(close_started.wait(), 1)
        release_close.set()
        await asyncio.wait_for(close_finished.wait(), 1)
        old_ws.close.assert_awaited_once()

    async def test_stale_disconnect_during_broadcast_does_not_clear_new_incumbent(self):
        input_transport = self.transport.input()
        old_ws = AsyncMock()
        new_ws = AsyncMock()

        await self.output.set_client_connection(old_ws)

        # Simulate a successor replacing old_ws while ClientDisconnectedFrame
        # broadcast is suspended.
        async def hijack_broadcast(*args, **kwargs):
            self.output._websocket = new_ws

        input_transport.broadcast_frame = AsyncMock(side_effect=hijack_broadcast)

        await self.transport._on_client_disconnected(old_ws)

        input_transport.broadcast_frame.assert_awaited_once()
        self.assertIs(self.output._websocket, new_ws)
        self.assertEqual(self.disconnected, [])

    async def test_displaced_gated_handler_skips_on_client_connected_callback(self):
        input_transport = self.transport.input()
        input_transport._task_manager = TaskManager()
        input_transport._params.adoption_gate = AsyncMock(return_value=True)
        ws_a = AsyncMock(remote_address=("127.0.0.1", 1001))
        ws_b = AsyncMock(remote_address=("127.0.0.1", 1002))
        ws_c = AsyncMock(remote_address=("127.0.0.1", 1003))

        async def messages():
            yield "hello"

        ws_b.__aiter__ = lambda self=None: messages()
        input_transport._websocket = ws_a

        connected_calls = []
        input_transport._callbacks.on_client_disconnected = AsyncMock()
        input_transport._callbacks.on_client_connected = AsyncMock(
            side_effect=connected_calls.append
        )

        # While ws_b awaits cancelling ws_a's monitor, ws_c displaces ws_b.
        async def displace_with_c(ws):
            input_transport._websocket = ws_c

        input_transport._cancel_monitor_for = AsyncMock(side_effect=displace_with_c)
        input_transport._start_monitor = AsyncMock()
        input_transport._process_message = AsyncMock()

        await input_transport._client_handler_gated(ws_b)

        input_transport._cancel_monitor_for.assert_awaited_once_with(ws_a)
        self.assertEqual(connected_calls, [])
        input_transport._start_monitor.assert_not_awaited()
        input_transport._process_message.assert_not_awaited()
        self.assertIs(input_transport._websocket, ws_c)


if __name__ == "__main__":
    unittest.main()
