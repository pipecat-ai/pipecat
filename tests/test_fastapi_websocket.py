#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import contextlib
import io
import time
import unittest
from unittest.mock import AsyncMock, PropertyMock, call

import websockets
from fastapi import FastAPI, WebSocket
from loguru import logger
from starlette.websockets import WebSocketDisconnect, WebSocketState

from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    OutputAudioRawFrame,
    TextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.serializers.base_serializer import FrameSerializer
from pipecat.serializers.protobuf import ProtobufFrameSerializer
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketCallbacks,
    FastAPIWebsocketClient,
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
    _WebSocketMessageIterator,
)
from pipecat.workers.runner import WorkerRunner

try:
    import uvicorn
except ModuleNotFoundError:
    # uvicorn comes with the `runner` extra.
    uvicorn = None


class TestWebSocketMessageIterator(unittest.IsolatedAsyncioTestCase):
    async def test_yields_binary_message(self):
        mock_websocket = AsyncMock()
        mock_websocket.receive.side_effect = [
            {"type": "websocket.receive", "bytes": b"binary data", "text": None},
            {"type": "websocket.disconnect"},
        ]

        iterator = _WebSocketMessageIterator(mock_websocket)
        messages = [msg async for msg in iterator]

        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0], b"binary data")

    async def test_yields_text_message(self):
        mock_websocket = AsyncMock()
        mock_websocket.receive.side_effect = [
            {"type": "websocket.receive", "bytes": None, "text": "text data"},
            {"type": "websocket.disconnect"},
        ]

        iterator = _WebSocketMessageIterator(mock_websocket)
        messages = [msg async for msg in iterator]

        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0], "text data")

    async def test_yields_mixed_messages(self):
        mock_websocket = AsyncMock()
        mock_websocket.receive.side_effect = [
            {"type": "websocket.receive", "bytes": b"binary", "text": None},
            {"type": "websocket.receive", "bytes": None, "text": "text"},
            {"type": "websocket.receive", "bytes": b"more binary", "text": None},
            {"type": "websocket.disconnect"},
        ]

        iterator = _WebSocketMessageIterator(mock_websocket)
        messages = [msg async for msg in iterator]

        self.assertEqual(len(messages), 3)
        self.assertEqual(messages[0], b"binary")
        self.assertEqual(messages[1], "text")
        self.assertEqual(messages[2], b"more binary")

    async def test_stops_on_disconnect(self):
        mock_websocket = AsyncMock()
        mock_websocket.receive.side_effect = [
            {"type": "websocket.disconnect"},
        ]

        iterator = _WebSocketMessageIterator(mock_websocket)
        messages = [msg async for msg in iterator]

        self.assertEqual(len(messages), 0)


class TestProtobufReceive(unittest.IsolatedAsyncioTestCase):
    async def test_continues_after_malformed_protobuf(self):
        serializer = ProtobufFrameSerializer()
        text = TextFrame(text="Still connected")
        audio = OutputAudioRawFrame(audio=b"\x00\x00" * 160, sample_rate=16000, num_channels=1)
        [text_data] = await serializer.serialize(text)
        [audio_data] = await serializer.serialize(audio)
        mock_ws = AsyncMock()
        mock_ws.receive.side_effect = [
            {"type": "websocket.receive", "bytes": b"\x80"},
            {"type": "websocket.receive", "bytes": text_data},
            {"type": "websocket.receive", "bytes": audio_data},
            {"type": "websocket.disconnect"},
        ]
        transport = FastAPIWebsocketTransport(
            mock_ws, FastAPIWebsocketParams(serializer=serializer)
        )
        input_transport = transport.input()
        input_transport.push_frame = AsyncMock()
        input_transport.push_audio_frame = AsyncMock()

        await input_transport._receive_messages()

        input_transport.push_frame.assert_awaited_once()
        self.assertEqual(input_transport.push_frame.call_args.args[0].text, text.text)
        input_transport.push_audio_frame.assert_awaited_once()
        self.assertEqual(input_transport.push_audio_frame.call_args.args[0].audio, audio.audio)
        self.assertEqual(mock_ws.receive.await_count, 4)


class _WordSerializer(FrameSerializer):
    """Deserializes a message to one TextFrame per word."""

    async def serialize(self, frame: Frame) -> list[str | bytes]:
        return []

    async def deserialize(self, data: str | bytes) -> list[Frame]:
        return [TextFrame(text=word) for word in str(data).split()]


class TestReceiveSeveralFrames(unittest.IsolatedAsyncioTestCase):
    async def test_every_frame_of_a_message_is_pushed_in_order(self):
        mock_ws = AsyncMock()
        mock_ws.receive.side_effect = [
            {"type": "websocket.receive", "text": "hello there world"},
            {"type": "websocket.disconnect"},
        ]
        transport = FastAPIWebsocketTransport(
            mock_ws, FastAPIWebsocketParams(serializer=_WordSerializer())
        )
        input_transport = transport.input()
        input_transport.push_frame = AsyncMock()

        await input_transport._receive_messages()

        pushed = [c.args[0].text for c in input_transport.push_frame.await_args_list]
        self.assertEqual(pushed, ["hello", "there", "world"])


class TestSendDisconnectRace(unittest.IsolatedAsyncioTestCase):
    """Tests for the race condition in issue #3912.

    When the remote side disconnects while send() is in flight, send() should
    not set _closing = True, because that flag means "we initiated the close."
    Setting it from send() prevents the receive loop from firing
    on_client_disconnected, which can cause the pipeline to hang.
    """

    def _make_client(self, mock_ws):
        callbacks = FastAPIWebsocketCallbacks(
            on_client_connected=AsyncMock(),
            on_client_disconnected=AsyncMock(),
            on_session_timeout=AsyncMock(),
        )
        client = FastAPIWebsocketClient(mock_ws, callbacks)
        return client, callbacks

    async def test_send_disconnect_does_not_set_closing(self):
        """send() should not set _closing when the remote side disconnects."""
        mock_ws = AsyncMock()
        type(mock_ws).client_state = PropertyMock(return_value=WebSocketState.CONNECTED)
        type(mock_ws).application_state = PropertyMock(return_value=WebSocketState.DISCONNECTED)
        mock_ws.send_bytes.side_effect = Exception("connection closed")

        client, _ = self._make_client(mock_ws)

        await client.send(b"audio data")

        self.assertFalse(client.is_closing)

    async def test_send_suppressed_after_disconnect(self):
        """After a failed send, _can_send() returns False via application_state.

        Simulates real Starlette behavior: application_state starts CONNECTED,
        transitions to DISCONNECTED when send_bytes raises (Starlette does this
        internally on OSError before re-raising as WebSocketDisconnect).
        """
        mock_ws = AsyncMock()
        type(mock_ws).client_state = PropertyMock(return_value=WebSocketState.CONNECTED)

        # application_state transitions from CONNECTED → DISCONNECTED on send failure
        app_state = {"state": WebSocketState.CONNECTED}
        type(mock_ws).application_state = PropertyMock(side_effect=lambda: app_state["state"])

        def fail_and_transition(data):
            app_state["state"] = WebSocketState.DISCONNECTED
            raise Exception("connection closed")

        mock_ws.send_bytes.side_effect = fail_and_transition

        client, _ = self._make_client(mock_ws)

        # First send: _can_send() passes (app_state CONNECTED), send_bytes raises,
        # Starlette sets app_state to DISCONNECTED
        await client.send(b"audio data")
        # Second send: _can_send() returns False (app_state now DISCONNECTED)
        await client.send(b"more audio")

        # send_bytes was only called once (the first attempt)
        mock_ws.send_bytes.assert_called_once()

    async def test_disconnect_callback_fires_when_send_races_receive(self):
        """Regression test for issue #3912.

        The receive loop is blocked waiting for the next message. Meanwhile,
        send() is called and hits an exception because the remote side closed.
        Then the receive loop unblocks and sees the disconnect.

        on_client_disconnected must still fire, because the remote side
        initiated the close — not us.
        """
        send_done = asyncio.Event()

        mock_ws = AsyncMock()
        type(mock_ws).client_state = PropertyMock(return_value=WebSocketState.CONNECTED)
        type(mock_ws).application_state = PropertyMock(return_value=WebSocketState.DISCONNECTED)
        mock_ws.send_bytes.side_effect = Exception("connection closed")

        # receive() blocks until send has completed, then returns disconnect.
        # This enforces the exact ordering that causes the bug.
        async def mock_receive():
            await send_done.wait()
            return {"type": "websocket.disconnect"}

        mock_ws.receive = mock_receive

        client, callbacks = self._make_client(mock_ws)

        # Simulate the _receive_messages logic from FastAPIWebsocketInputTransport
        async def receive_loop():
            try:
                async for _ in _WebSocketMessageIterator(mock_ws):
                    pass
            except Exception:
                pass
            if not client.is_closing:
                await client.trigger_client_disconnected()

        recv_task = asyncio.create_task(receive_loop())

        # Let the receive loop start and block on receive()
        await asyncio.sleep(0)

        # send() races — hits exception but does NOT set _closing
        await client.send(b"audio data")
        self.assertFalse(client.is_closing)

        # Unblock the receive loop — it sees the disconnect
        send_done.set()
        await recv_task

        # The callback fires because _closing was not poisoned by send()
        callbacks.on_client_disconnected.assert_called_once()

    async def test_send_text_disconnect_does_not_set_closing(self):
        """Same as test_send_disconnect_does_not_set_closing but with text data."""
        mock_ws = AsyncMock()
        type(mock_ws).client_state = PropertyMock(return_value=WebSocketState.CONNECTED)
        type(mock_ws).application_state = PropertyMock(return_value=WebSocketState.DISCONNECTED)
        mock_ws.send_text.side_effect = Exception("connection closed")

        client, _ = self._make_client(mock_ws)

        await client.send("text data")

        self.assertFalse(client.is_closing)

    async def test_disconnect_skips_close_after_send_disconnect(self):
        """disconnect() does not close a socket Starlette already marked DISCONNECTED.

        When the input transport stops first, the receive loop never reads the
        peer's disconnect, so client_state stays CONNECTED while a failed send has
        already set application_state to DISCONNECTED. Starlette refuses a close
        in that state with "Cannot call "send" once a close message has been sent".
        """
        mock_ws = AsyncMock()
        type(mock_ws).client_state = PropertyMock(return_value=WebSocketState.CONNECTED)
        type(mock_ws).application_state = PropertyMock(return_value=WebSocketState.DISCONNECTED)
        mock_ws.close = AsyncMock()

        client, _ = self._make_client(mock_ws)
        client._leave_counter = 1

        await client.disconnect()

        mock_ws.close.assert_not_called()


class TestDisconnectCloseTimeout(unittest.IsolatedAsyncioTestCase):
    """Tests for issue #4528.

    ``disconnect()`` must not block indefinitely on a half-closed peer that
    never acknowledges the WebSocket close handshake (e.g. a telephony call
    already torn down on the provider's side). The close should be bounded by
    ``ws_close_timeout`` so pipeline shutdown can proceed.
    """

    def _make_client(self, mock_ws, ws_close_timeout=0.5):
        callbacks = FastAPIWebsocketCallbacks(
            on_client_connected=AsyncMock(),
            on_client_disconnected=AsyncMock(),
            on_session_timeout=AsyncMock(),
        )
        client = FastAPIWebsocketClient(mock_ws, callbacks, ws_close_timeout=ws_close_timeout)
        # setup() bumps the leave counter to 1; disconnect() decrements to 0
        # and then performs the close.
        client._leave_counter = 1
        return client, callbacks

    @contextlib.contextmanager
    def _capture_logs(self, level):
        """Capture loguru output (pipecat uses loguru, not stdlib logging)."""
        sink = io.StringIO()
        handler_id = logger.add(sink, level=level, format="{message}")
        try:
            yield sink
        finally:
            logger.remove(handler_id)

    async def test_disconnect_bounded_when_close_hangs(self):
        """disconnect() returns within ws_close_timeout if close() never completes."""
        never = asyncio.Event()

        async def hanging_close():
            await never.wait()  # peer never ACKs the close handshake

        mock_ws = AsyncMock()
        type(mock_ws).client_state = PropertyMock(return_value=WebSocketState.CONNECTED)
        mock_ws.close = hanging_close

        client, _ = self._make_client(mock_ws, ws_close_timeout=0.1)

        start = time.monotonic()
        with self._capture_logs("DEBUG") as logs:
            # wait_for is the regression guard: against the old unbounded code
            # disconnect() never returns, so this fails fast with TimeoutError
            # instead of hanging CI on the ~10s ASGI close-handshake timeout.
            await asyncio.wait_for(client.disconnect(), timeout=5.0)
        elapsed = time.monotonic() - start

        self.assertLess(elapsed, 2.0)
        self.assertTrue(client.is_closing)
        self.assertIn("WebSocket close exceeded", logs.getvalue())

        # The close task outlives the timeout; cancel it to clean up.
        client._close_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await client._close_task

    async def test_disconnect_completes_when_close_succeeds(self):
        """Happy path: a peer that ACKs the close lets disconnect() finish fast."""
        mock_ws = AsyncMock()
        type(mock_ws).client_state = PropertyMock(return_value=WebSocketState.CONNECTED)
        mock_ws.close = AsyncMock()

        client, _ = self._make_client(mock_ws, ws_close_timeout=5.0)

        await client.disconnect()
        await asyncio.sleep(0)  # let the done callback run

        mock_ws.close.assert_awaited_once()
        self.assertTrue(client.is_closing)
        self.assertTrue(client._close_task.done())

    async def test_disconnect_noop_when_other_holders_remain(self):
        """disconnect() only closes once the last holder leaves."""
        mock_ws = AsyncMock()
        type(mock_ws).client_state = PropertyMock(return_value=WebSocketState.CONNECTED)
        mock_ws.close = AsyncMock()

        client, _ = self._make_client(mock_ws)
        client._leave_counter = 2  # input + output both hold the client

        await client.disconnect()  # one leaves; one holder remains

        mock_ws.close.assert_not_called()
        self.assertFalse(client.is_closing)

    async def test_close_error_is_logged_not_raised(self):
        """An exception from close() is swallowed (logged), not propagated."""
        mock_ws = AsyncMock()
        type(mock_ws).client_state = PropertyMock(return_value=WebSocketState.CONNECTED)
        mock_ws.close = AsyncMock(side_effect=RuntimeError("already closed"))

        client, _ = self._make_client(mock_ws, ws_close_timeout=5.0)

        with self._capture_logs("ERROR") as logs:
            await client.disconnect()  # must not raise
            # The done callback runs via call_soon (not synchronously), so yield
            # once to let it consume and log the exception before we assert.
            await asyncio.sleep(0)

        self.assertTrue(client._close_task.done())
        self.assertIsInstance(client._close_task.exception(), RuntimeError)
        self.assertIn("exception while closing the websocket", logs.getvalue())

    async def test_close_after_peer_gone_logs_debug_not_error(self):
        """A WebSocketDisconnect from close() (peer already gone) is logged at DEBUG."""
        mock_ws = AsyncMock()
        type(mock_ws).client_state = PropertyMock(return_value=WebSocketState.CONNECTED)
        mock_ws.close = AsyncMock(side_effect=WebSocketDisconnect(code=1006))

        client, _ = self._make_client(mock_ws, ws_close_timeout=5.0)

        errors = io.StringIO()
        error_id = logger.add(errors, level="ERROR", format="{message}")
        try:
            with self._capture_logs("DEBUG") as logs:
                await client.disconnect()  # must not raise
                await asyncio.sleep(0)  # let the done callback run
        finally:
            logger.remove(error_id)

        self.assertEqual(errors.getvalue(), "")
        self.assertIn("peer already disconnected", logs.getvalue())
        self.assertIn("WebSocketDisconnect (code=1006)", logs.getvalue())

    async def test_close_error_message_includes_exception_class(self):
        """Any other close() exception stays at ERROR, with its class name and text."""
        mock_ws = AsyncMock()
        type(mock_ws).client_state = PropertyMock(return_value=WebSocketState.CONNECTED)
        mock_ws.close = AsyncMock(side_effect=RuntimeError("boom"))

        client, _ = self._make_client(mock_ws, ws_close_timeout=5.0)

        with self._capture_logs("ERROR") as logs:
            await client.disconnect()
            await asyncio.sleep(0)

        self.assertIn("exception while closing the websocket", logs.getvalue())
        self.assertIn("RuntimeError (boom)", logs.getvalue())

    async def test_close_success_logs_no_error(self):
        """A close that succeeds logs nothing at ERROR."""
        mock_ws = AsyncMock()
        type(mock_ws).client_state = PropertyMock(return_value=WebSocketState.CONNECTED)
        mock_ws.close = AsyncMock()

        client, _ = self._make_client(mock_ws, ws_close_timeout=5.0)

        with self._capture_logs("ERROR") as logs:
            await client.disconnect()
            await asyncio.sleep(0)

        self.assertEqual(logs.getvalue(), "")

    async def test_transport_passes_ws_close_timeout_to_client(self):
        """The transport wires params.ws_close_timeout through to its client."""
        mock_ws = AsyncMock()
        params = FastAPIWebsocketParams(ws_close_timeout=1.25)

        transport = FastAPIWebsocketTransport(mock_ws, params)

        self.assertEqual(transport._client._ws_close_timeout, 1.25)


class _CoalescingSerializer(FrameSerializer):
    """Emits one coalesced payload every third frame, buffering the two before it."""

    def __init__(self):
        super().__init__()
        self._seen = 0

    async def serialize(self, frame: Frame) -> list[str | bytes]:
        """Emit the accumulated block on every third frame."""
        self._seen += 1
        if self._seen % 3:
            return []
        return [b"\x00" * 960]

    async def deserialize(self, data: str | bytes) -> list[Frame]:
        """Unused; only the output transport is exercised here."""
        return []


class TestWriteAudioFramePacesWrittenFrames(unittest.IsolatedAsyncioTestCase):
    """Tests for issue #5592.

    The telephony serializers resample through a stream resampler, which buffers
    audio across calls: most calls emit no payload and a later one emits a larger
    block. Those frames have still been written, so pacing follows the frames
    taken rather than the payloads that go out, and the frames have to keep
    reaching downstream consumers.
    """

    def _make_output(self, serializer):
        mock_ws = AsyncMock()
        type(mock_ws).client_state = PropertyMock(return_value=WebSocketState.CONNECTED)
        type(mock_ws).application_state = PropertyMock(return_value=WebSocketState.CONNECTED)

        params = FastAPIWebsocketParams(audio_out_enabled=True, serializer=serializer)
        output = FastAPIWebsocketTransport(mock_ws, params).output()
        output._sample_rate = 8000
        output._write_audio_sleep = AsyncMock()
        return output, mock_ws

    @staticmethod
    def _audio_frame():
        return OutputAudioRawFrame(audio=b"\x00" * 320, sample_rate=8000, num_channels=1)

    async def test_every_frame_is_paced_when_payloads_are_coalesced(self):
        """Pacing follows the frames taken, not the payloads that go out."""
        output, mock_ws = self._make_output(_CoalescingSerializer())

        written = [await output.write_frame(self._audio_frame()) for _ in range(9)]

        self.assertEqual(written, [True] * 9)
        self.assertEqual(output._write_audio_sleep.await_count, 9)
        self.assertEqual(mock_ws.send_bytes.await_count, 3)

    async def test_other_frames_go_to_the_serializer_unpaced(self):
        serializer = _CoalescingSerializer()
        serializer.serialize = AsyncMock(return_value=["hello"])
        output, mock_ws = self._make_output(serializer)
        frame = TextFrame("hello")

        written = await output.write_frame(frame)

        self.assertTrue(written)
        serializer.serialize.assert_awaited_once_with(frame)
        mock_ws.send_text.assert_awaited_once_with("hello")
        output._write_audio_sleep.assert_not_awaited()

    async def test_every_payload_of_a_list_is_sent_in_order(self):
        serializer = _CoalescingSerializer()
        serializer.serialize = AsyncMock(return_value=["first", b"second"])
        output, mock_ws = self._make_output(serializer)

        self.assertTrue(await output.write_frame(TextFrame("hello")))

        sends = [made for made in mock_ws.mock_calls if made[0] in ("send_text", "send_bytes")]
        self.assertEqual(sends, [call.send_text("first"), call.send_bytes(b"second")])

    async def test_payloads_are_cut_into_fixed_size_packets(self):
        serializer = _CoalescingSerializer()
        serializer.serialize = AsyncMock(return_value=[b"\x01" * 6, b"\x02" * 2])
        output, mock_ws = self._make_output(serializer)
        output._params.fixed_audio_packet_size = 4

        self.assertTrue(await output.write_frame(TextFrame("hello")))

        sent = [made.args[0] for made in mock_ws.send_bytes.await_args_list]
        self.assertEqual(sent, [b"\x01" * 4, b"\x01\x01\x02\x02"])

    async def test_frame_is_not_written_when_serializing_fails(self):
        """A serializer that raises leaves the frame unwritten, and unpaced."""
        serializer = _CoalescingSerializer()
        serializer.serialize = AsyncMock(side_effect=RuntimeError("cannot serialize"))
        output, _ = self._make_output(serializer)

        written = await output.write_frame(self._audio_frame())

        self.assertFalse(written)
        output._write_audio_sleep.assert_not_awaited()


class _RawAudioSerializer(FrameSerializer):
    """Sends output audio as its raw bytes and reads incoming bytes as input audio."""

    async def serialize(self, frame: Frame) -> str | bytes | None:
        """Return the audio of an output audio frame, nothing for other frames."""
        return frame.audio if isinstance(frame, OutputAudioRawFrame) else None

    async def deserialize(self, data: str | bytes) -> Frame | None:
        """Wrap incoming bytes in an input audio frame."""
        if isinstance(data, bytes):
            return InputAudioRawFrame(audio=data, sample_rate=8000, num_channels=1)
        return None


class TestInputReadsAfterEndFrame(unittest.IsolatedAsyncioTestCase):
    """The input transport keeps reading the WebSocket after the ``EndFrame``.

    The ``EndFrame`` stops the input transport while the output transport may
    still hold audio to play, and the WebSocket stays open until that audio is
    out. A telephony peer keeps sending audio during that time. Left unread, it
    fills the ASGI server's receive queue; the server then stops reading the
    socket, never sees the replies to its own keepalive pings, and closes the
    connection with a keepalive ping timeout, so the rest of the bot's audio is
    lost.
    """

    SAMPLE_RATE = 8000

    def _audio(self, secs: float) -> OutputAudioRawFrame:
        return OutputAudioRawFrame(
            audio=b"\x01\x00" * int(self.SAMPLE_RATE * secs),
            sample_rate=self.SAMPLE_RATE,
            num_channels=1,
        )

    def _make_worker(self, websocket) -> tuple[FastAPIWebsocketTransport, PipelineWorker]:
        transport = FastAPIWebsocketTransport(
            websocket,
            FastAPIWebsocketParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
                # No trailing silence, so the bytes sent can be counted.
                audio_out_end_silence_secs=0,
                serializer=_RawAudioSerializer(),
            ),
        )
        worker = PipelineWorker(
            Pipeline([transport.input(), transport.output()]),
            params=PipelineParams(
                audio_in_sample_rate=self.SAMPLE_RATE, audio_out_sample_rate=self.SAMPLE_RATE
            ),
        )
        return transport, worker

    @staticmethod
    async def _run(worker: PipelineWorker):
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        await runner.run()

    def _make_mock_websocket(self):
        """A connected WebSocket whose peer sends nothing and never disconnects.

        ``mock_ws.reads`` counts the calls to ``receive()`` and
        ``mock_ws.reading`` tells whether one is waiting for a message.
        """
        never = asyncio.Event()
        mock_ws = AsyncMock()
        type(mock_ws).client_state = PropertyMock(return_value=WebSocketState.CONNECTED)
        type(mock_ws).application_state = PropertyMock(return_value=WebSocketState.CONNECTED)
        mock_ws.reads = 0
        mock_ws.reading = False

        async def receive():
            mock_ws.reads += 1
            mock_ws.reading = True
            try:
                await never.wait()
            finally:
                mock_ws.reading = False

        mock_ws.receive = receive
        return mock_ws

    @unittest.skipIf(uvicorn is None, "uvicorn (the `runner` extra) is not installed")
    async def test_audio_outlasting_the_keepalive_reaches_a_peer_that_keeps_sending(self):
        """Audio queued with the ``EndFrame`` arrives in full, past the server's keepalive.

        A real uvicorn server runs the transport and a real WebSocket client
        stands in for a telephony media stream. The keepalive is shortened from
        uvicorn's default of 20 seconds to 0.5, so audio of 2.4 seconds outlasts
        it. Without the read after the ``EndFrame`` the server closes the
        connection with code 1011 (keepalive ping timeout) about a second in
        and the client receives less than half of the audio.
        """
        keepalive_secs = 0.5
        audio = self._audio(2.4)

        app = FastAPI()

        @app.websocket("/ws")
        async def endpoint(websocket: WebSocket):
            await websocket.accept()
            _, worker = self._make_worker(websocket)
            # The bot's last words and the end of the session arrive together.
            await worker.queue_frames([audio, EndFrame()])
            await self._run(worker)

        server = uvicorn.Server(
            uvicorn.Config(
                app,
                host="127.0.0.1",
                port=0,
                log_level="error",
                ws_ping_interval=keepalive_secs,
                ws_ping_timeout=keepalive_secs,
            )
        )
        serving = asyncio.create_task(server.serve())
        while not server.started:
            await asyncio.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]

        received = 0
        try:
            async with websockets.connect(f"ws://127.0.0.1:{port}/ws", ping_interval=None) as peer:

                async def keep_sending():
                    # A telephony peer sends about 50 messages a second; faster
                    # here, to fill the server's receive queue sooner.
                    while True:
                        await peer.send(b"\x00" * 160)
                        await asyncio.sleep(0.005)

                sending = asyncio.create_task(keep_sending())
                try:
                    async for message in peer:
                        received += len(message)
                except websockets.ConnectionClosed:
                    pass
                finally:
                    sending.cancel()
                close_code = peer.close_code
        finally:
            server.should_exit = True
            await serving

        self.assertEqual(close_code, 1000)
        self.assertEqual(received, len(audio.audio))

    async def test_cancel_stops_the_read_after_end_frame(self):
        """A ``CancelFrame`` stops the read at once, while audio is still playing."""
        mock_ws = self._make_mock_websocket()
        transport, worker = self._make_worker(mock_ws)
        await worker.queue_frames([self._audio(10), EndFrame()])
        running = asyncio.create_task(self._run(worker))

        try:
            # The first read is the receive loop's, which the EndFrame stops.
            # The second is the read that goes on while the audio plays.
            async with asyncio.timeout(2):
                while not (mock_ws.reads == 2 and mock_ws.reading):
                    await asyncio.sleep(0.01)
        finally:
            # A CancelFrame queued on the worker would wait behind the EndFrame.
            await transport.input().queue_frame(CancelFrame())
            await asyncio.wait_for(running, timeout=2)

        self.assertFalse(mock_ws.reading)
        self.assertEqual(mock_ws.reads, 2)

    async def test_read_after_end_frame_ends_with_the_pipeline(self):
        """Once the output transport has closed the WebSocket, nothing is left reading."""
        mock_ws = self._make_mock_websocket()
        _, worker = self._make_worker(mock_ws)
        await worker.queue_frames([self._audio(0.2), EndFrame()])

        await asyncio.wait_for(self._run(worker), timeout=5)

        mock_ws.close.assert_awaited_once()
        self.assertFalse(mock_ws.reading)
        self.assertEqual(
            sum(len(call.args[0]) for call in mock_ws.send_bytes.await_args_list),
            int(self.SAMPLE_RATE * 0.2) * 2,
        )


if __name__ == "__main__":
    unittest.main()
