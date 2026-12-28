#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the eval transport, over its server and over an accepted WebSocket.

Each runs the transport in a pipeline: the server with a real WebSocket
client connecting to it, the accepted WebSocket with a stand-in for the
FastAPI WebSocket the bot accepted.
"""

import asyncio
import base64
import contextlib
import io
import json
import socket
import unittest
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock

import websockets
from PIL import Image
from starlette.websockets import WebSocketState

import pipecat.processors.frameworks.rtvi.models as RTVI
from pipecat.evals.fastapi_transport import (
    EvalFastAPIWebsocketInputTransport,
    EvalFastAPIWebsocketOutputTransport,
    EvalFastAPIWebsocketTransport,
)
from pipecat.evals.serializer import (
    EVAL_BOT_IMAGE_TYPE,
    EVAL_IMAGE_MESSAGE_TYPE,
    EvalConnectionFlags,
    EvalSerializer,
)
from pipecat.evals.transport import EvalTransport, EvalTransportParams
from pipecat.frames.frames import (
    EndFrame,
    Frame,
    LLMConfigureOutputFrame,
    OutputAudioRawFrame,
    OutputImageRawFrame,
    TextFrame,
    UserImageRawFrame,
    UserImageRequestFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.transports.base_transport import BaseTransport, VideoInSourceParams
from pipecat.workers.runner import WorkerRunner

IMAGE = OutputImageRawFrame(image=b"\x00" * 12, size=(2, 2), format="RGB")
AUDIO = OutputAudioRawFrame(audio=b"\x00\x00" * 160, sample_rate=16000, num_channels=1)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("localhost", 0))
        return s.getsockname()[1]


class _FrameRecorder(FrameProcessor):
    """Passes every frame on, keeping each one it sees going downstream."""

    def __init__(self):
        super().__init__()
        self.frames: list[Frame] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM:
            self.frames.append(frame)
        await self.push_frame(frame, direction)

    def skip_tts_settings(self) -> list[bool | None]:
        """The ``skip_tts`` of every output setting the transport pushed so far."""
        return [f.skip_tts for f in self.frames if isinstance(f, LLMConfigureOutputFrame)]


class _AcceptedWebSocket:
    """Stands in for the FastAPI WebSocket a bot accepted, keeping what the bot sends."""

    def __init__(self):
        self.client_state = WebSocketState.CONNECTED
        self.application_state = WebSocketState.CONNECTED
        self.headers: dict[str, str] = {}
        self.sent: list[str | bytes] = []
        self._incoming: asyncio.Queue[dict] = asyncio.Queue()

    async def receive(self) -> dict:
        return await self._incoming.get()

    async def send_text(self, data: str):
        self.sent.append(data)

    async def send_bytes(self, data: bytes):
        self.sent.append(data)

    async def close(self, code: int = 1000, reason: str | None = None):
        self.application_state = WebSocketState.DISCONNECTED
        self._incoming.put_nowait({"type": "websocket.disconnect"})

    def sent_types(self) -> list[str]:
        """The type of each JSON message the bot sent."""
        return [json.loads(m).get("type") for m in self.sent if isinstance(m, str)]


@contextlib.asynccontextmanager
async def _running(
    transport: BaseTransport, *, greet: bool = False
) -> AsyncIterator[tuple[PipelineWorker, _FrameRecorder]]:
    """Run ``transport`` in a pipeline, ending it on the way out.

    With ``greet``, the bot queues a greeting from ``on_client_connected``.
    """
    recorder = _FrameRecorder()
    worker = PipelineWorker(
        Pipeline([transport.input(), recorder, transport.output()]),
        cancel_on_idle_timeout=False,
    )
    if greet:

        @transport.event_handler("on_client_connected")
        async def on_connected(transport, websocket):
            await worker.queue_frames([TextFrame("greeting")])

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    run_task = asyncio.create_task(runner.run())
    try:
        yield worker, recorder
        await worker.queue_frame(EndFrame())
        await asyncio.wait_for(run_task, timeout=5)
    finally:
        if not run_task.done():
            await runner.cancel()
            run_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await run_task


def _greeting_settings(recorder: _FrameRecorder) -> list[bool | None]:
    """For each greeting, the ``skip_tts`` of the last output setting pushed ahead of it."""
    settings: list[bool | None] = []
    current = None
    for frame in recorder.frames:
        if isinstance(frame, LLMConfigureOutputFrame):
            current = frame.skip_tts
        elif isinstance(frame, TextFrame) and frame.text == "greeting":
            settings.append(current)
    return settings


async def _wait_for(condition, timeout: float = 5.0):
    """Wait until ``condition()`` holds."""
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.01)


async def _captures(serializer: EvalSerializer) -> tuple[bool, bool]:
    """Whether the serializer sends the bot's audio and its images to the harness."""
    return bool(await serializer.serialize(AUDIO)), bool(await serializer.serialize(IMAGE))


async def _register_image(serializer: EvalSerializer):
    """Register an image with the serializer, as the harness's eval-image message does."""
    buffer = io.BytesIO()
    Image.new("RGB", (4, 3), (255, 0, 0)).save(buffer, format="PNG")
    message = {
        "label": RTVI.MESSAGE_LABEL,
        "type": "client-message",
        "id": "1",
        "data": {
            "t": EVAL_IMAGE_MESSAGE_TYPE,
            "d": {
                "image": base64.b64encode(buffer.getvalue()).decode("ascii"),
                "format": "image/png",
            },
        },
    }
    await serializer.deserialize(json.dumps(message))


class TestServerConnectionFlags(unittest.IsolatedAsyncioTestCase):
    """The server reads each connection's flags from its URL's query."""

    async def _connect(self, port: int, path: str):
        """Connect a client, retrying until the server is listening."""
        for _ in range(50):
            try:
                return await websockets.connect(f"ws://localhost:{port}{path}")
            except OSError:
                await asyncio.sleep(0.1)
        self.fail(f"could not connect to ws://localhost:{port}")

    async def _connections(self, paths: list[str]) -> list[tuple[bool | None, bool, bool]]:
        """Connect once per path, one after another.

        Returns, per connection: the greeting's ``skip_tts``, and whether the
        bot's audio and images are captured.
        """
        port = _free_port()
        serializer = EvalSerializer()
        with self.assertWarns(DeprecationWarning):
            transport = EvalTransport(
                params=EvalTransportParams(serializer=serializer), host="localhost", port=port
            )
        observed = []
        async with _running(transport, greet=True) as (worker, recorder):
            for count, path in enumerate(paths, 1):
                client = await self._connect(port, path)
                await _wait_for(lambda count=count: len(_greeting_settings(recorder)) == count)
                observed.append((_greeting_settings(recorder)[-1], *await _captures(serializer)))
                await client.close()
        return observed

    async def test_skip_tts_is_read_from_the_query(self):
        paths = ["/?skip_tts=true", "/?skip_tts=1", "/?skip_tts=YES", "/", "/?skip_tts=false"]
        observed = await self._connections(paths)
        self.assertEqual(
            [skip_tts for skip_tts, _, _ in observed], [True, True, True, False, False]
        )

    async def test_each_greeting_sees_its_own_connections_output_setting(self):
        observed = await self._connections(["/?skip_tts=true", "/", "/?skip_tts=true"])
        self.assertEqual([skip_tts for skip_tts, _, _ in observed], [True, False, True])

    async def test_capture_flags_are_read_from_the_query(self):
        observed = await self._connections(
            ["/?capture_bot_audio=true", "/?capture_bot_images=true", "/?skip_tts=true"]
        )
        self.assertEqual(
            [captures for _, *captures in observed],
            [[True, False], [False, True], [False, False]],
        )


class TestEvalFastAPIWebsocketTransport(unittest.IsolatedAsyncioTestCase):
    def _transport(
        self, flags: EvalConnectionFlags, websocket: _AcceptedWebSocket | None = None
    ) -> EvalFastAPIWebsocketTransport:
        params = EvalTransportParams(serializer=EvalSerializer())
        return EvalFastAPIWebsocketTransport(
            websocket or _AcceptedWebSocket(),  # type: ignore[arg-type]
            params,
            flags,
        )

    def test_uses_the_eval_input_and_output(self):
        transport = self._transport(EvalConnectionFlags())
        self.assertIsInstance(transport.input(), EvalFastAPIWebsocketInputTransport)
        self.assertIsInstance(transport.output(), EvalFastAPIWebsocketOutputTransport)

    async def test_capture_flags_reach_the_serializer(self):
        for audio, images in ((True, True), (True, False), (False, True), (False, False)):
            with self.subTest(audio=audio, images=images):
                serializer = EvalSerializer()
                EvalFastAPIWebsocketTransport(
                    _AcceptedWebSocket(),  # type: ignore[arg-type]
                    EvalTransportParams(serializer=serializer),
                    EvalConnectionFlags(capture_bot_audio=audio, capture_bot_images=images),
                )
                self.assertEqual(await _captures(serializer), (audio, images))

    async def test_images_are_not_written_again(self):
        """Images reach the serializer as they arrive, so the video output skips them."""
        websocket = _AcceptedWebSocket()
        params = EvalTransportParams(
            serializer=EvalSerializer(),
            video_out_enabled=True,
            video_out_width=2,
            video_out_height=2,
        )
        transport = EvalFastAPIWebsocketTransport(
            websocket,  # type: ignore[arg-type]
            params,
            EvalConnectionFlags(capture_bot_images=True),
        )
        async with _running(transport) as (worker, recorder):
            await worker.queue_frames([IMAGE])
            await _wait_for(lambda: IMAGE in recorder.frames)
            # Give the video output time to write the image.
            await asyncio.sleep(0.2)
        self.assertEqual(websocket.sent_types().count(EVAL_BOT_IMAGE_TYPE), 1)

    def test_accepts_an_on_request_only_camera(self):
        params = EvalTransportParams(
            serializer=EvalSerializer(),
            video_in_enabled=True,
            video_in_sources={"camera": VideoInSourceParams(on_request_only=True)},
        )
        EvalFastAPIWebsocketTransport(
            _AcceptedWebSocket(),  # type: ignore[arg-type]
            params,
            EvalConnectionFlags(),
        )

    async def test_skip_tts_is_configured_before_on_client_connected(self):
        for skip_tts in (True, False):
            with self.subTest(skip_tts=skip_tts):
                transport = self._transport(EvalConnectionFlags(skip_tts=skip_tts))
                async with _running(transport, greet=True) as (worker, recorder):
                    await _wait_for(lambda: _greeting_settings(recorder))
                self.assertEqual(_greeting_settings(recorder), [skip_tts])


class TestUserImageRequests(unittest.IsolatedAsyncioTestCase):
    """The input answers an image request with the harness's image, or an error without one."""

    def _transports(self) -> list[tuple[BaseTransport, EvalSerializer]]:
        """The eval transport over its server and over an accepted WebSocket, with their serializers."""
        server_serializer = EvalSerializer()
        with self.assertWarns(DeprecationWarning):
            server = EvalTransport(
                params=EvalTransportParams(serializer=server_serializer),
                host="localhost",
                port=_free_port(),
            )
        accepted_serializer = EvalSerializer()
        accepted = EvalFastAPIWebsocketTransport(
            _AcceptedWebSocket(),  # type: ignore[arg-type]
            EvalTransportParams(serializer=accepted_serializer),
            EvalConnectionFlags(),
        )
        return [(server, server_serializer), (accepted, accepted_serializer)]

    async def _request_image(self, transport: BaseTransport) -> tuple[UserImageRequestFrame, list]:
        """Request the user's image; return the request and the frames pushed after it."""
        request = UserImageRequestFrame(user_id="user", result_callback=AsyncMock())
        async with _running(transport) as (worker, recorder):
            await worker.queue_frames([request])
            await _wait_for(lambda: request in recorder.frames)
            # The image, when there is one, follows the request.
            await asyncio.sleep(0.2)
        return request, recorder.frames[recorder.frames.index(request) + 1 :]

    async def test_request_without_an_image_is_answered_with_an_error(self):
        for transport, _ in self._transports():
            with self.subTest(transport=type(transport).__name__):
                request, after = await self._request_image(transport)

                callback = request.result_callback
                assert isinstance(callback, AsyncMock)
                callback.assert_awaited_once()
                self.assertIn("error", callback.await_args.args[0])
                self.assertFalse(any(isinstance(f, UserImageRawFrame) for f in after))

    async def test_request_with_an_image_is_served_the_image(self):
        for transport, serializer in self._transports():
            with self.subTest(transport=type(transport).__name__):
                await _register_image(serializer)

                request, after = await self._request_image(transport)

                images = [f for f in after if isinstance(f, UserImageRawFrame)]
                self.assertEqual(len(images), 1)
                self.assertIs(images[0].request, request)
                self.assertEqual(images[0].size, (4, 3))
                callback = request.result_callback
                assert isinstance(callback, AsyncMock)
                callback.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
