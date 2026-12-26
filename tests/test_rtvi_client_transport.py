#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for :class:`pipecat.transports.websocket.rtvi_client.RTVIClientTransport`.

``TestRTVIClientTransportHandshake`` covers the RTVI-specific bits added on top of
the WebSocket client transport (the ``client-ready`` handshake message and
``bot-ready`` detection). ``TestRTVIClientTransportIntegration`` runs the transport
in a real pipeline against a tiny RTVI WebSocket server and asserts the bot's
server messages arrive as raw messages, in order and downstream only.
"""

import asyncio
import base64
import json
import socket
import unittest

import websockets

import pipecat.processors.frameworks.rtvi.models as RTVI
from pipecat.frames.frames import (
    InputTransportMessageFrame,
    OutputAudioRawFrame,
)
from pipecat.pipeline.capabilities import BotCapabilities
from pipecat.serializers.rtvi_client import RTVIClientSerializer
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transports.websocket.client import WebsocketClientParams
from pipecat.transports.websocket.rtvi_client import RTVIClientTransport
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup


def _rtvi(msg_type: str, data: dict | None = None) -> str:
    return json.dumps({"label": RTVI.MESSAGE_LABEL, "type": msg_type, "id": "x", "data": data})


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("localhost", 0))
        return s.getsockname()[1]


class _BotServer:
    """A tiny RTVI server: on client-ready, it sends its scripted replies."""

    def __init__(self, port: int, replies: list[str]):
        self.port = port
        self.replies = replies
        self.received: list[dict] = []
        self.messages: asyncio.Queue[dict] = asyncio.Queue()
        self.server = None

    async def handler(self, ws):
        async for raw in ws:
            message = json.loads(raw)
            self.received.append(message)
            await self.messages.put(message)
            if message.get("type") == "client-ready":
                for reply in self.replies:
                    await ws.send(reply)

    async def next_message(self, type: str) -> dict:
        """The next message of ``type`` the server receives."""
        while True:
            message = await asyncio.wait_for(self.messages.get(), timeout=5)
            if message.get("type") == type:
                return message

    async def __aenter__(self):
        self.server = await websockets.serve(self.handler, "localhost", self.port)
        return self

    async def __aexit__(self, *exc):
        self.server.close()
        await self.server.wait_closed()

    @property
    def url(self) -> str:
        return f"ws://localhost:{self.port}"


def _bot_ready(data: dict | None = None) -> str:
    return _rtvi("bot-ready", {"version": RTVI.PROTOCOL_VERSION} if data is None else data)


class TestRTVIClientTransportHandshake(unittest.IsolatedAsyncioTestCase):
    async def _connect(
        self, server: _BotServer, transport: RTVIClientTransport | None = None
    ) -> RTVIClientTransport:
        """A transport connected to ``server`` through its output, noting bot-ready."""
        transport = transport or RTVIClientTransport(server.url)
        self.ready = asyncio.Event()

        @transport.event_handler("on_bot_ready")
        async def on_bot_ready(transport):
            self.ready.set()

        output = transport.output()
        await output.setup(frame_processor_setup(TaskManager(), audio_out_sample_rate=16000))
        self.addAsyncCleanup(output.cleanup)
        return transport

    async def _capabilities(self, data: dict | None) -> BotCapabilities | None:
        """What the transport reads from a bot-ready carrying ``data``."""
        async with _BotServer(_free_port(), [_rtvi("bot-ready", data)]) as server:
            transport = await self._connect(server)
            await asyncio.wait_for(self.ready.wait(), timeout=5)
            return transport.bot_capabilities

    def test_defaults_to_rtvi_client_serializer(self):
        params = WebsocketClientParams()
        RTVIClientTransport("ws://localhost:0", params)
        self.assertIsInstance(params.serializer, RTVIClientSerializer)

    async def test_raw_audio_carries_bare_pcm(self):
        """The audio write path sends the PCM as given: no WAV header on the wire."""
        pcm = bytes(range(256)) * 4
        async with _BotServer(_free_port(), []) as server:
            transport = await self._connect(server)

            self.assertTrue(
                await transport.output().write_frame(
                    OutputAudioRawFrame(audio=pcm, sample_rate=16000, num_channels=1)
                )
            )
            sent = await server.next_message("raw-audio")

        self.assertEqual(base64.b64decode(sent["data"]["base64Audio"]), pcm)
        self.assertEqual(sent["data"]["sampleRate"], 16000)
        self.assertEqual(sent["data"]["numChannels"], 1)

    async def test_send_client_ready_message(self):
        async with _BotServer(_free_port(), []) as server:
            await self._connect(server)
            sent = await server.next_message("client-ready")

        self.assertEqual(sent["label"], RTVI.MESSAGE_LABEL)
        self.assertEqual(sent["data"]["version"], RTVI.PROTOCOL_VERSION)
        self.assertIn("library", sent["data"]["about"])

    async def test_only_a_labelled_bot_ready_completes_the_handshake(self):
        # Each message carries capabilities of its own, so the ones the
        # transport reports name the message that completed the handshake.
        replies = [
            _rtvi("bot-llm-text", {"capabilities": {"audio_in": True}}),
            json.dumps({"type": "bot-ready", "data": {"capabilities": {"video_in": True}}}),
            "not json",
            b"\x08\xe1\xff",  # bytes that aren't UTF-8, such as a protobuf frame
            _bot_ready({"version": "2.0.0", "capabilities": {"audio_out": True}}),
            _bot_ready({"version": "2.0.0", "capabilities": {"video_out": True}}),
        ]
        async with _BotServer(_free_port(), replies) as server:
            transport = await self._connect(server)
            await asyncio.wait_for(self.ready.wait(), timeout=5)

        self.assertTrue(transport.bot_ready)
        self.assertEqual(transport.bot_capabilities, BotCapabilities(audio_out=True))

    async def test_capabilities(self):
        reported = await self._capabilities(
            {"version": "2.0.0", "capabilities": {"audio_in": False, "audio_out": True}}
        )

        self.assertEqual(reported, BotCapabilities(audio_in=False, audio_out=True))
        self.assertIsNone(await self._capabilities({"version": "1.0.0"}))
        self.assertIsNone(await self._capabilities(None))
        self.assertIsNone(await self._capabilities({"capabilities": {"audio_in": "maybe"}}))

    async def test_bot_ready_flag_set_on_message(self):
        async with _BotServer(_free_port(), [_bot_ready()]) as server:
            transport = RTVIClientTransport(server.url)
            self.assertFalse(transport.bot_ready)
            await self._connect(server, transport)
            await asyncio.wait_for(self.ready.wait(), timeout=5)

        self.assertTrue(transport.bot_ready)


class TestRTVIClientTransportIntegration(unittest.IsolatedAsyncioTestCase):
    """Run the transport in a pipeline against a real RTVI server."""

    async def test_bot_messages_arrive_as_raw_messages(self):
        replies = [
            _bot_ready(),
            _rtvi("bot-llm-started"),
            _rtvi("bot-llm-text", {"text": "Paris"}),
            _rtvi("bot-llm-stopped"),
            _rtvi(
                "user-transcription",
                {"text": "hello", "user_id": "u", "timestamp": "t", "final": True},
            ),
        ]
        async with _BotServer(_free_port(), replies) as server:
            transport = RTVIClientTransport(server.url)
            down, up = await run_test(
                transport.input(),
                frames_to_send=[SleepFrame(sleep=0.5)],  # let connect/handshake/replies flow
                start_timeout=5.0,  # the input transport connects before the pipeline starts
            )

        # The bot's reports arrived as raw messages, in the order it sent them.
        reports = [f.message for f in down if isinstance(f, InputTransportMessageFrame)]
        self.assertEqual(
            [m["type"] for m in reports],
            [
                "bot-ready",
                "bot-llm-started",
                "bot-llm-text",
                "bot-llm-stopped",
                "user-transcription",
            ],
        )
        self.assertEqual(reports[2]["data"]["text"], "Paris")
        # Downstream only: the worker's RTVIProcessor, ahead of the pipeline,
        # would take them for a client's messages to it.
        self.assertFalse(any(isinstance(f, InputTransportMessageFrame) for f in up))

        # The transport completed the handshake (the server saw client-ready).
        self.assertTrue(any(m.get("type") == "client-ready" for m in server.received))
        self.assertTrue(transport.bot_ready)

    async def test_bot_ready_is_handled_before_the_bots_next_message(self):
        # The bot reports right after bot-ready; the handler, checking what the
        # bot reported, runs before any of that reaches the pipeline.
        order: list[str] = []

        class _Recording(RTVIClientSerializer):
            async def deserialize(self, data):
                order.append(json.loads(data)["type"])
                return await super().deserialize(data)

        async with _BotServer(_free_port(), [_bot_ready(), _rtvi("bot-llm-started")]) as server:
            transport = RTVIClientTransport(
                server.url, WebsocketClientParams(serializer=_Recording())
            )

            @transport.event_handler("on_bot_ready")
            async def _on_bot_ready(_transport):
                await asyncio.sleep(0.1)
                order.append("on_bot_ready")

            await run_test(
                transport.input(), frames_to_send=[SleepFrame(sleep=0.5)], start_timeout=5.0
            )

        self.assertEqual(order, ["on_bot_ready", "bot-ready", "bot-llm-started"])


if __name__ == "__main__":
    unittest.main()
