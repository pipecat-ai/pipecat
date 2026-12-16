#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for text that reaches a websocket TTS service while it reconnects.

The service runs against a local fake Cartesia server that drops the first
connection when it receives text.
"""

import asyncio
import base64
import json
from dataclasses import dataclass, field

import pytest
from websockets.asyncio.server import serve

from pipecat.frames.frames import TTSAudioRawFrame, TTSSpeakFrame
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.tests.utils import SleepFrame, run_test

AUDIO = base64.b64encode(b"\x01\x00" * 2400).decode()


@dataclass
class _FakeCartesia:
    # Seconds each handshake takes, from the first.
    handshake_delays: list[float]
    handshakes: int = 0
    # The text each connection received, in the order they opened.
    text_per_connection: list[list[str]] = field(default_factory=list)
    # Whether the first connection ends with a close frame, as an idle timeout
    # does, rather than being dropped.
    close_first: bool = False

    async def process_request(self, connection, request):
        delay = self.handshake_delays[self.handshakes]
        self.handshakes += 1
        await asyncio.sleep(delay)

    async def handle(self, websocket):
        received: list[str] = []
        self.text_per_connection.append(received)
        async for message in websocket:
            request = json.loads(message)
            if not request["transcript"]:
                continue
            received.append(request["transcript"])
            if len(self.text_per_connection) == 1:
                if self.close_first:
                    await websocket.close()
                else:
                    websocket.transport.abort()
                return
            context_id = request["context_id"]
            await websocket.send(
                json.dumps({"type": "chunk", "context_id": context_id, "data": AUDIO})
            )
            await websocket.send(json.dumps({"type": "done", "context_id": context_id}))


@pytest.mark.asyncio
@pytest.mark.parametrize("handshake_delays", [[0, 0.1, 0.2, 0], [0, 0.3, 0.1, 0]])
async def test_text_during_a_reconnect_uses_the_new_connection(handshake_delays):
    cartesia = _FakeCartesia(handshake_delays)
    async with serve(
        cartesia.handle, "127.0.0.1", 0, process_request=cartesia.process_request
    ) as server:
        port = server.sockets[0].getsockname()[1]
        tts = CartesiaTTSService(
            api_key="test",
            url=f"ws://127.0.0.1:{port}",
            settings=CartesiaTTSService.Settings(voice="voice"),
        )
        down_frames, _ = await run_test(
            tts,
            frames_to_send=[
                TTSSpeakFrame("One."),
                SleepFrame(sleep=0.05),
                TTSSpeakFrame("Two."),
                SleepFrame(sleep=0.6),
            ],
        )

    assert cartesia.handshakes == 2
    assert cartesia.text_per_connection == [["One."], ["Two."]]
    assert any(isinstance(frame, TTSAudioRawFrame) for frame in down_frames)


class _ReceiveLoopNoticesTheDropLate(CartesiaTTSService):
    """Leaves the dropped connection unhandled for a while, as a busy loop does."""

    async def _maybe_try_reconnect(self, *args, **kwargs):
        await asyncio.sleep(0.1)
        return await super()._maybe_try_reconnect(*args, **kwargs)


@pytest.mark.asyncio
async def test_text_before_the_receive_loop_reconnects_waits_for_it():
    cartesia = _FakeCartesia([0, 0, 0])
    async with serve(
        cartesia.handle, "127.0.0.1", 0, process_request=cartesia.process_request
    ) as server:
        port = server.sockets[0].getsockname()[1]
        tts = _ReceiveLoopNoticesTheDropLate(
            api_key="test",
            url=f"ws://127.0.0.1:{port}",
            settings=CartesiaTTSService.Settings(voice="voice"),
        )
        down_frames, _ = await run_test(
            tts,
            frames_to_send=[
                TTSSpeakFrame("One."),
                SleepFrame(sleep=0.05),
                TTSSpeakFrame("Two."),
                SleepFrame(sleep=0.6),
            ],
        )

    assert cartesia.handshakes == 2
    assert cartesia.text_per_connection == [["One."], ["Two."]]
    assert any(isinstance(frame, TTSAudioRawFrame) for frame in down_frames)


@pytest.mark.asyncio
async def test_text_while_a_closed_connection_reopens_is_spoken_on_it():
    cartesia = _FakeCartesia([0, 0.3, 0], close_first=True)
    async with serve(
        cartesia.handle, "127.0.0.1", 0, process_request=cartesia.process_request
    ) as server:
        port = server.sockets[0].getsockname()[1]
        tts = CartesiaTTSService(
            api_key="test",
            url=f"ws://127.0.0.1:{port}",
            settings=CartesiaTTSService.Settings(voice="voice"),
        )
        down_frames, _ = await asyncio.wait_for(
            run_test(
                tts,
                frames_to_send=[
                    TTSSpeakFrame("One."),
                    SleepFrame(sleep=0.05),
                    TTSSpeakFrame("Two."),
                    SleepFrame(sleep=0.6),
                ],
            ),
            timeout=5,
        )

    assert cartesia.handshakes == 2
    assert cartesia.text_per_connection == [["One."], ["Two."]]
    assert any(isinstance(frame, TTSAudioRawFrame) for frame in down_frames)
