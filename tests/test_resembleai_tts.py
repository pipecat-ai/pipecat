#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import base64
import json

import pytest
from websockets.asyncio.server import serve

from pipecat.frames.frames import (
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.services.resembleai.tts import ResembleAITTSService
from pipecat.tests.utils import SleepFrame, run_test


@pytest.mark.asyncio
async def test_resembleai_receive_returns_when_server_closes():
    """A clean server close ends the receive loop so the base class can reconnect."""

    async def handler(ws):
        await ws.close()

    async with serve(handler, "127.0.0.1", 0) as server:
        port = next(iter(server.sockets)).getsockname()[1]
        service = ResembleAITTSService(
            api_key="test-key", voice_id="test-voice", url=f"ws://127.0.0.1:{port}"
        )
        await service._connect_websocket()

        await asyncio.wait_for(service._receive_messages(), timeout=2)

        await service._disconnect_websocket()


@pytest.mark.asyncio
async def test_resembleai_character_timestamps_do_not_repeat_text_in_context():
    """Per-character audio_timestamps don't add the spoken text to the context again."""

    async def handler(ws):
        async for raw in ws:
            msg = json.loads(raw)
            chars = list(msg["data"])
            await ws.send(
                json.dumps(
                    {
                        "type": "audio",
                        "request_id": msg["request_id"],
                        "audio_content": base64.b64encode(b"\x00\x00" * 30000).decode(),
                        "audio_timestamps": {
                            "graph_chars": chars,
                            "graph_times": [[i * 0.05, (i + 1) * 0.05] for i in range(len(chars))],
                        },
                    }
                )
            )
            await ws.send(json.dumps({"type": "audio_end", "request_id": msg["request_id"]}))

    async with serve(handler, "127.0.0.1", 0) as server:
        port = next(iter(server.sockets)).getsockname()[1]
        tts = ResembleAITTSService(
            api_key="test-key",
            url=f"ws://127.0.0.1:{port}",
            settings=ResembleAITTSService.Settings(voice="test-voice"),
        )
        context = LLMContext()
        aggregators = LLMContextAggregatorPair(context)
        await run_test(
            Pipeline([tts, aggregators.assistant()]),
            frames_to_send=[
                LLMFullResponseStartFrame(),
                LLMTextFrame("Hi there."),
                LLMFullResponseEndFrame(),
                SleepFrame(sleep=1.5),
            ],
            expected_down_frames=None,
        )

    assert context.get_messages() == [{"role": "assistant", "content": "Hi there."}]
