#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import pytest
from websockets.asyncio.server import serve

from pipecat.services.resembleai.tts import ResembleAITTSService
from pipecat.tests.utils import SleepFrame, run_test


@pytest.mark.asyncio
async def test_resembleai_reconnects_when_server_closes():
    """A clean server close ends the receive loop and the service reconnects."""
    connections = 0

    async def handler(ws):
        nonlocal connections
        connections += 1
        if connections == 1:
            await ws.close()
        else:
            await ws.wait_closed()

    async with serve(handler, "127.0.0.1", 0) as server:
        port = next(iter(server.sockets)).getsockname()[1]
        service = ResembleAITTSService(
            api_key="test-key",
            settings=ResembleAITTSService.Settings(voice="test-voice"),
            url=f"ws://127.0.0.1:{port}",
            reconnect_backoff_min_wait=0,
            reconnect_backoff_max_wait=0,
        )

        await run_test(service, frames_to_send=[SleepFrame(sleep=1.0)])

    assert connections == 2
