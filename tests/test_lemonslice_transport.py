#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the LemonSlice transport."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest

from pipecat.frames.frames import StartFrame
from pipecat.transports.lemonslice.transport import (
    LemonSliceNewSessionRequest,
    LemonSliceTransportClient,
)
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup

CONTROL_URL = "https://example.com/control"


async def _start_shared_client(
    calls: list[str],
) -> tuple[LemonSliceTransportClient, MagicMock]:
    """Set up and start a client the way an input and an output transport do.

    Returns:
        The client, and the fake LemonSlice API it ends its session with.
    """
    daily = MagicMock()
    daily.setup = AsyncMock()
    daily.join = AsyncMock()
    daily.leave = AsyncMock(side_effect=lambda: calls.append("leave"))
    daily.cleanup = AsyncMock()

    api = MagicMock()
    api.create_session = AsyncMock(
        return_value={
            "session_id": "session-1",
            "control_url": CONTROL_URL,
            "room_url": "https://example.daily.co/room",
        }
    )
    api.end_session = AsyncMock(side_effect=lambda *args: calls.append("end_session"))

    with (
        patch("pipecat.transports.lemonslice.transport.LemonSliceApi", return_value=api),
        patch("pipecat.transports.lemonslice.transport.DailyTransportClient", return_value=daily),
    ):
        client = LemonSliceTransportClient(
            bot_name="Pipecat",
            callbacks=MagicMock(),
            api_key="test-key",
            session_request=LemonSliceNewSessionRequest(agent_id="agent"),
            session=MagicMock(),
        )
        setup = frame_processor_setup(TaskManager())
        await asyncio.gather(client.setup(setup), client.setup(setup))
    await client.start(StartFrame())
    await client.start(StartFrame())
    api.create_session.assert_awaited_once()
    daily.join.assert_awaited_once()
    return client, api


@pytest.mark.asyncio
async def test_the_session_outlives_the_first_transport_to_stop():
    """The input and output transports share one client, and both start it.

    The input transport stops first, while the output still has audio to flush,
    so leaving the room and then ending the session wait for the output too.
    """
    calls: list[str] = []
    client, api = await _start_shared_client(calls)

    await client.stop()
    assert calls == []

    await client.stop()
    assert calls == ["leave", "end_session"]
    api.end_session.assert_awaited_once_with("session-1", CONTROL_URL)


@pytest.mark.asyncio
async def test_a_session_that_fails_to_end_is_ended_at_cleanup():
    """stop() logs a failure to end the session instead of raising; cleanup() tries again."""
    client, api = await _start_shared_client([])
    api.end_session.side_effect = [aiohttp.ClientError("unavailable"), None]

    await client.stop()
    await client.stop()
    await asyncio.gather(client.cleanup(), client.cleanup())
    assert api.end_session.await_count == 2
