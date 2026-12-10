#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the LemonSlice transport."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import pytest

from pipecat.frames.frames import StartFrame
from pipecat.transports.lemonslice.transport import (
    LemonSliceNewSessionRequest,
    LemonSliceTransportClient,
)
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup


async def _start_shared_client(monkeypatch):
    """Set up and start a client the way an input and an output transport do."""
    import pipecat.transports.lemonslice.transport as lemonslice

    daily = MagicMock()
    daily.setup = AsyncMock()
    daily.join = AsyncMock()
    daily.leave = AsyncMock()
    daily.cleanup = AsyncMock()
    monkeypatch.setattr(lemonslice, "DailyTransportClient", lambda *args, **kwargs: daily)

    client = LemonSliceTransportClient(
        bot_name="Pipecat",
        callbacks=MagicMock(),
        api_key="test-key",
        session_request=LemonSliceNewSessionRequest(agent_id="agent"),
        session=MagicMock(),
    )

    async def fake_initialize():
        client._session_id = "session-1"
        client._control_url = "https://example.com/control"
        return "https://example.daily.co/room"

    monkeypatch.setattr(client, "_initialize", fake_initialize)
    api = MagicMock()
    api.end_session = AsyncMock()
    client._api = api

    setup = frame_processor_setup(TaskManager())
    await asyncio.gather(client.setup(setup), client.setup(setup))
    await client.start(StartFrame())
    await client.start(StartFrame())
    return client, daily, api


@pytest.mark.asyncio
async def test_the_session_outlives_the_first_transport_to_stop(monkeypatch):
    """The input and output transports share one client, and both start it.

    The input transport stops first, while the output still has audio to flush,
    so leaving the room and then ending the session wait for the output too.
    """
    client, daily, api = await _start_shared_client(monkeypatch)
    calls = []
    daily.leave.side_effect = lambda: calls.append("leave")
    api.end_session.side_effect = lambda *args: calls.append("end_session")

    await client.stop()
    assert calls == []

    await client.stop()
    assert calls == ["leave", "end_session"]


@pytest.mark.asyncio
async def test_a_session_that_fails_to_end_is_ended_at_cleanup(monkeypatch):
    """stop() logs a failure to end the session instead of raising; cleanup() tries again."""
    client, _, api = await _start_shared_client(monkeypatch)
    api.end_session.side_effect = [aiohttp.ClientError("unavailable"), None]

    await client.stop()
    await client.stop()
    await asyncio.gather(client.cleanup(), client.cleanup())
    assert api.end_session.await_count == 2
