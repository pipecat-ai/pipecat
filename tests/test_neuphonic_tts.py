#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the audio sample rate NeuphonicTTSService requests."""

import asyncio
from urllib.parse import parse_qs, urlparse

import pytest
from websockets.protocol import State

from pipecat.services.neuphonic.tts import NeuphonicTTSService
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup


class FakeWebsocket:
    """Websocket that parks its receive loop until closed."""

    def __init__(self):
        self.state = State.OPEN
        self.closed = asyncio.Event()

    async def send(self, msg: str):
        pass

    async def close(self):
        self.state = State.CLOSED
        self.closed.set()

    def __aiter__(self):
        return self

    async def __anext__(self):
        await self.closed.wait()
        raise StopAsyncIteration


async def _requested_query(monkeypatch, **service_kwargs) -> dict[str, list[str]]:
    """Set the service up and return the query it connected with."""
    urls: list[str] = []

    async def fake_websocket_connect(uri, **_kwargs):
        urls.append(uri)
        return FakeWebsocket()

    monkeypatch.setattr(
        "pipecat.services.websocket_service.websocket_connect", fake_websocket_connect
    )
    service = NeuphonicTTSService(api_key="test-key", **service_kwargs)
    try:
        await service.setup(frame_processor_setup(TaskManager(), audio_out_sample_rate=16000))
        assert urls
        return parse_qs(urlparse(urls[0]).query)
    finally:
        await service.cleanup()


@pytest.mark.asyncio
async def test_default_sample_rate_is_requested(monkeypatch):
    query = await _requested_query(monkeypatch)
    assert query["sampling_rate"] == ["22050"]


@pytest.mark.asyncio
async def test_pipeline_sample_rate_is_requested_when_none_is_configured(monkeypatch):
    """The audio is labeled with the pipeline's rate, so that is the rate to ask for."""
    query = await _requested_query(monkeypatch, sample_rate=None)
    assert query["sampling_rate"] == ["16000"]
