#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for a websocket STT service whose connect failed."""

import asyncio
import importlib
import time
from collections.abc import AsyncGenerator
from unittest.mock import patch

import pytest
import pytest_asyncio
from aiohttp import web
from websockets.protocol import State

from pipecat.frames.frames import ErrorFrame, Frame, InputAudioRawFrame
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.frame_processor import FrameProcessorSetup
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import WebsocketSTTService
from pipecat.tests.utils import SleepFrame, run_test

SAMPLE_RATE = 16000


class Websocket:
    """An open websocket that never receives anything."""

    state = State.OPEN

    async def send(self, message):
        pass

    async def ping(self):
        pass

    async def close(self):
        self.state = State.CLOSED

    def __aiter__(self):
        return self

    async def __anext__(self):
        await asyncio.sleep(3600)


class ConnectFailingSTTService(WebsocketSTTService):
    """Connects the way websocket STT services do, failing the first ``failures`` times.

    A failed connect reports an error and leaves no websocket, and the receive
    loop starts either way.
    """

    def __init__(self, *, failures: int, **kwargs):
        kwargs.setdefault("reconnect_backoff_min_wait", 0.05)
        kwargs.setdefault("reconnect_backoff_max_wait", 0.05)
        super().__init__(settings=STTSettings(model=None, language=None), **kwargs)
        self._failures = failures
        self.connect_attempts = 0
        self._receive_task: asyncio.Task | None = None

    async def setup(self, setup: FrameProcessorSetup):
        await super().setup(setup)
        await self._connect()

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        yield None

    async def _connect(self):
        await super()._connect()
        await self._connect_websocket()
        if not self._receive_task:
            self._receive_task = self.create_task(self._receive_task_handler(self._report_error))

    async def _disconnect(self):
        await super()._disconnect()
        if self._receive_task:
            await self.cancel_task(self._receive_task)
            self._receive_task = None
        await self._disconnect_websocket()

    async def _connect_websocket(self):
        self.connect_attempts += 1
        if self.connect_attempts <= self._failures:
            self._websocket = None
            await self.push_error(
                error_msg="Unable to connect", exception=ConnectionError("HTTP 503")
            )
            return
        self._websocket = Websocket()

    async def _disconnect_websocket(self):
        self._websocket = None

    async def _receive_messages(self):
        if self._websocket is None:
            raise ConnectionError("not connected")
        async for _ in self._websocket:
            pass


async def _run(service: ConnectFailingSTTService, seconds: float = 0.5):
    frames: list[Frame] = []
    for _ in range(int(seconds * 50)):
        frames += [
            InputAudioRawFrame(audio=b"\0\0" * 320, sample_rate=SAMPLE_RATE, num_channels=1),
            SleepFrame(sleep=0.02),
        ]
    return await run_test(
        service,
        frames_to_send=frames,
        expected_up_frames=None,
        pipeline_params=PipelineParams(audio_in_sample_rate=SAMPLE_RATE),
    )


@pytest.mark.asyncio
async def test_failed_connect_is_retried_like_a_drop():
    service = ConnectFailingSTTService(failures=1, sample_rate=SAMPLE_RATE)

    await _run(service)

    assert service.connect_attempts == 2
    assert service.is_usable is True


@pytest.mark.asyncio
async def test_connect_that_keeps_failing_gives_up_as_permanent():
    """Unusable once the reconnect attempts run out, so a `ServiceSwitcher` can fail over."""
    service = ConnectFailingSTTService(failures=100, sample_rate=SAMPLE_RATE)

    _, up = await _run(service)

    assert service.connect_attempts == 6
    assert service.is_usable is False
    errors = [frame for frame in up if isinstance(frame, ErrorFrame)]
    assert "failed to reconnect after 5 attempts" in errors[-1].error


@pytest.mark.asyncio
async def test_connected_service_is_not_reconnected():
    service = ConnectFailingSTTService(failures=0, sample_rate=SAMPLE_RATE)

    await _run(service)

    assert service.connect_attempts == 1
    assert service.is_usable is True


@pytest.mark.asyncio
async def test_failed_connect_is_not_retried_without_reconnect_on_error():
    service = ConnectFailingSTTService(
        failures=100, sample_rate=SAMPLE_RATE, reconnect_on_error=False
    )

    await _run(service)

    assert service.connect_attempts == 1


@pytest.mark.asyncio
async def test_teardown_stops_a_reconnect_waiting_on_backoff():
    service = ConnectFailingSTTService(
        failures=100,
        sample_rate=SAMPLE_RATE,
        reconnect_backoff_min_wait=30,
        reconnect_backoff_max_wait=30,
    )

    start = time.monotonic()
    await _run(service, 0.2)

    assert time.monotonic() - start < 5
    assert service.connect_attempts == 2


SERVICES = [
    ("assemblyai.stt", "AssemblyAISTTService", {}),
    ("aws.stt", "AWSTranscribeSTTService", {"region": "us-east-1", "aws_access_key_id": "test-id"}),
    ("fish.stt", "FishAudioSTTService", {}),
    ("gladia.stt", "GladiaSTTService", {}),
    ("inworld.stt", "InworldSTTService", {}),
    ("meta.stt", "MetaSTTService", {}),
    ("openai.stt", "OpenAIRealtimeSTTService", {}),
    ("soniox.stt", "SonioxSTTService", {}),
    ("together.stt", "TogetherSTTService", {}),
    ("xai.stt", "XAISTTService", {}),
]


@pytest_asyncio.fixture
async def gladia_url(aiohttp_server):
    """A Gladia API that opens every session at an unreachable websocket URL."""

    async def open_session(request):
        return web.json_response({"url": "wss://example.invalid", "id": "session"})

    app = web.Application()
    app.router.add_post("/v2/live", open_session)
    server = await aiohttp_server(app)
    return str(server.make_url("/v2/live"))


def _make_service(module: str, name: str, kwargs: dict, gladia_url: str, **params):
    cls = getattr(importlib.import_module(f"pipecat.services.{module}"), name)
    if name == "GladiaSTTService":
        # Gladia opens its session over HTTP before connecting the websocket.
        kwargs = {**kwargs, "url": gladia_url}
    return cls(api_key="test-key", sample_rate=SAMPLE_RATE, **kwargs, **params)


@pytest.mark.asyncio
@pytest.mark.parametrize(("module", "name", "kwargs"), SERVICES)
async def test_failed_connect_starts_the_receive_loop(module, name, kwargs, gladia_url):
    """The receive loop is what retries, so it starts even without a websocket."""
    service = _make_service(
        module,
        name,
        kwargs,
        gladia_url,
        reconnect_backoff_min_wait=0.05,
        reconnect_backoff_max_wait=0.05,
    )
    attempts = []

    async def fail_connect(uri, **kwargs):
        attempts.append(uri)
        raise ConnectionRefusedError(111, "Connection refused")

    # No audio is sent, so only the receive loop connects again.
    with patch("pipecat.services.websocket_service.websocket_connect", fail_connect):
        await run_test(service, frames_to_send=[SleepFrame(sleep=0.3)])

    assert len(attempts) >= 2


@pytest.mark.asyncio
@pytest.mark.parametrize(("module", "name", "kwargs"), SERVICES)
async def test_teardown_without_a_connection_stops_the_receive_loop(
    module, name, kwargs, gladia_url
):
    """Ending the pipeline stops a receive loop waiting to reconnect."""
    service = _make_service(
        module,
        name,
        kwargs,
        gladia_url,
        reconnect_backoff_min_wait=30,
        reconnect_backoff_max_wait=30,
    )

    async def fail_connect(uri, **kwargs):
        raise ConnectionRefusedError(111, "Connection refused")

    with patch("pipecat.services.websocket_service.websocket_connect", fail_connect):
        await _run(service, 0.2)

    assert not service.task_manager.current_tasks()
