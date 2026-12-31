#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the WebsocketTTSService keepalive."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from unittest.mock import MagicMock

import pytest
from websockets.exceptions import ConnectionClosedError
from websockets.protocol import State

from pipecat.services.tts_service import WebsocketTTSService
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup

KEEPALIVE_INTERVAL = 0.01


class KeepaliveTTSService(WebsocketTTSService):
    """Minimal websocket TTS service that records its keepalives."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.keepalives = 0
        self.failures_left = 0
        self.connection = MagicMock(state=State.OPEN)
        self._websocket = self.connection

    async def start_keepalive(self):
        self._create_keepalive_task(KEEPALIVE_INTERVAL)

    async def stop_keepalive(self):
        await self._cancel_keepalive_task()

    async def run_tts(self, text: str, context_id: str):
        yield None

    async def _connect_websocket(self):
        pass

    async def _disconnect_websocket(self):
        pass

    async def _receive_messages(self):
        pass

    async def _send_keepalive(self):
        if self.failures_left:
            self.failures_left -= 1
            raise ConnectionClosedError(None, None)
        self.keepalives += 1


@asynccontextmanager
async def _running_service() -> AsyncIterator[tuple[KeepaliveTTSService, TaskManager]]:
    task_manager = TaskManager()
    service = KeepaliveTTSService()
    await service.setup(frame_processor_setup(task_manager))
    try:
        yield service, task_manager
    finally:
        await service.stop_keepalive()
        await service.cleanup()


def _keepalive_tasks(task_manager: TaskManager) -> list[asyncio.Task]:
    return [t for t in task_manager.current_tasks() if t.get_name().endswith("::keepalive")]


async def _wait_for_keepalives(service: KeepaliveTTSService, count: int):
    async with asyncio.timeout(1):
        while service.keepalives < count:
            await asyncio.sleep(KEEPALIVE_INTERVAL)


@pytest.mark.asyncio
async def test_keepalive_sent_periodically():
    """Keepalives are sent every interval while the websocket is open, until stopped."""
    async with _running_service() as (service, task_manager):
        await service.start_keepalive()
        await _wait_for_keepalives(service, 3)

        await service.stop_keepalive()
        assert _keepalive_tasks(task_manager) == []
        sent = service.keepalives
        await asyncio.sleep(KEEPALIVE_INTERVAL * 5)
        assert service.keepalives == sent


@pytest.mark.asyncio
async def test_keepalive_survives_failed_send():
    """A failed send is logged and later keepalives still go out."""
    async with _running_service() as (service, task_manager):
        service.failures_left = 2
        await service.start_keepalive()
        await _wait_for_keepalives(service, 2)
        assert service.failures_left == 0
        assert len(_keepalive_tasks(task_manager)) == 1


@pytest.mark.asyncio
async def test_keepalive_skipped_while_websocket_not_open():
    """No keepalive is sent while the websocket is closed, and sending resumes once it reopens."""
    async with _running_service() as (service, _):
        service.connection.state = State.CLOSED
        await service.start_keepalive()
        await asyncio.sleep(KEEPALIVE_INTERVAL * 5)
        assert service.keepalives == 0
        service.connection.state = State.OPEN
        await _wait_for_keepalives(service, 1)


@pytest.mark.asyncio
async def test_starting_keepalive_keeps_running_task():
    """Starting the keepalive while it is running leaves the running task in place."""
    async with _running_service() as (service, task_manager):
        await service.start_keepalive()
        task = _keepalive_tasks(task_manager)
        await service.start_keepalive()
        assert _keepalive_tasks(task_manager) == task


@pytest.mark.asyncio
async def test_starting_keepalive_replaces_finished_task():
    """A keepalive task that has finished is replaced by a new one."""
    async with _running_service() as (service, task_manager):
        await service.start_keepalive()
        [finished] = _keepalive_tasks(task_manager)
        await task_manager.cancel_task(finished)
        assert finished.done()

        await service.start_keepalive()
        [task] = _keepalive_tasks(task_manager)
        assert task is not finished
        await _wait_for_keepalives(service, 1)
