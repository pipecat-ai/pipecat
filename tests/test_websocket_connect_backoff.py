#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for how WebsocketService holds back handshakes after failed ones."""

import asyncio
import time
from unittest.mock import AsyncMock, patch

import pytest
from websockets.datastructures import Headers
from websockets.exceptions import InvalidStatus
from websockets.http11 import Response
from websockets.protocol import State

from pipecat.frames.frames import ErrorFrame, Frame, StartFrame, TTSSpeakFrame
from pipecat.services.ai_service import AIService
from pipecat.services.tts_service import WebsocketTTSService
from pipecat.services.websocket_service import WebsocketConnectDeferredError, WebsocketService
from pipecat.tests.utils import SleepFrame, run_test

WAIT = 0.05


def _refused(retry_after: str | None = None) -> InvalidStatus:
    headers = Headers({"Retry-After": retry_after} if retry_after is not None else {})
    return InvalidStatus(Response(429, "Too Many Requests", headers))


class _Websocket:
    """An open websocket that never receives anything."""

    state = State.OPEN

    async def send(self, message):
        pass

    async def ping(self):
        pass

    async def close(self):
        self.state = State.CLOSED


class _Handshakes:
    """Stands in for ``websocket_connect``, refusing the first ``failures`` handshakes."""

    def __init__(self, failures: int, error_factory=_refused):
        self.failures = failures
        self.error_factory = error_factory
        self.times: list[float] = []

    async def __call__(self, *args, **kwargs):
        self.times.append(time.monotonic())
        if len(self.times) <= self.failures:
            raise self.error_factory()
        return _Websocket()


def _patch_handshakes(handshakes: _Handshakes):
    return patch("pipecat.services.websocket_service.websocket_connect", new=handshakes)


class _Service(AIService, WebsocketService):
    """A frame processor mixing in WebsocketService, recording what it reports."""

    def __init__(self, **kwargs):
        AIService.__init__(self)
        WebsocketService.__init__(
            self, reconnect_backoff_min_wait=WAIT, reconnect_backoff_max_wait=WAIT, **kwargs
        )
        self.reported: list[tuple[ErrorFrame, bool]] = []

    async def _connect_websocket(self):
        self._websocket = await self._websocket_connect("wss://example.test")

    async def _disconnect_websocket(self):
        self._websocket = None

    async def _receive_messages(self):
        pass

    async def _report_error(self, error: ErrorFrame, force_treat_as_permanent: bool = False):
        self.reported.append((error, force_treat_as_permanent))
        await self.push_error_frame(error, force_treat_as_permanent=force_treat_as_permanent)


async def _try_connect(service: _Service) -> Exception | None:
    try:
        await service._websocket_connect("wss://example.test")
    except Exception as e:
        return e
    return None


@pytest.mark.asyncio
async def test_a_first_failure_is_retried_at_once():
    service = _Service()
    handshakes = _Handshakes(failures=1)

    with _patch_handshakes(handshakes):
        assert isinstance(await _try_connect(service), InvalidStatus)
        assert await _try_connect(service) is None

    assert len(handshakes.times) == 2


@pytest.mark.asyncio
async def test_a_second_failure_holds_back_the_next_until_the_backoff_passes():
    service = _Service()
    handshakes = _Handshakes(failures=2)

    with _patch_handshakes(handshakes):
        assert isinstance(await _try_connect(service), InvalidStatus)
        assert isinstance(await _try_connect(service), InvalidStatus)
        assert isinstance(await _try_connect(service), WebsocketConnectDeferredError)
        assert len(handshakes.times) == 2

        await asyncio.sleep(WAIT)
        assert await _try_connect(service) is None

    assert len(handshakes.times) == 3


@pytest.mark.asyncio
async def test_handshakes_stop_after_the_maximum_failures_in_a_row():
    service = _Service()
    handshakes = _Handshakes(failures=100)

    with _patch_handshakes(handshakes):
        for _ in range(WebsocketService._connect_max_failures):
            assert isinstance(await _try_connect(service), InvalidStatus)
            await asyncio.sleep(WAIT)
        assert isinstance(await _try_connect(service), WebsocketConnectDeferredError)

    assert len(handshakes.times) == WebsocketService._connect_max_failures
    assert service.is_usable is False
    error, permanent = service.reported[-1]
    assert permanent
    assert "failed to connect 4 times in a row" in error.error


@pytest.mark.asyncio
async def test_a_retry_after_longer_than_the_backoff_is_waited_out():
    service = _Service()
    handshakes = _Handshakes(failures=1, error_factory=lambda: _refused("1"))

    with _patch_handshakes(handshakes):
        await _try_connect(service)

    assert service._handshake_not_before - time.monotonic() > 0.9


@pytest.mark.asyncio
async def test_a_retry_after_is_capped():
    service = _Service()
    handshakes = _Handshakes(failures=1, error_factory=lambda: _refused("3600"))

    with _patch_handshakes(handshakes):
        await _try_connect(service)

    wait = service._handshake_not_before - time.monotonic()
    assert wait <= WebsocketService._connect_max_retry_after


@pytest.mark.asyncio
async def test_a_successful_handshake_starts_the_count_over():
    service = _Service()
    handshakes = _Handshakes(failures=2)

    with _patch_handshakes(handshakes):
        for _ in range(3):
            await _try_connect(service)
            await asyncio.sleep(WAIT)

    assert len(handshakes.times) == 3
    assert service._handshake_failures == 0
    assert service._handshake_not_before == 0.0


@pytest.mark.asyncio
async def test_making_the_service_usable_again_starts_the_count_over():
    service = _Service()
    handshakes = _Handshakes(failures=WebsocketService._connect_max_failures)

    with _patch_handshakes(handshakes):
        for _ in range(WebsocketService._connect_max_failures):
            await _try_connect(service)
            await asyncio.sleep(WAIT)
        assert service.is_usable is False

        await service.set_usable(True)
        assert await _try_connect(service) is None

    assert service._handshake_failures == 0


@pytest.mark.asyncio
async def test_receive_loop_reconnects_are_not_held_back_but_count():
    service = _Service()
    handshakes = _Handshakes(failures=1)

    with _patch_handshakes(handshakes):
        await _try_connect(service)
        service._reconnect_in_progress = True
        assert await _try_connect(service) is None

    assert len(handshakes.times) == 2


@pytest.mark.asyncio
async def test_connect_and_disconnect_cycles_do_not_start_the_count_over():
    service = _Service()
    handshakes = _Handshakes(failures=100)

    with _patch_handshakes(handshakes):
        for _ in range(WebsocketService._connect_max_failures + 2):
            await service._disconnect()
            await service._connect()
            await _try_connect(service)
            await asyncio.sleep(WAIT)

    assert len(handshakes.times) == WebsocketService._connect_max_failures


@pytest.mark.asyncio
async def test_connect_held_back_follows_the_gate():
    service = _Service()
    handshakes = _Handshakes(failures=WebsocketService._connect_max_failures)

    with _patch_handshakes(handshakes):
        assert not service._connect_held_back
        await _try_connect(service)
        assert not service._connect_held_back
        await _try_connect(service)
        assert service._connect_held_back
        await asyncio.sleep(WAIT)
        assert not service._connect_held_back

        for _ in range(2):
            await _try_connect(service)
            await asyncio.sleep(WAIT)
        assert service._connect_held_back

        await service.set_usable(True)
        assert not service._connect_held_back


@pytest.mark.asyncio
async def test_a_receive_loop_reconnect_waits_out_a_retry_after():
    service = _Service()
    handshakes = _Handshakes(failures=1, error_factory=lambda: _refused("5"))

    with _patch_handshakes(handshakes):
        await _try_connect(service)
        # Set by the receive loop around its reconnects.
        service._reconnect_in_progress = True
        with patch(
            "pipecat.services.websocket_service.asyncio.sleep", new_callable=AsyncMock
        ) as sleep:
            await service._reconnect_websocket(1)

    (wait,), _ = sleep.await_args
    assert 4.9 < wait <= 5
    assert len(handshakes.times) == 2


class _OnDemandTTSService(WebsocketTTSService):
    """Connects the way websocket TTS services do: at start, and again on demand to speak.

    A failed connect reports an error and leaves no websocket.
    """

    def __init__(self, **kwargs):
        super().__init__(reconnect_backoff_min_wait=WAIT, reconnect_backoff_max_wait=WAIT, **kwargs)

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self._connect()

    async def _connect(self):
        await super()._connect()
        await self._connect_websocket()

    async def _connect_websocket(self):
        try:
            self._websocket = await self._websocket_connect("wss://example.test")
        except Exception as e:
            self._websocket = None
            await self.push_error(error_msg=f"Error connecting: {e}", exception=e)

    async def _disconnect_websocket(self):
        self._websocket = None

    async def _receive_messages(self):
        pass

    async def run_tts(self, text: str, context_id: str):
        if not self._websocket or self._websocket.state is State.CLOSED:
            await self._connect()
        yield None


@pytest.mark.asyncio
async def test_a_tts_service_refused_on_every_turn_gives_up():
    """Turns during the backoff make no handshake, and after the last failure the
    service is unusable, so later turns make none either."""
    service = _OnDemandTTSService()
    handshakes = _Handshakes(failures=100)

    frames: list[Frame] = []
    for i in range(12):
        frames += [TTSSpeakFrame(f"Turn {i}."), SleepFrame(sleep=WAIT / 2)]

    with _patch_handshakes(handshakes):
        _, up = await run_test(service, frames_to_send=frames, expected_up_frames=None)

    assert len(handshakes.times) == WebsocketService._connect_max_failures
    assert service.is_usable is False
    # The first failure is retried at once, the later ones after the backoff.
    gaps = [b - a for a, b in zip(handshakes.times, handshakes.times[1:])]
    assert min(gaps[1:]) >= WAIT
    errors = [f for f in up if isinstance(f, ErrorFrame)]
    assert any("failed to connect 4 times in a row" in e.error for e in errors)


@pytest.mark.asyncio
async def test_a_tts_service_refused_once_speaks_again_after_the_backoff():
    service = _OnDemandTTSService()
    handshakes = _Handshakes(failures=1)

    frames = [SleepFrame(sleep=WAIT * 2), TTSSpeakFrame("Hello.")]
    with _patch_handshakes(handshakes):
        await run_test(service, frames_to_send=frames, expected_up_frames=None)

    assert len(handshakes.times) == 2
    assert service.is_usable is True
