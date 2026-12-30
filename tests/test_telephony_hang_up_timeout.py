#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests that a telephony provider that never answers cannot hold up a hang-up."""

import asyncio
import contextlib
from collections.abc import AsyncIterator
from unittest.mock import patch

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from loguru import logger
from pydantic import ValidationError

from pipecat.frames.frames import EndFrame
from pipecat.serializers.plivo import PlivoFrameSerializer
from pipecat.serializers.telnyx import TelnyxFrameSerializer
from pipecat.serializers.twilio import TwilioFrameSerializer

TIMEOUT_SECS = 0.2


def _twilio() -> TwilioFrameSerializer:
    return TwilioFrameSerializer(
        stream_sid="stream",
        call_sid="the-call",
        account_sid="account",
        auth_token="token",
        params=TwilioFrameSerializer.InputParams(hang_up_timeout_secs=TIMEOUT_SECS),
    )


def _telnyx() -> TelnyxFrameSerializer:
    return TelnyxFrameSerializer(
        stream_id="stream",
        outbound_encoding="PCMU",
        inbound_encoding="PCMU",
        call_control_id="the-call",
        api_key="key",
        params=TelnyxFrameSerializer.InputParams(hang_up_timeout_secs=TIMEOUT_SECS),
    )


def _plivo() -> PlivoFrameSerializer:
    return PlivoFrameSerializer(
        stream_id="stream",
        call_id="the-call",
        auth_id="account",
        auth_token="token",
        params=PlivoFrameSerializer.InputParams(hang_up_timeout_secs=TIMEOUT_SECS),
    )


@contextlib.asynccontextmanager
async def _unresponsive_provider() -> AsyncIterator[list[str]]:
    """Send every hang-up request to a local server that never answers it."""
    received: list[str] = []
    release = asyncio.Event()

    async def never_answer(request: web.Request) -> web.Response:
        received.append(request.method)
        await release.wait()
        return web.Response()

    app = web.Application()
    app.router.add_route("*", "/", never_answer)
    server = TestServer(app)
    await server.start_server()
    client_session = aiohttp.ClientSession

    class LocalSession:
        """A real client session that sends its requests to the local server."""

        def __init__(self, **kwargs):
            self.session = client_session(**kwargs)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc_info):
            await self.session.close()

        def post(self, url, **kwargs):
            return self.session.post(server.make_url("/"), **kwargs)

        def delete(self, url, **kwargs):
            return self.session.delete(server.make_url("/"), **kwargs)

    try:
        with patch("aiohttp.ClientSession", LocalSession):
            yield received
    finally:
        release.set()
        await server.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("make_serializer", [_twilio, _telnyx, _plivo])
async def test_hang_up_gives_up_on_a_provider_that_never_answers(make_serializer):
    serializer = make_serializer()
    errors: list[str] = []
    sink = logger.add(lambda message: errors.append(message.record["message"]), level="ERROR")

    try:
        async with _unresponsive_provider() as received:
            result = await asyncio.wait_for(serializer.serialize(EndFrame()), timeout=5)
    finally:
        logger.remove(sink)

    assert result == []
    assert len(received) == 1
    assert len(errors) == 1
    assert errors[0].startswith("Timed out hanging up") and "the-call" in errors[0]


@pytest.mark.parametrize(
    "serializer", [TwilioFrameSerializer, TelnyxFrameSerializer, PlivoFrameSerializer]
)
def test_hang_up_is_bounded_by_default(serializer):
    assert serializer.InputParams().hang_up_timeout_secs == 10.0


@pytest.mark.parametrize(
    "serializer", [TwilioFrameSerializer, TelnyxFrameSerializer, PlivoFrameSerializer]
)
@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
def test_hang_up_timeout_must_be_a_positive_number(serializer, timeout):
    """aiohttp reads zero or less as no limit, and raises on an infinite one."""
    with pytest.raises(ValidationError):
        serializer.InputParams(hang_up_timeout_secs=timeout)
