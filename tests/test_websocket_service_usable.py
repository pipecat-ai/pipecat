#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for how reconnecting a WebsocketService follows whether it is still usable."""

import pytest
from websockets.exceptions import InvalidStatus

from pipecat.utils.errors import ErrorCategory
from tests.websocket_service_helpers import (
    START,
    BareClient,
    EchoSTTService,
    FakeClock,
    LogRecorder,
    Refusal,
    WebsocketServer,
    audio,
    running,
    wait_until,
)


@pytest.fixture
def logs():
    with LogRecorder().installed() as recorder:
        yield recorder


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def server(clock):
    return WebsocketServer(clock.monotonic)


def refused(status: int) -> str:
    return f"server rejected WebSocket connection: HTTP {status}"


@pytest.mark.asyncio
async def test_an_unusable_service_does_not_reconnect(logs, clock, server):
    async with running(server, EchoSTTService, clock) as run:
        first = await server.connection(0)
        await run.service.set_usable(False)
        first.drop()

        await logs.wait_for("not reconnecting")

        assert logs.matching("not reconnecting") == [
            f"{run.service} not reconnecting: the service is no longer usable"
        ]
        assert len(server.handshakes) == 1
        assert run.errors == []


@pytest.mark.asyncio
async def test_a_working_service_reconnects(clock, server):
    async with running(server, EchoSTTService, clock) as run:
        (await server.connection(0)).drop()
        await server.connection(1)

        assert len(server.handshakes) == 2
        assert run.service.is_usable
        assert run.errors == []


@pytest.mark.asyncio
async def test_rejected_credentials_stop_further_attempts(logs, clock, server):
    """Reporting a rejection that can't be retried ends the service, abandoning the rest."""
    async with running(server, EchoSTTService, clock) as run:
        first = await server.connection(0)
        server.refuse_every = Refusal(401)
        first.drop()

        await logs.wait_for("abandoning reconnection")
        # The handler runs in a task of its own, which may not have started yet.
        await wait_until(lambda: run.usable_changes, "the usability change")

        (error,) = run.errors
        assert error.message == f"{run.service} reconnection attempt 1 failed: {refused(401)}"
        assert error.frame.category == ErrorCategory.AUTHENTICATION
        assert isinstance(error.frame.exception, InvalidStatus)
        assert error.frame.exception.response.status_code == 401
        assert not error.usable
        assert run.usable_changes == [False]
        assert len(server.handshakes) == 2


@pytest.mark.asyncio
async def test_transient_failures_use_every_attempt_before_giving_up(clock, server):
    """Only the error that gives up ends the service; each failed attempt leaves it usable."""
    make = lambda uri: EchoSTTService(uri, reconnect_backoff_min_wait=1.0)
    async with running(server, make, clock) as run:
        first = await server.connection(0)
        server.refuse_every = Refusal(503)
        first.drop()

        await clock.run_until(lambda: len(run.errors) == 6, "giving up")

        service = run.service
        attempt = lambda n: f"{service} reconnection attempt {n} failed: {refused(503)}"
        assert [(e.message, e.usable) for e in run.errors] == [
            *[(attempt(n), True) for n in range(1, 6)],
            (f"{service} failed to reconnect after 5 attempts: {refused(503)}", False),
        ]
        assert [e.frame.category for e in run.errors] == [ErrorCategory.SERVER] * 6
        assert run.connection_errors == run.error_messages
        assert run.usable_changes == [False]
        assert server.handshake_times == [START + s for s in (0, 0, 1, 3, 7, 15)]
        assert clock.sleeps == [1.0, 2.0, 4.0, 8.0]


@pytest.mark.asyncio
async def test_a_client_that_isnt_a_frame_processor_still_reconnects(server):
    """A client with no usability to track is always worth reconnecting."""
    async with server.serving():
        client = BareClient(server.uri)
        await client.open()
        try:
            (await server.connection(0)).drop()
            await (await server.connection(1)).send("hello")
            await wait_until(lambda: client.messages == ["hello"], "the message")
        finally:
            await client.close()

    assert len(server.handshakes) == 2


@pytest.mark.asyncio
async def test_without_reconnect_on_error_a_drop_leaves_the_service_usable(clock, server):
    """Not reconnecting in the receive loop isn't the service running out of ways back."""
    make = lambda uri: EchoSTTService(uri, reconnect_on_error=False)
    async with running(server, make, clock) as run:
        await (await server.connection(0)).close()

        await run.wait_connection_errors(1)

        message = f"{run.service} connection closed by server"
        assert run.connection_errors == [message]
        assert [(e.message, e.usable) for e in run.errors] == [(message, True)]
        assert run.usable_changes == []
        assert len(server.handshakes) == 1


@pytest.mark.asyncio
async def test_without_reconnect_on_error_a_send_reconnects_on_demand(clock, server):
    make = lambda uri: EchoSTTService(uri, reconnect_on_error=False, send_with_retry=True)
    async with running(server, make, clock) as run:
        await (await server.connection(0)).close()
        await run.wait_connection_errors(1)

        with pytest.warns(DeprecationWarning, match="send_with_retry"):
            await run.send(audio())

        second = await server.connection(1)
        await second.wait_received(1)
        assert second.received == [audio().audio]
        assert len(server.handshakes) == 2
