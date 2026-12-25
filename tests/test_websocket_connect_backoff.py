#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for how WebsocketService holds back handshakes after failed ones."""

import pytest

from pipecat.frames.frames import InterruptionFrame, TTSSpeakFrame, TTSUpdateSettingsFrame
from pipecat.services.settings import TTSSettings
from pipecat.services.websocket_service import WebsocketConnectDeferredError
from tests.websocket_service_helpers import (
    MAX_CONNECT_FAILURES,
    START,
    EchoSTTService,
    EchoTTSService,
    FakeClock,
    LogRecorder,
    Refusal,
    ServiceRun,
    WebsocketServer,
    running,
)

REFUSED = "server rejected WebSocket connection: HTTP 429"

REFUSED_503 = "server rejected WebSocket connection: HTTP 503"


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


def tts(**kwargs):
    """Builds an EchoTTSService whose backoff starts at 1s and doubles."""
    return lambda uri: EchoTTSService(uri, reconnect_backoff_min_wait=1.0, **kwargs)


def held_back(run: ServiceRun, wait: float, failures: int) -> str:
    """The error a connect held back by ``failures`` failed handshakes reports."""
    return (
        f"Error connecting: {run.service} not connecting for another {wait:.1f}s "
        f"after {failures} failed attempts"
    )


def gave_up(run: ServiceRun, error: str = REFUSED) -> str:
    """The error that reports giving up after the last failed handshake."""
    return f"{run.service} failed to connect {MAX_CONNECT_FAILURES} times in a row: {error}"


def deferred(run: ServiceRun) -> list[bool]:
    """Whether each error came from a connect held back without a handshake."""
    return [isinstance(e.frame.exception, WebsocketConnectDeferredError) for e in run.errors]


@pytest.mark.asyncio
async def test_a_first_failure_is_retried_at_once(clock, server):
    server.refuse(Refusal())
    async with running(server, tts(), clock) as run:
        await run.send(TTSSpeakFrame("Hello."))
        connection = await server.connection(0)
        await connection.wait_received(1)

        assert server.handshake_times == [START, START]
        assert [handshake.refused for handshake in server.handshakes] == [429, None]
        assert connection.received == ["Hello."]
        assert [(e.message, e.usable) for e in run.errors] == [
            (f"Error connecting: {REFUSED}", True)
        ]


@pytest.mark.asyncio
async def test_a_second_failure_holds_back_the_next_until_the_backoff_passes(clock, server):
    server.refuse(Refusal(), Refusal())
    async with running(server, tts(), clock) as run:
        await run.send(TTSSpeakFrame("Turn 1."))
        await run.send(TTSSpeakFrame("Turn 2."))
        clock.advance(0.5)
        await run.send(TTSSpeakFrame("Turn 3."))
        clock.advance(0.5)
        await run.send(TTSSpeakFrame("Turn 4."))
        connection = await server.connection(0)
        await connection.wait_received(1)

        assert server.handshake_times == [START, START, START + 1]
        assert run.error_messages == [
            f"Error connecting: {REFUSED}",
            f"Error connecting: {REFUSED}",
        ]
        assert deferred(run) == [False, False]
        assert connection.received == ["Turn 4."]


@pytest.mark.asyncio
async def test_handshakes_stop_after_the_maximum_failures_in_a_row(logs, clock, server):
    """The last failure gives up for good: nothing connects again until made usable."""
    server.refuse_every = Refusal()
    async with running(server, tts(), clock) as run:
        await run.send(TTSSpeakFrame("Turn 1."))
        clock.advance(1)
        await run.send(TTSSpeakFrame("Turn 2."))
        await run.send(TTSSpeakFrame("Turn 3."))
        clock.advance(2)
        await run.send(TTSSpeakFrame("Turn 4."))
        clock.advance(4)
        await run.send(TTSSpeakFrame("Turn 5."))
        clock.advance(8)
        await run.send(TTSSpeakFrame("Turn 6."))
        await run.send(TTSSpeakFrame("Turn 7."))
        await run.send(InterruptionFrame())

        service = run.service
        refused = f"Error connecting: {REFUSED}"
        assert server.handshake_times == [START + s for s in (0, 0, 1, 3, 7, 15)]
        assert [(e.message, e.usable) for e in run.errors] == [
            *[(refused, True)] * 5,
            (gave_up(run), False),
            (refused, False),
            (f"Error connecting: {service} not connecting: gave up after 6 failed attempts", False),
        ]
        assert deferred(run) == [False] * 7 + [True]
        assert run.connection_errors == [gave_up(run)]
        assert run.usable_changes == [False]
        assert logs.matching("not speaking") == [
            f"{service}: service is no longer usable, not speaking [Turn 6.]",
            f"{service}: service is no longer usable, not speaking [Turn 7.]",
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "retry_after, wait", [("10", 10.0), ("3600", 30.0)], ids=["waited out", "capped"]
)
async def test_a_retry_after_holds_back_the_next_handshake(clock, server, retry_after, wait):
    """A refusal's ``Retry-After`` holds back even the retry of a first failure, up to 30s."""
    server.refuse(Refusal(429, retry_after))
    async with running(server, tts(), clock) as run:
        await run.send(TTSSpeakFrame("Turn 1."))
        clock.advance(wait - 0.5)
        await run.send(TTSSpeakFrame("Turn 2."))
        clock.advance(0.5)
        await run.send(TTSSpeakFrame("Turn 3."))
        connection = await server.connection(0)
        await connection.wait_received(1)

        assert server.handshake_times == [START, START + wait]
        assert run.error_messages == [f"Error connecting: {REFUSED}"]
        assert connection.received == ["Turn 3."]


@pytest.mark.asyncio
async def test_a_retry_after_date_is_ignored(clock, server):
    server.refuse(Refusal(429, "Wed, 21 Oct 2026 07:28:00 GMT"))
    async with running(server, tts(), clock) as run:
        await run.send(TTSSpeakFrame("Hello."))
        connection = await server.connection(0)
        await connection.wait_received(1)

        assert server.handshake_times == [START, START]
        assert run.error_messages == [f"Error connecting: {REFUSED}"]


@pytest.mark.asyncio
async def test_a_successful_handshake_starts_the_count_over(clock, server):
    """After a handshake succeeds, the next failure is retried at once, as a first one."""
    server.refuse(Refusal(), Refusal())
    async with running(server, tts(), clock) as run:
        await run.send(TTSSpeakFrame("Turn 1."))
        clock.advance(1)
        await run.send(TTSSpeakFrame("Turn 2."))
        first = await server.connection(0)
        await first.wait_received(1)

        server.refuse(Refusal())
        await run.send(TTSUpdateSettingsFrame(delta=TTSSettings(voice="other")))
        await run.send(TTSSpeakFrame("Turn 3."))
        second = await server.connection(1)
        await second.wait_received(1)

        assert server.handshake_times == [START, START, START + 1, START + 1, START + 1]
        assert await first.wait_ended() == 1000
        assert first.received == ["Turn 2."]
        assert second.received == ["Turn 3."]
        assert deferred(run) == [False, False, False]


@pytest.mark.asyncio
async def test_making_the_service_usable_again_starts_the_count_over(clock, server):
    server.refuse_every = Refusal()
    async with running(server, tts(), clock) as run:
        await run.send(TTSSpeakFrame("Turn 1."))
        clock.advance(1)
        await run.send(TTSSpeakFrame("Turn 2."))
        clock.advance(2)
        await run.send(TTSSpeakFrame("Turn 3."))
        clock.advance(4)
        await run.send(TTSSpeakFrame("Turn 4."))
        clock.advance(8)
        await run.send(TTSSpeakFrame("Turn 5."))

        server.refuse_every = None
        server.refuse(Refusal())
        await run.service.set_usable(True)
        await run.send(TTSSpeakFrame("Turn 6."))
        await run.send(TTSSpeakFrame("Turn 7."))
        connection = await server.connection(0)
        await connection.wait_received(1)

        assert server.handshake_times == [START + s for s in (0, 0, 1, 3, 7, 15, 15, 15)]
        refused = f"Error connecting: {REFUSED}"
        assert connection.received == ["Turn 7."]
        assert run.usable_changes == [False, True]
        assert run.error_messages == [refused] * 5 + [gave_up(run), refused, refused]
        assert deferred(run) == [False] * 8


@pytest.mark.asyncio
async def test_disconnecting_and_connecting_again_keeps_the_count(clock, server):
    """A settings change reconnects, and its handshakes count toward the same limit."""
    server.refuse_every = Refusal()
    async with running(server, tts(), clock) as run:
        await run.send(TTSUpdateSettingsFrame(delta=TTSSettings(voice="v1")))
        await run.send(TTSUpdateSettingsFrame(delta=TTSSettings(voice="v2")))
        clock.advance(1)
        await run.send(TTSUpdateSettingsFrame(delta=TTSSettings(voice="v3")))
        clock.advance(2)
        await run.send(TTSUpdateSettingsFrame(delta=TTSSettings(voice="v4")))
        clock.advance(4)
        await run.send(TTSUpdateSettingsFrame(delta=TTSSettings(voice="v5")))
        clock.advance(8)
        await run.send(TTSUpdateSettingsFrame(delta=TTSSettings(voice="v6")))

        refused = f"Error connecting: {REFUSED}"
        assert server.handshake_times == [START + s for s in (0, 0, 1, 3, 7, 15)]
        assert run.error_messages == [
            refused,
            refused,
            held_back(run, 1.0, 2),
            refused,
            refused,
            refused,
            gave_up(run),
            refused,
        ]
        assert run.usable_changes == [False]


@pytest.mark.asyncio
async def test_text_sent_while_held_back_is_skipped_quietly(clock, server):
    """Text makes no handshake and reports nothing while held back or after giving up."""
    server.refuse_every = Refusal()
    async with running(server, tts(), clock) as run:
        await run.send(TTSSpeakFrame("Turn 1."))
        await run.send(TTSSpeakFrame("Turn 2."))
        clock.advance(1)
        await run.send(TTSSpeakFrame("Turn 3."))
        clock.advance(2)
        await run.send(TTSSpeakFrame("Turn 4."))
        clock.advance(4)
        await run.send(TTSSpeakFrame("Turn 5."))
        clock.advance(8)
        await run.send(TTSSpeakFrame("Turn 6."))

        server.refuse_every = None
        await run.service.set_usable(True)
        await run.send(TTSSpeakFrame("Turn 7."))
        connection = await server.connection(0)
        await connection.wait_received(1)

        refused = f"Error connecting: {REFUSED}"
        assert server.handshake_times == [START + s for s in (0, 0, 1, 3, 7, 15, 15)]
        assert run.error_messages == [refused] * 5 + [gave_up(run), refused]
        assert deferred(run) == [False] * 7
        assert connection.received == ["Turn 7."]


@pytest.mark.asyncio
async def test_receive_loop_reconnects_count_toward_the_limit(logs, clock, server):
    """The receive loop's failed reconnects and the first connect's add up to giving up."""
    server.refuse_every = Refusal(503)
    make = lambda uri: EchoSTTService(uri, reconnect_backoff_min_wait=1.0)
    async with running(server, make, clock) as run:
        await clock.run_until(lambda: len(run.connection_errors) == 6, "giving up")

        service = run.service
        attempt = lambda n: f"{service} reconnection attempt {n} failed: {REFUSED_503}"
        assert server.handshake_times == [START + s for s in (0, 0, 1, 3, 7, 15)]
        assert [(e.message, e.usable) for e in run.errors] == [
            (f"Unable to connect: {REFUSED_503}", True),
            *[(attempt(n), True) for n in range(1, 5)],
            (gave_up(run, REFUSED_503), False),
            (attempt(5), False),
        ]
        assert run.connection_errors == [
            *[attempt(n) for n in range(1, 5)],
            gave_up(run, REFUSED_503),
            attempt(5),
        ]
        assert logs.matching("abandoning reconnection") == [
            f"{service} abandoning reconnection: the service is no longer usable"
        ]


@pytest.mark.asyncio
async def test_a_receive_loop_reconnect_that_wakes_early_is_not_held_back(clock, server):
    """A sleep may end just before its deadline: the reconnect connects all the same."""
    make = lambda uri: EchoSTTService(uri, reconnect_backoff_min_wait=1.0)
    async with running(server, make, clock) as run:
        first = await server.connection(0)
        server.refuse(Refusal(429, "10"))
        first.drop()
        await clock.run_until(
            lambda: clock.pending("sleep") and clock.sleeps[-1] == 9.0, "the hold"
        )
        clock.wake_early(clock.pending("sleep")[0], by=0.001)
        await server.wait_handshakes(3)

        assert server.handshake_times == [START, START, pytest.approx(START + 10 - 0.001)]
        assert [handshake.refused for handshake in server.handshakes] == [None, 429, None]
        assert deferred(run) == [False]


@pytest.mark.asyncio
async def test_a_receive_loop_reconnect_waits_out_a_retry_after(logs, clock, server):
    """A reconnect isn't refused while held back: it waits until the hold ends."""
    make = lambda uri: EchoSTTService(uri, reconnect_backoff_min_wait=1.0)
    async with running(server, make, clock) as run:
        first = await server.connection(0)
        server.refuse(Refusal(429, "10"))
        first.drop()

        await clock.run_until(lambda: len(server.connections) == 2, "the reconnect")

        assert server.handshake_times == [START, START, START + 10]
        assert clock.sleeps == [1.0, 9.0]
        assert logs.matching("before reconnecting") == [
            f"{run.service} waiting 9.0s before reconnecting"
        ]
        assert deferred(run) == [False]
