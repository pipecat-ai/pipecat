#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for WebsocketService reconnection and lifecycle behavior."""

import asyncio
import contextlib
import time
from collections.abc import Iterator
from unittest.mock import Mock, patch

import pytest
from websockets.asyncio.client import ClientConnection
from websockets.exceptions import ConnectionClosedError, ConnectionClosedOK
from websockets.protocol import State

from pipecat.frames.frames import InputAudioRawFrame, STTUpdateSettingsFrame
from pipecat.services.deepgram.flux.stt import DeepgramFluxSTTService
from pipecat.services.settings import STTSettings
from pipecat.services.websocket_service import (
    WS_CLOSE_TIMEOUT,
    WS_LIVENESS_TIMEOUT,
    WS_RECONNECT_OPEN_TIMEOUT,
    WS_SEND_TIMEOUT,
)
from tests.websocket_service_helpers import (
    FAIL_PREFIX,
    START,
    BareClient,
    ConnectRecorder,
    EchoSTTService,
    EchoTTSService,
    FakeClock,
    LogRecorder,
    PeerConnection,
    Refusal,
    WebsocketServer,
    audio,
    running,
    serving_in_a_thread,
    wait_until,
)

REFUSED_503 = "server rejected WebSocket connection: HTTP 503"

DROPPED = "no close frame received or sent"

ABORTING = "dropping a websocket connection that is still open, aborting it"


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


# ---------------------------------------------------------------------------
# Receive loop: how each way a connection ends is handled
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_normal_close_ends_the_receive_loop(logs, clock, server):
    """A server's normal close, raised by ``recv()``, ends the loop without reconnecting."""
    async with running(server, lambda uri: EchoSTTService(uri, read_with_recv=True), clock) as run:
        await (await server.connection(0)).close(1000)

        await logs.wait_for(f"{run.service} connection closed normally")

        assert len(server.handshakes) == 1
        assert run.errors == []
        assert run.connection_errors == []


async def _drop(connection: PeerConnection):
    connection.drop()


async def _close_with_error(connection: PeerConnection):
    await connection.close(1011, "overloaded")


async def _close_normally(connection: PeerConnection):
    await connection.close(1000)


async def _send_a_message_the_service_fails_on(connection: PeerConnection):
    await connection.send(f"{FAIL_PREFIX}something broke")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "end, warning",
    [
        (_drop, f"connection closed, but with an error: {DROPPED}"),
        (
            _close_with_error,
            "connection closed, but with an error: received 1011 (internal error) "
            "overloaded; then sent 1011 (internal error) overloaded",
        ),
        (_close_normally, "connection closed by server"),
        (_send_a_message_the_service_fails_on, "error receiving messages: something broke"),
    ],
    ids=["dropped", "closed with an error", "closed normally", "failed on a message"],
)
async def test_a_connection_that_ends_is_reconnected(logs, clock, server, end, warning):
    """However the connection ends, the loop reconnects and reads the new connection."""
    async with running(server, EchoSTTService, clock) as run:
        await end(await server.connection(0))

        await (await server.connection(1)).send("hello")
        await run.wait_transcripts(1)

        assert run.transcripts() == [("final", "hello")]
        assert len(server.handshakes) == 2
        assert logs.matching(warning) == [f"{run.service} {warning}"]
        assert run.errors == []
        assert run.connection_errors == []


# ---------------------------------------------------------------------------
# Exponential backoff: the server refuses to reconnect
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reconnecting_succeeds_on_a_later_attempt(clock, server):
    """Refused reconnects are retried after a growing backoff until one succeeds."""
    make = lambda uri: EchoSTTService(uri, reconnect_backoff_min_wait=1.0)
    async with running(server, make, clock) as run:
        first = await server.connection(0)
        server.refuse(Refusal(503), Refusal(503))
        first.drop()

        await clock.run_until(lambda: len(server.connections) == 2, "the reconnect")
        await server.connections[1].send("hello")
        await run.wait_transcripts(1)

        service = run.service
        assert server.handshake_times == [START, START, START + 1, START + 3]
        assert clock.sleeps == [1.0, 2.0]
        assert [(e.message, e.usable) for e in run.errors] == [
            (f"{service} reconnection attempt 1 failed: {REFUSED_503}", True),
            (f"{service} reconnection attempt 2 failed: {REFUSED_503}", True),
        ]
        assert run.connection_errors == run.error_messages
        assert run.transcripts() == [("final", "hello")]


@pytest.mark.asyncio
async def test_a_connect_that_reports_its_own_error_fails_verification(clock, server):
    """A failed connect that doesn't raise leaves nothing to verify, which fails the attempt."""
    make = lambda uri: EchoSTTService(
        uri, raise_connect_errors=False, reconnect_backoff_min_wait=1.0
    )
    async with running(server, make, clock) as run:
        first = await server.connection(0)
        server.refuse_every = Refusal(503)
        first.drop()

        await clock.run_until(lambda: len(run.connection_errors) == 6, "giving up")

        service = run.service
        unverified = f"{service} websocket reconnection failed verification"
        unable = f"Unable to connect: {REFUSED_503}"
        assert run.connection_errors == [
            *[f"{service} reconnection attempt {n} failed: {unverified}" for n in range(1, 6)],
            f"{service} failed to reconnect after 5 attempts: {unverified}",
        ]
        assert [(e.message, e.usable) for e in run.errors] == [
            *[
                error
                for failed in run.connection_errors[:5]
                for error in ((unable, True), (failed, True))
            ],
            (run.connection_errors[5], False),
        ]
        assert len(server.handshakes) == 6


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "jitter, sleeps",
    [(0.0, [0.5, 1.0, 2.0, 4.0]), (1.0, [0.75, 1.5, 3.0, 6.0])],
    ids=["none", "most"],
)
async def test_reconnects_back_off_from_half_a_second_by_default(clock, server, jitter, sleeps):
    """The first attempt is immediate, each wait doubles, and none follows the last failure."""
    clock.jitter = jitter
    async with running(server, EchoSTTService, clock) as run:
        first = await server.connection(0)
        server.refuse_every = Refusal(503)
        first.drop()

        await clock.run_until(lambda: run.usable_changes == [False], "giving up")

        assert clock.sleeps == sleeps
        reconnects = [START + sum(sleeps[:n]) for n in range(5)]
        assert server.handshake_times == [START, *reconnects]


@pytest.mark.asyncio
async def test_jitter_keeps_a_wait_within_the_maximum(clock, server):
    clock.jitter = 1.0
    make = lambda uri: EchoSTTService(
        uri, reconnect_backoff_min_wait=1.0, reconnect_backoff_max_wait=2.5
    )
    async with running(server, make, clock) as run:
        first = await server.connection(0)
        server.refuse_every = Refusal(503)
        first.drop()

        await clock.run_until(lambda: run.usable_changes == [False], "giving up")

        assert clock.sleeps == [1.5, 2.5, 2.5, 2.5]


@pytest.mark.asyncio
async def test_a_reconnect_already_in_progress_is_not_started_again(logs, clock, server):
    """A send that fails while the receive loop reconnects leaves reconnecting to the loop."""
    make = lambda uri: EchoSTTService(uri, reconnect_backoff_min_wait=1.0, send_with_retry=True)
    async with running(server, make, clock) as run:
        first = await server.connection(0)
        server.refuse(Refusal(503))
        first.drop()
        await clock.wait_for("sleep")

        with pytest.warns(DeprecationWarning, match="send_with_retry"):
            await run.send(audio())

        service = run.service
        assert logs.matching("already in progress") == [
            f"{service} reconnect attempt aborted: already in progress"
        ]
        assert logs.matching("unable to reconnect") == [
            f"{service} send failed; unable to reconnect"
        ]
        assert len(server.handshakes) == 2

        clock.advance(1)
        await server.connection(1)
        assert server.handshake_times == [START, START, START + 1]


# ---------------------------------------------------------------------------
# Quick failures: the server accepts and then closes at once
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_connections_that_fail_at_once_give_up_after_three(clock, server):
    """A server that closes every connection right away is given up on after three."""
    async with running(server, EchoSTTService, clock) as run:
        for index in range(3):
            connection = await server.connection(index)
            await connection.send(f"message {index}")
            await run.wait_transcripts(index + 1)
            await connection.close(1008, "Invalid API key")

        await run.wait_connection_errors(1)

        service = run.service
        message = f"{service} connection failed 3 times immediately after connecting"
        assert run.connection_errors == [message]
        assert [(e.message, e.usable) for e in run.errors] == [(message, False)]
        assert run.usable_changes == [False]
        assert len(server.handshakes) == 3


@pytest.mark.asyncio
async def test_a_stable_connection_starts_the_quick_failure_count_over(logs, clock, server):
    """A connection that lasted counts as stable, so three new quick failures are needed."""
    async with running(server, EchoSTTService, clock) as run:
        for index in range(6):
            connection = await server.connection(index)
            await connection.send(f"message {index}")
            await run.wait_transcripts(index + 1)
            if index == 2:
                clock.advance(10)
            connection.drop()

        await run.wait_connection_errors(1)

        service = run.service
        assert run.connection_errors == [
            f"{service} connection failed 3 times immediately after connecting"
        ]
        assert len(server.handshakes) == 6
        assert logs.matching("consecutive quick failures") == [
            f"{service} connection lasted only 0.0s ({count}/3 consecutive quick failures)"
            for count in (1, 2, 1, 2, 3)
        ]


# ---------------------------------------------------------------------------
# Waiting for the server to confirm a connection
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_messages_up_to_the_confirmation_are_handled_before_it(clock, server):
    """The messages up to the confirmation are handled while waiting, the rest after."""
    server.greeting = ["hello", "connected", "after"]
    make = lambda uri: EchoSTTService(uri, confirmation="connected")
    async with running(server, make, clock) as run:
        await run.wait_transcripts(3)
        await wait_until(lambda: run.connected == 1, "the confirmation")

        assert run.transcripts() == [
            ("interim", "hello"),
            ("interim", "connected"),
            ("final", "after"),
        ]


@pytest.mark.asyncio
async def test_a_connection_closed_before_confirming_is_reconnected(logs, clock, server):
    """A connection that closes before confirming isn't confirmed, and is reconnected."""

    async def close_the_first(connection: PeerConnection):
        if len(server.connections) == 1:
            await connection.close()
        else:
            await connection.send("connected")
            await connection.send("after")

    server.greeting = ["hello"]
    server.on_connect = close_the_first
    make = lambda uri: EchoSTTService(uri, confirmation="connected")
    async with running(server, make, clock) as run:
        await run.wait_transcripts(4)
        await wait_until(lambda: run.connected == 1, "the confirmation")

        assert run.transcripts() == [
            ("interim", "hello"),
            ("interim", "hello"),
            ("interim", "connected"),
            ("final", "after"),
        ]
        assert logs.matching("connection closed by server") == [
            f"{run.service} connection closed by server"
        ]
        assert len(server.handshakes) == 2


@pytest.mark.asyncio
async def test_a_missing_confirmation_counts_as_a_quick_failure(logs, clock, server):
    """A connection never confirmed fails as soon as the wait ends, so three give up."""
    server.greeting = ["hello"]
    make = lambda uri: EchoSTTService(uri, confirmation="connected")
    async with running(server, make, clock) as run:
        for index in range(3):
            await server.connection(index)
            timer = await clock.wait_for("timeout")
            assert timer.delay == 10.0
            clock.advance(10)

        await run.wait_connection_errors(1)

        service = run.service
        unconfirmed = f"{service} did not confirm the connection within 10.0s"
        assert run.connection_errors == [
            f"{service} connection failed 3 times immediately after connecting"
        ]
        assert logs.matching(unconfirmed) == [
            f"{service} error receiving messages: {unconfirmed}",
            f"{service} error receiving messages: {unconfirmed}",
        ]
        assert len(server.handshakes) == 3


@pytest.mark.asyncio
async def test_an_error_handling_a_message_before_the_confirmation_reconnects(logs, clock, server):
    """An error raised handling a message while waiting ends the connection."""

    async def greet(connection: PeerConnection):
        first = len(server.connections) == 1
        await connection.send(f"{FAIL_PREFIX}rejected" if first else "connected")

    server.on_connect = greet
    make = lambda uri: EchoSTTService(uri, confirmation="connected")
    async with running(server, make, clock) as run:
        await wait_until(lambda: run.connected == 1, "the confirmation")
        await run.wait_transcripts(1)

        assert logs.matching("rejected") == [f"{run.service} error receiving messages: rejected"]
        assert run.transcripts() == [("interim", "connected")]
        assert run.connection_errors == []
        assert len(server.handshakes) == 2


# ---------------------------------------------------------------------------
# Disconnecting and reconnecting
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_disconnect_closes_cleanly_without_reconnecting(logs, clock, server):
    """Ending the pipeline closes the connection, and the loop ends without reconnecting."""
    async with running(server, EchoSTTService, clock) as run:
        connection = await server.connection(0)
        await run.end()

        assert await connection.wait_ended() == 1000
        assert logs.matching("receive loop ended during disconnect") == [
            f"{run.service} receive loop ended during disconnect"
        ]
        assert logs.matching("did not acknowledge the websocket close") == []
        assert logs.matching(ABORTING) == []
        assert len(server.handshakes) == 1
        assert run.errors == []


@pytest.mark.asyncio
async def test_connecting_again_starts_the_reconnect_state_over(clock, server):
    """Connecting again after a disconnect reconnects drops, with a new quick-failure count."""
    async with running(server, EchoSTTService, clock) as run:
        for index in range(2):
            connection = await server.connection(index)
            await connection.send(f"message {index}")
            await run.wait_transcripts(index + 1)
            connection.drop()

        replaced = await server.connection(2)
        await replaced.send("message 2")
        await run.wait_transcripts(3)
        await run.send(STTUpdateSettingsFrame(delta=STTSettings(model="other")))
        assert await replaced.wait_ended() == 1000

        for index in range(3, 6):
            connection = await server.connection(index)
            await connection.send(f"message {index}")
            await run.wait_transcripts(index + 1)
            connection.drop()

        await run.wait_connection_errors(1)

        assert run.connection_errors == [
            f"{run.service} connection failed 3 times immediately after connecting"
        ]
        assert len(server.handshakes) == 6


# ---------------------------------------------------------------------------
# Connect arguments
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_kwargs, close_timeout",
    [
        ({}, WS_CLOSE_TIMEOUT),
        ({"ws_close_timeout": 7.5}, 7.5),
        ({"ws_close_timeout": 7.5, "connect_kwargs": {"close_timeout": 0}}, 0),
    ],
    ids=["default", "constructor", "per connect"],
)
async def test_connections_get_the_close_timeout(server, service_kwargs, close_timeout):
    """The close timeout comes from the constructor unless a connect passes its own."""
    with ConnectRecorder().patching() as connects:
        async with running(server, lambda uri: EchoSTTService(uri, **service_kwargs)):
            await server.connection(0)

    assert [kwargs["close_timeout"] for _, kwargs in connects.calls] == [close_timeout]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "connect_kwargs, open_timeouts",
    [
        ({}, [None, WS_RECONNECT_OPEN_TIMEOUT]),
        ({"open_timeout": 7.5}, [7.5, 7.5]),
    ],
    ids=["default", "connect override"],
)
async def test_only_a_reconnect_shortens_the_open_timeout(server, connect_kwargs, open_timeouts):
    """A first connection keeps the websockets default unless its connect passes its own."""
    make = lambda uri: EchoSTTService(uri, connect_kwargs=connect_kwargs)
    with ConnectRecorder().patching() as connects:
        async with running(server, make):
            (await server.connection(0)).drop()
            await server.connection(1)

    assert [kwargs.get("open_timeout") for _, kwargs in connects.calls] == open_timeouts


@pytest.mark.asyncio
async def test_connections_carry_the_uri_and_the_connect_arguments(server):
    """The URI and the connect's arguments reach the server."""
    headers = {"Authorization": "Bearer token"}
    make = lambda uri: EchoSTTService(uri, connect_kwargs={"additional_headers": headers})
    async with running(server, make):
        await server.connection(0)

    (handshake,) = server.handshakes
    assert handshake.path == "/listen"
    assert handshake.headers["Authorization"] == "Bearer token"


# ---------------------------------------------------------------------------
# Close timeout: a peer that never acknowledges the close
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_close_the_peer_never_acknowledges_is_bounded_and_logged(logs):
    """The close gives up after ``ws_close_timeout``, logs it, and the loop doesn't reconnect."""
    server = WebsocketServer()
    make = lambda uri: EchoSTTService(uri, ws_close_timeout=0.3)
    async with running(server, make) as run:
        connection = await server.connection(0)
        connection.stop_reading()

        started = time.monotonic()
        await run.end()
        elapsed = time.monotonic() - started

        # Bounded by ws_close_timeout rather than the websockets default of 10s.
        assert 0.3 <= elapsed < 3.0
        assert logs.matching("did not acknowledge the websocket close") == [
            "Peer did not acknowledge the websocket close within 0.3s; connection dropped"
        ]
        assert logs.matching("error during disconnect") == [
            f"{run.service} error during disconnect: sent 1000 (OK); no close frame received"
        ]
        assert len(server.handshakes) == 1


# ---------------------------------------------------------------------------
# Send timeout: a peer that has stopped reading
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_kwargs, send_timeout",
    [({}, WS_SEND_TIMEOUT), ({"ws_send_timeout": 3.5}, 3.5)],
    ids=["default", "constructor"],
)
async def test_a_stalled_send_drops_the_connection(
    logs, clock, server, service_kwargs, send_timeout
):
    """A send that outlasts the send timeout drops the connection, which is reconnected.

    Pausing writes is what the transport does once a peer stops reading and the
    write buffer fills, which leaves the send waiting on the peer.
    """
    make = lambda uri: EchoSTTService(uri, **service_kwargs)
    with ConnectRecorder().patching() as connects:
        async with running(server, make, clock) as run:
            first = await server.connection(0)
            connects.connections[0].pause_writing()
            await run.worker.queue_frame(audio())

            timer = await clock.wait_for("timeout")
            assert timer.delay == send_timeout
            clock.advance(send_timeout)

            await run.wait_errors(1)
            assert await first.wait_ended() == 1006
            await server.connection(1)

            (error,) = run.errors
            assert isinstance(error.frame.exception, ConnectionClosedError)
            assert error.message == f"Error sending audio: {DROPPED}"
            assert error.usable
            assert logs.matching("did not complete") == [
                f"Websocket send to {server.host} did not complete within {send_timeout}s; "
                f"the peer has stopped reading, dropping the connection"
            ]


@pytest.mark.asyncio
async def test_without_a_send_timeout_a_stalled_send_waits(clock, server):
    """With no send timeout a stalled send waits for the peer, however long.

    The audio frame goes on downstream only once its send returns.
    """
    make = lambda uri: EchoSTTService(uri, ws_send_timeout=None)
    with ConnectRecorder().patching() as connects:
        async with running(server, make, clock) as run:
            connection = await server.connection(0)
            connects.connections[0].pause_writing()
            await run.worker.queue_frame(audio())
            await connection.wait_received(1)
            clock.advance(3600)

            assert not run.downstream.of_type(InputAudioRawFrame)

            connects.connections[0].resume_writing()
            await wait_until(
                lambda: run.downstream.of_type(InputAudioRawFrame), "the send to return"
            )

            assert connection.received == [audio().audio]
            assert connection.open
            assert clock.timeouts == []
            assert run.errors == []


@pytest.mark.asyncio
async def test_a_timeout_raised_by_the_send_itself_is_not_the_send_timeout(logs, clock, server):
    """A ``TimeoutError`` from the send itself reaches the caller and keeps the connection."""
    async with running(server, EchoSTTService, clock) as run:
        connection = await server.connection(0)
        with patch.object(ClientConnection, "send", side_effect=TimeoutError("inner")):
            await run.send(audio())

        (error,) = run.errors
        assert isinstance(error.frame.exception, TimeoutError)
        assert error.message == "Error sending audio: inner"
        assert logs.matching("did not complete") == []
        assert connection.open
        assert len(server.handshakes) == 1


# ---------------------------------------------------------------------------
# Liveness timeout: a peer that vanished without closing
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def pongs() -> Iterator[list[asyncio.Future]]:
    """Collect what each ping a client sends waits on, which is done once it is answered."""
    waiting = []
    ping = ClientConnection.ping

    async def recording_ping(self, *args, **kwargs):
        pong = await ping(self, *args, **kwargs)
        waiting.append(pong)
        return pong

    with patch.object(ClientConnection, "ping", recording_ping):
        yield waiting


async def _stay_quiet(connection: PeerConnection, seconds: float):
    await asyncio.sleep(seconds)


async def _answer_no_pings(connection: PeerConnection, seconds: float):
    await connection.send("hello")
    connection.stop_reading()
    await asyncio.sleep(seconds)


async def _send_without_answering_more_pings(connection: PeerConnection, seconds: float):
    # Seldom enough to be pinged in between.
    await asyncio.sleep(0.5)
    connection.stop_reading()
    for _ in range(round(seconds / 0.3)):
        await connection.send("hello")
        await asyncio.sleep(0.3)


@pytest.mark.asyncio
async def test_a_peer_that_vanished_is_noticed_and_reconnected(logs):
    """A peer that answers nothing is dropped after the liveness timeout, with no send stuck.

    A peer that stops reading is what the client sees of a vanished one: its
    data is taken and nothing ever comes back.
    """
    server = WebsocketServer()
    make = lambda uri: EchoSTTService(uri, ws_liveness_timeout=0.6, ws_close_timeout=0.1)
    with pongs() as answers:
        async with running(server, make) as run:
            first = await server.connection(0)
            await wait_until(lambda: answers and answers[0].done(), "an answered ping")
            first.stop_reading()

            started = time.monotonic()
            await (await server.connection(1)).send("hello")
            elapsed = time.monotonic() - started
            await run.wait_transcripts(1)

        assert 0.3 <= elapsed < 1.5
        assert run.transcripts() == [("final", "hello")]
        assert run.errors == []
        assert logs.matching("did not answer a ping") == [
            f"Websocket peer {server.host} sent nothing for 0.6s and did not answer a ping, "
            f"dropping the connection"
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "behave",
    [_stay_quiet, _send_without_answering_more_pings, _answer_no_pings],
    ids=["quiet but answers pings", "sends but stopped answering", "never answered a ping"],
)
async def test_a_peer_that_did_not_go_silent_keeps_its_connection(logs, behave):
    """An answered ping is enough, and so is any message.

    One that never answered a ping may be slow to start, or not answer them at
    all, and a new connection would go the same way.
    """
    server = WebsocketServer()
    make = lambda uri: EchoSTTService(uri, ws_liveness_timeout=0.6, ws_close_timeout=0.1)
    async with running(server, make):
        connection = await server.connection(0)
        await behave(connection, 1.8)

        assert connection.open
        assert len(server.handshakes) == 1
        assert logs.matching("did not answer a ping") == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "make_service, pings",
    [
        (EchoSTTService, True),
        (lambda uri: DeepgramFluxSTTService(api_key="key", url=uri), True),
        (EchoTTSService, False),
    ],
    ids=["stt", "flux stt", "tts"],
)
async def test_only_stt_services_check_on_a_quiet_peer_by_default(make_service, pings):
    """An STT service with a dead connection looks like one with nothing to transcribe."""
    server = WebsocketServer()
    with patch.object(
        ClientConnection, "ping", autospec=True, side_effect=ClientConnection.ping
    ) as ping:
        async with running(server, make_service):
            await server.connection(0)
            await asyncio.sleep(WS_LIVENESS_TIMEOUT / 3 + 0.5)

    assert ping.called == pings


@pytest.mark.asyncio
async def test_a_connection_that_ends_while_a_ping_is_out_is_not_called_silent(logs):
    """The peer closed the connection rather than going silent."""
    server = WebsocketServer()
    make = lambda uri: EchoSTTService(uri, ws_liveness_timeout=0.6, ws_close_timeout=0.1)
    with pongs() as answers:
        async with running(server, make):
            first = await server.connection(0)
            await wait_until(lambda: answers and answers[0].done(), "an answered ping")
            first.stop_reading()
            await wait_until(lambda: len(answers) == 2, "the second ping")
            first.drop()
            await server.connection(1)
            await asyncio.sleep(0.6)

    assert len(server.handshakes) == 2
    assert logs.matching("did not answer a ping") == []


@pytest.mark.asyncio
async def test_a_network_outage_keeps_the_connection(logs):
    """The old connection is kept, even if new ones work again before it recovers."""
    server = WebsocketServer()
    make = lambda uri: EchoSTTService(uri, ws_liveness_timeout=0.6)
    with pongs() as answers:
        async with running(server, make) as run:
            connection = await server.connection(0)
            await wait_until(lambda: answers and answers[0].done(), "an answered ping")
            server.stop_listening()
            connection.stop_reading()
            await asyncio.sleep(1.2)
            async with await asyncio.start_server(
                lambda reader, writer: writer.close(), "127.0.0.1", server.port
            ):
                await asyncio.sleep(1.2)
            connection.resume_reading()
            await connection.send("hello")
            await run.wait_transcripts(1)

            assert connection.open
            assert run.errors == []
            assert logs.matching("did not answer a ping") == []


@pytest.mark.asyncio
async def test_whether_the_network_is_up_is_judged_by_the_address_in_the_uri(logs):
    """The open connection may be to a proxy, which still answers when the network past it is down."""
    server = WebsocketServer()

    def make(uri):
        elsewhere = {"host": "127.0.0.1", "port": server.port}
        return EchoSTTService(
            "ws://provider.invalid",
            ws_liveness_timeout=0.6,
            ws_close_timeout=0.1,
            connect_kwargs=elsewhere,
        )

    with pongs() as answers:
        async with running(server, make):
            connection = await server.connection(0)
            await wait_until(lambda: answers and answers[0].done(), "an answered ping")
            connection.stop_reading()
            await asyncio.sleep(1.8)

            assert connection.open
            assert logs.matching("did not answer a ping") == []


class HeldClient(BareClient):
    """Handles no messages until ``release`` is set."""

    def __init__(self, uri: str, **kwargs):
        super().__init__(uri, **kwargs)
        self.release = asyncio.Event()

    async def _receive_messages(self):
        await self.release.wait()
        await super()._receive_messages()


@pytest.mark.asyncio
async def test_time_with_reading_paused_does_not_count(logs):
    """A peer can't be heard while the messages it sent wait to be handled.

    ``websockets`` pauses reading once more messages wait than its queue holds,
    and pongs then go unread too.
    """
    server = WebsocketServer()
    messages = [str(i) for i in range(40)]
    async with server.serving():
        client = HeldClient(server.uri, ws_liveness_timeout=0.6)
        with pongs() as answers:
            await client.open()
            await wait_until(lambda: answers and answers[0].done(), "an answered ping")
        connection = await server.connection(0)
        for message in messages:
            await connection.send(message)
        await asyncio.sleep(1.8)
        client.release.set()
        await wait_until(lambda: client.messages == messages, "the messages")

        assert connection.open
        assert logs.matching("did not answer a ping") == []
        await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_kwargs",
    [
        {"ws_liveness_timeout": None},
        {"ws_liveness_timeout": 0.3, "connect_kwargs": {"ping_interval": None}},
        {"ws_liveness_timeout": 0.3, "connect_kwargs": {"ping_timeout": 60}},
    ],
    ids=["no timeout", "pings turned off", "own ping timeout"],
)
async def test_liveness_is_not_watched_when_turned_off(service_kwargs):
    """Without a timeout, or for a connect with its own keepalive, silence is left alone."""
    server = WebsocketServer()
    make = lambda uri: EchoSTTService(uri, ws_close_timeout=0.1, **service_kwargs)
    async with running(server, make):
        connection = await server.connection(0)
        await asyncio.sleep(0.5)
        connection.stop_reading()
        await asyncio.sleep(1.0)

        assert connection.open
        assert len(server.handshakes) == 1


@pytest.mark.asyncio
async def test_a_blocked_event_loop_does_not_drop_the_connection(logs):
    """Hearing nothing while the client couldn't listen doesn't count against the peer."""
    # The peer needs an event loop of its own, to answer while the client's is blocked.
    with serving_in_a_thread() as uri, pongs() as answers:
        client = BareClient(uri, ws_liveness_timeout=0.6)
        await client.open()
        await wait_until(lambda: answers and answers[0].done(), "an answered ping")
        time.sleep(1.0)  # noqa: ASYNC251
        await asyncio.sleep(0.3)

        assert logs.matching("did not answer a ping") == []
        await client.close()


# ---------------------------------------------------------------------------
# Dropped connections: replacing or clearing an open connection aborts it
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_cancelled_disconnect_still_ends_the_connection(logs, server):
    """A disconnect cancelled before its close ends the connection as it clears it.

    The service says goodbye and waits for the server to close, which this one
    never does, and cancelling the pipeline cancels the settings change that is
    disconnecting.
    """
    async with running(server, lambda uri: EchoSTTService(uri, goodbye=True)) as run:
        connection = await server.connection(0)
        await run.worker.queue_frame(STTUpdateSettingsFrame(delta=STTSettings(model="other")))
        await connection.wait_received(1)

        await run.worker.cancel()

        assert await connection.wait_ended() == 1006
        assert connection.received == ["bye"]
        assert logs.matching(ABORTING) == [f"{run.service}: {ABORTING}"]
        assert len(server.handshakes) == 1


@pytest.mark.asyncio
async def test_replacing_a_connection_aborts_only_the_old_one(logs, clock, server):
    """A service that opens its new connection first drops the old one by replacing it."""
    make = lambda uri: EchoSTTService(uri, switch_on_settings=True)
    async with running(server, make, clock) as run:
        old = await server.connection(0)
        await run.send(STTUpdateSettingsFrame(delta=STTSettings(model="other")))

        assert await old.wait_ended() == 1006
        new = await server.connection(1)
        await new.send("hello")
        await run.wait_transcripts(1)

        assert new.open
        assert run.transcripts() == [("final", "hello")]
        assert logs.matching(ABORTING) == [f"{run.service}: {ABORTING}"]
        assert len(server.handshakes) == 2


class OwnedConnection:
    """A connection that isn't a ``websockets`` one, which its owner closes.

    It receives nothing until it is closed.
    """

    def __init__(self):
        self.state = State.OPEN
        self.transport = Mock()
        self.closed = asyncio.Event()

    async def send(self, message):
        pass

    async def recv(self):
        await self.closed.wait()
        raise ConnectionClosedOK(None, None)

    async def ping(self):
        pass

    async def close(self):
        self.state = State.CLOSED
        self.closed.set()

    async def wait_closed(self):
        await self.closed.wait()

    def __aiter__(self):
        return self

    async def __anext__(self):
        await self.closed.wait()
        raise StopAsyncIteration


@pytest.mark.asyncio
async def test_replacing_a_connection_that_isnt_a_websockets_one_leaves_it_alone(logs, server):
    """Only ``websockets`` connections are aborted; any other is left for its owner."""

    async def owned_connect(uri, **kwargs):
        return OwnedConnection()

    make = lambda uri: EchoSTTService(uri, switch_on_settings=True)
    with ConnectRecorder(owned_connect).patching() as connects:
        async with running(server, make) as run:
            await run.send(STTUpdateSettingsFrame(delta=STTSettings(model="other")))

            old, new = connects.connections
            old.transport.abort.assert_not_called()
            assert not old.closed.is_set()
            assert new.state is State.OPEN
            assert logs.matching(ABORTING) == []


class EarlyConnectionSTTService(EchoSTTService):
    """Sets its connection before initializing its bases."""

    def __init__(self, uri: str, **kwargs):
        self._websocket = None
        super().__init__(uri, **kwargs)


@pytest.mark.asyncio
async def test_a_service_can_set_its_connection_before_initializing_its_bases(clock, server):
    """The connection reads as unset before the websocket service is initialized."""
    async with running(server, EarlyConnectionSTTService, clock) as run:
        await (await server.connection(0)).send("hello")
        await run.wait_transcripts(1)

        assert run.transcripts() == [("final", "hello")]
