#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the SIP connection layer."""

import asyncio
import logging

import pytest
import pytest_asyncio

# The ``sip`` extra is optional; skip the whole module when baresip-python
# isn't installed, matching CI environments that don't pull it.
pytest.importorskip("baresip")

from baresip import (  # noqa: E402
    BaresipError,
    BridgeError,
    CallBusy,
    CallFailed,
    CloseCause,
    Config,
    Event,
)

from pipecat.transports.sip.media_encryption import SIPMediaEncryption  # noqa: E402
from tests.sip_transport_helpers import FakeBaresip, FakeCall, wait_until  # noqa: E402

TRANSPORT_JITTER_BUFFER = "audio_jitter_buffer_type fixed\naudio_jitter_buffer_ms 40-60\n"


@pytest_asyncio.fixture
async def baresip(monkeypatch):
    fake = FakeBaresip(monkeypatch)
    yield fake
    await fake.close()


def capture(connection, event_name):
    """Collect an event's payloads and an asyncio.Event set on arrival."""
    payloads = []
    arrived = asyncio.Event()

    @connection.event_handler(event_name)
    async def handler(connection, *args):
        payloads.append(args[0] if args else None)
        arrived.set()

    return payloads, arrived


async def settle(connection, call: FakeCall):
    """Wait until the connection has handled every event ``call`` fired so far."""
    marker = object()
    handled = asyncio.Event()

    @connection.event_handler("info")
    async def on_info(connection, data):
        if data["body"] is marker:
            handled.set()

    call.send_info("application/x-settle", marker)
    await asyncio.wait_for(handled.wait(), 5)


async def dial(baresip, connection, uri="sip:9196@example.com") -> FakeCall:
    """Dial ``uri`` and return the call the stack placed."""
    await connection.dial(uri)
    return baresip.calls[-1]


async def answered_outbound_call(baresip, connection) -> FakeCall:
    """Dial and report the far end's answer; returns the fake call."""
    call = await dial(baresip, connection)
    call.fire(Event.CALL_ANSWERED)
    return call


async def config_text(baresip, **kwargs) -> str:
    """The stack config text a connection made with ``kwargs`` starts the stack with."""
    await baresip.connection(**kwargs).connect()
    return baresip.runtime.config.extra_config_text


@pytest.mark.asyncio
async def test_connect_registers_and_emits_registered(baresip):
    connection = baresip.connection()
    payloads, arrived = capture(connection, "registered")

    await connection.connect()

    assert baresip.runtime.config is not None
    assert baresip.registrations == ["sip:1001@example.com"]
    await asyncio.wait_for(arrived.wait(), 5)
    assert payloads == ["sip:1001@example.com"]
    assert connection.is_connected


@pytest.mark.asyncio
async def test_rtp_timeout_defaults_to_thirty_seconds(baresip):
    await baresip.connection().connect()

    assert baresip.runtime.config.rtp_timeout == 30


@pytest.mark.asyncio
async def test_runtime_starts_with_config_object(baresip):
    # The object form is load-bearing: expose_headers and instance_id are
    # applied by Runtime.start() only when it receives a Config; rendered
    # text silently drops them.
    connection = baresip.connection(
        net_interface="127.0.0.1",
        expose_headers=("X-Case",),
        rtp_timeout=30,
        instance_id="0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0",
    )

    await connection.connect()

    config = baresip.runtime.config
    assert isinstance(config, Config)
    assert config.net_interface == "127.0.0.1"
    assert config.expose_headers == ("X-Case",)
    assert config.rtp_timeout == 30
    assert config.instance_id == "0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0"


@pytest.mark.asyncio
async def test_debug_logging_settings_reach_config(baresip):
    await baresip.connection(native_log_level="debug", sip_trace=True).connect()

    config = baresip.runtime.config
    assert config.native_log_level == "debug"
    assert config.sip_trace is True
    # The stdlib gate must open far enough for the DEBUG-level SIP trace.
    assert logging.getLogger("baresip").level == logging.DEBUG


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kwargs, text",
    [
        (
            {"jitter_buffer_mode": "adaptive", "jitter_buffer_ms": (20, 100)},
            "audio_jitter_buffer_type adaptive\naudio_jitter_buffer_ms 20-100\n",
        ),
        ({"jitter_buffer_mode": "off"}, "audio_jitter_buffer_type off\n"),
        # Unset means the transport's own default, rendered explicitly, not
        # the stack's compiled setting, which is 60 ms deeper.
        ({}, TRANSPORT_JITTER_BUFFER),
        # A range alone means a fixed buffer, and reaches the stack's default.
        ({"jitter_buffer_ms": (40, 60)}, TRANSPORT_JITTER_BUFFER),
        (
            {"jitter_buffer_ms": (100, 200)},
            "audio_jitter_buffer_type fixed\naudio_jitter_buffer_ms 100-200\n",
        ),
    ],
)
async def test_jitter_buffer_renders_into_config(baresip, kwargs, text):
    assert await config_text(baresip, **kwargs) == text


@pytest.mark.parametrize(
    "kwargs",
    [
        {"jitter_buffer_mode": "fixed"},  # a range is required
        {"jitter_buffer_mode": "off", "jitter_buffer_ms": (20, 40)},
        {"jitter_buffer_mode": "sometimes", "jitter_buffer_ms": (20, 40)},
        {"jitter_buffer_ms": (60, 40)},  # min must not exceed max
        {"jitter_buffer_ms": (0, 40)},
        {"jitter_buffer_ms": (20,)},
    ],
)
@pytest.mark.asyncio
async def test_jitter_buffer_rejects_inconsistent_arguments(baresip, kwargs):
    with pytest.raises(ValueError):
        baresip.connection(**kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "first, second, match",
    [
        # The buffer belongs to the process-wide stack, like net_interface.
        ({"jitter_buffer_ms": (40, 60)}, {"jitter_buffer_ms": (20, 40)}, "jitter buffer"),
        # One stack per process owns the listen socket.
        ({"reg_interval": 0, "sip_port": 5060}, {"reg_interval": 0, "sip_port": 5070}, "sip_port"),
        ({}, {"extra_config": ("sip_verify_server no",)}, "extra_config"),
        ({}, {"net_interface": "127.0.0.1"}, "net_interface"),
    ],
)
async def test_conflicting_runtime_settings_raise(baresip, first, second, match):
    await baresip.connection(**first).connect()

    with pytest.raises(ValueError, match=match):
        await baresip.connection(user="1002", **second).connect()


@pytest.mark.asyncio
@pytest.mark.parametrize("port", [1, 5060, 65535])
async def test_sip_port_renders_into_config(baresip, port):
    text = await config_text(baresip, reg_interval=0, sip_port=port)

    assert text == f"sip_listen 0.0.0.0:{port}\n" + TRANSPORT_JITTER_BUFFER


@pytest.mark.parametrize("port", [0, -1, 65536, "5060", 5060.0, True])
@pytest.mark.asyncio
async def test_sip_port_rejects_invalid_values(baresip, port):
    with pytest.raises(ValueError):
        baresip.connection(sip_port=port)


@pytest.mark.asyncio
async def test_extra_config_lines_follow_the_transports_own(baresip):
    text = await config_text(
        baresip, sip_port=5060, extra_config=("sip_verify_server no", "rtp_ports 20000-20100")
    )

    assert text == (
        "sip_listen 0.0.0.0:5060\n"
        + TRANSPORT_JITTER_BUFFER
        + "sip_verify_server no\nrtp_ports 20000-20100\n"
    )


@pytest.mark.parametrize(
    "extra_config", ["sip_verify_server no", ("",), ("a b\nc d",), ("a\x00b",), (5,)]
)
@pytest.mark.asyncio
async def test_extra_config_rejects_malformed_values(baresip, extra_config):
    with pytest.raises(ValueError, match="extra_config"):
        baresip.connection(extra_config=extra_config)


@pytest.mark.asyncio
async def test_extra_params_render_into_the_account_aor(baresip):
    baresip.connection(extra_params=("medianat=ice", "stunserver=stun:stun.example.com:3478"))

    (account,) = baresip.accounts
    assert account.extra_params == ("medianat=ice", "stunserver=stun:stun.example.com:3478")
    assert "medianat=ice" in account.aor()
    assert "stunserver=stun:stun.example.com:3478" in account.aor()


@pytest.mark.asyncio
async def test_media_encryption_defaults_to_none_and_leaves_the_account_as_before(baresip):
    baresip.connection()

    (account,) = baresip.accounts
    assert account.media_encryption == "none"
    assert account.requires_srtp is False
    assert "mediaenc" not in account.aor()


@pytest.mark.parametrize(
    "domain, transport, registrar",
    [
        ("example.com", "udp", "sip:example.com;transport=udp"),
        ("example.com", "tls", "sip:example.com;transport=tls"),
        ("example.com:5061", "tls", "sip:example.com:5061;transport=tls"),
    ],
)
@pytest.mark.asyncio
async def test_registrar_defaults_to_the_domain_of_a_registering_account(
    baresip, domain, transport, registrar
):
    baresip.connection(domain=domain, transport=transport)

    (account,) = baresip.accounts
    assert account.registrar == registrar
    assert f'outbound="{registrar}"' in account.aor()


@pytest.mark.asyncio
async def test_registrar_is_not_defaulted_for_an_account_that_does_not_register(baresip):
    baresip.connection(reg_interval=0)

    (account,) = baresip.accounts
    assert account.registrar is None
    assert "outbound" not in account.aor()


@pytest.mark.asyncio
async def test_registrar_given_is_used_as_given(baresip):
    baresip.connection(registrar="sbc.example.com;transport=tcp")
    # An address given is used in trunk mode too.
    baresip.connection(registrar="sbc.example.com", reg_interval=0)

    registering, trunk = baresip.accounts
    assert registering.registrar == "sbc.example.com;transport=tcp"
    assert trunk.registrar == "sbc.example.com"


@pytest.mark.parametrize("param", ['outbound="sip:sbc.example.com"', "outbound1=sip:a.example.com"])
@pytest.mark.asyncio
async def test_registrar_is_not_defaulted_over_an_outbound_in_extra_params(baresip, param):
    baresip.connection(extra_params=("medianat=stun", param))

    (account,) = baresip.accounts
    assert account.registrar is None
    assert account.aor().count("outbound") == 1


@pytest.mark.asyncio
async def test_unregistered_sibling_shares_a_registering_account(baresip):
    # The consult leg of a transfer does not register; it has to agree with
    # the registered connection whose user agent it places its call on.
    connection = baresip.connection()
    await connection.connect()

    sibling = baresip.track(connection.consult_connection())
    await sibling.connect()

    assert sibling.is_connected


@pytest.mark.parametrize("value", [SIPMediaEncryption.SRTP, "srtp", "SRTP"])
@pytest.mark.asyncio
async def test_media_encryption_srtp_reaches_the_account(baresip, value):
    connection = baresip.connection(media_encryption=value)
    # The consult leg of a transfer is on the same account, so it encrypts too.
    connection.consult_connection()

    account, consult_account = baresip.accounts
    assert account.media_encryption == "srtp"
    assert account.requires_srtp is True
    assert consult_account.media_encryption == "srtp"


@pytest.mark.parametrize("value", ["dtls", "", None, 0, True])
@pytest.mark.asyncio
async def test_media_encryption_rejects_an_unknown_value(baresip, value):
    with pytest.raises(ValueError, match="media encryption must be one of 'none', 'srtp'"):
        baresip.connection(media_encryption=value)


@pytest.mark.asyncio
async def test_conflicting_media_encryption_on_one_account_raises(baresip):
    await baresip.connection().connect()

    second = baresip.connection(media_encryption=SIPMediaEncryption.SRTP)
    with pytest.raises(ValueError, match="media_encryption"):
        await second.connect()


@pytest.mark.asyncio
async def test_media_encrypted_follows_the_active_call(baresip):
    connection = baresip.connection()
    await connection.connect()
    assert connection.media_encrypted is False  # no call

    call = await answered_outbound_call(baresip, connection)
    assert connection.media_encrypted is False
    call.media_encrypted = True
    assert connection.media_encrypted is True


@pytest.mark.asyncio
async def test_trunk_mode_skips_registration(baresip):
    connection = baresip.connection(reg_interval=0)

    await connection.connect()

    assert baresip.registrations == []
    assert connection.is_connected


@pytest.mark.asyncio
async def test_two_connections_share_one_runtime(baresip):
    first = baresip.connection()
    second = baresip.connection(user="1002")

    await first.connect()
    await second.connect()
    assert len(baresip.runtimes) == 1

    await first.disconnect()
    assert not baresip.runtime.closed
    await second.disconnect()
    assert baresip.runtime.closed


@pytest.mark.asyncio
async def test_shared_owner_pairing_runs_work_once(baresip):
    connection = baresip.connection()

    # Both transport halves call connect()/disconnect(); the body runs once.
    await connection.connect()
    await connection.connect()
    assert len(baresip.registrations) == 1

    await connection.disconnect()
    assert not baresip.runtime.closed
    await connection.disconnect()
    assert baresip.runtime.closed


@pytest.mark.asyncio
async def test_incoming_routed_to_idle_connection(baresip):
    first = baresip.connection()
    second = baresip.connection()
    await first.connect()
    await second.connect()

    first_payloads, first_arrived = capture(first, "incoming")
    second_payloads, second_arrived = capture(second, "incoming")

    call_a = baresip.ring(headers={"X-Case": "42"})
    await asyncio.wait_for(first_arrived.wait(), 5)
    assert first.has_active_call
    assert first_payloads == [
        {
            "sessionId": call_a.session_id,
            "sipCallId": call_a.call_id,
            "direction": "in",
            "sipFrom": "sip:2002@example.com",
            "sipTo": "sip:1001@example.com",
            "displayName": None,
            "sipHeaders": {"X-Case": "42"},
        }
    ]

    call_b = baresip.ring()
    await asyncio.wait_for(second_arrived.wait(), 5)
    assert second.has_active_call
    assert second_payloads[0]["sessionId"] == call_b.session_id

    call_c = baresip.ring()
    await wait_until(lambda: call_c.requests_to("reject"), "the surplus call to be rejected")
    assert len(first_payloads) == len(second_payloads) == 1


@pytest.mark.asyncio
async def test_dial_returns_session_id_and_busy_raises(baresip):
    connection = baresip.connection()
    await connection.connect()

    session_id = await connection.dial("sip:9196@example.com", headers={"X-Case": "1"})

    (call,) = baresip.calls
    assert session_id == call.session_id
    assert connection.session_id == call.session_id
    assert connection.call_direction == "out"
    assert baresip.dials[0].args == ("sip:9196@example.com",)
    assert baresip.dials[0].kwargs == {"headers": {"X-Case": "1"}, "video": False}
    with pytest.raises(RuntimeError):
        await connection.dial("sip:9197@example.com")
    assert len(baresip.dials) == 1


@pytest.mark.asyncio
async def test_dial_needs_a_connection(baresip):
    connection = baresip.connection()

    with pytest.raises(RuntimeError, match="not connected"):
        await connection.dial("sip:9196@example.com")


@pytest.mark.asyncio
async def test_consult_connection_shares_account_and_is_registrationless(baresip):
    connection = baresip.connection(transport="tls", extra_params=("medianat=stun",))

    connection.consult_connection()

    _, consult = baresip.accounts
    assert consult.user == "1001"
    assert consult.domain == "example.com"
    assert consult.transport == "tls"
    assert consult.extra_params == ("medianat=stun",)
    # A consult leg never registers; it reuses the primary's registered UA.
    assert consult.reg_interval == 0


@pytest.mark.asyncio
async def test_consult_leg_is_not_routed_inbound(baresip):
    # A consult leg opts out of inbound routing, so an incoming call is never
    # handed to it while it sits idle between connect and dial. Even when the
    # primary is busy, the call is rejected rather than landing on the consult.
    primary = baresip.connection()
    await primary.connect()
    baresip.ring()  # the primary is now busy
    assert primary.has_active_call

    consult = baresip.track(primary.consult_connection())
    await consult.connect()

    incoming = baresip.ring()
    await wait_until(lambda: incoming.requests_to("reject"), "the call to be rejected")
    assert not consult.has_active_call


@pytest.mark.asyncio
async def test_consult_connection_connects_against_configured_runtime(baresip):
    # A sibling must present the primary's runtime-wide settings, or acquiring
    # the already-running runtime raises on a mismatch.
    connection = baresip.connection(rtp_timeout=10, video_size=(320, 240))
    await connection.connect()

    consult = baresip.track(connection.consult_connection())
    await consult.connect()  # must not raise on a settings mismatch

    assert len(baresip.runtimes) == 1  # the sibling reuses the running runtime
    assert consult.is_connected
    assert len(baresip.registrations) == 1  # only the primary registered


@pytest.mark.asyncio
async def test_wait_established_delegates_to_call(baresip):
    connection = baresip.connection()
    await connection.connect()
    call = await dial(baresip, connection)
    call.establish()

    await connection.wait_established(timeout=5.0)

    # dial() also arms an establishment watcher that awaits wait_established().
    assert (5.0,) in [r.args for r in call.requests_to("wait_established")]


@pytest.mark.asyncio
async def test_dial_failure_emits_call_failed(baresip):
    connection = baresip.connection()
    await connection.connect()
    payloads, arrived = capture(connection, "call_failed")

    call = await dial(baresip, connection)
    call.refuse(CallBusy("busy here"))

    await asyncio.wait_for(arrived.wait(), 5)
    assert payloads == [{"sessionId": call.session_id, "error": "CallBusy", "message": "busy here"}]


@pytest.mark.asyncio
async def test_local_hangup_of_ringing_dial_does_not_emit_call_failed(baresip):
    # hangup() of a not-yet-established dial-out closes the call, which makes
    # the binding's wait_established() raise; that close is a requested stop,
    # not a failure, so the establishment watcher stays quiet.
    connection = baresip.connection()
    await connection.connect()
    payloads, _ = capture(connection, "call_failed")

    call = await dial(baresip, connection)
    await connection.hangup()
    await settle(connection, call)

    assert call.requests_to("hangup")
    assert payloads == []


@pytest.mark.asyncio
async def test_call_events_relay_established_and_closed(baresip):
    connection = baresip.connection()
    await connection.connect()
    established_payloads, established = capture(connection, "call_established")
    closed_payloads, closed = capture(connection, "call_closed")

    call = await dial(baresip, connection)
    # Connect fires on the later of answered + audio RTP, not the SIP handshake.
    call.connect_media()
    await asyncio.wait_for(established.wait(), 5)
    assert established_payloads == [
        {
            "sessionId": call.session_id,
            "sipCallId": call.call_id,
            "direction": "out",
            "origin": "sip:1001@example.com",
            "destination": "sip:9196@example.com",
        }
    ]

    call.close("hangup")
    await asyncio.wait_for(closed.wait(), 5)
    assert closed_payloads[0]["reason"] == "hangup"
    assert closed_payloads[0]["transferred"] is False  # a hangup is not a transfer
    assert closed_payloads[0]["established"] is True
    assert not connection.has_active_call
    assert connection.session_id is None
    assert connection.call_direction is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cause, text, reason, transferred",
    [
        (CloseCause.TIMEOUT, "rtp stream error", "rtp timeout", False),
        # A completed transfer (blind or Replaces) is told apart from a hangup
        # by the call's close cause.
        (CloseCause.TRANSFERRED, "Call transfered", "Call transfered", True),
    ],
)
async def test_call_closed_reason_follows_the_close_cause(
    baresip, cause, text, reason, transferred
):
    connection = baresip.connection()
    await connection.connect()
    closed_payloads, closed = capture(connection, "call_closed")

    call = await dial(baresip, connection)
    call.close(text, cause=cause)

    await asyncio.wait_for(closed.wait(), 5)
    assert closed_payloads[0]["reason"] == reason
    assert closed_payloads[0]["transferred"] is transferred


@pytest.mark.asyncio
async def test_call_closed_keeps_the_final_stats(baresip):
    connection = baresip.connection()
    await connection.connect()
    assert connection.final_stats is None

    call = await dial(baresip, connection)
    call.final_stats = object()
    call.close()

    assert connection.final_stats is call.final_stats


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "events",
    [
        # Answered alone does not connect: media is not up yet.
        [(Event.CALL_ANSWERED, None)],
        # Early media: RTP can arrive before the 200 OK; connect still waits for
        # answered so the bot does not greet over ringback.
        [(Event.CALL_RTPESTAB, "audio")],
        # RTPESTAB fires per stream; a voice bot connects on audio, not video.
        [(Event.CALL_ANSWERED, None), (Event.CALL_RTPESTAB, "video")],
        # The SIP handshake alone is not media.
        [(Event.CALL_ESTABLISHED, None), (Event.CALL_RTPESTAB, "video")],
    ],
)
async def test_connect_requires_answered_and_audio_rtp(baresip, events):
    connection = baresip.connection()
    await connection.connect()
    payloads, established = capture(connection, "call_established")

    call = await dial(baresip, connection)
    for event, text in events:
        call.fire(event, text)
    await settle(connection, call)
    assert payloads == []

    # The rest of the media path connects, exactly once.
    call.connect_media()
    call.fire(Event.CALL_RTPESTAB, "audio")
    await asyncio.wait_for(established.wait(), 5)
    await settle(connection, call)
    assert len(payloads) == 1


@pytest.mark.asyncio
async def test_call_answered_fires_when_the_far_end_answers(baresip):
    # The far end's answer is reported at once, before any audio arrives.
    connection = baresip.connection()
    await connection.connect()
    payloads, answered = capture(connection, "call_answered")
    established_payloads, _ = capture(connection, "call_established")

    call = await dial(baresip, connection)
    call.fire(Event.CALL_ANSWERED)

    await asyncio.wait_for(answered.wait(), 5)
    assert payloads == [
        {
            "sessionId": call.session_id,
            "sipCallId": call.call_id,
            "direction": "out",
            "origin": "sip:1001@example.com",
            "destination": "sip:9196@example.com",
        }
    ]
    await settle(connection, call)
    assert established_payloads == []


@pytest.mark.asyncio
async def test_close_before_connect_reports_not_established(baresip):
    # A call that never reaches media-up reports established=False on close
    # (and never emitted call_established).
    connection = baresip.connection()
    await connection.connect()
    established_payloads, _ = capture(connection, "call_established")
    closed_payloads, closed = capture(connection, "call_closed")

    call = await dial(baresip, connection)
    call.fire(Event.CALL_ANSWERED)  # no audio RTP
    call.close("timeout")
    await asyncio.wait_for(closed.wait(), 5)

    assert closed_payloads[0]["established"] is False
    assert established_payloads == []


@pytest.mark.asyncio
async def test_renegotiated_fires_only_once_established(baresip):
    connection = baresip.connection()
    await connection.connect()
    payloads, arrived = capture(connection, "renegotiated")

    call = await dial(baresip, connection)
    # The initial answer's REMOTE_SDP is negotiation, not an update.
    call.fire(Event.CALL_REMOTE_SDP, "answer")
    call.connect_media()
    call.fire(Event.CALL_REMOTE_SDP, "offer")

    await asyncio.wait_for(arrived.wait(), 5)
    await settle(connection, call)
    assert len(payloads) == 1
    assert payloads[0]["sdp"] == "offer"


@pytest.mark.asyncio
async def test_ringing_and_early_dialog_are_progress(baresip):
    connection = baresip.connection()
    await connection.connect()
    payloads, _ = capture(connection, "call_progress")

    call = await dial(baresip, connection)
    call.fire(Event.CALL_RINGING)
    call.fire(Event.CALL_PROGRESS)
    await settle(connection, call)

    assert [payload["sessionId"] for payload in payloads] == [call.session_id] * 2


@pytest.mark.asyncio
async def test_remote_hold_and_resume_are_emitted(baresip):
    connection = baresip.connection()
    await connection.connect()
    payloads, _ = capture(connection, "remote_hold")

    call = await dial(baresip, connection)
    call.fire(Event.CALL_HOLD)
    call.fire(Event.CALL_RESUME)
    await settle(connection, call)

    assert [payload["on"] for payload in payloads] == [True, False]


@pytest.mark.asyncio
async def test_shared_account_registers_once(baresip):
    release = asyncio.Event()

    async def register():
        await release.wait()

    baresip.on_register = register
    connections = [baresip.connection() for _ in range(3)]
    registered = [capture(connection, "registered") for connection in connections]

    connecting = asyncio.gather(*(connection.connect() for connection in connections))
    await asyncio.sleep(0)
    release.set()
    await asyncio.wait_for(connecting, 5)

    await baresip.connection().connect()

    assert baresip.registrations == ["sip:1001@example.com"]
    for payloads, arrived in registered:
        await asyncio.wait_for(arrived.wait(), 5)
        assert payloads == ["sip:1001@example.com"]


@pytest.mark.asyncio
async def test_failed_shared_registration_is_retried(baresip):
    baresip.fail_next("register", RuntimeError("408"))
    first = baresip.connection()
    second = baresip.connection()

    with pytest.raises(RuntimeError):
        await first.connect()
    await second.connect()

    assert len(baresip.registrations) == 2
    assert second.is_connected


@pytest.mark.asyncio
async def test_failed_registration_is_retried_while_the_account_is_in_use(baresip):
    # A connection that does not register keeps the account's user agent, and
    # with it the failed registration, alive.
    await baresip.connection(reg_interval=0).connect()
    baresip.fail_next("register", RuntimeError("408"))
    first = baresip.connection()
    second = baresip.connection()

    with pytest.raises(RuntimeError):
        await first.connect()
    await second.connect()

    assert len(baresip.registrations) == 2
    assert second.is_connected


@pytest.mark.asyncio
async def test_shared_registration_failure_reaches_every_waiter_and_is_retried(baresip):
    release = asyncio.Event()

    async def register():
        await release.wait()

    baresip.on_register = register
    baresip.fail_next("register", RuntimeError("408"))
    connections = [baresip.connection() for _ in range(3)]

    connecting = asyncio.gather(
        *(connection.connect() for connection in connections), return_exceptions=True
    )
    await asyncio.sleep(0)
    release.set()
    results = await asyncio.wait_for(connecting, 5)

    assert [type(result) for result in results] == [RuntimeError] * 3
    assert not any(connection.is_connected for connection in connections)
    assert len(baresip.registrations) == 1

    late = baresip.connection()
    await late.connect()

    assert len(baresip.registrations) == 2
    assert late.is_connected


@pytest.mark.asyncio
async def test_cancelled_waiter_leaves_the_shared_registration_running(baresip):
    started = asyncio.Event()
    release = asyncio.Event()

    async def register():
        started.set()
        await release.wait()

    baresip.on_register = register
    connections = [baresip.connection() for _ in range(3)]
    tasks = [asyncio.create_task(connection.connect()) for connection in connections]
    await asyncio.wait_for(started.wait(), 5)
    await asyncio.sleep(0)

    # The first connection is the one that started the registration.
    tasks[0].cancel()
    with pytest.raises(asyncio.CancelledError):
        await tasks[0]
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks[1:]), 5)

    assert len(baresip.registrations) == 1
    assert not connections[0].is_connected
    assert all(connection.is_connected for connection in connections[1:])


@pytest.mark.asyncio
async def test_cancelled_sole_connect_cancels_the_registration(baresip):
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def register():
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    baresip.on_register = register
    connection = baresip.connection()
    connecting = asyncio.create_task(connection.connect())
    await asyncio.wait_for(started.wait(), 5)

    connecting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await connecting

    await asyncio.wait_for(cancelled.wait(), 5)
    assert not connection.is_connected
    assert baresip.runtime.closed


@pytest.mark.asyncio
async def test_account_registers_again_after_its_last_connection(baresip):
    first = baresip.connection()
    await first.connect()
    await first.disconnect()

    await baresip.connection().connect()

    assert len(baresip.registrations) == 2


@pytest.mark.asyncio
async def test_disconnect_unregisters_the_account(baresip):
    connection = baresip.connection()
    await connection.connect()

    await connection.disconnect()

    assert baresip.unregistrations == ["sip:1001@example.com"]
    assert baresip.runtime.closed
    assert not connection.is_connected


@pytest.mark.asyncio
async def test_shared_account_unregisters_after_its_last_connection(baresip):
    first = baresip.connection()
    second = baresip.connection()
    await first.connect()
    await second.connect()

    await first.disconnect()
    assert baresip.unregistrations == []

    await second.disconnect()
    assert baresip.unregistrations == ["sip:1001@example.com"]


@pytest.mark.asyncio
async def test_unregister_failure_does_not_block_disconnect(baresip):
    baresip.fail_next("unregister", BaresipError("registrar gone"))
    connection = baresip.connection()
    await connection.connect()

    await connection.disconnect()

    assert baresip.unregistrations == ["sip:1001@example.com"]
    assert baresip.runtime.closed


@pytest.mark.asyncio
async def test_disconnect_hangs_up_active_call(baresip):
    connection = baresip.connection()
    await connection.connect()
    call = await dial(baresip, connection)

    await connection.disconnect()

    assert len(call.requests_to("hangup")) == 1
    assert call.listeners == []
    assert baresip.runtime.closed
    assert not connection.has_active_call
    assert not connection.is_connected


@pytest.mark.asyncio
async def test_hangup_headers_are_handed_to_the_stack_when_set(baresip):
    connection = baresip.connection()
    await connection.connect()
    call = await answered_outbound_call(baresip, connection)

    await connection.set_hangup_headers({"X-RouteType": "queue", "X-RouteValue": 7})

    (request,) = call.requests_to("set_hangup_headers")
    assert request.args == ({"X-RouteType": "queue", "X-RouteValue": "7"},)


@pytest.mark.parametrize("end", ["hangup", "disconnect"])
@pytest.mark.asyncio
async def test_ending_the_call_leaves_the_headers_to_the_stack(baresip, end):
    connection = baresip.connection()
    await connection.connect()
    call = await answered_outbound_call(baresip, connection)

    await connection.set_hangup_headers({"X-RouteType": "queue"})
    await getattr(connection, end)()

    # The stack sends the headers it was handed; the hang-up names none.
    (request,) = call.requests_to("hangup")
    assert (request.args, request.kwargs) == ((), {})


@pytest.mark.asyncio
async def test_hangup_headers_are_replaced_and_cleared(baresip):
    connection = baresip.connection()
    await connection.connect()
    call = await answered_outbound_call(baresip, connection)

    await connection.set_hangup_headers({"X-RouteType": "queue"})
    await connection.set_hangup_headers({"X-RouteType": "agent"})
    await connection.set_hangup_headers(None)

    assert [r.args for r in call.requests_to("set_hangup_headers")] == [
        ({"X-RouteType": "queue"},),
        ({"X-RouteType": "agent"},),
        (None,),
    ]


@pytest.mark.asyncio
async def test_hangup_headers_need_an_answered_call(baresip):
    connection = baresip.connection()
    await connection.connect()
    with pytest.raises(RuntimeError, match="no active call"):
        await connection.set_hangup_headers({"X-RouteType": "queue"})

    call = await dial(baresip, connection)
    with pytest.raises(RuntimeError, match="answered"):
        await connection.set_hangup_headers({"X-RouteType": "queue"})
    assert call.requests_to("set_hangup_headers") == []


@pytest.mark.asyncio
async def test_hangup_headers_can_be_set_once_an_inbound_call_is_answered(baresip):
    connection = baresip.connection()
    await connection.connect()
    call = baresip.ring()

    await connection.answer()
    await connection.set_hangup_headers({"X-RouteType": "queue"})

    assert [r.args for r in call.requests_to("set_hangup_headers")] == [({"X-RouteType": "queue"},)]


@pytest.mark.parametrize(
    "headers",
    [
        {"": "v"},
        {"X Bad": "v"},
        {"X-Bad:": "v"},
        {"X-Bad\n": "v"},
        {"X-Ok": "a\r\nInjected: 1"},
        {"X-Ok": "a\0b"},
        {"X-Ok": None},
        {"Content-Length": "0"},
        {"call-id": "abc"},
        "X-Ok: 1",
    ],
)
@pytest.mark.asyncio
async def test_hangup_headers_are_checked_when_set(baresip, headers):
    connection = baresip.connection()
    await connection.connect()
    call = await answered_outbound_call(baresip, connection)

    with pytest.raises(ValueError):
        await connection.set_hangup_headers(headers)
    assert call.requests_to("set_hangup_headers") == []


@pytest.mark.asyncio
async def test_hangup_headers_too_long_for_the_stack_are_refused_when_set(baresip):
    connection = baresip.connection()
    await connection.connect()
    call = await answered_outbound_call(baresip, connection)

    # "X-Fits: <value>\r\n" is the value plus ten bytes; 2048 is one too many.
    with pytest.raises(ValueError, match="less than 2048 bytes, got 2048"):
        await connection.set_hangup_headers({"X-Fits": "a" * 2038})
    assert call.requests_to("set_hangup_headers") == []

    await connection.set_hangup_headers({"X-Fits": "a" * 2037})
    assert [r.args for r in call.requests_to("set_hangup_headers")] == [({"X-Fits": "a" * 2037},)]


@pytest.mark.asyncio
async def test_sip_info_is_emitted_with_its_content_type_and_body(baresip):
    connection = baresip.connection()
    await connection.connect()
    call = await answered_outbound_call(baresip, connection)
    payloads, arrived = capture(connection, "info")

    call.send_info("application/json", b'{"event":"hold"}')

    await asyncio.wait_for(arrived.wait(), 5)
    assert payloads == [
        {
            "sessionId": call.session_id,
            "contentType": "application/json",
            "body": b'{"event":"hold"}',
        }
    ]


@pytest.mark.asyncio
async def test_dtmf_and_audio_warnings_are_emitted_with_the_session(baresip):
    connection = baresip.connection()
    await connection.connect()
    call = await answered_outbound_call(baresip, connection)
    digits = []
    warnings = []

    @connection.event_handler("dtmf")
    async def on_dtmf(connection, digit_event, session_id):
        digits.append((digit_event.digit, session_id))

    @connection.event_handler("audio_warning")
    async def on_audio_warning(connection, warning, direction, session_id):
        warnings.append((warning.message, direction, session_id))

    call.press("5")
    call.warn("rx", "rx underrun")
    await settle(connection, call)

    assert digits == [("5", call.session_id)]
    assert warnings == [("rx underrun", "out", call.session_id)]


@pytest.mark.asyncio
async def test_call_listeners_are_removed_when_the_call_closes(baresip):
    connection = baresip.connection()
    await connection.connect()
    call = await answered_outbound_call(baresip, connection)

    call.close()

    assert call.listeners == []
    assert call.dtmf_listeners == []
    assert call.info_listeners == []
    assert call.warning_listeners == []


@pytest.mark.asyncio
async def test_call_control_reaches_the_call(baresip):
    connection = baresip.connection()
    await connection.connect()
    call = await answered_outbound_call(baresip, connection)

    await connection.send_dtmf("12#")
    await connection.hold()
    await connection.resume()
    await connection.set_video_direction("sendrecv")

    # The establishment watcher's wait is left out.
    requests = [(r.name, r.args) for r in call.requests if r.name != "wait_established"]
    assert requests == [
        ("send_dtmf", ("12#",)),
        ("hold", ()),
        ("resume", ()),
        ("set_video_direction", ("sendrecv",)),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "headers, sent",
    [
        (None, None),
        ({"User-to-User": "56a3;encoding=hex"}, {"User-to-User": "56a3;encoding=hex"}),
        ({"X-Case": 1234}, {"X-Case": "1234"}),
    ],
)
async def test_transfer_passes_headers_through(baresip, headers, sent):
    connection = baresip.connection()
    await connection.connect()
    call = await answered_outbound_call(baresip, connection)

    await connection.transfer("sip:9197@example.com", headers=headers)

    (request,) = call.requests_to("transfer")
    assert request.args == ("sip:9197@example.com",)
    assert request.kwargs == {"headers": sent}


@pytest.mark.asyncio
async def test_transfer_checks_headers_like_every_other_path(baresip):
    connection = baresip.connection()
    await connection.connect()
    call = await answered_outbound_call(baresip, connection)

    with pytest.raises(ValueError, match="invalid SIP header name"):
        await connection.transfer("sip:9197@example.com", headers={"X Case": "1"})
    assert call.requests_to("transfer") == []


@pytest.mark.asyncio
async def test_attended_transfer_splices_with_the_consult_call(baresip):
    connection = baresip.connection()
    await connection.connect()
    call = await answered_outbound_call(baresip, connection)
    consult = baresip.track(connection.consult_connection())
    await consult.connect()

    with pytest.raises(RuntimeError, match="consult SIPConnection has no active call"):
        await connection.attended_transfer(consult)
    consult_call = await dial(baresip, consult, "sip:9197@example.com")
    await connection.attended_transfer(consult)

    (request,) = call.requests_to("attended_transfer")
    assert request.args == (consult_call,)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "args, kwargs, sent",
    [
        ((), {}, {"status": 486, "reason": None, "headers": None}),
        (
            (503,),
            {"reason": "Try Elsewhere", "headers": {"Retry-After": 30}},
            {"status": 503, "reason": "Try Elsewhere", "headers": {"Retry-After": "30"}},
        ),
    ],
)
async def test_reject_passes_status_reason_and_headers_through(baresip, args, kwargs, sent):
    connection = baresip.connection()
    await connection.connect()
    call = baresip.ring()

    await connection.reject(*args, **kwargs)

    (request,) = call.requests_to("reject")
    assert request.kwargs == sent


@pytest.mark.asyncio
async def test_reject_checks_headers_like_every_other_path(baresip):
    connection = baresip.connection()
    await connection.connect()
    call = baresip.ring()

    with pytest.raises(ValueError, match="written by the SIP stack"):
        await connection.reject(503, headers={"Content-Length": "0"})
    assert call.requests_to("reject") == []


@pytest.mark.asyncio
async def test_answer_passes_video_and_headers_through(baresip):
    connection = baresip.connection()
    await connection.connect()
    call = baresip.ring()

    await connection.answer(video=True, headers={"X-Agent": "pipecat"})

    (request,) = call.requests_to("answer")
    assert request.kwargs == {"video": True, "headers": {"X-Agent": "pipecat"}}
    assert connection.call_direction == "in"


@pytest.mark.asyncio
async def test_media_taps_reach_the_active_call(baresip):
    connection = baresip.connection()
    await connection.connect()
    call = await answered_outbound_call(baresip, connection)
    call.audio.receive(b"\x01\x00" * 4)

    assert connection.read_audio(4) == b"\x01\x00" * 2
    assert connection.write_audio(b"\x02\x00") == 2
    connection.flush_tx()
    assert connection.audio_info().tx_sample_rate == 8000
    assert connection.write_video_frame(b"\x00") is True
    await connection.request_keyframe()

    assert call.audio.written == b"\x02\x00"
    assert call.audio.flushes == 1
    assert call.video.writes == [b"\x00"]
    assert call.video.keyframe_requests == 1


@pytest.mark.asyncio
async def test_media_taps_with_inactive_media_are_quiet(baresip):
    connection = baresip.connection()
    await connection.connect()
    call = await answered_outbound_call(baresip, connection)
    call.audio.active = False
    call.video.active = False

    assert connection.read_audio(320) == b""
    assert connection.write_audio(b"\x00" * 320) == 0
    assert connection.flush_tx() is None
    assert connection.audio_info() is None
    assert connection.read_video_frame() is None
    assert connection.write_video_frame(b"\x00") is False
    await connection.request_keyframe()


@pytest.mark.asyncio
async def test_media_taps_without_call_are_quiet(baresip):
    connection = baresip.connection()

    assert connection.read_audio(320) == b""
    assert connection.write_audio(b"\x00" * 320) == 0
    assert connection.read_video_frame() is None
    assert connection.write_video_frame(b"\x00") is False
    assert connection.audio_info() is None
    assert connection.flush_tx() is None
    await connection.request_keyframe()
    # Direction changes are call-level: without a call they refuse.
    with pytest.raises(RuntimeError):
        await connection.set_video_direction("sendrecv")


@pytest.mark.asyncio
async def test_register_failure_releases_runtime(baresip):
    baresip.fail_next("register", RuntimeError("401"))
    connection = baresip.connection()

    with pytest.raises(RuntimeError):
        await connection.connect()

    assert baresip.runtime.closed
    assert not connection.is_connected

    # A failed connect is terminal: the same error re-raises, unretried.
    with pytest.raises(RuntimeError):
        await connection.connect()
    assert len(baresip.registrations) == 1


@pytest.mark.asyncio
async def test_ua_create_failure_releases_runtime(baresip):
    baresip.fail_next("create", RuntimeError("alloc failed"))
    connection = baresip.connection()

    with pytest.raises(RuntimeError):
        await connection.connect()

    assert baresip.runtime.closed
    assert not connection.is_connected


async def bridged_connections(baresip) -> tuple:
    """A connection's call and a consult connection's call, not bridged yet."""
    caller = baresip.connection()
    await caller.connect()
    caller_call = await answered_outbound_call(baresip, caller)
    target = baresip.track(caller.consult_connection())
    await target.connect()
    target_call = await dial(baresip, target, "sip:3003@example.com")
    return caller, caller_call, target, target_call


@pytest.mark.asyncio
async def test_dial_passes_a_display_name_only_when_given(baresip):
    connection = baresip.connection()
    await connection.connect()

    call = await dial(baresip, connection)
    call.close()
    await connection.dial("sip:9196@example.com", display_name="Front Desk")

    assert [(d.args, d.kwargs) for d in baresip.dials] == [
        (("sip:9196@example.com",), {"headers": None, "video": False}),
        (
            ("sip:9196@example.com",),
            {"headers": None, "video": False, "display_name": "Front Desk"},
        ),
    ]


@pytest.mark.asyncio
async def test_dial_lets_a_refused_display_name_through(baresip):
    connection = baresip.connection()
    await connection.connect()
    baresip.fail_next("dial", ValueError("display_name must not be empty"))

    with pytest.raises(ValueError, match="display_name"):
        await connection.dial("sip:9196@example.com", display_name="")

    # The failed dial leaves the connection free for the next one.
    assert not connection.has_active_call
    call = await dial(baresip, connection)
    assert connection.session_id == call.session_id


@pytest.mark.asyncio
async def test_bridge_connects_the_two_connections_calls(baresip):
    caller, caller_call, target, target_call = await bridged_connections(baresip)
    assert not caller.bridged
    assert not target.bridged

    await caller.bridge(target)

    (request,) = caller_call.requests_to("bridge")
    assert request.args == (target_call,)
    assert caller.bridged
    assert target.bridged

    await caller.unbridge()

    assert len(caller_call.requests_to("unbridge")) == 1
    assert not caller.bridged
    assert not target.bridged


@pytest.mark.asyncio
async def test_bridge_needs_a_call_on_both_connections(baresip):
    caller = baresip.connection()
    await caller.connect()
    caller_call = await answered_outbound_call(baresip, caller)
    idle = baresip.track(caller.consult_connection())
    await idle.connect()

    with pytest.raises(RuntimeError, match="other SIPConnection has no active call"):
        await caller.bridge(idle)
    with pytest.raises(RuntimeError, match="no active call"):
        await idle.bridge(caller)
    # Without a call there is no bridge to end.
    await idle.unbridge()

    assert not idle.bridged
    assert caller_call.requests_to("bridge") == []


@pytest.mark.asyncio
async def test_bridge_lets_the_bindings_refusal_through(baresip):
    caller, caller_call, target, _ = await bridged_connections(baresip)
    caller_call.fail_next("bridge", BridgeError("both calls must be established to be bridged"))

    with pytest.raises(BridgeError, match="must be established"):
        await caller.bridge(target)

    assert not caller.bridged


@pytest.mark.asyncio
async def test_a_bridged_call_takes_no_audio_from_the_application(baresip):
    caller, caller_call, target, target_call = await bridged_connections(baresip)
    await caller.bridge(target)

    assert caller.write_audio(b"\x00" * 320) == 0
    caller.flush_tx()
    assert target.write_audio(b"\x00" * 320) == 0
    target.flush_tx()

    assert caller_call.audio.bridged_writes == 1
    assert target_call.audio.bridged_writes == 1
    assert caller_call.audio.writes == target_call.audio.writes == []
    assert caller_call.audio.flushes == target_call.audio.flushes == 0


@pytest.mark.asyncio
async def test_a_transfer_request_on_a_bridged_call_is_refused(baresip):
    caller, caller_call, target, _ = await bridged_connections(baresip)

    # Not bridged: the request is left to the binding's own policy.
    caller_call.fire(Event.CALL_TRANSFER, "sip:x@example.com")
    await settle(caller, caller_call)
    assert caller_call.requests_to("reject_transfer") == []

    await caller.bridge(target)
    caller_call.fire(Event.CALL_TRANSFER, "sip:x@example.com")
    await wait_until(lambda: caller_call.requests_to("reject_transfer"), "the refusal")

    (refusal,) = caller_call.requests_to("reject_transfer")
    assert refusal.args == (603,)


@pytest.mark.asyncio
async def test_call_failed_carries_the_sip_status_the_far_end_gave(baresip):
    connection = baresip.connection()
    await connection.connect()
    payloads, _ = capture(connection, "call_failed")

    call = await dial(baresip, connection)
    call.refuse(CallBusy("call failed: 486 Busy Here", status=486, reason="Busy Here"))
    await wait_until(lambda: payloads, "the failure")
    assert payloads == [
        {
            "sessionId": call.session_id,
            "error": "CallBusy",
            "message": "call failed: 486 Busy Here",
            "sipStatusCode": 486,
            "sipReasonPhrase": "Busy Here",
        }
    ]

    # A failure with no answer from the far end has no status to carry.
    call.close()
    call = await dial(baresip, connection)
    call.refuse(CallFailed("call failed: Connection refused"))
    await wait_until(lambda: len(payloads) == 2, "the second failure")
    assert payloads[1] == {
        "sessionId": call.session_id,
        "error": "CallFailed",
        "message": "call failed: Connection refused",
    }


@pytest.mark.asyncio
async def test_call_data_describes_the_active_call(baresip):
    connection = baresip.connection()
    await connection.connect()
    assert connection.call_data() == {"sessionId": None, "established": False}

    call = await dial(baresip, connection)

    assert connection.call_data() == {
        "sessionId": call.session_id,
        "sipCallId": call.call_id,
        "direction": "out",
        "origin": "sip:1001@example.com",
        "destination": "sip:9196@example.com",
        "established": False,
    }
