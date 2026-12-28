#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the SIP transport."""

import asyncio
import contextlib
import itertools
import os
import signal
from unittest.mock import patch

import numpy as np
import pytest
import pytest_asyncio

# The ``sip`` extra is optional; skip the whole module when baresip-python
# isn't installed, matching CI environments that don't pull it.
pytest.importorskip("baresip")

from baresip import BridgeError, CallBusy, CallFailed, CloseCause, Event  # noqa: E402

from pipecat.audio.mixers.base_audio_mixer import BaseAudioMixer  # noqa: E402
from pipecat.frames.frames import (  # noqa: E402
    ClientConnectedFrame,
    InputAudioRawFrame,
    InputDTMFFrame,
    InputTransportStartAudioStreamingFrame,
    InterruptionFrame,
    KeypadEntry,
    OutputAudioRawFrame,
    OutputDTMFFrame,
    TTSAudioRawFrame,
)
from pipecat.transports.sip.transport import (  # noqa: E402
    AUDIO_IN_DISCARD_BYTES,
    AUDIO_OUT_DRAIN_SECS,
    SIPCallTransferFrame,
    SIPOutputTransport,
    SIPParams,
    SIPTransport,
    wait_for_call_transfers,
)
from tests.sip_transport_helpers import (  # noqa: E402
    WAIT_TIMEOUT_SECS,
    FakeBaresip,
    FakeCall,
    SIPCall,
    TransportClock,
    wait_until,
)


@pytest_asyncio.fixture
async def baresip(monkeypatch):
    fake = FakeBaresip(monkeypatch)
    yield fake
    await end_transferred_calls()
    await fake.close()


async def end_transferred_calls():
    """End the transferred calls a test left for the process to carry."""
    waiting = asyncio.create_task(wait_for_call_transfers(handle_signals=False))
    # Let the wait start before it is cancelled, which ends the calls.
    await asyncio.sleep(0)
    waiting.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await waiting


def audio_frame(pattern: bytes, repeat: int, sample_rate: int, num_channels: int = 1):
    return OutputAudioRawFrame(
        audio=pattern * repeat, sample_rate=sample_rate, num_channels=num_channels
    )


@pytest.fixture
def recorded_sleeps():
    """Record the delay of every ``asyncio.sleep``, sleeping as asked."""
    sleep = asyncio.sleep
    delays = []

    async def recording_sleep(delay, *args, **kwargs):
        delays.append(delay)
        return await sleep(delay, *args, **kwargs)

    with patch("asyncio.sleep", recording_sleep):
        yield delays


def test_params_default_20ms_chunks():
    assert SIPParams().audio_out_10ms_chunks == 2
    assert SIPParams().auto_answer is True
    assert SIPParams().trunk is None


@pytest.mark.asyncio
async def test_params_reject_unsupported_channel_counts(baresip):
    with pytest.raises(ValueError, match="audio_in_channels"):
        SIPTransport(baresip.connection(), SIPParams(audio_in_channels=3))
    with pytest.raises(ValueError, match="audio_out_channels"):
        SIPTransport(baresip.connection(), SIPParams(audio_out_channels=0))


@pytest.mark.asyncio
async def test_connection_property_returns_the_connection_given(baresip):
    connection = baresip.connection()

    assert SIPTransport(connection).connection is connection


@pytest.mark.asyncio
async def test_start_dialout_returns_session_and_error_pair(baresip):
    sip = SIPCall(baresip)

    async with sip.running():
        session_id, error = await sip.transport.start_dialout({"sipUri": "sip:9196@example.com"})
        assert (session_id, error) == (sip.call.session_id, None)
        (dial,) = baresip.dials
        assert dial.args == ("sip:9196@example.com",)
        assert dial.kwargs == {"headers": None, "video": False}

        sip.call.close()
        _, error = await sip.transport.start_dialout({})
        assert error == "settings must include 'sipUri' or 'phoneNumber'"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "settings, video",
    [
        ({"video": "inactive"}, "inactive"),
        ({"video": 1}, True),
        ({"headers": {"X-Case": "1"}}, False),
    ],
)
async def test_start_dialout_passes_video_and_headers_through(baresip, settings, video):
    sip = SIPCall(baresip)

    async with sip.running():
        await sip.transport.start_dialout({"sipUri": "sip:x@example.com", **settings})

    (dial,) = baresip.dials
    assert dial.kwargs == {"headers": settings.get("headers"), "video": video}
    assert type(dial.kwargs["video"]) is type(video)


@pytest.mark.asyncio
async def test_start_dialout_phone_number_uses_trunk(baresip):
    sip = SIPCall(baresip, trunk="trunk.example.com")

    async with sip.running():
        _, error = await sip.transport.start_dialout({"phoneNumber": "+15551230000"})

    assert error is None
    assert baresip.dials[0].args == ("sip:+15551230000@trunk.example.com",)


@pytest.mark.asyncio
async def test_start_dialout_phone_number_needs_a_trunk(baresip):
    sip = SIPCall(baresip)

    async with sip.running():
        _, error = await sip.transport.start_dialout({"phoneNumber": "+15551230000"})

    assert error == "phoneNumber dial-out requires SIPParams.trunk"
    assert baresip.dials == []


@pytest.mark.asyncio
async def test_start_dialout_busy_and_failure_never_raise(baresip):
    sip = SIPCall(baresip)

    async with sip.running():
        await sip.dial_out()
        _, error = await sip.transport.start_dialout({"sipUri": "sip:9197@example.com"})
        assert error == "transport already has an active call"

        sip.call.close()
        baresip.fail_next("dial", RuntimeError("boom"))
        session_id, error = await sip.transport.start_dialout({"sipUri": "sip:9197@example.com"})
        assert session_id == ""
        assert "boom" in error


@pytest.mark.asyncio
async def test_dialout_event_sequence_and_compound_emission(baresip):
    sip = SIPCall(baresip)
    sip.record(
        "on_dialout_connected",
        "on_dialout_answered",
        "on_dialout_stopped",
        "on_first_participant_joined",
        "on_participant_joined",
        "on_client_connected",
        "on_participant_left",
        "on_client_disconnected",
    )

    async with sip.running():
        await sip.transport.start_dialout({"sipUri": "sip:9196@example.com"})
        call = sip.call
        expected = {
            "sessionId": call.session_id,
            "sipCallId": call.call_id,
            "origin": "sip:1001@example.com",
            "destination": "sip:9196@example.com",
        }
        call.fire(Event.CALL_RINGING)
        call.fire(Event.CALL_PROGRESS)
        await sip.settle()
        assert sip.events == [("on_dialout_connected", (expected,))]

        call.connect_media()
        await wait_until(lambda: sip.recorded("on_client_connected"), "the call to connect")
        participant = {"id": call.session_id, "info": {"userName": "sip:9196@example.com"}}
        assert sip.events[1:] == [
            ("on_dialout_answered", (expected,)),
            ("on_first_participant_joined", (participant,)),
            ("on_participant_joined", (participant,)),
            ("on_client_connected", (participant,)),
        ]
        await wait_until(
            lambda: sip.downstream.of_type(ClientConnectedFrame), "the client connected frame"
        )

        call.close("hangup")
        await wait_until(lambda: sip.recorded("on_client_disconnected"), "the call to close")
        assert sip.events[5:] == [
            ("on_dialout_stopped", (dict(expected, reason="hangup"),)),
            ("on_participant_left", (participant, "leftCall")),
            ("on_client_disconnected", (participant,)),
        ]


@pytest.mark.asyncio
async def test_dialout_stopped_fires_when_never_established(baresip):
    # A dial-out that closes before connect (never established) must still fire
    # on_dialout_stopped, so a bot that tears down on it does not hang; the
    # connected-only pair (participant_left / client_disconnected) stays silent.
    sip = SIPCall(baresip)
    sip.record("on_dialout_stopped", "on_participant_left", "on_client_disconnected")

    async with sip.running():
        await sip.transport.start_dialout({"sipUri": "sip:9196@example.com"})
        sip.call.close("timeout")
        await wait_until(lambda: sip.recorded("on_dialout_stopped"), "the dial-out to stop")
        await sip.settle()

    assert [name for name, _ in sip.events] == ["on_dialout_stopped"]
    ((stopped,),) = sip.recorded("on_dialout_stopped")
    assert stopped["sessionId"] == sip.call.session_id
    assert stopped["reason"] == "timeout"


@pytest.mark.asyncio
async def test_next_call_gets_its_own_first_participant_joined(baresip):
    sip = SIPCall(baresip)
    sip.record("on_first_participant_joined", "on_dialout_stopped")

    async with sip.running():
        await sip.dial_out()
        sip.call.close()
        await wait_until(lambda: sip.recorded("on_dialout_stopped"), "the first call to stop")
        await sip.dial_out()
        await sip.settle()

    assert len(sip.recorded("on_first_participant_joined")) == 2


@pytest.mark.asyncio
async def test_dialin_flow_auto_answers_and_fires_connected(baresip):
    sip = SIPCall(baresip)
    sip.record("on_dialin_connected", "on_dialin_stopped", "on_client_connected")

    async with sip.running():
        call = await sip.dial_in(headers={"X-Case": "42"})
        (answer,) = call.requests_to("answer")
        assert answer.kwargs == {"video": False, "headers": None}
        connected = {
            "sessionId": call.session_id,
            "sipCallId": call.call_id,
            "direction": "in",
            "sipFrom": "sip:2002@example.com",
            "sipTo": "sip:1001@example.com",
            "displayName": None,
            "sipHeaders": {"X-Case": "42"},
        }
        assert sip.recorded("on_dialin_connected") == [(connected,)]
        ((participant,),) = sip.recorded("on_client_connected")
        assert participant == {"id": call.session_id, "info": {"userName": "sip:2002@example.com"}}

        call.close("hangup")
        await wait_until(lambda: sip.recorded("on_dialin_stopped"), "the dial-in to stop")

    ((stopped,),) = sip.recorded("on_dialin_stopped")
    assert stopped == {
        "sessionId": call.session_id,
        "sipCallId": call.call_id,
        "sipFrom": "sip:2002@example.com",
        "sipTo": "sip:1001@example.com",
        "displayName": None,
        "sipHeaders": {"X-Case": "42"},
        "reason": "hangup",
    }


@pytest.mark.asyncio
async def test_auto_answer_disabled_leaves_call_ringing(baresip):
    sip = SIPCall(baresip, auto_answer=False)
    incoming = []

    @sip.connection.event_handler("incoming")
    async def on_incoming(connection, data):
        incoming.append(data)

    async with sip.running():
        call = baresip.ring()
        await wait_until(lambda: incoming, "the incoming call")
        await sip.settle()

        assert call.requests_to("answer") == []


@pytest.mark.asyncio
@pytest.mark.parametrize("params", [{"video_in_enabled": True}, {"video_out_enabled": True}])
async def test_video_params_answer_with_video(baresip, params):
    sip = SIPCall(baresip, **params)

    async with sip.running():
        call = baresip.ring()
        await wait_until(lambda: call.requests_to("answer"), "the call to be answered")

    assert call.requests_to("answer")[0].kwargs["video"] is True


@pytest.mark.asyncio
async def test_answer_failure_fires_dialin_error(baresip):
    sip = SIPCall(baresip)
    sip.record("on_dialin_error")

    async with sip.running():
        call = baresip.make_call()
        call.fail_next("answer", RuntimeError("488 Not Acceptable"))
        baresip.ring(call)
        await wait_until(lambda: sip.recorded("on_dialin_error"), "the dial-in error")

    assert sip.recorded("on_dialin_error") == [
        ({"sessionId": call.session_id, "errorMsg": "488 Not Acceptable"},)
    ]


@pytest.mark.asyncio
async def test_dtmf_event_and_frame_push(baresip):
    sip = SIPCall(baresip)
    sip.record("on_dtmf_event")

    async with sip.running():
        call = await sip.dial_in()
        call.press("5")
        await wait_until(lambda: sip.downstream.of_type(InputDTMFFrame), "the DTMF frame")

    assert sip.recorded("on_dtmf_event") == [({"sessionId": call.session_id, "tone": "5"},)]
    (frame,) = sip.downstream.of_type(InputDTMFFrame)
    assert frame.button == KeypadEntry.FIVE


@pytest.mark.asyncio
async def test_dtmf_a_to_d_filtered_but_reported(baresip):
    sip = SIPCall(baresip)
    sip.record("on_dtmf_event")

    async with sip.running():
        call = await sip.dial_in()
        call.press("A")
        await wait_until(lambda: sip.recorded("on_dtmf_event"), "the DTMF event")
        await sip.settle()

    assert sip.recorded("on_dtmf_event")[0][0]["tone"] == "A"
    assert sip.downstream.of_type(InputDTMFFrame) == []


@pytest.mark.asyncio
async def test_sip_info_reaches_the_on_sip_info_handler(baresip):
    sip = SIPCall(baresip)
    sip.record("on_sip_info")

    async with sip.running():
        call = await sip.dial_in()
        pushed = len(sip.downstream.frames)
        call.send_info("application/json", b'{"event":"hold"}')
        await wait_until(lambda: sip.recorded("on_sip_info"), "the SIP INFO")
        await sip.settle()

        data = {
            "sessionId": call.session_id,
            "contentType": "application/json",
            "body": b'{"event":"hold"}',
        }
        assert sip.recorded("on_sip_info") == [(data,)]
        assert len(sip.downstream.frames) == pushed  # an event only, no frame


@pytest.mark.asyncio
async def test_send_dtmf_session_fallback_and_validation(baresip):
    sip = SIPCall(baresip)

    async with sip.running():
        error = await sip.transport.send_dtmf({"tones": "1"})
        assert error == "Can't send DTMF if 'sessionId' is not set"

        call = await sip.dial_out()
        assert await sip.transport.send_dtmf({}) == "Can't send DTMF if 'tones' is not set"
        assert await sip.transport.send_dtmf({"tones": "1", "sessionId": "999"}) == (
            "no such session"
        )
        assert await sip.transport.send_dtmf({"tones": "12#"}) is None
        assert [r.args for r in call.requests_to("send_dtmf")] == [("12#",)]

        call.fail_next("send_dtmf", RuntimeError("no audio"))
        assert await sip.transport.send_dtmf({"tones": "3"}) == "no audio"

        sip.record("on_dialout_stopped")
        call.close()
        await wait_until(lambda: sip.recorded("on_dialout_stopped"), "the dial-out to stop")
        error = await sip.transport.send_dtmf({"tones": "4"})
        assert error == "Can't send DTMF if 'sessionId' is not set"


@pytest.mark.asyncio
async def test_stop_dialout_hangs_up_the_session(baresip):
    sip = SIPCall(baresip)

    async with sip.running():
        call = await sip.dial_out()
        assert await sip.transport.stop_dialout("999") == "no such dial-out session"
        assert call.requests_to("hangup") == []

        assert await sip.transport.stop_dialout(call.session_id) is None
        assert len(call.requests_to("hangup")) == 1

        call.fail_next("hangup", RuntimeError("gone"))
        assert await sip.transport.stop_dialout(call.session_id) == "gone"


@pytest.mark.asyncio
async def test_send_dtmf_falls_back_to_the_dial_in_session(baresip):
    sip = SIPCall(baresip)
    sip.record("on_dialin_stopped")

    async with sip.running():
        call = await sip.dial_in()
        assert await sip.transport.send_dtmf({"tones": "4"}) is None
        assert [r.args for r in call.requests_to("send_dtmf")] == [("4",)]

        call.close()
        await wait_until(lambda: sip.recorded("on_dialin_stopped"), "the dial-in to stop")
        error = await sip.transport.send_dtmf({"tones": "4"})
        assert error == "Can't send DTMF if 'sessionId' is not set"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "dtmf_mode, accepted, refused",
    [
        # The default mode is rtpevent: telephone-event passes, sip-info is
        # refused with the remedy named.
        ("rtpevent", ["telephone-event"], ["sip-info"]),
        ("info", ["sip-info"], ["telephone-event"]),
        ("auto", ["telephone-event", "sip-info"], []),
    ],
)
async def test_send_dtmf_method_validated_against_connection_mode(
    baresip, dtmf_mode, accepted, refused
):
    sip = SIPCall(baresip, connection=baresip.connection(dtmf_mode=dtmf_mode))

    async with sip.running():
        call = await sip.dial_out()
        for method in accepted:
            assert await sip.transport.send_dtmf({"tones": "1", "method": method}) is None
        for method in refused:
            assert "dtmf_mode" in await sip.transport.send_dtmf({"tones": "1", "method": method})
        error = await sip.transport.send_dtmf({"tones": "1", "method": "inband"})
        assert "unknown DTMF method" in error

    assert len(call.requests_to("send_dtmf")) == len(accepted)


@pytest.mark.asyncio
async def test_set_hangup_headers_reaches_the_connection_and_reports_errors(baresip):
    sip = SIPCall(baresip)

    async with sip.running():
        # No call yet: the connection refuses, and the transport reports it.
        error = await sip.transport.set_hangup_headers({"X-RouteType": "queue"})
        assert "no active call" in error

        call = await sip.dial_out()
        assert await sip.transport.set_hangup_headers({"X-RouteType": "queue"}) is None
        assert "invalid SIP header name" in await sip.transport.set_hangup_headers({"X Bad": "v"})
        assert await sip.transport.set_hangup_headers(None) is None

    assert [r.args for r in call.requests_to("set_hangup_headers")] == [
        ({"X-RouteType": "queue"},),
        (None,),
    ]


@pytest.mark.asyncio
async def test_sip_refer_sends_refer(baresip):
    sip = SIPCall(baresip)

    async with sip.running():
        call = await sip.dial_in()
        error = await sip.transport.sip_refer({})
        assert error == "Can't transfer SIP call if 'toEndPoint' is not set"
        error = await sip.transport.sip_refer({"sessionId": "999", "toEndPoint": "sip:x@x.com"})
        assert error == "no such session"
        assert await sip.transport.sip_refer({"toEndPoint": "sip:9197@example.com"}) is None

        call.fail_next("transfer", RuntimeError("declined"))
        assert "declined" in await sip.transport.sip_refer({"toEndPoint": "sip:9198@x.com"})

    transfers = call.requests_to("transfer")
    assert [(r.args, r.kwargs) for r in transfers] == [
        (("sip:9197@example.com",), {"headers": None}),
        (("sip:9198@x.com",), {"headers": None}),
    ]


@pytest.mark.asyncio
async def test_sip_refer_needs_a_session(baresip):
    sip = SIPCall(baresip)

    async with sip.running():
        error = await sip.transport.sip_refer({"toEndPoint": "sip:9197@example.com"})

    assert error == "Can't transfer SIP call if 'sessionId' is not set"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sip_headers, sent",
    [
        (
            {"User-to-User": "56a390f3;encoding=hex", "X-Case": "1234"},
            {"User-to-User": "56a390f3;encoding=hex", "X-Case": "1234"},
        ),
        ({"X-Case": 1234}, {"X-Case": "1234"}),
    ],
)
async def test_sip_refer_passes_sip_headers_to_the_transfer(baresip, sip_headers, sent):
    sip = SIPCall(baresip)

    async with sip.running():
        call = await sip.dial_in()
        settings = {"toEndPoint": "sip:9197@x.com", "sipHeaders": sip_headers}
        assert await sip.transport.sip_refer(settings) is None

    (transfer,) = call.requests_to("transfer")
    assert transfer.args == ("sip:9197@x.com",)
    assert transfer.kwargs == {"headers": sent}


@pytest.mark.parametrize(
    "sip_headers",
    ["X-Case: 1", ["X-Case"], {"X-Case": None}, {"X Case": "1"}, {"Content-Length": "0"}],
)
@pytest.mark.asyncio
async def test_sip_refer_refuses_malformed_sip_headers(baresip, sip_headers):
    sip = SIPCall(baresip)

    async with sip.running():
        call = await sip.dial_in()
        error = await sip.transport.sip_refer(
            {"toEndPoint": "sip:9197@x.com", "sipHeaders": sip_headers}
        )

    assert "SIP header" in error
    assert call.requests_to("transfer") == []


@pytest.mark.asyncio
async def test_sip_refer_refuses_headers_in_both_places(baresip):
    sip = SIPCall(baresip)

    async with sip.running():
        call = await sip.dial_in()
        error = await sip.transport.sip_refer(
            {"toEndPoint": "sip:9197@x.com?X-A=1", "sipHeaders": {"X-B": "2"}}
        )
        assert "both toEndPoint and sipHeaders" in error
        assert call.requests_to("transfer") == []

        # Headers in the URI alone still go through untouched.
        assert await sip.transport.sip_refer({"toEndPoint": "sip:9197@x.com?X-A=1"}) is None

    (transfer,) = call.requests_to("transfer")
    assert transfer.args == ("sip:9197@x.com?X-A=1",)
    assert transfer.kwargs == {"headers": None}


@pytest.mark.asyncio
async def test_sip_attended_transfer_dials_consult_then_splices(baresip):
    baresip.on_dial = lambda call: call.establish()
    sip = SIPCall(baresip)

    async with sip.running():
        call = await sip.dial_in()
        accounts = len(baresip.accounts)

        # Bad inputs are refused before any consult leg is placed.
        error = await sip.transport.sip_attended_transfer({})
        assert error == "Can't transfer SIP call if 'toEndPoint' is not set"
        error = await sip.transport.sip_attended_transfer(
            {"sessionId": "999", "toEndPoint": "sip:9196@example.com"}
        )
        assert error == "no such session"
        assert len(baresip.accounts) == accounts
        assert baresip.dials == []

        # Dial the target, confirm it answered, splice, tear the consult leg down.
        settings = {"toEndPoint": "sip:9196@example.com"}
        assert await sip.transport.sip_attended_transfer(settings) is None

        consult_call = sip.call
        (dial,) = baresip.dials
        assert dial.args == ("sip:9196@example.com",)
        assert dial.kwargs == {"headers": None, "video": False}
        assert consult_call.requests_to("wait_established")
        (splice,) = call.requests_to("attended_transfer")
        assert splice.args == (consult_call,)
        assert consult_call.requests_to("hangup")
        assert call.requests_to("resume") == []
        # The consult leg places its call on the account's user agent, unregistered.
        assert len(baresip.registrations) == 1


@pytest.mark.asyncio
async def test_sip_attended_transfer_sends_sip_headers_on_the_consult_call(baresip):
    baresip.on_dial = lambda call: call.establish()
    sip = SIPCall(baresip)

    async with sip.running():
        await sip.dial_in()
        headers = {"User-to-User": "56a390f3;encoding=hex", "X-Case": 1234}
        settings = {"toEndPoint": "sip:9196@example.com", "sipHeaders": headers}
        assert await sip.transport.sip_attended_transfer(settings) is None

    (dial,) = baresip.dials
    assert dial.kwargs["headers"] == {"User-to-User": "56a390f3;encoding=hex", "X-Case": "1234"}


@pytest.mark.asyncio
@pytest.mark.parametrize("sip_headers", ["X-Case: 1", {"Call-ID": "abc"}])
async def test_sip_attended_transfer_refuses_malformed_sip_headers(baresip, sip_headers):
    sip = SIPCall(baresip)

    async with sip.running():
        await sip.dial_in()
        accounts = len(baresip.accounts)
        error = await sip.transport.sip_attended_transfer(
            {"toEndPoint": "sip:9196@example.com", "sipHeaders": sip_headers}
        )

    assert "SIP header" in error
    assert len(baresip.accounts) == accounts
    assert baresip.dials == []


@pytest.mark.asyncio
async def test_sip_attended_transfer_failure_cleans_up_and_resumes(baresip):
    baresip.on_dial = lambda call: call.establish()
    sip = SIPCall(baresip)

    async with sip.running():
        call = await sip.dial_in()
        call.fail_next("attended_transfer", RuntimeError("replaces_unsupported"))

        error = await sip.transport.sip_attended_transfer({"toEndPoint": "sip:9196@example.com"})

        assert "replaces_unsupported" in error
        assert sip.call.requests_to("hangup")  # the consult leg is torn down even on failure
        # A failed splice leaves the active call on hold; it must be resumed.
        assert len(call.requests_to("resume")) == 1


@pytest.mark.asyncio
async def test_sip_attended_transfer_setup_failure_leaves_active_call_alone(baresip):
    # A consult leg that never establishes must not touch the active call:
    # the splice never held it, so there is nothing to resume.
    baresip.on_dial = lambda call: call.refuse(CallBusy("no answer"))
    sip = SIPCall(baresip)

    async with sip.running():
        call = await sip.dial_in()

        error = await sip.transport.sip_attended_transfer({"toEndPoint": "sip:9196@example.com"})

        assert "no answer" in error
        assert sip.call.requests_to("hangup")
        assert call.requests_to("attended_transfer") == []
        assert call.requests_to("resume") == []


TRANSFER_EVENTS = ("on_attended_transfer_answered", "on_attended_transfer_failed")
TARGET = "sip:9196@example.com"
NO_TRANSFER = "no attended transfer is in progress"
TONE = b"\x07\x00"


class ToneMixer(BaseAudioMixer):
    """A mixer whose sound is a constant sample, so its audio is recognisable."""

    async def start(self, sample_rate: int):
        self.sample_rate = sample_rate

    async def stop(self):
        pass

    async def process_frame(self, frame):
        pass

    async def mix(self, audio: bytes) -> bytes:
        return TONE * (len(audio) // 2)


def transfer_call(baresip, **params) -> SIPCall:
    """A SIPCall recording the transfer events, with 8 kHz pipeline audio."""
    params = {"audio_in_sample_rate": 8000, "audio_out_sample_rate": 8000, **params}
    sip = SIPCall(baresip, **params)
    sip.record(*TRANSFER_EVENTS)
    return sip


async def start_transfer(sip: SIPCall, **settings) -> tuple[FakeCall, FakeCall]:
    """Receive a call and start a steered attended transfer; returns both calls."""
    caller = await sip.dial_in()
    target = await start_target_call(sip, **settings)
    return caller, target


async def start_target_call(sip: SIPCall, **settings) -> FakeCall:
    """Start a steered attended transfer of the current call; returns the target's call."""
    settings = {"toEndPoint": TARGET, **settings}
    start = sip.transport.sip_start_attended_transfer(settings)
    # It returns while the target still rings.
    assert await asyncio.wait_for(start, WAIT_TIMEOUT_SECS) is None
    return sip.call


async def answer(sip: SIPCall, target: FakeCall):
    """Have the target answer and wait for the transport to report it."""
    target.fire(Event.CALL_ANSWERED)
    target.establish()
    await wait_until(lambda: sip.recorded("on_attended_transfer_answered"), "the answer")


def answered_data(target: FakeCall) -> dict:
    """The call data the transfer events report for ``target``."""
    return {"sessionId": target.session_id, "sipCallId": target.call_id, "destination": TARGET}


patterns = itertools.count(0x20)


async def assert_pipeline_on(sip: SIPCall, on: FakeCall, off: FakeCall):
    """Check that the pipeline's audio is written to ``on`` and not to ``off``."""
    frame = audio_frame(bytes([next(patterns), 0]), 160, 8000)
    await sip.play(frame)
    assert frame.audio in on.audio.writes
    assert frame.audio not in off.audio.writes


async def let_the_input_poll(call: FakeCall, polls: int = 6):
    """Wait until the input has polled ``call`` ``polls`` more times, some 10 ms apart."""
    reads = len(call.audio.reads) + polls
    await wait_until(lambda: len(call.audio.reads) >= reads, "the input to poll the call")


def tones(call: FakeCall) -> list[bytes]:
    """The hold music chunks written to ``call``."""
    return [w for w in call.audio.writes if w == TONE * (len(w) // 2)]


@pytest.mark.asyncio
async def test_start_attended_transfer_calls_the_target_and_stays_with_the_caller(baresip):
    sip = transfer_call(baresip)

    async with sip.running():
        caller, target = await start_transfer(sip, sipHeaders={"X-Case": 1234})
        accounts = len(baresip.accounts)

        (dial,) = baresip.dials
        assert dial.args == (TARGET,)
        assert dial.kwargs == {"headers": {"X-Case": "1234"}, "video": False}
        await assert_pipeline_on(sip, caller, target)
        await sip.settle()
        assert sip.events == []

        # One transfer at a time, whichever form asks.
        busy = "an attended transfer is already in progress"
        settings = {"toEndPoint": "sip:1@x.com"}
        assert await sip.transport.sip_start_attended_transfer(settings) == busy
        assert await sip.transport.sip_attended_transfer(settings) == busy
        assert len(baresip.dials) == 1
        assert len(baresip.accounts) == accounts


@pytest.mark.asyncio
async def test_start_attended_transfer_refuses_bad_settings_before_calling(baresip):
    sip = transfer_call(baresip)

    async with sip.running():
        await sip.dial_in()
        accounts = len(baresip.accounts)

        start = sip.transport.sip_start_attended_transfer
        assert await start({}) == "Can't transfer SIP call if 'toEndPoint' is not set"
        assert await start({"sessionId": "999", "toEndPoint": TARGET}) == "no such session"
        error = await start({"toEndPoint": TARGET, "sipHeaders": {"X-Case": "1\r\n2"}})
        assert "single line of text" in error
        assert baresip.dials == []
        assert len(baresip.accounts) == accounts


@pytest.mark.asyncio
async def test_start_attended_transfer_reports_a_call_that_cannot_be_placed(baresip):
    sip = transfer_call(baresip)

    async with sip.running():
        caller = await sip.dial_in()
        baresip.fail_next("dial", RuntimeError("not connected"))

        error = await sip.transport.sip_start_attended_transfer({"toEndPoint": TARGET})

        assert "not connected" in error
        assert await sip.transport.sip_brief_attended_transfer() == NO_TRANSFER
        # A new transfer can start.
        target = await start_target_call(sip)
        assert len(baresip.dials) == 2
        await assert_pipeline_on(sip, caller, target)


@pytest.mark.asyncio
async def test_attended_transfer_answered_is_reported_once(baresip):
    sip = transfer_call(baresip)

    async with sip.running():
        caller, target = await start_transfer(sip)

        target.fire(Event.CALL_ANSWERED)
        target.fire(Event.CALL_ANSWERED)
        await sip.settle()

        assert sip.events == [("on_attended_transfer_answered", (answered_data(target),))]
        await assert_pipeline_on(sip, caller, target)  # the bot chooses when to move


@pytest.mark.asyncio
async def test_brief_attended_transfer_moves_the_pipeline_to_the_target(baresip):
    sip = transfer_call(baresip)

    async with sip.running():
        caller, target = await start_transfer(sip)
        flushes = caller.audio.flushes

        # Valid before the target answers.
        assert await sip.transport.sip_brief_attended_transfer() is None
        await assert_pipeline_on(sip, target, caller)
        assert caller.audio.flushes == flushes + 1  # speech queued for the caller is dropped

        assert await sip.transport.sip_brief_attended_transfer() is None  # already there
        await assert_pipeline_on(sip, target, caller)
        assert caller.audio.flushes == flushes + 1


@pytest.mark.asyncio
async def test_attended_transfer_steps_need_a_transfer_in_progress(baresip):
    sip = transfer_call(baresip)

    async with sip.running():
        await sip.dial_in()

        assert await sip.transport.sip_brief_attended_transfer() == NO_TRANSFER
        assert await sip.transport.sip_complete_attended_transfer() == NO_TRANSFER
        assert await sip.transport.sip_cancel_attended_transfer() == NO_TRANSFER


@pytest.mark.asyncio
async def test_complete_attended_transfer_connects_the_caller_and_the_target(baresip):
    sip = transfer_call(baresip)

    async with sip.running():
        caller, target = await start_transfer(sip)

        # Not before the target has answered.
        complete = sip.transport.sip_complete_attended_transfer()
        error = await asyncio.wait_for(complete, WAIT_TIMEOUT_SECS)
        assert error == "the transfer target has not answered"
        assert caller.requests_to("attended_transfer") == []

        # Answered, but its call is not set up yet.
        target.fire(Event.CALL_ANSWERED)
        await wait_until(lambda: sip.recorded("on_attended_transfer_answered"), "the answer")
        assert await sip.transport.sip_brief_attended_transfer() is None

        async def splice():
            # The target's call closes by protocol while the splice runs.
            target.close("replaced")
            await sip.settle()

        caller.on_request("attended_transfer", splice)
        complete = asyncio.create_task(sip.transport.sip_complete_attended_transfer())
        # The connection's own watcher waits with no timeout; the transport passes one.
        await wait_until(
            lambda: [r for r in target.requests_to("wait_established") if r.args],
            "the transport to wait for the target's call",
        )
        assert caller.requests_to("attended_transfer") == []
        target.establish()
        assert await complete is None
        await sip.settle()

        (splice_request,) = caller.requests_to("attended_transfer")
        assert splice_request.args == (target,)
        assert caller.requests_to("resume") == []
        assert [name for name, _ in sip.events] == ["on_attended_transfer_answered"]
        assert await sip.transport.sip_cancel_attended_transfer() == NO_TRANSFER
        await assert_pipeline_on(sip, caller, target)


@pytest.mark.asyncio
async def test_complete_attended_transfer_refused_returns_to_the_caller(baresip):
    sip = transfer_call(baresip)

    async with sip.running():
        caller, target = await start_transfer(sip)
        await answer(sip, target)
        await sip.transport.sip_brief_attended_transfer()
        caller.fail_next("attended_transfer", RuntimeError("501 Not implemented"))

        error = await sip.transport.sip_complete_attended_transfer()
        await sip.settle()

        assert "501 Not implemented" in error
        assert len(caller.requests_to("resume")) == 1  # the splice left the caller on hold
        assert len(target.requests_to("hangup")) == 1
        assert await sip.transport.sip_cancel_attended_transfer() == NO_TRANSFER
        await assert_pipeline_on(sip, caller, target)
        # The returned error is the report; no event repeats it.
        assert [name for name, _ in sip.events] == ["on_attended_transfer_answered"]


@pytest.mark.asyncio
async def test_cancel_attended_transfer_drops_the_target_and_returns_to_the_caller(baresip):
    sip = transfer_call(baresip)

    async with sip.running():
        caller, target = await start_transfer(sip)
        await sip.transport.sip_brief_attended_transfer()

        assert await sip.transport.sip_cancel_attended_transfer() is None
        # The target's call closes because this side hung up: not a failure.
        target.close("Rejected by user")
        await sip.settle()

        assert len(target.requests_to("hangup")) == 1
        await assert_pipeline_on(sip, caller, target)
        assert sip.events == []
        # A new transfer can start, with the pipeline still on the caller.
        target = await start_target_call(sip, toEndPoint="sip:1@x.com")
        assert len(baresip.dials) == 2
        await assert_pipeline_on(sip, caller, target)


@pytest.mark.asyncio
async def test_attended_transfer_target_not_answering_is_reported(baresip):
    sip = transfer_call(baresip)

    async with sip.running():
        caller, target = await start_transfer(sip)

        target.refuse(CallBusy("486 Busy Here"))
        await wait_until(lambda: sip.recorded("on_attended_transfer_failed"), "the failure")
        # The stack reports the same call closing afterwards.
        target.close("486 Busy Here")
        await sip.settle()

        expected = {"sessionId": target.session_id, "errorMsg": "486 Busy Here"}
        assert sip.events == [("on_attended_transfer_failed", (expected,))]
        assert len(target.requests_to("hangup")) == 1
        assert await sip.transport.sip_brief_attended_transfer() == NO_TRANSFER


@pytest.mark.asyncio
async def test_attended_transfer_target_hanging_up_returns_to_the_caller(baresip):
    sip = transfer_call(baresip)

    async with sip.running():
        caller, target = await start_transfer(sip)
        await answer(sip, target)
        await sip.transport.sip_brief_attended_transfer()

        target.close("Connection reset")
        await wait_until(lambda: sip.recorded("on_attended_transfer_failed"), "the failure")

        assert sip.events == [
            ("on_attended_transfer_answered", (answered_data(target),)),
            (
                "on_attended_transfer_failed",
                ({**answered_data(target), "errorMsg": "Connection reset"},),
            ),
        ]
        await assert_pipeline_on(sip, caller, target)
        assert await sip.transport.sip_brief_attended_transfer() == NO_TRANSFER


@pytest.mark.asyncio
async def test_caller_hanging_up_ends_the_call_to_the_transfer_target(baresip):
    sip = transfer_call(baresip)
    sip.record("on_dialin_stopped")

    async with sip.running():
        caller, target = await start_transfer(sip)
        await sip.transport.sip_brief_attended_transfer()

        caller.close()
        await wait_until(lambda: sip.recorded("on_dialin_stopped"), "the dial-in to stop")
        await sip.settle()

        assert len(target.requests_to("hangup")) == 1
        assert await sip.transport.sip_brief_attended_transfer() == NO_TRANSFER
        # The caller's own close is the report.
        assert [name for name, _ in sip.events] == ["on_dialin_stopped"]


@pytest.mark.asyncio
async def test_leaving_ends_an_attended_transfer_in_progress(baresip):
    sip = transfer_call(baresip)

    async with sip.running():
        _, target = await start_transfer(sip)
        await sip.end()

    assert len(target.requests_to("hangup")) == 1


@pytest.mark.asyncio
async def test_hold_music_plays_only_while_the_pipeline_is_with_the_target(baresip):
    sip = transfer_call(baresip, hold_mixer=ToneMixer())

    async with sip.running():
        caller, target = await start_transfer(sip)
        await let_the_input_poll(caller)
        assert tones(caller) == []  # the bot is still talking to the caller

        await sip.transport.sip_brief_attended_transfer()
        await wait_until(lambda: tones(caller), "the hold music")
        assert caller.audio.flushes == 1
        await assert_pipeline_on(sip, target, caller)

        await sip.transport.sip_cancel_attended_transfer()
        assert caller.audio.flushes == 2  # music still queued is dropped
        written = list(caller.audio.writes)
        await let_the_input_poll(caller)
        assert caller.audio.writes == written

        # A transfer that ends before the pipeline moved never plays the music.
        target = await start_target_call(sip)
        target.refuse(CallBusy("486 Busy Here"))
        await wait_until(lambda: sip.recorded("on_attended_transfer_failed"), "the failure")
        await let_the_input_poll(caller)
        assert caller.audio.writes == written
        assert caller.audio.flushes == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("buffered, chunks", [(0, 4), (960, 1), (1280, 0)])
async def test_hold_music_tops_up_the_callers_transmit_buffer(baresip, buffered, chunks):
    sip = transfer_call(baresip, hold_mixer=ToneMixer())

    async with sip.running():
        caller, _ = await start_transfer(sip)
        # 8 kHz mono: the music keeps 80 ms (1280 bytes) queued, in 20 ms chunks.
        caller.audio.tx_buffered = buffered
        caller.audio.tx_holds_writes = True

        await sip.transport.sip_brief_attended_transfer()
        await wait_until(lambda: len(caller.audio.writes) == chunks, "the hold music")
        await let_the_input_poll(caller)

        assert caller.audio.writes == [TONE * 160] * chunks


@pytest.mark.asyncio
async def test_hold_music_is_converted_to_the_callers_rate_and_channels(baresip):
    sip = transfer_call(baresip, hold_mixer=ToneMixer())

    async with sip.running():
        caller, _ = await start_transfer(sip)
        caller.audio.tx_sample_rate = 48000
        caller.audio.tx_channels = 2
        caller.audio.tx_holds_writes = True

        await sip.transport.sip_brief_attended_transfer()
        await wait_until(lambda: caller.audio.tx_buffered >= 15360, "the hold music")
        await let_the_input_poll(caller)

    # 80 ms queued at 48 kHz stereo, in 20 ms chunks.
    assert [len(chunk) for chunk in caller.audio.writes] == [3840] * 4
    samples = np.frombuffer(caller.audio.written, dtype=np.int16).reshape(-1, 2)
    assert (samples[:, 0] == samples[:, 1]).all()  # mono upmixed to both channels


@pytest.mark.asyncio
async def test_hold_music_waits_for_a_call_that_can_take_audio(baresip):
    sip = transfer_call(baresip, hold_mixer=ToneMixer())

    async with sip.running():
        caller, _ = await start_transfer(sip)
        caller.audio.tx_ready = False

        await sip.transport.sip_brief_attended_transfer()
        await let_the_input_poll(caller)
        assert caller.audio.writes == []

        caller.audio.tx_ready = True
        await wait_until(lambda: tones(caller), "the hold music")


@pytest.mark.asyncio
async def test_set_hold_music_starts_and_stops_the_sender(baresip):
    sip = transfer_call(baresip, hold_mixer=ToneMixer())
    output = sip.transport.output()
    assert isinstance(output, SIPOutputTransport)

    # Not before the transport has started the mixer.
    await output.set_hold_music(True)

    async with sip.running():
        call = await sip.dial_in()
        await let_the_input_poll(call)
        assert call.audio.writes == []

        await output.set_hold_music(True)
        await output.set_hold_music(True)
        await wait_until(lambda: tones(call), "the hold music")

        await output.set_hold_music(False)
        await output.set_hold_music(False)
        assert call.audio.flushes == 1  # music still queued is dropped
        written = list(call.audio.writes)
        await let_the_input_poll(call)
        assert call.audio.writes == written


@pytest.mark.asyncio
async def test_set_hold_music_without_a_mixer_plays_nothing(baresip):
    sip = transfer_call(baresip)
    output = sip.transport.output()
    assert isinstance(output, SIPOutputTransport)

    async with sip.running():
        call = await sip.dial_in()
        await output.set_hold_music(True)
        await let_the_input_poll(call)

        assert call.audio.writes == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reason, cause, reported",
    [
        # A completed transfer closes the active call; the connection flags it
        # from the call's close cause, so the transport reports reason
        # "transferred" for a bot to tell it apart from a hangup.
        ("Call transfered", CloseCause.TRANSFERRED, "transferred"),
        # A caller hangup racing an in-flight REFER is reported as the hangup.
        ("hangup", None, "hangup"),
    ],
)
async def test_transfer_close_reports_transferred_reason(baresip, reason, cause, reported):
    sip = SIPCall(baresip)
    sip.record("on_dialin_stopped")

    async with sip.running():
        call = await sip.dial_in()
        call.close(reason, cause=cause)
        await wait_until(lambda: sip.recorded("on_dialin_stopped"), "the dial-in to stop")

    ((stopped,),) = sip.recorded("on_dialin_stopped")
    assert stopped["reason"] == reported
    assert "transferred" not in stopped  # internal flag, not exposed to the bot


@pytest.mark.asyncio
async def test_dialout_transfer_close_reports_transferred_reason(baresip):
    sip = SIPCall(baresip)
    sip.record("on_dialout_stopped")

    async with sip.running():
        call = await sip.dial_out()
        call.close("Call transfered", cause=CloseCause.TRANSFERRED)
        await wait_until(lambda: sip.recorded("on_dialout_stopped"), "the dial-out to stop")

    assert sip.recorded("on_dialout_stopped")[0][0]["reason"] == "transferred"


@pytest.mark.asyncio
async def test_call_close_reports_the_final_stats(baresip):
    sip = SIPCall(baresip)
    sip.record("on_call_quality_stats")

    async with sip.running():
        call = await sip.dial_out()
        call.final_stats = object()
        call.close()
        await wait_until(lambda: sip.recorded("on_call_quality_stats"), "the call stats")

    assert sip.recorded("on_call_quality_stats") == [(call.final_stats,)]


@pytest.mark.asyncio
async def test_write_audio_frame_resamples_to_call_rate(baresip):
    sip = SIPCall(baresip, audio_out_sample_rate=16000)

    async with sip.running():
        call = await sip.dial_out()
        # Ten 20 ms frames; the QQ resampler produces output from the very
        # first chunk (that near-zero priming is the point of QQ).
        await sip.play(*[audio_frame(b"\x01\x00", 320, 16000) for _ in range(10)])

        # 200 ms in at 16 kHz -> ~100 ms (3200 bytes) out at 8 kHz.
        assert 2800 <= len(call.audio.written) <= 3400


@pytest.mark.asyncio
async def test_write_audio_frame_follows_a_change_of_the_call_rate(baresip):
    # A renegotiation moves the call from an 8 kHz codec to a 48 kHz one.
    sip = SIPCall(baresip, audio_out_sample_rate=16000)
    frames = [audio_frame(b"\x01\x00", 320, 16000) for _ in range(5)]

    async with sip.running():
        call = await sip.dial_out()
        await sip.play(*frames)
        before = len(call.audio.written)
        call.audio.tx_sample_rate = 48000
        await sip.play(*[audio_frame(b"\x01\x00", 320, 16000) for _ in range(5)])

        # 100 ms in at 16 kHz -> ~100 ms (9600 bytes) out at 48 kHz.
        assert 8400 <= len(call.audio.written) - before <= 10200


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "out_channels, tx_channels, pattern, written",
    [
        (1, 1, b"\x02\x00\x04\x00", b"\x02\x00\x04\x00"),
        (1, 2, b"\x02\x00\x04\x00", b"\x02\x00\x02\x00\x04\x00\x04\x00"),
        (2, 1, b"\x02\x00\x04\x00\x06\x00\x08\x00", b"\x03\x00\x07\x00"),
        (2, 2, b"\x02\x00\x04\x00\x06\x00\x08\x00", b"\x02\x00\x04\x00\x06\x00\x08\x00"),
    ],
)
async def test_write_audio_frame_converts_pipeline_channels_to_call_channels(
    baresip, out_channels, tx_channels, pattern, written
):
    sip = SIPCall(baresip, audio_out_sample_rate=48000, audio_out_channels=out_channels)
    # One 20 ms chunk of the pipeline's channels.
    repeat = 960 * 2 * out_channels // len(pattern)

    async with sip.running():
        call = await sip.dial_out()
        call.audio.tx_sample_rate = 48000
        call.audio.tx_channels = tx_channels
        await sip.play(audio_frame(pattern, repeat, 48000, out_channels))

        assert call.audio.written == written * repeat


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tx_channels, written",
    [
        (2, b"\x02\x00\x02\x00\x04\x00\x04\x00"),
        (1, b"\x02\x00\x04\x00"),
    ],
)
async def test_write_audio_frame_converts_from_the_frames_own_channel_count(
    baresip, tx_channels, written
):
    # The base output transport labels a chunk with its source frame's
    # channel count, so mono TTS audio arrives mono at audio_out_channels=2.
    sip = SIPCall(baresip, audio_out_sample_rate=48000, audio_out_channels=2)

    async with sip.running():
        call = await sip.dial_out()
        call.audio.tx_sample_rate = 48000
        call.audio.tx_channels = tx_channels
        # 40 ms of mono fills exactly one output chunk at two channels.
        await sip.play(audio_frame(b"\x02\x00\x04\x00", 960, 48000))

        assert call.audio.written == written * 960


@pytest.mark.asyncio
async def test_write_audio_frame_resamples_two_channels_through_mono(baresip):
    sip = SIPCall(baresip, audio_out_sample_rate=16000, audio_out_channels=2)

    async with sip.running():
        call = await sip.dial_out()
        call.audio.tx_sample_rate = 48000
        call.audio.tx_channels = 2
        # 200 ms of 16 kHz stereo, both channels alike.
        await sip.play(*[audio_frame(b"\x10\x00", 3200, 16000, 2) for _ in range(2)])

        # 200 ms of 48 kHz stereo is 9600 frames of 4 bytes, less whatever the
        # resampler still holds; both channels of every frame are equal.
        written = call.audio.written
        assert len(written) % 4 == 0
        assert 30000 <= len(written) <= 38400
        samples = np.frombuffer(written, dtype=np.int16).reshape(-1, 2)
        assert (samples[:, 0] == samples[:, 1]).all()


@pytest.mark.asyncio
async def test_mono_tts_and_end_silence_reach_a_two_channel_call(baresip):
    # A mono TTS frame, then the mono silence the base sends before the
    # pipeline ends.
    sip = SIPCall(baresip, audio_out_channels=2, audio_out_sample_rate=48000)

    async with sip.running():
        call = await sip.dial_out()
        call.audio.tx_sample_rate = 48000
        call.audio.tx_channels = 2
        # 40 ms of mono fills exactly one output chunk at two channels.
        await sip.play(
            TTSAudioRawFrame(audio=b"\x02\x00" * 1920, sample_rate=48000, num_channels=1)
        )
        await sip.end()

    assert sip.errors() == []
    samples = np.frombuffer(call.audio.written, dtype=np.int16).reshape(-1, 2)
    assert (samples[:, 0] == samples[:, 1]).all()
    assert (samples[:1920, 0] == 2).all()
    assert (samples[1920:, 0] == 0).all()
    # The speech, then the base's end-of-call silence, at real-time length.
    assert len(samples) == 1920 + 48000 * sip.params.audio_out_end_silence_secs


@pytest.mark.asyncio
async def test_write_audio_frame_without_ready_call_writes_nothing(baresip):
    sip = SIPCall(baresip, audio_out_sample_rate=8000)

    with patch("pipecat.transports.base_output.logger") as logger:
        async with sip.running():
            call = await sip.dial_out()
            call.audio.active = False
            await sip.play(audio_frame(b"\x01\x00", 160, 8000))
            call.audio.active = True
            call.audio.tx_ready = False
            call.audio.tx_sample_rate = 0
            await sip.play(audio_frame(b"\x01\x00", 160, 8000))

    # The frames are dropped quietly: not written, not passed on, no write error.
    assert call.audio.writes == []
    assert sip.played.of_type(OutputAudioRawFrame) == []
    assert not logger.error.called
    assert sip.errors() == []


@pytest.mark.asyncio
async def test_write_audio_frame_retries_rejected_remainder(baresip):
    sip = SIPCall(baresip, audio_out_sample_rate=8000)

    async with sip.running():
        call = await sip.dial_out()
        # The transmit buffer takes half the first time, the rest on retry.
        call.audio.accepts = [160]
        await sip.play(audio_frame(b"\x01\x00", 160, 8000))

        assert call.audio.writes == [b"\x01\x00" * 80, b"\x01\x00" * 80]


@pytest.mark.asyncio
async def test_write_audio_frame_sleeps_off_excess_buffer(baresip, recorded_sleeps):
    sip = SIPCall(baresip, audio_out_sample_rate=8000)

    async with sip.running():
        call = await sip.dial_out()
        # 8 kHz mono: high water is 1280 bytes (80 ms); report 3200 buffered.
        call.audio.tx_buffered = 3200
        await sip.play(audio_frame(b"\x01\x00", 160, 8000))

        assert call.audio.writes == [b"\x01\x00" * 160]

    # (3200 - 1280) bytes of excess at 16000 bytes/s -> 0.12 s.
    assert pytest.approx(0.12) in recorded_sleeps


@pytest.mark.asyncio
async def test_write_audio_frame_bails_when_call_dies_mid_retry(baresip):
    sip = SIPCall(baresip, audio_out_sample_rate=8000)

    async with sip.running():
        call = await sip.dial_out()
        # The transmit buffer refuses everything, then the call's audio goes away.
        call.audio.accepts = [0] * 1000
        await sip.worker.queue_frame(audio_frame(b"\x01\x00", 160, 8000))
        await wait_until(lambda: len(call.audio.accepts) < 1000, "the first write")
        call.audio.active = False
        await sip.play()
        call.audio.active = True
        call.audio.accepts = []
        await sip.play(audio_frame(b"\x02\x00", 160, 8000))

        assert call.audio.writes == [b"\x02\x00" * 160]


@pytest.mark.asyncio
async def test_interruption_flushes_transmit_buffer(baresip):
    sip = SIPCall(baresip)

    async with sip.running():
        call = await sip.dial_out()
        await sip.send(InterruptionFrame())
        await wait_until(lambda: call.audio.flushes, "the transmit buffer to be flushed")

    assert call.audio.flushes == 1


@pytest.mark.asyncio
async def test_audio_warning_routed_by_direction(baresip):
    # Direction and session id ride on the event itself, captured when the
    # warning fired.
    sip = SIPCall(baresip)
    sip.record("on_dialin_warning", "on_dialout_warning", "on_dialin_stopped")

    async with sip.running():
        call = await sip.dial_in()
        call.warn("rx", "rx underrun")
        await wait_until(lambda: sip.recorded("on_dialin_warning"), "the dial-in warning")
        call.close()
        await wait_until(lambda: sip.recorded("on_dialin_stopped"), "the dial-in to stop")

        call = await sip.dial_out()
        call.warn("tx", "tx starved")
        await wait_until(lambda: sip.recorded("on_dialout_warning"), "the dial-out warning")

    ((dialin,),) = sip.recorded("on_dialin_warning")
    assert dialin["sessionId"] == baresip.calls[0].session_id
    assert "rx underrun" in dialin["errorMsg"]
    ((dialout,),) = sip.recorded("on_dialout_warning")
    assert dialout["sessionId"] == call.session_id
    assert "tx starved" in dialout["errorMsg"]


@pytest.mark.asyncio
async def test_set_video_direction_never_raises(baresip):
    sip = SIPCall(baresip)

    async with sip.running():
        error = await sip.transport.set_video_direction("sendrecv")
        assert error == "transport has no active call"

        call = await sip.dial_out()
        assert await sip.transport.add_video() is None
        call.fail_next("set_video_direction", RuntimeError("retry shortly"))
        error = await sip.transport.remove_video()
        assert error is not None and "retry shortly" in error

    assert [r.args for r in call.requests_to("set_video_direction")] == [
        ("sendrecv",),
        ("inactive",),
    ]


@pytest.mark.asyncio
async def test_renegotiation_fires_participant_updated(baresip):
    sip = SIPCall(baresip)
    sip.record("on_participant_updated")

    async with sip.running():
        call = await sip.dial_in()
        call.fire(Event.CALL_REMOTE_SDP, "offer")
        await wait_until(lambda: sip.recorded("on_participant_updated"), "the update")

    participant = {"id": call.session_id, "info": {"userName": "sip:2002@example.com"}}
    assert sip.recorded("on_participant_updated") == [(participant,)]


@pytest.mark.asyncio
async def test_remote_hold_fires_participant_updated(baresip):
    sip = SIPCall(baresip)
    sip.record("on_participant_updated")

    async with sip.running():
        call = await sip.dial_in()
        call.fire(Event.CALL_HOLD)
        call.fire(Event.CALL_RESUME)
        await wait_until(lambda: len(sip.recorded("on_participant_updated")) == 2, "the updates")

    on_hold = [args[0]["media"] for args in sip.recorded("on_participant_updated")]
    assert on_hold == [{"onHold": True}, {"onHold": False}]


@pytest.mark.asyncio
async def test_dialout_failure_fires_dialout_error(baresip):
    sip = SIPCall(baresip)
    sip.record("on_dialout_error")

    async with sip.running():
        await sip.transport.start_dialout({"sipUri": "sip:9196@example.com"})
        sip.call.refuse(CallBusy("busy here"))
        await wait_until(lambda: sip.recorded("on_dialout_error"), "the dial-out error")

    assert sip.recorded("on_dialout_error") == [
        ({"sessionId": sip.call.session_id, "errorMsg": "busy here", "error": "CallBusy"},)
    ]


@pytest.mark.asyncio
async def test_write_dtmf_sends_the_digits_on_the_call(baresip):
    sip = SIPCall(baresip)

    async with sip.running():
        call = await sip.dial_out()
        await sip.send(OutputDTMFFrame(button=KeypadEntry.ONE))
        await wait_until(lambda: call.requests_to("send_dtmf"), "the DTMF to be sent")

    assert [r.args for r in call.requests_to("send_dtmf")] == [("1",)]


@pytest.mark.asyncio
async def test_write_dtmf_without_call_does_not_raise(baresip):
    # A DTMF frame can arrive with no active call (queued across a hangup);
    # raising would kill the media sender task for the session.
    sip = SIPCall(baresip, audio_out_sample_rate=8000)

    with patch("pipecat.transports.sip.transport.logger") as logger:
        async with sip.running():
            await sip.play(OutputDTMFFrame(button=KeypadEntry.ONE))
            # The sender lives on: a call's audio still goes out.
            call = await sip.dial_out()
            await sip.play(audio_frame(b"\x01\x00", 160, 8000))

    assert "unable to send DTMF" in logger.warning.call_args_list[0].args[0]
    assert call.audio.writes == [b"\x01\x00" * 160]
    assert sip.errors() == []


@pytest.mark.asyncio
async def test_connect_failure_fires_on_error(baresip):
    baresip.fail_next("register", RuntimeError("401 Unauthorized"))
    sip = SIPCall(baresip)
    sip.record("on_error")

    async with sip.running():
        await wait_until(lambda: sip.recorded("on_error"), "the connect error")

    # The input and the output both connect, and each reports the failure.
    assert sip.recorded("on_error") == [("401 Unauthorized",)] * 2
    assert baresip.runtime.closed


@pytest.mark.asyncio
async def test_receive_audio_pushes_input_frames(baresip):
    sip = SIPCall(baresip, audio_in_sample_rate=8000)
    pcm = b"\x01\x00" * 160  # 20 ms at 8 kHz

    async with sip.running():
        call = await sip.dial_out()
        call.audio.receive(pcm)
        await wait_until(lambda: sip.downstream.of_type(InputAudioRawFrame), "the audio")

    (frame,) = sip.downstream.of_type(InputAudioRawFrame)
    assert frame.audio == pcm
    assert frame.sample_rate == 8000
    assert frame.num_channels == 1


@pytest.mark.asyncio
async def test_receive_audio_waits_for_streaming_to_start(baresip):
    sip = SIPCall(baresip, audio_in_sample_rate=8000, audio_in_stream_on_start=False)

    async with sip.running():
        call = await sip.dial_out()
        call.audio.receive(b"\x01\x00" * 160)
        await sip.settle()
        assert call.audio.reads == []

        await sip.send(InputTransportStartAudioStreamingFrame())
        await wait_until(lambda: sip.downstream.of_type(InputAudioRawFrame), "the audio")

    (frame,) = sip.downstream.of_type(InputAudioRawFrame)
    assert frame.audio == b"\x01\x00" * 160


@pytest.mark.asyncio
async def test_receive_audio_resamples_to_pipeline_rate(baresip):
    sip = SIPCall(baresip, audio_in_sample_rate=16000)
    pcm = b"\x01\x00" * 160

    async with sip.running():
        call = await sip.dial_out()  # the call is 8 kHz: upsample
        call.audio.receive(pcm)
        await wait_until(lambda: not call.audio.received, "the audio to be read")
        call.audio.receive(pcm)
        await wait_until(lambda: sip.downstream.of_type(InputAudioRawFrame), "the audio")

    frames = sip.downstream.of_type(InputAudioRawFrame)
    assert all(frame.sample_rate == 16000 for frame in frames)
    assert sum(len(frame.audio) for frame in frames) > 0


@pytest.mark.asyncio
async def test_receive_audio_follows_a_change_of_the_call_rate(baresip):
    # A renegotiation moves the call from an 8 kHz mono codec to a 48 kHz
    # stereo one; the reader keeps delivering audio.
    sip = SIPCall(baresip, audio_in_sample_rate=16000)

    async with sip.running():
        call = await sip.dial_out()
        call.audio.receive(b"\x01\x00" * 160)
        await wait_until(lambda: len(sip.downstream.of_type(InputAudioRawFrame)) == 1, "audio")
        call.audio.rx_sample_rate = 48000
        call.audio.rx_channels = 2
        call.audio.receive(b"\x01\x00" * 1920)
        await wait_until(lambda: len(sip.downstream.of_type(InputAudioRawFrame)) == 2, "audio")

    assert sip.errors() == []
    frames = sip.downstream.of_type(InputAudioRawFrame)
    assert all(frame.sample_rate == 16000 and len(frame.audio) > 0 for frame in frames)


@pytest.mark.asyncio
async def test_receive_audio_reads_the_call_the_pipeline_is_on(baresip):
    sip = transfer_call(baresip)

    def pushed():
        return [frame.audio for frame in sip.downstream.of_type(InputAudioRawFrame)]

    async with sip.running():
        caller, target = await start_transfer(sip)

        # The pipeline is with the caller: the caller's audio is pushed and the
        # target's is read and dropped.
        target.audio.receive(b"\x02\x00" * 80)
        await wait_until(lambda: not target.audio.received, "the target's audio to be dropped")
        assert target.audio.reads[-1] == AUDIO_IN_DISCARD_BYTES
        caller.audio.receive(b"\x01\x00" * 80)
        await wait_until(pushed, "the caller's audio")
        assert pushed() == [b"\x01\x00" * 80]

        # The pipeline is with the target: the other way round.
        await sip.transport.sip_brief_attended_transfer()
        caller.audio.receive(b"\x01\x00" * 80)
        await wait_until(lambda: not caller.audio.received, "the caller's audio to be dropped")
        assert caller.audio.reads[-1] == AUDIO_IN_DISCARD_BYTES
        target.audio.receive(b"\x02\x00" * 80)
        await wait_until(lambda: len(pushed()) == 2, "the target's audio")
        assert pushed() == [b"\x01\x00" * 80, b"\x02\x00" * 80]


@pytest.mark.asyncio
async def test_write_audio_frame_and_flush_go_to_the_call_the_pipeline_is_on(baresip):
    sip = transfer_call(baresip)

    async with sip.running():
        caller, target = await start_transfer(sip)
        frame = audio_frame(b"\x00\x00", 160, 8000)

        await sip.play(frame)
        assert caller.audio.writes == [frame.audio]
        assert target.audio.writes == []

        await sip.transport.sip_brief_attended_transfer()
        await sip.play(frame)
        assert caller.audio.writes == [frame.audio]
        assert target.audio.writes == [frame.audio]

        flushes = caller.audio.flushes
        await sip.send(InterruptionFrame())
        await wait_until(lambda: target.audio.flushes, "the target's buffer to be flushed")
        assert target.audio.flushes == 1
        assert caller.audio.flushes == flushes


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "in_channels, rx_channels, pcm, pushed",
    [
        (1, 1, b"\x02\x00\x04\x00", b"\x02\x00\x04\x00"),
        (1, 2, b"\x02\x00\x04\x00\x06\x00\x08\x00", b"\x03\x00\x07\x00"),
        (2, 1, b"\x02\x00\x04\x00", b"\x02\x00\x02\x00\x04\x00\x04\x00"),
        (2, 2, b"\x02\x00\x04\x00\x06\x00\x08\x00", b"\x02\x00\x04\x00\x06\x00\x08\x00"),
    ],
)
async def test_receive_audio_converts_call_channels_to_pipeline_channels(
    baresip, in_channels, rx_channels, pcm, pushed
):
    sip = SIPCall(baresip, audio_in_sample_rate=48000, audio_in_channels=in_channels)

    async with sip.running():
        call = await sip.dial_out()
        call.audio.rx_sample_rate = 48000
        call.audio.rx_channels = rx_channels
        call.audio.receive(pcm)
        await wait_until(lambda: sip.downstream.of_type(InputAudioRawFrame), "the audio")

    (frame,) = sip.downstream.of_type(InputAudioRawFrame)
    assert frame.audio == pushed
    assert frame.num_channels == in_channels
    # The reader pulls up to 40 ms of the call's audio at a time.
    assert call.audio.reads[-1] == 480 * 2 * rx_channels * 4


@pytest.mark.asyncio
async def test_receive_audio_resamples_two_channels_through_mono(baresip):
    sip = SIPCall(baresip, audio_in_sample_rate=16000, audio_in_channels=2)

    async with sip.running():
        call = await sip.dial_out()  # the call is 48 kHz stereo: downsample
        call.audio.rx_sample_rate = 48000
        call.audio.rx_channels = 2
        call.audio.receive(b"\x10\x00" * 3840 * 3)  # 120 ms of 48 kHz stereo
        await wait_until(lambda: not call.audio.received, "the audio to be read")
        await wait_until(lambda: sip.downstream.of_type(InputAudioRawFrame), "the audio")

    frames = sip.downstream.of_type(InputAudioRawFrame)
    assert all(f.num_channels == 2 and f.sample_rate == 16000 for f in frames)
    samples = np.frombuffer(b"".join(f.audio for f in frames), dtype=np.int16).reshape(-1, 2)
    assert (samples[:, 0] == samples[:, 1]).all()


@pytest.mark.asyncio
async def test_receive_audio_surfaces_unexpected_errors(baresip):
    sip = SIPCall(baresip)

    async with sip.running():
        call = await sip.dial_out()
        call.audio.read_error = RuntimeError("runtime is dead")
        await wait_until(sip.errors, "the reader error")

    (error,) = sip.errors()
    assert "SIP audio reader failed" in error
    assert "runtime is dead" in error


@pytest.mark.asyncio
async def test_registered_maps_to_dialin_ready_and_before_leave_once(baresip):
    sip = SIPCall(baresip)
    sip.record("on_connected", "on_dialin_ready", "on_before_leave", "on_left")

    async with sip.running():
        await wait_until(lambda: sip.recorded("on_connected"), "the connection")
        await sip.end()
        await wait_until(lambda: sip.recorded("on_left"), "the connection to leave")

    assert sip.recorded("on_dialin_ready") == [("sip:1001@example.com",)]
    assert sip.recorded("on_connected") == [()]
    # Both the input and the output leave; the event fires once.
    assert sip.recorded("on_before_leave") == [()]
    assert sip.recorded("on_left") == [()]


@pytest.mark.asyncio
async def test_ending_the_pipeline_hangs_up_the_call(baresip):
    sip = SIPCall(baresip)

    async with sip.running():
        call = await sip.dial_out()
        await sip.end()

    assert len(call.requests_to("hangup")) == 1
    assert baresip.unregistrations == ["sip:1001@example.com"]


#
# sip_call_transfer: a transfer the transport carries itself
#

CALL_TRANSFER_EVENTS = (
    "on_call_transfer_initiated",
    "on_call_transfer_answered",
    "on_call_transfer_completed",
)
CALL_END_EVENTS = (
    "on_dialin_stopped",
    "on_dialout_stopped",
    "on_participant_left",
    "on_client_disconnected",
)
NO_CALL_TRANSFER = "no call transfer is in progress"
CALLER = {"sipFrom": "sip:2002@example.com", "sipTo": "sip:1001@example.com"}


def call_transfer_call(baresip, **params) -> SIPCall:
    """A SIPCall recording the call transfer events and the ends of calls, at 8 kHz."""
    params = {"audio_in_sample_rate": 8000, "audio_out_sample_rate": 8000, **params}
    sip = SIPCall(baresip, **params)
    sip.record(*CALL_TRANSFER_EVENTS, *CALL_END_EVENTS)
    return sip


async def start_call_transfer(sip: SIPCall, **settings) -> tuple[FakeCall, FakeCall]:
    """Receive a call and transfer it; returns the caller's and the target's calls."""
    caller = await sip.dial_in()
    target = await call_target(sip, **settings)
    return caller, target


async def call_target(sip: SIPCall, **settings) -> FakeCall:
    """Transfer the current call; returns the target's call, still ringing."""
    settings = {"toEndPoint": TARGET, **settings}
    assert await sip.transport.sip_call_transfer(settings) is None
    target = sip.call
    await sip.settle()
    return target


async def bridge(sip: SIPCall, target: FakeCall):
    """Have the target answer, and wait until the transport has bridged the two calls."""
    target.fire(Event.CALL_ANSWERED)
    target.establish()
    await wait_until(lambda: sip.recorded("on_call_transfer_answered"), "the bridge")


async def transport_waits_for(target: FakeCall):
    """Wait until the transport waits for the target's call to be set up."""
    # The connection's own watcher waits with no timeout; the transport passes one.
    await wait_until(
        lambda: [r for r in target.requests_to("wait_established") if r.args],
        "the transport to wait for the target's call",
    )


def transfer_data(caller: FakeCall) -> dict:
    """What the call transfer events report about a transfer of ``caller``."""
    return {"sessionId": caller.session_id, "sipCallId": caller.call_id, "toEndPoint": TARGET}


def completion(caller: FakeCall, **fields) -> tuple:
    """The arguments of an ``on_call_transfer_completed`` event."""
    return ({**transfer_data(caller), **fields},)


async def wait_for_completion(sip: SIPCall):
    await wait_until(lambda: sip.recorded("on_call_transfer_completed"), "the transfer to end")


def participant(call: FakeCall) -> dict:
    return {"id": call.session_id, "info": {"userName": call.peer}}


def close_on_hangup(call: FakeCall):
    """Have the stack close ``call`` when it is hung up, as it does once the far end replies."""

    async def close():
        call.close()

    call.on_request("hangup", close)


def ring_tone(call: FakeCall) -> list[bytes]:
    """The chunks of ring tone written to ``call``: sound that is not the hold mixer's."""
    return [w for w in call.audio.writes if any(w) and w != TONE * (len(w) // 2)]


def recorded_names(sip: SIPCall) -> list[str]:
    return [name for name, _ in sip.events]


@pytest.mark.asyncio
async def test_call_transfer_calls_the_target_and_returns_while_it_rings(baresip):
    sip = call_transfer_call(baresip)

    async with sip.running():
        caller, target = await start_call_transfer(sip)
        accounts = len(baresip.accounts)
        await sip.settle()

        (dial,) = baresip.dials
        assert dial.args == (TARGET,)
        assert dial.kwargs == {"headers": None, "video": False}
        assert caller.audio.flushes == 1  # the bot's queued speech is dropped
        assert [r.args for r in target.requests_to("wait_established")] == [()]
        assert caller.requests_to("bridge") == []
        assert sip.events == [("on_call_transfer_initiated", (transfer_data(caller),))]

        # One transfer at a time, whichever method asks.
        busy = "a call transfer is already in progress"
        settings = {"toEndPoint": "sip:1@x.com"}
        assert await sip.transport.sip_call_transfer(settings) == busy
        assert await sip.transport.sip_attended_transfer(settings) == busy
        assert await sip.transport.sip_start_attended_transfer(settings) == busy
        assert await sip.transport.sip_refer(settings) == busy
        assert len(baresip.dials) == 1
        assert len(baresip.accounts) == accounts
        assert caller.requests_to("transfer") == []


@pytest.mark.asyncio
async def test_call_transfer_sends_the_caller_name_and_headers_on_the_targets_call(baresip):
    sip = call_transfer_call(baresip)

    async with sip.running():
        await start_call_transfer(sip, callerName="Support line", sipHeaders={"X-Case": 1234})

    (dial,) = baresip.dials
    assert dial.args == (TARGET,)
    assert dial.kwargs == {
        "headers": {"X-Case": "1234"},
        "video": False,
        "display_name": "Support line",
    }


@pytest.mark.asyncio
async def test_call_transfer_calls_a_phone_number_through_the_trunk(baresip):
    sip = call_transfer_call(baresip, trunk="trunk.example.com")

    async with sip.running():
        await sip.dial_in()
        assert await sip.transport.sip_call_transfer({"toEndPoint": "+15551234567"}) is None

    (dial,) = baresip.dials
    assert dial.args == ("sip:+15551234567@trunk.example.com",)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "settings, expected",
    [
        ({}, "'toEndPoint' is not set"),
        ({"toEndPoint": 15551234567}, "toEndPoint must be a string"),
        ({"toEndPoint": "9196@example.com"}, 'must start with either "sip:" or "+"'),
        ({"toEndPoint": "+15551234567"}, "requires SIPParams.trunk"),
        ({"toEndPoint": "sip:1@x.com", "sessionId": "999"}, "no such session"),
        ({"toEndPoint": "sip:1@x.com", "sipHeaders": {"X-Case": "1\r\n2"}}, "single line"),
        ({"toEndPoint": "sip:1@x.com", "callerName": 7}, "callerName must be a string"),
        ({"toEndPoint": "+15551234567", "callerId": "+15550000000"}, "does not support callerId"),
        ({"toEndPoint": "sip:1@x.com", "extension": "123"}, "does not support extension"),
        (
            {"toEndPoint": "sip:1@x.com", "extension": "1", "waitBeforeExtensionDialSec": 2},
            "does not support extension, waitBeforeExtensionDialSec",
        ),
        (
            {"toEndPoint": "sip:1@x.com", "returnOnFailure": "yes"},
            "returnOnFailure must be true or false",
        ),
    ],
)
async def test_call_transfer_refuses_bad_settings_before_calling(baresip, settings, expected):
    sip = call_transfer_call(baresip)

    async with sip.running():
        caller = await sip.dial_in()
        accounts = len(baresip.accounts)

        assert expected in await sip.transport.sip_call_transfer(settings)
        await sip.settle()

        assert baresip.dials == []
        assert len(baresip.accounts) == accounts
        assert caller.audio.flushes == 0
        assert await sip.transport.sip_end_call_transfer() == NO_CALL_TRANSFER
        assert recorded_names(sip) == []


@pytest.mark.asyncio
async def test_call_transfer_needs_a_session(baresip):
    sip = call_transfer_call(baresip)

    async with sip.running():
        error = await sip.transport.sip_call_transfer({"toEndPoint": TARGET})

    assert error == "Can't transfer SIP call if 'sessionId' is not set"
    assert baresip.dials == []


@pytest.mark.asyncio
async def test_call_transfer_that_cannot_be_placed_leaves_the_callers_call_alone(baresip):
    sip = call_transfer_call(baresip)

    async with sip.running():
        caller = await sip.dial_in()
        baresip.fail_next("dial", ValueError("display_name must not be empty"))

        error = await sip.transport.sip_call_transfer({"toEndPoint": TARGET, "callerName": ""})
        await sip.settle()

        assert error == "display_name must not be empty"
        assert caller.requests_to("hangup") == []
        assert await sip.transport.sip_end_call_transfer() == NO_CALL_TRANSFER
        assert recorded_names(sip) == []  # nothing was placed, so nothing is reported
        frame = audio_frame(b"\x23\x00", 160, 8000)
        await sip.play(frame)
        assert frame.audio in caller.audio.writes  # the bot still speaks to the caller
        await sip.end()

    # The connection made for the target's call was let go.
    assert baresip.runtime.closed


@pytest.mark.asyncio
async def test_call_transfer_bridges_the_two_calls_when_the_target_answers(baresip):
    sip = call_transfer_call(baresip)

    async with sip.running():
        caller, target = await start_call_transfer(sip)

        await bridge(sip, target)
        # A second report of the answer changes nothing.
        target.fire(Event.CALL_ANSWERED)
        await sip.settle()

        (request,) = caller.requests_to("bridge")
        assert request.args == (target,)
        assert [r.args for r in target.requests_to("wait_established")] == [(), (30.0,)]
        assert caller.requests_to("hangup") == []
        assert target.requests_to("hangup") == []
        assert len(sip.recorded("on_call_transfer_answered")) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("first", ["refused", "closed"])
async def test_call_transfer_to_a_target_that_is_not_reached_ends_the_callers_call(baresip, first):
    sip = call_transfer_call(baresip)

    async with sip.running():
        caller, target = await start_call_transfer(sip)

        # The target's call fails, and the stack reports it closing too.
        if first == "refused":
            # The status comes from the failure itself, not from its message.
            target.refuse(CallBusy("call failed: busy", status=486, reason="Busy Here"))
            await wait_for_completion(sip)
            target.close("486 Busy Here")
            expected = completion(
                caller,
                completeStatus="failed",
                errorMsg="call failed: busy",
                sipStatusCode=486,
                sipReasonPhrase="Busy Here",
            )
        else:
            target.close("603 Decline")
            await wait_for_completion(sip)
            target.refuse(CallFailed("603 Decline"))
            expected = completion(
                caller,
                completeStatus="failed",
                errorMsg="603 Decline",
                sipStatusCode=603,
                sipReasonPhrase="Decline",
            )
        await sip.settle()

        assert sip.recorded("on_call_transfer_completed") == [expected]
        assert len(caller.requests_to("hangup")) == 1
        # The caller's call, which the failure ended, is reported as any call's end is.
        caller.close()
        await wait_until(lambda: sip.recorded("on_client_disconnected"), "the call to end")
        assert recorded_names(sip) == [
            "on_call_transfer_initiated",
            "on_call_transfer_completed",
            "on_dialin_stopped",
            "on_participant_left",
            "on_client_disconnected",
        ]
        await sip.end()

    assert baresip.runtime.closed


@pytest.mark.asyncio
async def test_call_transfer_that_cannot_be_bridged_ends_both_calls(baresip):
    sip = call_transfer_call(baresip)

    async with sip.running():
        caller, target = await start_call_transfer(sip)
        caller.fail_next("bridge", BridgeError("a call's audio has not started"))

        target.fire(Event.CALL_ANSWERED)
        target.establish()
        await wait_for_completion(sip)

        assert len(target.requests_to("hangup")) == 1
        assert len(caller.requests_to("hangup")) == 1
        assert sip.recorded("on_call_transfer_completed") == [
            completion(caller, completeStatus="failed", errorMsg="a call's audio has not started")
        ]
        assert sip.recorded("on_call_transfer_answered") == []


@pytest.mark.asyncio
async def test_bridged_call_ends_when_the_target_hangs_up(baresip):
    sip = call_transfer_call(baresip)

    async with sip.running():
        caller, target = await start_call_transfer(sip)
        await bridge(sip, target)

        target.close("bye")
        await wait_for_completion(sip)

        assert len(caller.requests_to("hangup")) == 1
        assert target.requests_to("hangup") == []  # its call is already gone
        assert sip.recorded("on_call_transfer_completed") == [
            completion(caller, completeStatus="completed", endedBy="target")
        ]
        await sip.end()

    assert baresip.runtime.closed


@pytest.mark.asyncio
@pytest.mark.parametrize("bridged", [False, True])
async def test_the_caller_hanging_up_ends_the_targets_call(baresip, bridged):
    sip = call_transfer_call(baresip)

    async with sip.running():
        caller, target = await start_call_transfer(sip)
        if bridged:
            await bridge(sip, target)
        reported = len(sip.events)

        caller.close()
        await wait_for_completion(sip)
        await sip.settle()

        assert len(target.requests_to("hangup")) == 1
        assert caller.requests_to("hangup") == []  # the caller's call is already gone
        if bridged:
            # The bot's call was reported as ended at the bridge.
            assert sip.events[reported:] == [
                (
                    "on_call_transfer_completed",
                    completion(caller, completeStatus="completed", endedBy="caller"),
                )
            ]
        else:
            assert sip.events[reported] == (
                "on_call_transfer_completed",
                completion(caller, completeStatus="failed", errorMsg="the caller hung up"),
            )
            assert recorded_names(sip)[reported + 1 :] == [
                "on_dialin_stopped",
                "on_participant_left",
                "on_client_disconnected",
            ]


@pytest.mark.asyncio
async def test_the_bot_neither_speaks_into_nor_hears_a_call_transfer(baresip):
    sip = call_transfer_call(baresip)

    async with sip.running():
        caller, target = await start_call_transfer(sip)

        frame = audio_frame(b"\x24\x00", 160, 8000)
        await sip.play(frame)
        assert frame.audio not in caller.audio.writes
        assert frame.audio not in target.audio.writes

        caller.audio.receive(b"\x01\x00" * 80)
        target.audio.receive(b"\x02\x00" * 80)
        await wait_until(
            lambda: not caller.audio.received and not target.audio.received,
            "the audio to be dropped",
        )
        assert caller.audio.reads[-1] == AUDIO_IN_DISCARD_BYTES
        assert target.audio.reads[-1] == AUDIO_IN_DISCARD_BYTES
        await sip.settle()
        assert sip.downstream.of_type(InputAudioRawFrame) == []


#
# A call transfer queued behind the bot's speech
#


@pytest.mark.asyncio
async def test_a_queued_call_transfer_starts_after_the_speech_before_it_is_sent(baresip):
    sip = call_transfer_call(baresip)

    with TransportClock().patching() as clock:
        async with sip.running():
            caller = await sip.dial_in()
            caller.audio.tx_buffered = 320  # speech written, not sent yet

            await sip.worker.queue_frame(SIPCallTransferFrame(settings={"toEndPoint": TARGET}))
            await clock.run_for(0.5)
            assert baresip.dials == []

            caller.audio.tx_buffered = 0
            await clock.run_until(lambda: baresip.dials, "the target to be called")
            assert clock.now < AUDIO_OUT_DRAIN_SECS
            await wait_until(lambda: sip.recorded("on_call_transfer_initiated"), "the transfer")

    (dial,) = baresip.dials
    assert dial.args == (TARGET,)


@pytest.mark.asyncio
async def test_a_queued_call_transfer_waits_a_second_at_most_for_the_speech(baresip):
    sip = call_transfer_call(baresip)

    with TransportClock().patching() as clock:
        async with sip.running():
            caller = await sip.dial_in()
            caller.audio.tx_buffered = 320  # speech that never goes out

            # The clock stands still until the transport starts waiting, so the
            # wait is timed from then, however long the frame took to get there.
            sleeps = len(clock.pending("sleep"))
            await sip.worker.queue_frame(SIPCallTransferFrame(settings={"toEndPoint": TARGET}))
            await wait_until(lambda: len(clock.pending("sleep")) > sleeps, "the wait to start")
            started = clock.now

            await clock.run_for(AUDIO_OUT_DRAIN_SECS - 0.1)
            assert baresip.dials == []

            await clock.run_until(lambda: baresip.dials, "the target to be called")
            assert clock.now - started == pytest.approx(AUDIO_OUT_DRAIN_SECS, abs=0.02)


@pytest.mark.asyncio
async def test_a_queued_call_transfer_that_cannot_start_is_an_error(baresip):
    sip = call_transfer_call(baresip)

    async with sip.running():
        await sip.dial_in()
        await sip.worker.queue_frame(SIPCallTransferFrame(settings={"toEndPoint": "9196"}))
        await wait_until(sip.errors, "the error")

    assert sip.errors() == [
        'Unable to transfer SIP call: toEndPoint: 9196 must start with either "sip:" or "+"'
    ]
    assert baresip.dials == []


@pytest.mark.asyncio
async def test_a_queued_call_transfer_does_not_wait_for_a_call_that_stopped_sending(baresip):
    sip = call_transfer_call(baresip)

    with TransportClock().patching() as clock:
        async with sip.running():
            caller = await sip.dial_in()
            # Audio is left in the buffer, but the call no longer sends it.
            caller.audio.tx_buffered = 320
            caller.audio.tx_ready = False

            await sip.worker.queue_frame(SIPCallTransferFrame(settings={"toEndPoint": TARGET}))
            # The clock stands still: the transfer starts without a wait.
            await wait_until(lambda: baresip.dials, "the target to be called")
            assert clock.now == 0


@pytest.mark.asyncio
async def test_a_queued_call_transfer_survives_the_caller_talking_over_the_bot(baresip):
    sip = call_transfer_call(baresip)
    speech = TTSAudioRawFrame(audio=b"\x01\x00" * 4000, sample_rate=8000, num_channels=1)

    with TransportClock().patching() as clock:
        async with sip.running():
            caller = await sip.dial_in()
            # The transmit buffer fills up, so the half-second sentence goes out slowly.
            caller.audio.tx_holds_writes = True
            await sip.worker.queue_frame(speech)
            await sip.worker.queue_frame(SIPCallTransferFrame(settings={"toEndPoint": TARGET}))
            await wait_until(lambda: len(caller.audio.writes) == 5, "the speech to fill the buffer")

            # The caller talks over the bot, while the output waits for the buffer to drain.
            await sip.worker.queue_frame(InterruptionFrame())
            await wait_until(lambda: caller.audio.flushes, "the interruption")
            await clock.run_until(lambda: baresip.dials, "the target to be called")

            assert caller.audio.flushes == 2  # at the interruption, and at the transfer
            assert len(caller.audio.writes) == 6  # the sentence was cut short


#
# What the caller hears while the target rings
#


@pytest.mark.asyncio
@pytest.mark.parametrize("sample_rate", [8000, 11025])
async def test_ring_tone_is_two_seconds_on_and_four_off(baresip, sample_rate):
    sip = call_transfer_call(baresip, audio_out_sample_rate=sample_rate)
    second = sample_rate * 2

    with TransportClock().patching() as clock:
        async with sip.running():
            caller = await sip.dial_in()
            caller.audio.tx_sample_rate = sample_rate
            await call_target(sip)
            await clock.run_until(
                lambda: len(caller.audio.written) >= 7 * second, "seven seconds of ring tone"
            )

    written = caller.audio.written
    heard = [np.frombuffer(written[i * second : (i + 1) * second], np.int16) for i in range(7)]
    # The seventh second carries on with the next cycle.
    assert [bool(np.abs(each).max() > 1000) for each in heard] == [True, True] + [False] * 4 + [
        True
    ]
    assert not np.abs(np.concatenate(heard[2:6])).any()
    # The tone is 440 Hz and 480 Hz, and nothing else.
    spectrum = np.abs(np.fft.rfft(heard[0]))
    assert sorted(int(i) for i in np.argsort(spectrum)[-2:]) == [440, 480]


@pytest.mark.asyncio
async def test_set_hold_music_plays_a_ring_tone_when_asked_and_no_mixer_is_set(baresip):
    sip = call_transfer_call(baresip)
    output = sip.transport.output()
    assert isinstance(output, SIPOutputTransport)

    # Not before the transport has started.
    await output.set_hold_music(True, or_ring_tone=True)

    async with sip.running():
        call = await sip.dial_in()
        await let_the_input_poll(call)
        assert call.audio.writes == []

        await output.set_hold_music(True, or_ring_tone=True)
        await wait_until(lambda: ring_tone(call), "the ring tone")

        await output.set_hold_music(False)
        assert call.audio.flushes == 1  # the tone still queued is dropped
        written = list(call.audio.writes)
        await let_the_input_poll(call)
        assert call.audio.writes == written


@pytest.mark.asyncio
async def test_set_hold_music_plays_the_hold_mixer_rather_than_a_ring_tone(baresip):
    sip = call_transfer_call(baresip, hold_mixer=ToneMixer())
    output = sip.transport.output()
    assert isinstance(output, SIPOutputTransport)

    async with sip.running():
        call = await sip.dial_in()

        await output.set_hold_music(True, or_ring_tone=True)
        await wait_until(lambda: tones(call), "the hold music")

        assert ring_tone(call) == []


@pytest.mark.asyncio
async def test_call_transfer_plays_to_the_caller_only_while_the_target_rings(baresip):
    sip = call_transfer_call(baresip)

    async with sip.running():
        caller, target = await start_call_transfer(sip)
        await wait_until(lambda: ring_tone(caller), "the ring tone")
        at_bridge = []

        async def on_bridge():
            at_bridge.append(caller.audio.flushes)

        caller.on_request("bridge", on_bridge)
        await bridge(sip, target)
        written = list(caller.audio.writes)
        await let_the_input_poll(caller)

        assert at_bridge == [2]  # the ring tone was stopped before the bridge
        assert caller.audio.writes == written
        assert caller.audio.bridged_writes == 0


@pytest.mark.asyncio
async def test_call_transfer_plays_the_hold_mixer_while_the_target_rings(baresip):
    sip = call_transfer_call(baresip, hold_mixer=ToneMixer())

    async with sip.running():
        caller, _ = await start_call_transfer(sip)
        await wait_until(lambda: tones(caller), "the hold music")

        assert ring_tone(caller) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["cannot be placed", "target fails", "caller hangs up"])
async def test_call_transfer_stops_the_sound_when_the_target_is_not_reached(baresip, outcome):
    sip = call_transfer_call(baresip)

    async with sip.running():
        caller = await sip.dial_in()
        if outcome == "cannot be placed":
            baresip.fail_next("dial", RuntimeError("not connected"))
            error = await sip.transport.sip_call_transfer({"toEndPoint": TARGET})
            assert error == "not connected"
        else:
            target = await call_target(sip)
            await wait_until(lambda: ring_tone(caller), "the ring tone")
            if outcome == "target fails":
                target.refuse(CallBusy("486 Busy Here"))
            else:
                caller.close()
            await wait_for_completion(sip)

        if outcome == "caller hangs up":
            # The next call hears nothing.
            call = await sip.dial_in()
            await let_the_input_poll(call)
            assert call.audio.writes == []
        else:
            assert caller.audio.flushes == 2  # at the transfer, and when the sound stopped
            written = list(caller.audio.writes)
            await let_the_input_poll(caller)
            assert caller.audio.writes == written


#
# The events of a call transfer
#


@pytest.mark.asyncio
async def test_call_transfer_reports_each_stage_and_the_bots_call_as_ended(baresip):
    sip = call_transfer_call(baresip)

    async with sip.running():
        caller, target = await start_call_transfer(sip)
        await bridge(sip, target)
        target.close("bye")
        await wait_for_completion(sip)
        # The caller's call, which the transport hung up, closes: it was
        # already reported as ended at the bridge.
        caller.close()
        # The next call on the transport is reported in full again.
        call = await sip.dial_in()
        call.close()
        await wait_until(
            lambda: len(sip.recorded("on_client_disconnected")) == 2, "the next call to end"
        )

    data = transfer_data(caller)
    stopped = {"sessionId": caller.session_id, "sipCallId": caller.call_id, **CALLER}
    stopped |= {"displayName": None, "sipHeaders": {}}
    assert sip.events == [
        ("on_call_transfer_initiated", (data,)),
        # Bridged: the bot's call is reported as ended, the way Daily reports it.
        ("on_dialin_stopped", ({**stopped, "reason": "transferred"},)),
        ("on_participant_left", (participant(caller), "leftCall")),
        ("on_client_disconnected", (participant(caller),)),
        ("on_call_transfer_answered", (data,)),
        (
            "on_call_transfer_completed",
            completion(caller, completeStatus="completed", endedBy="target"),
        ),
        (
            "on_dialin_stopped",
            (
                {
                    **stopped,
                    "sessionId": call.session_id,
                    "sipCallId": call.call_id,
                    "reason": "hangup",
                },
            ),
        ),
        ("on_participant_left", (participant(call), "leftCall")),
        ("on_client_disconnected", (participant(call),)),
    ]


@pytest.mark.asyncio
async def test_call_transfer_reports_a_call_the_bot_placed_as_a_stopped_dialout(baresip):
    sip = call_transfer_call(baresip)

    async with sip.running():
        caller = await sip.dial_out()
        target = await call_target(sip)
        await bridge(sip, target)

    assert sip.recorded("on_dialout_stopped") == [
        (
            {
                "sessionId": caller.session_id,
                "sipCallId": caller.call_id,
                "origin": "sip:1001@example.com",
                "destination": "sip:9196@example.com",
                "reason": "transferred",
            },
        )
    ]
    assert sip.recorded("on_dialin_stopped") == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reason, status, phrase",
    [
        ('486 Busy Here,Q.850;cause=17;text="USER_BUSY"', 486, "Busy Here"),
        ("call failed: 603 Decline", 603, "Decline"),
        ("Connection refused", None, None),
        ("rejected after 2 s", None, None),
    ],
)
async def test_call_transfer_reads_the_sip_status_from_the_targets_close_reason(
    baresip, reason, status, phrase
):
    sip = call_transfer_call(baresip)

    async with sip.running():
        caller, target = await start_call_transfer(sip)
        target.close(reason)
        await wait_for_completion(sip)

    fields = {"completeStatus": "failed", "errorMsg": reason}
    if status is not None:
        fields |= {"sipStatusCode": status, "sipReasonPhrase": phrase}
    assert sip.recorded("on_call_transfer_completed") == [completion(caller, **fields)]


@pytest.mark.asyncio
async def test_call_transfer_returns_to_the_caller_on_failure_when_asked(baresip):
    sip = call_transfer_call(baresip)

    async with sip.running():
        caller, target = await start_call_transfer(sip, returnOnFailure=True)
        await wait_until(lambda: ring_tone(caller), "the ring tone")

        target.refuse(CallFailed("call failed: 603 Decline"))
        await wait_for_completion(sip)

        assert sip.recorded("on_call_transfer_completed") == [
            completion(
                caller,
                completeStatus="failed",
                errorMsg="call failed: 603 Decline",
                sipStatusCode=603,
                sipReasonPhrase="Decline",
            )
        ]
        assert len(target.requests_to("hangup")) == 1
        assert caller.requests_to("hangup") == []
        assert caller.audio.flushes == 2  # the ring tone stopped
        # The bot speaks to and hears the caller again.
        await assert_pipeline_on(sip, caller, target)
        caller.audio.receive(b"\x01\x00" * 80)
        await wait_until(lambda: sip.downstream.of_type(InputAudioRawFrame), "the caller's audio")
        # And can transfer the caller again.
        await call_target(sip)
        assert len(baresip.dials) == 2


#
# DTMF in a call transfer
#


@pytest.mark.asyncio
async def test_bridged_call_forwards_dtmf_both_ways_and_keeps_it_from_the_bot(baresip):
    sip = call_transfer_call(baresip)
    sip.record("on_dtmf_event")

    async with sip.running():
        caller, target = await start_call_transfer(sip)
        await bridge(sip, target)

        caller.press("5")
        await wait_until(lambda: target.requests_to("send_dtmf"), "the digit to reach the target")
        target.press("#")
        await wait_until(lambda: caller.requests_to("send_dtmf"), "the digit to reach the caller")
        await sip.settle()

    assert [r.args for r in target.requests_to("send_dtmf")] == [("5",)]
    assert [r.args for r in caller.requests_to("send_dtmf")] == [("#",)]
    assert sip.recorded("on_dtmf_event") == []
    assert sip.downstream.of_type(InputDTMFFrame) == []


@pytest.mark.asyncio
async def test_digits_pressed_while_the_target_rings_go_nowhere(baresip):
    sip = call_transfer_call(baresip)
    sip.record("on_dtmf_event")

    async with sip.running():
        caller, target = await start_call_transfer(sip)

        caller.press("5")
        target.press("#")
        await sip.settle()
        await sip.settle()

    assert target.requests_to("send_dtmf") == []
    assert caller.requests_to("send_dtmf") == []
    assert sip.recorded("on_dtmf_event") == []
    assert sip.downstream.of_type(InputDTMFFrame) == []


@pytest.mark.asyncio
async def test_forwarded_digits_keep_their_order(baresip):
    sip = call_transfer_call(baresip)
    sent = []
    first_sent = asyncio.Event()

    async with sip.running():
        caller, target = await start_call_transfer(sip)
        await bridge(sip, target)

        async def send():
            # The first digit takes longest to send.
            (digit,) = target.requests_to("send_dtmf")[-1].args
            if digit == "1":
                await first_sent.wait()
            sent.append(digit)

        target.on_request("send_dtmf", send)
        for digit in "123":
            caller.press(digit)
        await wait_until(lambda: target.requests_to("send_dtmf"), "the first digit")
        await sip.settle()
        assert len(target.requests_to("send_dtmf")) == 1  # the others wait their turn

        first_sent.set()
        await wait_until(lambda: len(sent) == 3, "the digits to be sent")

    assert sent == ["1", "2", "3"]


@pytest.mark.asyncio
async def test_a_digit_that_cannot_be_forwarded_does_not_end_the_bridged_call(baresip):
    sip = call_transfer_call(baresip)

    async with sip.running():
        caller, target = await start_call_transfer(sip)
        await bridge(sip, target)
        target.fail_next("send_dtmf", RuntimeError("no active call"))

        with patch("pipecat.utils.base_object.logger") as logger:
            caller.press("5")
            caller.press("6")
            await wait_until(lambda: len(target.requests_to("send_dtmf")) == 2, "both digits")
            await sip.settle()

        assert not logger.error.called  # the failure does not escape
        assert sip.recorded("on_call_transfer_completed") == []
        assert caller.requests_to("hangup") == []
        assert await sip.transport.sip_end_call_transfer() is None
        await wait_for_completion(sip)

    assert [r.args for r in target.requests_to("send_dtmf")] == [("5",), ("6",)]
    assert sip.recorded("on_call_transfer_completed") == [
        completion(caller, completeStatus="completed", endedBy="application")
    ]


#
# How a bridged call ends
#


def test_params_limit_a_transferred_call_to_two_hours_by_default():
    assert SIPParams().call_transfer_max_secs == 7200.0
    assert SIPParams(call_transfer_max_secs=None).call_transfer_max_secs is None


@pytest.mark.asyncio
async def test_bridged_call_ends_at_its_time_limit(baresip):
    sip = call_transfer_call(baresip)

    with (
        TransportClock().patching() as clock,
        patch("pipecat.transports.sip.transport.logger") as logger,
    ):
        async with sip.running():
            caller, target = await start_call_transfer(sip)
            await bridge(sip, target)
            (limit,) = clock.pending("timer")
            assert limit.delay == 7200.0

            clock.advance(7199)
            await sip.settle()
            assert caller.requests_to("hangup") == []

            clock.advance(1)
            await wait_for_completion(sip)

            assert len(target.requests_to("hangup")) == 1
            assert len(caller.requests_to("hangup")) == 1
            assert sip.recorded("on_call_transfer_completed") == [
                completion(caller, completeStatus="completed", endedBy="time_limit")
            ]

    warnings = [c.args[0] for c in logger.warning.call_args_list]
    assert [w for w in warnings if "time limit of 7200.0 s" in w] == [warnings[0]]


@pytest.mark.asyncio
async def test_the_time_limit_counts_from_the_answer_and_is_dropped_with_the_call(baresip):
    sip = call_transfer_call(baresip, call_transfer_max_secs=60)

    with TransportClock().patching() as clock:
        async with sip.running():
            caller, target = await start_call_transfer(sip)
            # A target that rings longer than the limit is not ended by it.
            clock.advance(120)
            await sip.settle()
            assert clock.pending("timer") == []
            assert sip.recorded("on_call_transfer_completed") == []

            await bridge(sip, target)
            (limit,) = clock.pending("timer")
            assert (limit.delay, limit.deadline) == (60, clock.now + 60)

            target.close("bye")
            await wait_for_completion(sip)
            assert clock.pending("timer") == []
            clock.advance(120)
            await sip.settle()

            assert len(caller.requests_to("hangup")) == 1  # by the target's hang-up alone
            assert sip.recorded("on_call_transfer_completed") == [
                completion(caller, completeStatus="completed", endedBy="target")
            ]


@pytest.mark.asyncio
async def test_no_time_limit_when_the_params_set_none(baresip):
    sip = call_transfer_call(baresip, call_transfer_max_secs=None)

    with TransportClock().patching() as clock:
        async with sip.running():
            caller, target = await start_call_transfer(sip)
            await bridge(sip, target)

            assert clock.pending("timer") == []


@pytest.mark.asyncio
async def test_end_call_transfer_hangs_both_calls_up(baresip):
    sip = call_transfer_call(baresip)

    async with sip.running():
        caller, target = await start_call_transfer(sip)
        await bridge(sip, target)

        assert await sip.transport.sip_end_call_transfer() is None
        await wait_for_completion(sip)

        assert len(target.requests_to("hangup")) == 1
        assert len(caller.requests_to("hangup")) == 1
        assert sip.recorded("on_call_transfer_completed") == [
            completion(caller, completeStatus="completed", endedBy="application")
        ]
        assert await sip.transport.sip_end_call_transfer() == NO_CALL_TRANSFER


@pytest.mark.asyncio
async def test_end_call_transfer_calls_off_a_transfer_whose_target_still_rings(baresip):
    sip = call_transfer_call(baresip)

    async with sip.running():
        # Even one that would return the bot to the caller on failure.
        caller, target = await start_call_transfer(sip, returnOnFailure=True)

        assert await sip.transport.sip_end_call_transfer() is None
        await wait_for_completion(sip)

        assert len(target.requests_to("hangup")) == 1
        assert len(caller.requests_to("hangup")) == 1
        assert sip.recorded("on_call_transfer_completed") == [
            completion(
                caller, completeStatus="failed", errorMsg="the application ended the transfer"
            )
        ]


#
# A transferred call outlives the pipeline
#


@pytest.mark.asyncio
async def test_the_pipelines_end_leaves_a_bridged_call_up(baresip):
    sip = call_transfer_call(baresip)
    sip.record("on_before_leave", "on_left")

    async with sip.running():
        caller, target = await start_call_transfer(sip)
        close_on_hangup(caller)
        await bridge(sip, target)
        await sip.end()

    await sip.settle()
    assert caller.requests_to("hangup") == []
    assert target.requests_to("hangup") == []
    assert sip.connection.has_active_call
    assert sip.connection.is_connected
    assert baresip.unregistrations == []
    reported = len(sip.events)

    waiting = asyncio.create_task(wait_for_call_transfers())
    await sip.settle()
    assert not waiting.done()

    # The target hangs up: the call is over and the transport lets go of the connection.
    target.close("bye")
    await asyncio.wait_for(waiting, WAIT_TIMEOUT_SECS)

    assert len(caller.requests_to("hangup")) == 1
    assert not sip.connection.is_connected  # let go by both the input and the output
    assert baresip.unregistrations == ["sip:1001@example.com"]
    assert baresip.runtime.closed
    await wait_until(lambda: sip.recorded("on_left"), "the transport to leave")
    assert sip.events[reported:] == [
        (
            "on_call_transfer_completed",
            completion(caller, completeStatus="completed", endedBy="target"),
        ),
        ("on_before_leave", ()),
        ("on_left", ()),
    ]


@pytest.mark.asyncio
async def test_the_pipelines_end_ends_a_transfer_whose_target_still_rings(baresip):
    sip = call_transfer_call(baresip)

    async with sip.running():
        caller, target = await start_call_transfer(sip)
        await sip.end()
        await wait_for_completion(sip)

    await asyncio.wait_for(wait_for_call_transfers(), WAIT_TIMEOUT_SECS)  # nothing to carry
    assert len(target.requests_to("hangup")) == 1
    assert len(caller.requests_to("hangup")) == 1  # by the transport leaving the call
    assert not sip.connection.is_connected
    assert baresip.runtime.closed
    assert sip.recorded("on_call_transfer_completed") == [
        completion(caller, completeStatus="failed", errorMsg="the transport left the call")
    ]


@pytest.mark.asyncio
async def test_wait_for_call_transfers_returns_at_once_with_nothing_to_wait_for(baresip):
    await asyncio.wait_for(wait_for_call_transfers(), WAIT_TIMEOUT_SECS)


async def carried_call(sip: SIPCall) -> tuple[FakeCall, FakeCall]:
    """Bridge a call transfer and end the pipeline, leaving the call to the transport."""
    async with sip.running():
        caller, target = await start_call_transfer(sip)
        close_on_hangup(caller)
        await bridge(sip, target)
        await sip.end()
    return caller, target


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["signal", "cancel"])
async def test_a_stop_hangs_both_parties_of_a_carried_call_up(baresip, stop):
    sip = call_transfer_call(baresip)
    caller, target = await carried_call(sip)

    waiting = asyncio.create_task(wait_for_call_transfers())
    await sip.settle()
    if stop == "signal":
        os.kill(os.getpid(), signal.SIGTERM)
        await asyncio.wait_for(waiting, WAIT_TIMEOUT_SECS)
    else:
        released = asyncio.Event()

        async def slow_hangup():
            await released.wait()

        target.on_request("hangup", slow_hangup)
        waiting.cancel()
        await wait_until(lambda: target.requests_to("hangup"), "the target's hang-up")
        assert not waiting.done()  # the cancelled wait waits for the hang-ups
        released.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(waiting, WAIT_TIMEOUT_SECS)

    assert len(target.requests_to("hangup")) == 1
    assert len(caller.requests_to("hangup")) == 1
    assert not sip.connection.is_connected
    await wait_for_completion(sip)
    assert sip.recorded("on_call_transfer_completed") == [
        completion(caller, completeStatus="completed", endedBy="shutdown")
    ]
    # The signal handlers are the process's own again.
    assert asyncio.get_running_loop().remove_signal_handler(signal.SIGTERM) is False


@pytest.mark.asyncio
async def test_a_wait_that_does_not_handle_signals_leaves_them_alone(baresip):
    def servers_handler(signum, frame):
        pass

    previous = {
        stop: signal.signal(stop, servers_handler) for stop in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        sip = call_transfer_call(baresip)
        caller, target = await carried_call(sip)

        waiting = asyncio.create_task(wait_for_call_transfers(handle_signals=False))
        await sip.settle()
        assert signal.getsignal(signal.SIGINT) is servers_handler
        assert signal.getsignal(signal.SIGTERM) is servers_handler

        # The server's shutdown cancels the wait, which still hangs both parties up.
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(waiting, WAIT_TIMEOUT_SECS)

        assert len(target.requests_to("hangup")) == 1
        assert len(caller.requests_to("hangup")) == 1
        await wait_for_completion(sip)
        assert sip.recorded("on_call_transfer_completed") == [
            completion(caller, completeStatus="completed", endedBy="shutdown")
        ]
        assert signal.getsignal(signal.SIGINT) is servers_handler
        assert signal.getsignal(signal.SIGTERM) is servers_handler
    finally:
        for stop, handler in previous.items():
            signal.signal(stop, handler)


@pytest.mark.asyncio
async def test_a_carried_call_still_ends_at_its_time_limit(baresip):
    sip = call_transfer_call(baresip, call_transfer_max_secs=60)

    with TransportClock().patching() as clock:
        caller, target = await carried_call(sip)
        clock.advance(60)
        await asyncio.wait_for(wait_for_call_transfers(), WAIT_TIMEOUT_SECS)

    assert len(caller.requests_to("hangup")) == 1
    assert len(target.requests_to("hangup")) == 1
    assert not sip.connection.is_connected
    await wait_for_completion(sip)
    assert sip.recorded("on_call_transfer_completed") == [
        completion(caller, completeStatus="completed", endedBy="time_limit")
    ]


#
# A steered attended transfer completed by bridging
#


@pytest.mark.asyncio
async def test_complete_attended_transfer_by_bridge_connects_the_calls_in_the_transport(baresip):
    sip = transfer_call(baresip, hold_mixer=ToneMixer())
    sip.record(*CALL_TRANSFER_EVENTS, *CALL_END_EVENTS)

    async with sip.running():
        caller, target = await start_transfer(sip)
        await answer(sip, target)
        await sip.transport.sip_brief_attended_transfer()
        await wait_until(lambda: tones(caller), "the hold music")
        flushes = caller.audio.flushes

        assert await sip.transport.sip_complete_attended_transfer(bridge=True) is None
        await wait_until(lambda: sip.recorded("on_call_transfer_answered"), "the bridge")

        (request,) = caller.requests_to("bridge")
        assert request.args == (target,)
        assert caller.requests_to("attended_transfer") == []  # no REFER
        assert target.requests_to("hangup") == []  # the target's call stays up
        assert caller.audio.flushes == flushes + 1  # the hold music stopped before the bridge
        # The bot is out of both calls.
        frame = audio_frame(b"\x25\x00", 160, 8000)
        await sip.play(frame)
        assert frame.audio not in caller.audio.writes
        assert frame.audio not in target.audio.writes
        assert caller.audio.bridged_writes == target.audio.bridged_writes == 0
        # The steered transfer is over.
        assert await sip.transport.sip_cancel_attended_transfer() == NO_TRANSFER

        data = transfer_data(caller)
        stopped = {"sessionId": caller.session_id, "sipCallId": caller.call_id, **CALLER}
        stopped |= {"displayName": None, "sipHeaders": {}, "reason": "transferred"}
        assert sip.events == [
            ("on_attended_transfer_answered", (answered_data(target),)),
            ("on_dialin_stopped", (stopped,)),
            ("on_participant_left", (participant(caller), "leftCall")),
            ("on_client_disconnected", (participant(caller),)),
            ("on_call_transfer_answered", (data,)),
        ]

        # From here it is a bridged call like any other.
        caller.press("5")
        target.press("6")
        await wait_until(lambda: target.requests_to("send_dtmf"), "the digit to reach the target")
        await wait_until(lambda: caller.requests_to("send_dtmf"), "the digit to reach the caller")
        assert [r.args for r in target.requests_to("send_dtmf")] == [("5",)]
        assert [r.args for r in caller.requests_to("send_dtmf")] == [("6",)]
        target.close("bye")
        await wait_for_completion(sip)
        await sip.settle()

        assert len(caller.requests_to("hangup")) == 1
        assert sip.events[5:] == [
            (
                "on_call_transfer_completed",
                completion(caller, completeStatus="completed", endedBy="target"),
            )
        ]
        await sip.end()

    assert baresip.runtime.closed


@pytest.mark.asyncio
async def test_complete_attended_transfer_by_bridge_that_fails_returns_to_the_caller(baresip):
    sip = transfer_call(baresip)
    sip.record(*CALL_TRANSFER_EVENTS)

    async with sip.running():
        caller, target = await start_transfer(sip)
        await answer(sip, target)
        await sip.transport.sip_brief_attended_transfer()
        caller.fail_next("bridge", BridgeError("the two calls' sample rates cannot be converted"))

        error = await sip.transport.sip_complete_attended_transfer(bridge=True)
        await sip.settle()

        assert error == "the two calls' sample rates cannot be converted"
        assert len(target.requests_to("hangup")) == 1
        assert caller.requests_to("resume") == []  # the caller was never put on hold
        assert await sip.transport.sip_end_call_transfer() == NO_CALL_TRANSFER
        assert await sip.transport.sip_cancel_attended_transfer() == NO_TRANSFER
        await assert_pipeline_on(sip, caller, target)
        assert recorded_names(sip) == ["on_attended_transfer_answered"]


@pytest.mark.asyncio
async def test_complete_attended_transfer_by_bridge_needs_an_answered_target(baresip):
    sip = transfer_call(baresip)

    async with sip.running():
        caller, _ = await start_transfer(sip)

        error = await sip.transport.sip_complete_attended_transfer(bridge=True)

        assert error == "the transfer target has not answered"
        assert caller.requests_to("bridge") == []


@pytest.mark.asyncio
async def test_a_slipping_bridge_is_logged_and_not_reported(baresip):
    sip = call_transfer_call(baresip)
    sip.record("on_dialin_warning", "on_dialout_warning")

    def logged(logger, text: str) -> list[str]:
        return [c.args[0] for c in logger.warning.call_args_list if text in c.args[0]]

    with patch("pipecat.transports.sip.transport.logger") as logger:
        async with sip.running():
            caller, target = await start_call_transfer(sip)
            await bridge(sip, target)

            target.warn("tx", "tx: the application is slow")
            caller.warn("bridge", "bridge: audio slipped (4 frames)")
            target.warn("bridge", "bridge: audio slipped (4 frames)")
            await wait_until(lambda: len(logged(logger, "audio slipped")) == 2, "the logs")
            await sip.settle()

            assert sip.recorded("on_dialin_warning") == []
            assert sip.recorded("on_dialout_warning") == []
            assert len(logged(logger, "audio slipped (4 frames)")) == 2
            assert logged(logger, "the application is slow") == []

            # Any other warning on the bot's own call is reported as before.
            caller.warn("tx", "tx: the application is slow")
            await wait_until(lambda: sip.recorded("on_dialin_warning"), "the warning")

    ((warning,),) = sip.recorded("on_dialin_warning")
    assert warning["sessionId"] == caller.session_id
    assert "tx: the application is slow" in warning["errorMsg"]
    assert sip.recorded("on_dialout_warning") == []


#
# Races in a call transfer
#


@pytest.mark.asyncio
async def test_a_target_reported_as_answered_twice_at_once_is_bridged_once(baresip):
    sip = call_transfer_call(baresip)

    async with sip.running():
        caller, target = await start_call_transfer(sip)

        target.fire(Event.CALL_ANSWERED)
        target.fire(Event.CALL_ANSWERED)
        await transport_waits_for(target)
        await sip.settle()
        target.establish()
        await wait_until(lambda: sip.recorded("on_call_transfer_answered"), "the bridge")
        await sip.settle()

        assert len(caller.requests_to("bridge")) == 1
        assert len(sip.recorded("on_call_transfer_answered")) == 1
        # The second answer did not wait for the target's call at all.
        assert [r.args for r in target.requests_to("wait_established")] == [(), (30.0,)]


@pytest.mark.asyncio
async def test_the_caller_hanging_up_while_the_bridge_is_set_up_ends_the_transfer_once(baresip):
    sip = call_transfer_call(baresip)

    async with sip.running():
        caller, target = await start_call_transfer(sip)
        target.fire(Event.CALL_ANSWERED)
        await transport_waits_for(target)

        caller.close()
        await wait_for_completion(sip)
        await wait_until(lambda: sip.recorded("on_client_disconnected"), "the call to end")
        await sip.settle()

        assert caller.requests_to("bridge") == []  # the caller's call is gone
        assert len(target.requests_to("hangup")) == 1
        assert sip.recorded("on_call_transfer_completed") == [
            completion(caller, completeStatus="failed", errorMsg="the caller hung up")
        ]
        assert recorded_names(sip) == [
            "on_call_transfer_initiated",
            "on_call_transfer_completed",
            "on_dialin_stopped",
            "on_participant_left",
            "on_client_disconnected",
        ]


@pytest.mark.asyncio
async def test_a_transfer_that_ends_as_the_targets_call_is_set_up_is_not_bridged(baresip):
    sip = call_transfer_call(baresip)

    async with sip.running():
        caller, target = await start_call_transfer(sip)
        target.fire(Event.CALL_ANSWERED)
        await transport_waits_for(target)

        close_on_hangup(caller)

        # The application ends the transfer just as the target's call finishes setting up.
        target.establish()
        assert await sip.transport.sip_end_call_transfer() is None
        await wait_for_completion(sip)
        await wait_until(lambda: sip.recorded("on_client_disconnected"), "the call to end")
        await sip.settle()

        assert caller.requests_to("bridge") == []
        assert len(caller.requests_to("hangup")) == 1
        assert len(target.requests_to("hangup")) == 1
        assert sip.recorded("on_call_transfer_completed") == [
            completion(
                caller, completeStatus="failed", errorMsg="the application ended the transfer"
            )
        ]
        assert sip.recorded("on_call_transfer_answered") == []


@pytest.mark.asyncio
async def test_a_target_that_answers_and_hangs_up_at_once_fails_the_transfer_once(baresip):
    sip = call_transfer_call(baresip)

    async with sip.running():
        caller, target = await start_call_transfer(sip)
        target.fire(Event.CALL_ANSWERED)
        await transport_waits_for(target)

        target.close("bye")
        await wait_for_completion(sip)
        # The target's call finishes setting up after the transfer has ended.
        target.establish()
        await sip.settle()

        assert caller.requests_to("bridge") == []  # nothing is left to bridge
        assert len(caller.requests_to("hangup")) == 1
        assert sip.recorded("on_call_transfer_completed") == [
            completion(caller, completeStatus="failed", errorMsg="bye")
        ]
        # The bot's call was never reported as ended, so its close is.
        caller.close()
        await wait_until(lambda: sip.recorded("on_client_disconnected"), "the call to end")
        assert recorded_names(sip) == [
            "on_call_transfer_initiated",
            "on_call_transfer_completed",
            "on_dialin_stopped",
            "on_participant_left",
            "on_client_disconnected",
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("other", ["target hangs up", "caller hangs up", "time limit"])
async def test_a_bridged_call_ended_two_ways_at_once_completes_once(baresip, other):
    sip = call_transfer_call(baresip)

    with TransportClock().patching() as clock:
        async with sip.running():
            caller, target = await start_call_transfer(sip)
            await bridge(sip, target)

            close_on_hangup(caller)
            close_on_hangup(target)
            if other == "target hangs up":
                target.close("bye")
            elif other == "caller hangs up":
                caller.close()
            else:
                clock.advance(7200)
            assert await sip.transport.sip_end_call_transfer() is None
            await wait_for_completion(sip)
            await sip.settle()
            await sip.end()

    assert sip.recorded("on_call_transfer_completed") == [
        completion(caller, completeStatus="completed", endedBy="application")
    ]
    assert baresip.runtime.closed
