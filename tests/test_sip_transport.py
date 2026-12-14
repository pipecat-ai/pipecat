#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the SIP transport."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import pytest

# The ``sip`` extra is optional; skip the whole module when baresip-python
# isn't installed, matching CI environments that don't pull it.
pytest.importorskip("baresip")

from pipecat.audio.mixers.base_audio_mixer import BaseAudioMixer  # noqa: E402
from pipecat.frames.frames import (  # noqa: E402
    ClientConnectedFrame,
    ErrorFrame,
    InputAudioRawFrame,
    InputDTMFFrame,
    InterruptionFrame,
    KeypadEntry,
    OutputAudioRawFrame,
    OutputDTMFFrame,
    TTSAudioRawFrame,
)
from pipecat.processors.frame_processor import FrameDirection  # noqa: E402
from pipecat.tests.utils import SleepFrame, run_test  # noqa: E402
from pipecat.transports.base_output import BaseOutputTransport  # noqa: E402
from pipecat.transports.sip.connection import SIPConnection  # noqa: E402
from pipecat.transports.sip.transport import (  # noqa: E402
    SIPCallTransferFrame,
    SIPOutputTransport,
    SIPParams,
    SIPTransport,
)


def make_connection(**kwargs):
    args = dict(user="1001", domain="example.com", password="secret")
    args.update(kwargs)
    connection = SIPConnection(**args)
    connection.connect = AsyncMock()
    connection.disconnect = AsyncMock()
    connection.dial = AsyncMock(return_value="7")
    connection.answer = AsyncMock()
    connection.hangup = AsyncMock()
    connection.send_dtmf = AsyncMock()
    connection.transfer = AsyncMock()
    return connection


def make_transport(connection=None, **params_kwargs):
    connection = connection or make_connection()
    params = SIPParams(audio_in_enabled=True, audio_out_enabled=True, **params_kwargs)
    transport = SIPTransport(connection, params)
    # The transport pushes frames off the input processor; a mock avoids
    # standing up the full frame-processor machinery.
    transport._input = Mock(push_frame=AsyncMock())
    return transport, connection


def record_events(transport, names):
    """Collect (event, args) tuples in emission order."""
    recorded = []
    for name in names:

        def make_handler(event_name):
            async def handler(transport, *args):
                recorded.append((event_name, args))

            return handler

        transport.add_event_handler(name, make_handler(name))
    return recorded


async def settle():
    for _ in range(20):
        await asyncio.sleep(0)


def set_active_call(connection, handle=7, incoming=False):
    connection._call = Mock(handle=handle)
    connection._call_incoming = incoming


OUT_PAYLOAD = {
    "sessionId": "7",
    "sipCallId": "out-abc",
    "direction": "out",
    "origin": "sip:1001@example.com",
    "destination": "sip:9196@example.com",
}

IN_PAYLOAD = {
    "sessionId": "9",
    "sipCallId": "in-abc",
    "direction": "in",
    "sipFrom": "sip:2002@example.com",
    "sipTo": "sip:1001@example.com",
    "displayName": "Bob",
    "sipHeaders": {"X-Case": "42"},
}


def test_params_default_20ms_chunks():
    assert SIPParams().audio_out_10ms_chunks == 2
    assert SIPParams().auto_answer is True
    assert SIPParams().trunk is None


@pytest.mark.asyncio
async def test_start_dialout_returns_session_and_error_pair():
    transport, connection = make_transport()

    session_id, error = await transport.start_dialout({"sipUri": "sip:9196@example.com"})
    assert (session_id, error) == ("7", None)
    connection.dial.assert_awaited_once_with("sip:9196@example.com", headers=None, video=False)

    _, error = await transport.start_dialout({})
    assert error == "settings must include 'sipUri' or 'phoneNumber'"


@pytest.mark.asyncio
async def test_start_dialout_phone_number_uses_trunk():
    transport, connection = make_transport(trunk="trunk.example.com")

    session_id, error = await transport.start_dialout({"phoneNumber": "+15551230000"})
    assert error is None
    connection.dial.assert_awaited_once_with(
        "sip:+15551230000@trunk.example.com", headers=None, video=False
    )

    no_trunk_transport, _ = make_transport()
    _, error = await no_trunk_transport.start_dialout({"phoneNumber": "+15551230000"})
    assert error == "phoneNumber dial-out requires SIPParams.trunk"


@pytest.mark.asyncio
async def test_start_dialout_busy_and_failure_never_raise():
    transport, connection = make_transport()
    set_active_call(connection)
    _, error = await transport.start_dialout({"sipUri": "sip:9196@example.com"})
    assert error == "transport already has an active call"

    transport, connection = make_transport()
    connection.dial = AsyncMock(side_effect=RuntimeError("boom"))
    session_id, error = await transport.start_dialout({"sipUri": "sip:9196@example.com"})
    assert session_id == ""
    assert "boom" in error


@pytest.mark.asyncio
async def test_dialout_event_sequence_and_compound_emission():
    transport, connection = make_transport()
    recorded = record_events(
        transport,
        [
            "on_dialout_connected",
            "on_dialout_answered",
            "on_dialout_stopped",
            "on_first_participant_joined",
            "on_participant_joined",
            "on_client_connected",
            "on_participant_left",
            "on_client_disconnected",
        ],
    )

    await connection._call_event_handler("call_progress", OUT_PAYLOAD)
    await connection._call_event_handler("call_progress", OUT_PAYLOAD)
    await settle()
    assert [name for name, _ in recorded] == ["on_dialout_connected"]
    connected_data = recorded[0][1][0]
    assert connected_data["origin"] == "sip:1001@example.com"
    assert connected_data["destination"] == "sip:9196@example.com"

    await connection._call_event_handler("call_established", OUT_PAYLOAD)
    await settle()
    assert [name for name, _ in recorded] == [
        "on_dialout_connected",
        "on_dialout_answered",
        "on_first_participant_joined",
        "on_participant_joined",
        "on_client_connected",
    ]
    participant = recorded[2][1][0]
    assert participant["id"] == "7"
    assert participant["info"]["userName"] == "sip:9196@example.com"
    transport._input.push_frame.assert_awaited()
    assert isinstance(transport._input.push_frame.await_args.args[0], ClientConnectedFrame)

    closed = dict(OUT_PAYLOAD, reason="hangup", established=True)
    await connection._call_event_handler("call_closed", closed)
    await settle()
    assert [name for name, _ in recorded][5:] == [
        "on_dialout_stopped",
        "on_participant_left",
        "on_client_disconnected",
    ]
    stopped = recorded[5][1][0]
    assert stopped == {
        "sessionId": "7",
        "sipCallId": "out-abc",
        "origin": "sip:1001@example.com",
        "destination": "sip:9196@example.com",
        "reason": "hangup",
    }
    left_args = recorded[6][1]
    assert left_args[1] == "leftCall"


@pytest.mark.asyncio
async def test_dialout_stopped_fires_when_never_established():
    # A dial-out that closes before connect (never established) must still fire
    # on_dialout_stopped, so a bot that tears down on it does not hang; the
    # connected-only pair (participant_left / client_disconnected) stays silent.
    transport, connection = make_transport()
    recorded = record_events(
        transport,
        ["on_dialout_stopped", "on_participant_left", "on_client_disconnected"],
    )

    closed = dict(OUT_PAYLOAD, reason="timeout", established=False)
    await connection._call_event_handler("call_closed", closed)
    await settle()

    assert [name for name, _ in recorded] == ["on_dialout_stopped"]
    stopped = recorded[0][1][0]
    assert stopped["sessionId"] == "7"
    assert stopped["reason"] == "timeout"


@pytest.mark.asyncio
async def test_dialin_flow_auto_answers_and_fires_connected():
    transport, connection = make_transport()
    recorded = record_events(
        transport, ["on_dialin_connected", "on_dialin_stopped", "on_client_connected"]
    )

    await connection._call_event_handler("incoming", IN_PAYLOAD)
    await settle()
    connection.answer.assert_awaited_once_with(video=False)

    await connection._call_event_handler("call_established", IN_PAYLOAD)
    await settle()
    assert recorded[0][0] == "on_dialin_connected"
    assert recorded[0][1][0] == IN_PAYLOAD
    participant = recorded[1][1][0]
    assert participant["info"]["userName"] == "Bob"

    closed = dict(IN_PAYLOAD, reason="hangup", established=True)
    await connection._call_event_handler("call_closed", closed)
    await settle()
    stopped = next(args[0] for name, args in recorded if name == "on_dialin_stopped")
    assert stopped["sessionId"] == "9"
    assert stopped["sipCallId"] == "in-abc"
    assert stopped["reason"] == "hangup"
    assert "direction" not in stopped and "established" not in stopped


@pytest.mark.asyncio
async def test_auto_answer_disabled_leaves_call_ringing():
    transport, connection = make_transport(auto_answer=False)

    await connection._call_event_handler("incoming", IN_PAYLOAD)
    await settle()

    connection.answer.assert_not_awaited()


def test_connection_property_returns_the_connection_given():
    transport, connection = make_transport()

    assert transport.connection is connection


@pytest.mark.asyncio
async def test_video_params_answer_with_video():
    transport, connection = make_transport(video_in_enabled=True)

    await connection._call_event_handler("incoming", IN_PAYLOAD)
    await settle()

    connection.answer.assert_awaited_once_with(video=True)


@pytest.mark.asyncio
async def test_dtmf_event_and_frame_push():
    transport, connection = make_transport()
    set_active_call(connection, handle=9, incoming=True)
    recorded = record_events(transport, ["on_dtmf_event"])

    await connection._call_event_handler("dtmf", SimpleNamespace(digit="5", duration_ms=80), "9")
    await settle()

    assert recorded[0][1][0] == {"sessionId": "9", "tone": "5"}
    frame = transport._input.push_frame.await_args.args[0]
    assert isinstance(frame, InputDTMFFrame)
    assert frame.button.value == "5"


@pytest.mark.asyncio
async def test_sip_info_reaches_the_on_sip_info_handler():
    transport, connection = make_transport()
    set_active_call(connection, handle=9, incoming=True)
    recorded = record_events(transport, ["on_sip_info"])
    data = {"sessionId": "9", "contentType": "application/json", "body": b'{"event":"hold"}'}

    await connection._call_event_handler("info", data)
    await settle()

    assert recorded == [("on_sip_info", (data,))]
    transport._input.push_frame.assert_not_awaited()  # an event only, no frame


@pytest.mark.asyncio
async def test_dtmf_a_to_d_filtered_but_reported():
    transport, connection = make_transport()
    set_active_call(connection, handle=9, incoming=True)
    recorded = record_events(transport, ["on_dtmf_event"])

    await connection._call_event_handler("dtmf", SimpleNamespace(digit="A", duration_ms=80), "9")
    await settle()

    assert recorded[0][1][0]["tone"] == "A"
    transport._input.push_frame.assert_not_awaited()


@pytest.mark.asyncio
async def test_send_dtmf_session_fallback_and_validation():
    transport, connection = make_transport()

    assert await transport.send_dtmf({"tones": "1"}) == "Can't send DTMF if 'sessionId' is not set"

    set_active_call(connection, handle=7)
    transport._dial_out_session_id = "7"
    assert await transport.send_dtmf({}) == "Can't send DTMF if 'tones' is not set"
    assert await transport.send_dtmf({"tones": "12#"}) is None
    connection.send_dtmf.assert_awaited_once_with("12#")


@pytest.mark.asyncio
async def test_send_dtmf_method_validated_against_connection_mode():
    # Default connection mode is rtpevent: telephone-event passes,
    # sip-info is refused with the remedy named.
    transport, connection = make_transport()
    set_active_call(connection, handle=7)
    transport._dial_out_session_id = "7"
    assert await transport.send_dtmf({"tones": "1", "method": "telephone-event"}) is None
    error = await transport.send_dtmf({"tones": "1", "method": "sip-info"})
    assert "dtmf_mode" in error
    assert "unknown DTMF method" in await transport.send_dtmf({"tones": "1", "method": "inband"})

    info_transport, info_connection = make_transport(connection=make_connection(dtmf_mode="info"))
    set_active_call(info_connection, handle=7)
    info_transport._dial_out_session_id = "7"
    assert await info_transport.send_dtmf({"tones": "1", "method": "sip-info"}) is None
    assert "dtmf_mode" in await info_transport.send_dtmf(
        {"tones": "1", "method": "telephone-event"}
    )

    auto_transport, auto_connection = make_transport(connection=make_connection(dtmf_mode="auto"))
    set_active_call(auto_connection, handle=7)
    auto_transport._dial_out_session_id = "7"
    assert await auto_transport.send_dtmf({"tones": "1", "method": "telephone-event"}) is None
    assert await auto_transport.send_dtmf({"tones": "1", "method": "sip-info"}) is None


@pytest.mark.asyncio
async def test_set_hangup_headers_reaches_the_connection_and_reports_errors():
    transport, connection = make_transport()

    # No call yet: the connection refuses, and the transport reports it.
    assert "no active call" in await transport.set_hangup_headers({"X-RouteType": "queue"})

    set_active_call(connection, handle=7)
    connection._answered = True
    call = connection._call
    call.set_hangup_headers = AsyncMock()
    assert await transport.set_hangup_headers({"X-RouteType": "queue"}) is None
    call.set_hangup_headers.assert_awaited_once_with({"X-RouteType": "queue"})

    assert "invalid SIP header name" in await transport.set_hangup_headers({"X Bad": "v"})
    call.set_hangup_headers.assert_awaited_once()

    assert await transport.set_hangup_headers(None) is None
    call.set_hangup_headers.assert_awaited_with(None)


@pytest.mark.asyncio
async def test_sip_refer_sends_refer():
    transport, connection = make_transport()
    set_active_call(connection, handle=7)
    transport._dial_in_session_id = "7"

    assert await transport.sip_refer({}) == "Can't transfer SIP call if 'toEndPoint' is not set"
    assert await transport.sip_refer({"toEndPoint": "sip:9197@example.com"}) is None
    connection.transfer.assert_awaited_once_with("sip:9197@example.com", headers=None)

    connection.transfer = AsyncMock(side_effect=RuntimeError("declined"))
    assert "declined" in await transport.sip_refer({"toEndPoint": "sip:9198@x.com"})


@pytest.mark.asyncio
async def test_sip_refer_passes_sip_headers_to_the_transfer():
    transport, connection = make_transport()
    set_active_call(connection, handle=7)
    transport._dial_in_session_id = "7"
    headers = {"User-to-User": "56a390f3;encoding=hex", "X-Case": "1234"}

    assert (
        await transport.sip_refer({"toEndPoint": "sip:9197@x.com", "sipHeaders": headers}) is None
    )
    connection.transfer.assert_awaited_once_with("sip:9197@x.com", headers=headers)


@pytest.mark.parametrize(
    "sip_headers",
    ["X-Case: 1", ["X-Case"], {"X-Case": None}, {"X Case": "1"}, {"Content-Length": "0"}],
)
@pytest.mark.asyncio
async def test_sip_refer_refuses_malformed_sip_headers(sip_headers):
    transport, connection = make_transport()
    set_active_call(connection, handle=7)
    transport._dial_in_session_id = "7"

    error = await transport.sip_refer({"toEndPoint": "sip:9197@x.com", "sipHeaders": sip_headers})

    assert "SIP header" in error
    connection.transfer.assert_not_awaited()


@pytest.mark.asyncio
async def test_sip_refer_sends_sip_header_values_as_strings():
    transport, connection = make_transport()
    set_active_call(connection, handle=7)
    transport._dial_in_session_id = "7"

    settings = {"toEndPoint": "sip:9197@x.com", "sipHeaders": {"X-Case": 1234}}
    assert await transport.sip_refer(settings) is None
    connection.transfer.assert_awaited_once_with("sip:9197@x.com", headers={"X-Case": "1234"})


@pytest.mark.asyncio
async def test_sip_refer_refuses_headers_in_both_places():
    transport, connection = make_transport()
    set_active_call(connection, handle=7)
    transport._dial_in_session_id = "7"

    error = await transport.sip_refer(
        {"toEndPoint": "sip:9197@x.com?X-A=1", "sipHeaders": {"X-B": "2"}}
    )
    assert "both toEndPoint and sipHeaders" in error
    connection.transfer.assert_not_awaited()

    # Headers in the URI alone still go through untouched, as before.
    assert await transport.sip_refer({"toEndPoint": "sip:9197@x.com?X-A=1"}) is None
    connection.transfer.assert_awaited_once_with("sip:9197@x.com?X-A=1", headers=None)


def _fake_consult():
    consult = Mock()
    consult.connect = AsyncMock()
    consult.dial = AsyncMock()
    consult.wait_established = AsyncMock()
    consult.disconnect = AsyncMock()
    consult.send_dtmf = AsyncMock()
    return consult


@pytest.mark.asyncio
async def test_sip_attended_transfer_dials_consult_then_splices():
    transport, connection = make_transport()
    set_active_call(connection, handle=7)
    transport._dial_in_session_id = "7"
    connection.attended_transfer = AsyncMock()
    consult = _fake_consult()
    connection.consult_connection = Mock(return_value=consult)

    # Bad inputs are refused before any consult leg is placed.
    assert (
        await transport.sip_attended_transfer({})
        == "Can't transfer SIP call if 'toEndPoint' is not set"
    )
    assert (
        await transport.sip_attended_transfer(
            {"sessionId": "999", "toEndPoint": "sip:9196@example.com"}
        )
        == "no such session"
    )
    connection.consult_connection.assert_not_called()

    # Happy path: dial the target, confirm it answered, splice, tear the
    # consult leg down.
    assert await transport.sip_attended_transfer({"toEndPoint": "sip:9196@example.com"}) is None
    consult.connect.assert_awaited_once()
    consult.dial.assert_awaited_once_with("sip:9196@example.com", headers=None)
    consult.wait_established.assert_awaited_once()
    connection.attended_transfer.assert_awaited_once_with(consult)
    consult.disconnect.assert_awaited_once()


@pytest.mark.asyncio
async def test_sip_attended_transfer_sends_sip_headers_on_the_consult_call():
    transport, connection = make_transport()
    set_active_call(connection, handle=7)
    transport._dial_in_session_id = "7"
    connection.attended_transfer = AsyncMock()
    consult = _fake_consult()
    connection.consult_connection = Mock(return_value=consult)

    headers = {"User-to-User": "56a390f3;encoding=hex", "X-Case": "1234"}
    settings = {"toEndPoint": "sip:9196@example.com", "sipHeaders": headers}
    assert await transport.sip_attended_transfer(settings) is None

    consult.dial.assert_awaited_once_with("sip:9196@example.com", headers=headers)
    connection.attended_transfer.assert_awaited_once_with(consult)


@pytest.mark.asyncio
@pytest.mark.parametrize("sip_headers", ["X-Case: 1", {"Call-ID": "abc"}])
async def test_sip_attended_transfer_refuses_malformed_sip_headers(sip_headers):
    transport, connection = make_transport()
    set_active_call(connection, handle=7)
    transport._dial_in_session_id = "7"
    connection.consult_connection = Mock()

    error = await transport.sip_attended_transfer(
        {"toEndPoint": "sip:9196@example.com", "sipHeaders": sip_headers}
    )

    assert "SIP header" in error
    connection.consult_connection.assert_not_called()


@pytest.mark.asyncio
async def test_sip_attended_transfer_failure_cleans_up_and_resumes():
    transport, connection = make_transport()
    set_active_call(connection, handle=7)
    transport._dial_in_session_id = "7"
    connection.attended_transfer = AsyncMock(side_effect=RuntimeError("replaces_unsupported"))
    connection.resume = AsyncMock()
    consult = _fake_consult()
    connection.consult_connection = Mock(return_value=consult)

    error = await transport.sip_attended_transfer({"toEndPoint": "sip:9196@example.com"})

    assert "replaces_unsupported" in error
    consult.disconnect.assert_awaited_once()  # consult leg torn down even on failure
    # A failed splice leaves the active call on hold; it must be resumed.
    connection.resume.assert_awaited_once()


@pytest.mark.asyncio
async def test_sip_attended_transfer_setup_failure_leaves_active_call_alone():
    # A consult leg that never establishes must not touch the active call:
    # the splice never held it, so there is nothing to resume.
    transport, connection = make_transport()
    set_active_call(connection, handle=7)
    transport._dial_in_session_id = "7"
    connection.attended_transfer = AsyncMock()
    connection.resume = AsyncMock()
    consult = _fake_consult()
    consult.wait_established = AsyncMock(side_effect=RuntimeError("no answer"))
    connection.consult_connection = Mock(return_value=consult)

    error = await transport.sip_attended_transfer({"toEndPoint": "sip:9196@example.com"})

    assert "no answer" in error
    connection.attended_transfer.assert_not_awaited()
    connection.resume.assert_not_awaited()
    consult.disconnect.assert_awaited_once()


TRANSFER_EVENTS = ["on_attended_transfer_answered", "on_attended_transfer_failed"]
AGENT_PAYLOAD = {
    "sessionId": "8",
    "sipCallId": "agent-abc",
    "direction": "out",
    "origin": "sip:1001@example.com",
    "destination": "sip:9196@example.com",
}


async def _started_transfer(**settings):
    """A transport in a call, with a steered attended transfer started."""
    transport, connection = make_transport()
    set_active_call(connection, handle=7)
    transport._dial_in_session_id = "7"
    connection.flush_tx = Mock()
    connection.attended_transfer = AsyncMock()
    connection.resume = AsyncMock()
    consult = _fake_consult()
    connection.consult_connection = Mock(return_value=consult)
    events = record_events(transport, TRANSFER_EVENTS)
    settings = {"toEndPoint": "sip:9196@example.com", **settings}
    assert await transport.sip_start_attended_transfer(settings) is None
    return transport, connection, consult, events


@pytest.mark.asyncio
async def test_start_attended_transfer_calls_the_target_and_stays_with_the_caller():
    headers = {"X-Case": "1234"}
    transport, connection, consult, events = await _started_transfer(sipHeaders=headers)

    consult.connect.assert_awaited_once()
    consult.dial.assert_awaited_once_with("sip:9196@example.com", headers=headers)
    consult.wait_established.assert_not_awaited()  # returns while the target rings
    assert transport._media_connection() is connection
    assert events == []

    # One transfer at a time, whichever form asks.
    busy = "an attended transfer is already in progress"
    assert await transport.sip_start_attended_transfer({"toEndPoint": "sip:1@x.com"}) == busy
    assert await transport.sip_attended_transfer({"toEndPoint": "sip:1@x.com"}) == busy
    connection.consult_connection.assert_called_once()


@pytest.mark.asyncio
async def test_start_attended_transfer_refuses_bad_settings_before_calling():
    transport, connection = make_transport()
    set_active_call(connection, handle=7)
    transport._dial_in_session_id = "7"
    connection.consult_connection = Mock()

    start = transport.sip_start_attended_transfer
    assert await start({}) == "Can't transfer SIP call if 'toEndPoint' is not set"
    assert await start({"sessionId": "999", "toEndPoint": "sip:1@x.com"}) == "no such session"
    error = await start({"toEndPoint": "sip:1@x.com", "sipHeaders": {"X-Case": "1\r\n2"}})
    assert "single line of text" in error
    connection.consult_connection.assert_not_called()


@pytest.mark.asyncio
async def test_start_attended_transfer_reports_a_call_that_cannot_be_placed():
    transport, connection = make_transport()
    set_active_call(connection, handle=7)
    transport._dial_in_session_id = "7"
    consult = _fake_consult()
    consult.dial = AsyncMock(side_effect=RuntimeError("not connected"))
    connection.consult_connection = Mock(return_value=consult)

    error = await transport.sip_start_attended_transfer({"toEndPoint": "sip:9196@example.com"})

    assert "not connected" in error
    consult.disconnect.assert_awaited_once()
    assert transport._agent is None


@pytest.mark.asyncio
async def test_attended_transfer_answered_is_reported_once():
    transport, connection, consult, events = await _started_transfer()

    await transport._on_agent_answered(consult, AGENT_PAYLOAD)
    await transport._on_agent_answered(consult, AGENT_PAYLOAD)
    await settle()

    expected = {"sessionId": "8", "sipCallId": "agent-abc", "destination": "sip:9196@example.com"}
    assert events == [("on_attended_transfer_answered", (expected,))]
    assert transport._media_connection() is connection  # the bot chooses when to move


@pytest.mark.asyncio
async def test_brief_attended_transfer_moves_the_pipeline_to_the_target():
    transport, connection, consult, events = await _started_transfer()

    # Valid before the target answers.
    assert await transport.sip_brief_attended_transfer() is None
    assert transport._media_connection() is consult
    assert transport._unheard_connection() is connection
    connection.flush_tx.assert_called_once()  # speech queued for the caller is dropped

    assert await transport.sip_brief_attended_transfer() is None  # already there
    connection.flush_tx.assert_called_once()


@pytest.mark.asyncio
async def test_attended_transfer_steps_need_a_transfer_in_progress():
    transport, connection = make_transport()
    set_active_call(connection, handle=7)

    none = "no attended transfer is in progress"
    assert await transport.sip_brief_attended_transfer() == none
    assert await transport.sip_complete_attended_transfer() == none
    assert await transport.sip_cancel_attended_transfer() == none


@pytest.mark.asyncio
async def test_complete_attended_transfer_connects_the_caller_and_the_target():
    transport, connection, consult, events = await _started_transfer()

    # Not before the target has answered.
    assert (
        await transport.sip_complete_attended_transfer() == "the transfer target has not answered"
    )
    connection.attended_transfer.assert_not_awaited()

    await transport._on_agent_answered(consult, AGENT_PAYLOAD)
    await transport.sip_brief_attended_transfer()

    async def splice(agent):
        # The target's call closes by protocol while the splice runs.
        await transport._on_agent_closed(consult, {**AGENT_PAYLOAD, "reason": "replaced"})

    connection.attended_transfer = AsyncMock(side_effect=splice)
    assert await transport.sip_complete_attended_transfer() is None
    await settle()

    consult.wait_established.assert_awaited_once()  # answered is not yet set up
    connection.attended_transfer.assert_awaited_once_with(consult)
    connection.resume.assert_not_awaited()
    consult.disconnect.assert_awaited_once()
    assert transport._agent is None
    assert transport._media_connection() is connection
    assert [name for name, _ in events] == ["on_attended_transfer_answered"]


@pytest.mark.asyncio
async def test_complete_attended_transfer_refused_returns_to_the_caller():
    transport, connection, consult, events = await _started_transfer()
    await transport._on_agent_answered(consult, AGENT_PAYLOAD)
    await transport.sip_brief_attended_transfer()
    connection.attended_transfer = AsyncMock(side_effect=RuntimeError("501 Not implemented"))

    error = await transport.sip_complete_attended_transfer()
    await settle()

    assert "501 Not implemented" in error
    connection.resume.assert_awaited_once()  # the splice left the caller on hold
    consult.disconnect.assert_awaited_once()
    assert transport._agent is None
    assert transport._media_connection() is connection
    # The returned error is the report; no event repeats it.
    assert [name for name, _ in events] == ["on_attended_transfer_answered"]


@pytest.mark.asyncio
async def test_cancel_attended_transfer_drops_the_target_and_returns_to_the_caller():
    transport, connection, consult, events = await _started_transfer()
    await transport.sip_brief_attended_transfer()

    assert await transport.sip_cancel_attended_transfer() is None
    # The target's call closes because this side hung up: not a failure.
    await transport._on_agent_closed(consult, {**AGENT_PAYLOAD, "reason": "Rejected by user"})
    await settle()

    consult.disconnect.assert_awaited_once()
    assert transport._agent is None
    assert transport._media_connection() is connection
    assert events == []
    # A new transfer can start.
    assert await transport.sip_start_attended_transfer({"toEndPoint": "sip:1@x.com"}) is None


@pytest.mark.asyncio
async def test_attended_transfer_target_not_answering_is_reported():
    transport, connection, consult, events = await _started_transfer()

    failure = {"sessionId": "8", "error": "CallBusy", "message": "486 Busy Here"}
    await transport._on_agent_failed(consult, failure)
    # The stack reports the same call closing afterwards.
    await transport._on_agent_closed(consult, {"sessionId": "8", "reason": "486 Busy Here"})
    await settle()

    expected = {"sessionId": "8", "errorMsg": "486 Busy Here"}
    assert events == [("on_attended_transfer_failed", (expected,))]
    consult.disconnect.assert_awaited_once()
    assert transport._agent is None


@pytest.mark.asyncio
async def test_attended_transfer_target_hanging_up_returns_to_the_caller():
    transport, connection, consult, events = await _started_transfer()
    await transport._on_agent_answered(consult, AGENT_PAYLOAD)
    await transport.sip_brief_attended_transfer()

    await transport._on_agent_closed(consult, {**AGENT_PAYLOAD, "reason": "Connection reset"})
    await settle()

    assert [name for name, _ in events] == [
        "on_attended_transfer_answered",
        "on_attended_transfer_failed",
    ]
    assert events[1][1][0]["errorMsg"] == "Connection reset"
    assert transport._media_connection() is connection
    consult.disconnect.assert_awaited_once()


@pytest.mark.asyncio
async def test_caller_hanging_up_ends_the_call_to_the_transfer_target():
    transport, connection, consult, events = await _started_transfer()
    await transport.sip_brief_attended_transfer()
    stopped = record_events(transport, ["on_dialin_stopped"])

    await transport._on_call_closed(connection, {**IN_PAYLOAD, "reason": "", "established": True})
    await settle()

    consult.disconnect.assert_awaited_once()
    assert transport._agent is None
    assert events == []  # the caller's own close is the report
    assert [name for name, _ in stopped] == ["on_dialin_stopped"]


@pytest.mark.asyncio
async def test_leaving_ends_an_attended_transfer_in_progress():
    transport, connection, consult, events = await _started_transfer()

    await transport._before_leave()

    consult.disconnect.assert_awaited_once()
    assert transport._agent is None


@pytest.mark.asyncio
async def test_hold_music_plays_only_while_the_pipeline_is_with_the_target():
    transport, connection, consult, events = await _started_transfer()
    transport._output = Mock(set_hold_music=AsyncMock())
    hold = transport._output.set_hold_music

    hold.assert_not_awaited()  # the bot is still talking to the caller
    await transport.sip_brief_attended_transfer()
    hold.assert_awaited_once_with(True)

    await transport.sip_cancel_attended_transfer()
    assert [call.args for call in hold.await_args_list] == [(True,), (False,)]

    # A transfer that ends before the pipeline moved never touched the music.
    hold.reset_mock()
    await transport.sip_start_attended_transfer({"toEndPoint": "sip:9196@example.com"})
    await transport._on_agent_failed(consult, {"sessionId": "8", "message": "486 Busy Here"})
    hold.assert_not_awaited()


class _ToneMixer(BaseAudioMixer):
    """A mixer whose sound is a constant sample, so its audio is recognisable."""

    async def start(self, sample_rate: int):
        self.sample_rate = sample_rate

    async def stop(self):
        self.sample_rate = None

    async def process_frame(self, frame):
        pass

    async def mix(self, audio: bytes) -> bytes:
        return b"\x07\x00" * (len(audio) // 2)


def _hold_output(**info):
    transport, connection = make_transport(hold_mixer=_ToneMixer())
    output = SIPOutputTransport(transport, connection, transport._params)
    output._sample_rate = 8000
    connection.write_audio = Mock(side_effect=lambda audio: len(audio))
    # One pass of the sender, then the cancellation that ends it.
    connection.audio_info = Mock(side_effect=[tx_info(**info), asyncio.CancelledError()])
    return output, connection


@pytest.mark.asyncio
async def test_hold_music_tops_up_the_callers_transmit_buffer():
    output, connection = _hold_output(tx_sample_rate=8000)

    with pytest.raises(asyncio.CancelledError):
        await output._send_hold_music()

    # An empty buffer takes 80 ms: four 20 ms chunks of the mixer's sound.
    assert [call.args[0] for call in connection.write_audio.call_args_list] == [
        b"\x07\x00" * 160
    ] * 4

    # A buffer that is already full takes nothing.
    output, connection = _hold_output(tx_sample_rate=8000, tx_buffered=1280)
    with pytest.raises(asyncio.CancelledError):
        await output._send_hold_music()
    connection.write_audio.assert_not_called()


@pytest.mark.asyncio
async def test_hold_music_is_converted_to_the_callers_rate_and_channels():
    output, connection = _hold_output(tx_sample_rate=48000, tx_channels=2)

    with pytest.raises(asyncio.CancelledError):
        await output._send_hold_music()

    written = b"".join(call.args[0] for call in connection.write_audio.call_args_list)
    assert len(written) > 0 and len(written) % 4 == 0
    samples = [written[i : i + 2] for i in range(0, len(written), 2)]
    assert samples[0::2] == samples[1::2]  # mono upmixed to both channels


@pytest.mark.asyncio
async def test_hold_music_waits_for_a_call_that_can_take_audio():
    output, connection = _hold_output(tx_ready=False)

    with pytest.raises(asyncio.CancelledError):
        await output._send_hold_music()

    connection.write_audio.assert_not_called()


@pytest.mark.asyncio
async def test_set_hold_music_starts_and_stops_the_sender():
    transport, connection = make_transport(hold_mixer=_ToneMixer())
    output = SIPOutputTransport(transport, connection, transport._params)
    connection.flush_tx = Mock()
    sender = Mock()
    output.create_task = Mock(return_value=sender)
    output.cancel_task = AsyncMock()

    # Not before the transport has started the mixer.
    await output.set_hold_music(True)
    output.create_task.assert_not_called()

    output._hold_mixer_started = True
    await output.set_hold_music(True)
    await output.set_hold_music(True)
    output.create_task.assert_called_once()
    output.create_task.call_args.args[0].close()  # the coroutine the mock never ran

    await output.set_hold_music(False)
    await output.set_hold_music(False)
    output.cancel_task.assert_awaited_once_with(sender)
    connection.flush_tx.assert_called_once()  # music still queued is dropped

    # No mixer: nothing to play.
    transport, connection = make_transport()
    output = SIPOutputTransport(transport, connection, transport._params)
    output.create_task = Mock()
    await output.set_hold_music(True)
    output.create_task.assert_not_called()


@pytest.mark.asyncio
async def test_transfer_close_reports_transferred_reason():
    # A completed transfer closes the active call; the connection flags it from the
    # call's close cause, so the transport reports reason "transferred" for a bot
    # to tell it apart from a hangup. The internal flag is not leaked downstream.
    transport, connection = make_transport()
    recorded = record_events(transport, ["on_dialin_stopped"])

    closed = dict(IN_PAYLOAD, reason="Call transfered", transferred=True, established=True)
    await connection._call_event_handler("call_closed", closed)
    await settle()

    stopped = recorded[0][1][0]
    assert stopped["reason"] == "transferred"
    assert "transferred" not in stopped  # internal flag, not exposed to the bot


@pytest.mark.asyncio
async def test_hangup_during_transfer_not_reported_as_transferred():
    # A caller hangup racing an in-flight REFER closes with a normal reason (the
    # connection flags only a transferred close cause), so it is reported
    # as the hangup — the pre-set-flag race that mislabeled it is gone.
    transport, connection = make_transport()
    recorded = record_events(transport, ["on_dialin_stopped"])

    closed = dict(IN_PAYLOAD, reason="hangup", established=True)
    await connection._call_event_handler("call_closed", closed)
    await settle()

    stopped = recorded[0][1][0]
    assert stopped["reason"] == "hangup"


def tx_info(**kwargs):
    """An AudioInfo stand-in with a healthy, empty transmit buffer."""
    fields = dict(tx_sample_rate=8000, tx_channels=1, tx_buffered=0, tx_ready=True)
    fields.update(kwargs)
    return SimpleNamespace(**fields)


@pytest.mark.asyncio
async def test_write_audio_frame_resamples_to_call_rate():
    transport, connection = make_transport()
    output = SIPOutputTransport(transport, connection, transport._params)
    connection.audio_info = Mock(return_value=tx_info())
    connection.write_audio = Mock(side_effect=len)

    # Feed a run of 20 ms frames; the QQ resampler produces output from
    # the very first chunk (that near-zero priming is the point of QQ).
    for _ in range(10):
        frame = OutputAudioRawFrame(audio=b"\x01\x00" * 320, sample_rate=16000, num_channels=1)
        assert await output.write_frame(frame) is True

    written = b"".join(c.args[0] for c in connection.write_audio.call_args_list)
    # 200 ms in at 16 kHz -> ~100 ms (3200 bytes) out at 8 kHz.
    assert 2800 <= len(written) <= 3400


@pytest.mark.asyncio
async def test_write_audio_frame_follows_a_change_of_the_call_rate():
    # A renegotiation moves the call from an 8 kHz codec to a 48 kHz one.
    transport, connection = make_transport()
    output = SIPOutputTransport(transport, connection, transport._params)
    connection.audio_info = Mock(return_value=tx_info(tx_sample_rate=8000))
    connection.write_audio = Mock(side_effect=len)
    frame = OutputAudioRawFrame(audio=b"\x01\x00" * 320, sample_rate=16000, num_channels=1)

    for _ in range(5):
        assert await output.write_frame(frame) is True
    connection.write_audio.reset_mock()
    connection.audio_info = Mock(return_value=tx_info(tx_sample_rate=48000))
    for _ in range(5):
        assert await output.write_frame(frame) is True

    written = b"".join(c.args[0] for c in connection.write_audio.call_args_list)
    # 100 ms in at 16 kHz -> ~100 ms (9600 bytes) out at 48 kHz.
    assert 8400 <= len(written) <= 10200


@pytest.mark.asyncio
async def test_write_audio_frame_upmixes_mono_to_call_channels():
    transport, connection = make_transport()
    output = SIPOutputTransport(transport, connection, transport._params)
    connection.audio_info = Mock(return_value=tx_info(tx_sample_rate=48000, tx_channels=2))
    connection.write_audio = Mock(side_effect=len)

    frame = OutputAudioRawFrame(audio=b"\x02\x00\x04\x00", sample_rate=48000, num_channels=1)
    await output.write_frame(frame)

    connection.write_audio.assert_called_once_with(b"\x02\x00\x02\x00\x04\x00\x04\x00")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "out_channels, tx_channels, audio, written",
    [
        (1, 1, b"\x02\x00\x04\x00", b"\x02\x00\x04\x00"),
        (1, 2, b"\x02\x00\x04\x00", b"\x02\x00\x02\x00\x04\x00\x04\x00"),
        (2, 1, b"\x02\x00\x04\x00\x06\x00\x08\x00", b"\x03\x00\x07\x00"),
        (2, 2, b"\x02\x00\x04\x00\x06\x00\x08\x00", b"\x02\x00\x04\x00\x06\x00\x08\x00"),
    ],
)
async def test_write_audio_frame_converts_pipeline_channels_to_call_channels(
    out_channels, tx_channels, audio, written
):
    transport, connection = make_transport(audio_out_channels=out_channels)
    output = SIPOutputTransport(transport, connection, transport._params)
    connection.audio_info = Mock(
        return_value=tx_info(tx_sample_rate=48000, tx_channels=tx_channels)
    )
    connection.write_audio = Mock(side_effect=len)

    frame = OutputAudioRawFrame(audio=audio, sample_rate=48000, num_channels=out_channels)
    assert await output.write_frame(frame) is True

    connection.write_audio.assert_called_once_with(written)


@pytest.mark.asyncio
async def test_write_audio_frame_resamples_two_channels_through_mono():
    transport, connection = make_transport(audio_out_channels=2)
    output = SIPOutputTransport(transport, connection, transport._params)
    connection.audio_info = Mock(return_value=tx_info(tx_sample_rate=48000, tx_channels=2))
    written = bytearray()
    connection.write_audio = Mock(side_effect=lambda b: written.extend(b) or len(b))

    # 100 ms of 16 kHz stereo, both channels alike.
    frame = OutputAudioRawFrame(audio=b"\x10\x00" * 3200, sample_rate=16000, num_channels=2)
    await output.write_frame(frame)
    await output.write_frame(frame)

    # 200 ms of 48 kHz stereo is 9600 frames of 4 bytes, less whatever the
    # resampler still holds; both channels of every frame are equal.
    assert len(written) % 4 == 0
    assert 30000 <= len(written) <= 38400
    samples = np.frombuffer(bytes(written), dtype=np.int16).reshape(-1, 2)
    assert (samples[:, 0] == samples[:, 1]).all()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tx_channels, written",
    [
        (2, b"\x02\x00\x02\x00\x04\x00\x04\x00"),
        (1, b"\x02\x00\x04\x00"),
    ],
)
async def test_write_audio_frame_converts_from_the_frames_own_channel_count(tx_channels, written):
    # The base output transport labels a chunk with its source frame's
    # channel count, so mono TTS audio arrives mono at audio_out_channels=2.
    transport, connection = make_transport(audio_out_channels=2)
    output = SIPOutputTransport(transport, connection, transport._params)
    connection.audio_info = Mock(
        return_value=tx_info(tx_sample_rate=48000, tx_channels=tx_channels)
    )
    connection.write_audio = Mock(side_effect=len)

    mono = OutputAudioRawFrame(audio=b"\x02\x00\x04\x00", sample_rate=48000, num_channels=1)
    assert await output.write_frame(mono) is True

    connection.write_audio.assert_called_once_with(written)


@pytest.mark.asyncio
async def test_mono_tts_and_end_silence_reach_a_two_channel_call():
    # Through the base output transport: a mono TTS frame, then the mono
    # silence the base sends before the pipeline ends.
    transport, connection = make_transport(audio_out_channels=2, audio_out_sample_rate=48000)
    output = SIPOutputTransport(transport, connection, transport._params)
    connection.audio_info = Mock(return_value=tx_info(tx_sample_rate=48000, tx_channels=2))
    written = bytearray()
    connection.write_audio = Mock(side_effect=lambda b: written.extend(b) or len(b))

    # 40 ms of mono fills exactly one output chunk at two channels.
    speech = TTSAudioRawFrame(audio=b"\x02\x00" * 1920, sample_rate=48000, num_channels=1)
    _, up_frames = await run_test(output, frames_to_send=[speech])

    assert not [f for f in up_frames if isinstance(f, ErrorFrame)]
    samples = np.frombuffer(bytes(written), dtype=np.int16).reshape(-1, 2)
    assert (samples[:, 0] == samples[:, 1]).all()
    assert (samples[:1920, 0] == 2).all()
    assert (samples[1920:, 0] == 0).all()
    # The speech, then the base's end-of-call silence, at real-time length.
    assert len(samples) == 1920 + 48000 * output._params.audio_out_end_silence_secs


def test_params_reject_unsupported_channel_counts():
    with pytest.raises(ValueError, match="audio_in_channels"):
        make_transport(audio_in_channels=3)
    with pytest.raises(ValueError, match="audio_out_channels"):
        make_transport(audio_out_channels=0)


@pytest.mark.asyncio
async def test_write_audio_frame_without_ready_call_returns_false():
    transport, connection = make_transport()
    output = SIPOutputTransport(transport, connection, transport._params)
    connection.audio_info = Mock(return_value=None)

    frame = OutputAudioRawFrame(audio=b"\x01\x00" * 320, sample_rate=16000, num_channels=1)
    assert await output.write_frame(frame) is False


@pytest.mark.asyncio
async def test_write_audio_frame_retries_rejected_remainder():
    transport, connection = make_transport()
    output = SIPOutputTransport(transport, connection, transport._params)
    connection.audio_info = Mock(return_value=tx_info())
    # The transmit buffer takes half the first time, the rest on retry.
    connection.write_audio = Mock(side_effect=[320, 320])

    frame = OutputAudioRawFrame(audio=b"\x01\x00" * 320, sample_rate=8000, num_channels=1)
    assert await output.write_frame(frame) is True

    first, second = connection.write_audio.call_args_list
    assert len(first.args[0]) == 640
    assert len(second.args[0]) == 320  # only the rejected remainder


@pytest.mark.asyncio
async def test_write_audio_frame_sleeps_off_excess_buffer():
    transport, connection = make_transport()
    output = SIPOutputTransport(transport, connection, transport._params)
    # 8 kHz mono: high water is 1280 bytes (80 ms); report 3200 buffered.
    connection.audio_info = Mock(return_value=tx_info(tx_buffered=3200))
    connection.write_audio = Mock(side_effect=len)

    frame = OutputAudioRawFrame(audio=b"\x01\x00" * 160, sample_rate=8000, num_channels=1)
    with patch("asyncio.sleep", new=AsyncMock()) as sleep:
        assert await output.write_frame(frame) is True

    # (3200 - 1280) bytes of excess at 16000 bytes/s -> 0.12 s.
    sleep.assert_awaited_once()
    assert sleep.await_args.args[0] == pytest.approx(0.12)


@pytest.mark.asyncio
async def test_write_audio_frame_bails_when_call_dies_mid_retry():
    transport, connection = make_transport()
    output = SIPOutputTransport(transport, connection, transport._params)
    # Ready at first, gone when the rejected remainder re-probes.
    connection.audio_info = Mock(side_effect=[tx_info(), None])
    connection.write_audio = Mock(return_value=0)

    frame = OutputAudioRawFrame(audio=b"\x01\x00" * 160, sample_rate=8000, num_channels=1)
    assert await output.write_frame(frame) is False


@pytest.mark.asyncio
async def test_audio_warning_routed_by_direction():
    # Direction and session id ride on the event itself, captured when
    # the warning fired — the call may already be detached by now.
    transport, connection = make_transport()
    recorded = record_events(transport, ["on_dialin_warning", "on_dialout_warning"])

    await connection._call_event_handler("audio_warning", "rx underrun", "in", "9")
    await settle()
    assert recorded[0][0] == "on_dialin_warning"
    assert recorded[0][1][0] == {"sessionId": "9", "errorMsg": "rx underrun"}

    await connection._call_event_handler("audio_warning", "tx starved", "out", "7")
    await settle()
    assert recorded[1][0] == "on_dialout_warning"


@pytest.mark.asyncio
async def test_interruption_flushes_transmit_buffer():
    connection = make_connection()
    connection.flush_tx = Mock()
    params = SIPParams(audio_out_enabled=True)
    transport = SIPTransport(connection, params)
    output = SIPOutputTransport(transport, connection, params)

    with patch.object(BaseOutputTransport, "process_frame", new=AsyncMock()) as base:
        await output.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)

    connection.flush_tx.assert_called_once()
    base.assert_awaited_once()


@pytest.mark.asyncio
async def test_set_video_direction_never_raises():
    transport, connection = make_transport()

    assert await transport.set_video_direction("sendrecv") == "transport has no active call"

    set_active_call(connection)
    connection.set_video_direction = AsyncMock()
    assert await transport.add_video() is None
    connection.set_video_direction.assert_awaited_with("sendrecv")

    connection.set_video_direction = AsyncMock(side_effect=RuntimeError("retry shortly"))
    error = await transport.remove_video()
    assert error is not None and "retry shortly" in error


@pytest.mark.asyncio
async def test_start_dialout_video_direction_passthrough():
    transport, connection = make_transport()

    await transport.start_dialout({"sipUri": "sip:x@example.com", "video": "inactive"})
    connection.dial.assert_awaited_once_with("sip:x@example.com", headers=None, video="inactive")


@pytest.mark.asyncio
async def test_renegotiation_fires_participant_updated():
    transport, connection = make_transport()
    recorded = record_events(transport, ["on_participant_updated"])

    await connection._call_event_handler("renegotiated", dict(IN_PAYLOAD, sdp="offer"))
    await settle()

    assert recorded and recorded[0][0] == "on_participant_updated"


@pytest.mark.asyncio
async def test_remote_hold_fires_participant_updated():
    transport, connection = make_transport()
    recorded = record_events(transport, ["on_participant_updated"])

    payload = dict(IN_PAYLOAD, on=True)
    await connection._call_event_handler("remote_hold", payload)
    await settle()

    participant = recorded[0][1][0]
    assert participant["media"] == {"onHold": True}


@pytest.mark.asyncio
async def test_dialout_failure_fires_dialout_error():
    transport, connection = make_transport()
    recorded = record_events(transport, ["on_dialout_error"])

    failure = {"sessionId": "7", "error": "CallBusy", "message": "busy here"}
    await connection._call_event_handler("call_failed", failure)
    await settle()

    assert recorded[0][1][0] == {
        "sessionId": "7",
        "errorMsg": "busy here",
        "error": "CallBusy",
    }


@pytest.mark.asyncio
async def test_write_dtmf_without_call_does_not_raise():
    # A DTMF frame can arrive with no active call (queued across a
    # hangup); raising would kill the media sender task for the session.
    transport, connection = make_transport()
    output = transport.output()

    await output.write_frame(OutputDTMFFrame(button=KeypadEntry.ONE))

    connection.send_dtmf.assert_not_awaited()


@pytest.mark.asyncio
async def test_connect_failure_fires_on_error():
    transport, connection = make_transport()
    connection.connect = AsyncMock(side_effect=RuntimeError("401 Unauthorized"))
    recorded = record_events(transport, ["on_error"])
    output = transport.output()

    with patch.object(BaseOutputTransport, "setup", AsyncMock()):
        with pytest.raises(RuntimeError):
            await output.setup(Mock())
    await settle()

    assert recorded[0][1][0] == "401 Unauthorized"


@pytest.mark.asyncio
async def test_receive_audio_pushes_input_frames():
    from pipecat.transports.sip.transport import SIPInputTransport

    transport, connection = make_transport()
    input_transport = SIPInputTransport(transport, connection, transport._params)
    input_transport._streaming = True
    input_transport._sample_rate = 8000  # pipeline rate == call rate: no resampling
    input_transport.push_audio_frame = AsyncMock()
    connection.audio_info = Mock(return_value=SimpleNamespace(rx_sample_rate=8000, rx_channels=1))
    pcm = b"\x01\x00" * 160  # 20 ms at 8 kHz
    # One poll with audio, one empty poll, then cancellation — which
    # must escape the reader untouched.
    connection.read_audio = Mock(side_effect=[pcm, b"", asyncio.CancelledError()])

    with pytest.raises(asyncio.CancelledError):
        await input_transport._receive_audio()

    frame = input_transport.push_audio_frame.await_args.args[0]
    assert isinstance(frame, InputAudioRawFrame)
    assert frame.audio == pcm
    assert frame.sample_rate == 8000
    assert frame.num_channels == 1


@pytest.mark.asyncio
async def test_receive_audio_resamples_to_pipeline_rate():
    from pipecat.transports.sip.transport import SIPInputTransport

    transport, connection = make_transport()
    input_transport = SIPInputTransport(transport, connection, transport._params)
    input_transport._streaming = True
    input_transport._sample_rate = 16000  # call is 8 kHz: upsample
    input_transport.push_audio_frame = AsyncMock()
    connection.audio_info = Mock(return_value=SimpleNamespace(rx_sample_rate=8000, rx_channels=1))
    pcm = b"\x01\x00" * 160
    connection.read_audio = Mock(side_effect=[pcm, pcm, asyncio.CancelledError()])

    with pytest.raises(asyncio.CancelledError):
        await input_transport._receive_audio()

    input_transport.push_audio_frame.assert_awaited()
    frame = input_transport.push_audio_frame.await_args.args[0]
    assert frame.sample_rate == 16000
    assert len(frame.audio) > 0


@pytest.mark.asyncio
async def test_receive_audio_follows_a_change_of_the_call_rate():
    # A renegotiation moves the call from an 8 kHz mono codec to a 48 kHz
    # stereo one; the reader keeps delivering audio.
    from pipecat.transports.sip.transport import SIPInputTransport

    transport, connection = make_transport()
    input_transport = SIPInputTransport(transport, connection, transport._params)
    input_transport._streaming = True
    input_transport._sample_rate = 16000
    input_transport.push_audio_frame = AsyncMock()
    input_transport.push_error = AsyncMock()
    narrow = SimpleNamespace(rx_sample_rate=8000, rx_channels=1)
    wide = SimpleNamespace(rx_sample_rate=48000, rx_channels=2)
    connection.audio_info = Mock(side_effect=[narrow, wide, wide])
    connection.read_audio = Mock(
        side_effect=[b"\x01\x00" * 160, b"\x01\x00" * 1920, asyncio.CancelledError()]
    )

    with pytest.raises(asyncio.CancelledError):
        await input_transport._receive_audio()

    input_transport.push_error.assert_not_awaited()
    frames = [call.args[0] for call in input_transport.push_audio_frame.await_args_list]
    assert len(frames) == 2
    assert all(frame.sample_rate == 16000 and len(frame.audio) > 0 for frame in frames)


def _agent_leg(transport, **info):
    """Give the transport a second call, to a transfer target."""
    agent = Mock()
    agent.audio_info = Mock(return_value=SimpleNamespace(**info))
    agent.read_audio = Mock(return_value=b"")
    agent.write_audio = Mock(side_effect=lambda audio: len(audio))
    transport._agent = agent
    return agent


@pytest.mark.asyncio
async def test_receive_audio_reads_the_call_the_pipeline_is_on():
    from pipecat.transports.sip.transport import AUDIO_IN_DISCARD_BYTES, SIPInputTransport

    transport, connection = make_transport()
    input_transport = SIPInputTransport(transport, connection, transport._params)
    input_transport._streaming = True
    input_transport._sample_rate = 8000
    input_transport.push_audio_frame = AsyncMock()
    caller_info = SimpleNamespace(rx_sample_rate=8000, rx_channels=1)
    connection.audio_info = Mock(return_value=caller_info)
    agent = _agent_leg(transport, rx_sample_rate=8000, rx_channels=1)

    # The pipeline is with the caller: the caller's audio is pushed and the
    # target's is read and dropped.
    connection.read_audio = Mock(side_effect=[b"\x01\x00" * 80, asyncio.CancelledError()])
    with pytest.raises(asyncio.CancelledError):
        await input_transport._receive_audio()
    assert input_transport.push_audio_frame.await_args.args[0].audio == b"\x01\x00" * 80
    agent.read_audio.assert_called_with(AUDIO_IN_DISCARD_BYTES)

    # The pipeline is with the target: the other way round.
    transport._on_agent_leg = True
    input_transport.push_audio_frame.reset_mock()
    connection.read_audio = Mock(return_value=b"\x01\x00" * 80)
    agent.read_audio = Mock(side_effect=[b"\x02\x00" * 80, asyncio.CancelledError()])
    with pytest.raises(asyncio.CancelledError):
        await input_transport._receive_audio()
    assert input_transport.push_audio_frame.await_args.args[0].audio == b"\x02\x00" * 80
    connection.read_audio.assert_called_with(AUDIO_IN_DISCARD_BYTES)


@pytest.mark.asyncio
async def test_write_audio_frame_and_flush_go_to_the_call_the_pipeline_is_on():
    transport, connection = make_transport()
    output = SIPOutputTransport(transport, connection, transport._params)
    connection.audio_info = Mock(return_value=tx_info(tx_sample_rate=8000))
    connection.write_audio = Mock(side_effect=lambda audio: len(audio))
    connection.flush_tx = Mock()
    agent = _agent_leg(transport, **vars(tx_info(tx_sample_rate=8000)))
    frame = OutputAudioRawFrame(audio=b"\x00" * 320, sample_rate=8000, num_channels=1)

    assert await output.write_frame(frame) is True
    connection.write_audio.assert_called_once()
    agent.write_audio.assert_not_called()

    transport._on_agent_leg = True
    assert await output.write_frame(frame) is True
    connection.write_audio.assert_called_once()
    agent.write_audio.assert_called_once_with(b"\x00" * 320)

    with patch.object(BaseOutputTransport, "process_frame", AsyncMock()):
        await output.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
    agent.flush_tx.assert_called_once()
    connection.flush_tx.assert_not_called()


@pytest.mark.asyncio
async def test_receive_audio_downmixes_interleaved_channels():
    from pipecat.transports.sip.transport import SIPInputTransport

    transport, connection = make_transport()
    input_transport = SIPInputTransport(transport, connection, transport._params)
    input_transport._streaming = True
    input_transport._sample_rate = 48000  # pipeline rate == call rate: no resampling
    input_transport.push_audio_frame = AsyncMock()
    connection.audio_info = Mock(return_value=SimpleNamespace(rx_sample_rate=48000, rx_channels=2))
    pcm = b"\x02\x00\x04\x00\x06\x00\x08\x00"  # two interleaved L/R frames
    connection.read_audio = Mock(side_effect=[pcm, asyncio.CancelledError()])

    with pytest.raises(asyncio.CancelledError):
        await input_transport._receive_audio()

    connection.read_audio.assert_called_with(7680)  # 40 ms of 48 kHz stereo
    frame = input_transport.push_audio_frame.await_args.args[0]
    assert frame.audio == b"\x03\x00\x07\x00"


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
    in_channels, rx_channels, pcm, pushed
):
    from pipecat.transports.sip.transport import SIPInputTransport

    transport, connection = make_transport(audio_in_channels=in_channels)
    input_transport = SIPInputTransport(transport, connection, transport._params)
    input_transport._streaming = True
    input_transport._sample_rate = 48000  # pipeline rate == call rate: no resampling
    input_transport.push_audio_frame = AsyncMock()
    connection.audio_info = Mock(
        return_value=SimpleNamespace(rx_sample_rate=48000, rx_channels=rx_channels)
    )
    connection.read_audio = Mock(side_effect=[pcm, asyncio.CancelledError()])

    with pytest.raises(asyncio.CancelledError):
        await input_transport._receive_audio()

    frame = input_transport.push_audio_frame.await_args.args[0]
    assert frame.audio == pushed
    assert frame.num_channels == in_channels


@pytest.mark.asyncio
async def test_receive_audio_resamples_two_channels_through_mono():
    from pipecat.transports.sip.transport import SIPInputTransport

    transport, connection = make_transport(audio_in_channels=2)
    input_transport = SIPInputTransport(transport, connection, transport._params)
    input_transport._streaming = True
    input_transport._sample_rate = 16000  # call is 48 kHz stereo: downsample
    input_transport.push_audio_frame = AsyncMock()
    connection.audio_info = Mock(return_value=SimpleNamespace(rx_sample_rate=48000, rx_channels=2))
    pcm = b"\x10\x00" * 3840  # 40 ms of 48 kHz stereo
    connection.read_audio = Mock(side_effect=[pcm, pcm, pcm, asyncio.CancelledError()])

    with pytest.raises(asyncio.CancelledError):
        await input_transport._receive_audio()

    frames = [c.args[0] for c in input_transport.push_audio_frame.await_args_list]
    assert frames and all(f.num_channels == 2 and f.sample_rate == 16000 for f in frames)
    samples = np.frombuffer(b"".join(f.audio for f in frames), dtype=np.int16).reshape(-1, 2)
    assert (samples[:, 0] == samples[:, 1]).all()


@pytest.mark.asyncio
async def test_receive_audio_surfaces_unexpected_errors():
    from pipecat.transports.sip.transport import SIPInputTransport

    transport, connection = make_transport()
    input_transport = SIPInputTransport(transport, connection, transport._params)
    input_transport._streaming = True
    input_transport.push_error = AsyncMock()
    connection.audio_info = Mock(return_value=SimpleNamespace(rx_sample_rate=8000, rx_channels=1))
    connection.read_audio = Mock(side_effect=RuntimeError("runtime is dead"))

    await input_transport._receive_audio()

    input_transport.push_error.assert_awaited_once()
    assert "runtime is dead" in input_transport.push_error.await_args.args[0]


@pytest.mark.asyncio
async def test_registered_maps_to_dialin_ready_and_before_leave_once():
    transport, connection = make_transport()
    recorded = record_events(transport, ["on_dialin_ready", "on_before_leave"])

    await connection._call_event_handler("registered", "sip:1001@example.com")
    await settle()
    assert recorded[0] == ("on_dialin_ready", ("sip:1001@example.com",))

    await transport._before_leave()
    await transport._before_leave()
    await settle()
    assert [name for name, _ in recorded].count("on_before_leave") == 1


#
# sip_call_transfer: a transfer the transport carries itself
#

TARGET_PAYLOAD = {
    "sessionId": "8",
    "sipCallId": "target-abc",
    "direction": "out",
    "origin": "sip:1001@example.com",
    "destination": "sip:9196@example.com",
}


CALLER_PAYLOAD = {**IN_PAYLOAD, "sessionId": "7"}
TRANSFER = {"sessionId": "7", "sipCallId": "in-abc", "toEndPoint": "sip:9196@example.com"}
CALL_TRANSFER_EVENTS = [
    "on_call_transfer_initiated",
    "on_call_transfer_answered",
    "on_call_transfer_completed",
    "on_dialin_stopped",
    "on_dialout_stopped",
    "on_participant_left",
    "on_client_disconnected",
]


def _in_a_call(**params_kwargs):
    """A transport in a call, with the connection a transfer would use faked."""
    transport, connection = make_transport(**params_kwargs)
    set_active_call(connection, handle=7)
    transport._dial_in_session_id = "7"
    connection.flush_tx = Mock()
    connection.bridge = AsyncMock()
    connection.call_data = Mock(return_value={**CALLER_PAYLOAD, "established": True})
    target = _fake_consult()
    connection.consult_connection = Mock(return_value=target)
    return transport, connection, target


async def _started_call_transfer(**settings):
    """A transport whose call transfer has placed the call to the target."""
    transport, connection, target = _in_a_call()
    settings = {"toEndPoint": "sip:9196@example.com", **settings}
    assert await transport.sip_call_transfer(settings) is None
    return transport, connection, target


async def _bridged_call_transfer():
    transport, connection, target = await _started_call_transfer()
    await transport._on_transfer_target_answered(target, TARGET_PAYLOAD)
    assert transport._transfer.bridged
    return transport, connection, target


@pytest.mark.asyncio
async def test_call_transfer_calls_the_target_and_returns_while_it_rings():
    transport, connection, target = await _started_call_transfer()

    target.connect.assert_awaited_once()
    target.dial.assert_awaited_once_with("sip:9196@example.com", headers=None, display_name=None)
    target.wait_established.assert_not_awaited()
    connection.bridge.assert_not_awaited()
    connection.flush_tx.assert_called_once()  # the bot's queued speech is dropped
    assert not transport._transfer.bridged

    # One transfer at a time, whichever method asks.
    busy = "a call transfer is already in progress"
    again = {"toEndPoint": "sip:1@x.com"}
    assert await transport.sip_call_transfer(again) == busy
    assert await transport.sip_attended_transfer(again) == busy
    assert await transport.sip_start_attended_transfer(again) == busy
    assert await transport.sip_refer(again) == busy
    connection.consult_connection.assert_called_once()


@pytest.mark.asyncio
async def test_call_transfer_sends_the_caller_name_and_headers_on_the_targets_call():
    headers = {"X-Case": "1234"}
    transport, connection, target = await _started_call_transfer(
        callerName="Support line", sipHeaders=headers
    )
    target.dial.assert_awaited_once_with(
        "sip:9196@example.com", headers=headers, display_name="Support line"
    )


@pytest.mark.asyncio
async def test_call_transfer_calls_a_phone_number_through_the_trunk():
    transport, connection, target = _in_a_call(trunk="trunk.example.com")
    assert await transport.sip_call_transfer({"toEndPoint": "+15551234567"}) is None
    target.dial.assert_awaited_once_with(
        "sip:+15551234567@trunk.example.com", headers=None, display_name=None
    )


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
    ],
)
async def test_call_transfer_refuses_bad_settings_before_calling(settings, expected):
    transport, connection, target = _in_a_call()
    assert expected in await transport.sip_call_transfer(settings)
    connection.consult_connection.assert_not_called()
    connection.flush_tx.assert_not_called()
    assert transport._transfer is None


@pytest.mark.asyncio
async def test_call_transfer_that_cannot_be_placed_leaves_the_callers_call_alone():
    transport, connection, target = _in_a_call()
    target.dial = AsyncMock(side_effect=ValueError("display_name must not be empty"))

    error = await transport.sip_call_transfer({"toEndPoint": "sip:9196@x.com", "callerName": ""})

    assert "display_name" in error
    target.disconnect.assert_awaited_once()
    connection.hangup.assert_not_awaited()
    assert transport._transfer is None


@pytest.mark.asyncio
async def test_call_transfer_bridges_the_two_calls_when_the_target_answers():
    transport, connection, target = await _started_call_transfer()

    await transport._on_transfer_target_answered(target, TARGET_PAYLOAD)
    await transport._on_transfer_target_answered(target, TARGET_PAYLOAD)

    target.wait_established.assert_awaited_once()
    connection.bridge.assert_awaited_once_with(target)
    assert transport._transfer.bridged
    connection.hangup.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "event, data",
    [
        ("_on_transfer_target_failed", {"sessionId": "8", "message": "call failed: 486 Busy Here"}),
        ("_on_transfer_target_closed", {**TARGET_PAYLOAD, "reason": "603 Decline"}),
    ],
)
async def test_call_transfer_to_a_target_that_is_not_reached_ends_the_callers_call(event, data):
    transport, connection, target = await _started_call_transfer()

    await getattr(transport, event)(target, data)

    target.disconnect.assert_awaited_once()
    connection.hangup.assert_awaited_once()
    assert transport._transfer is None
    # The target's call reports its end a second way; that is no second failure.
    await transport._on_transfer_target_closed(target, TARGET_PAYLOAD)
    connection.hangup.assert_awaited_once()


@pytest.mark.asyncio
async def test_call_transfer_that_cannot_be_bridged_ends_both_calls():
    transport, connection, target = await _started_call_transfer()
    connection.bridge = AsyncMock(side_effect=RuntimeError("a call's audio has not started"))

    await transport._on_transfer_target_answered(target, TARGET_PAYLOAD)

    target.disconnect.assert_awaited_once()
    connection.hangup.assert_awaited_once()
    assert transport._transfer is None


@pytest.mark.asyncio
async def test_bridged_call_ends_when_the_target_hangs_up():
    transport, connection, target = await _bridged_call_transfer()

    await transport._on_transfer_target_closed(target, {**TARGET_PAYLOAD, "reason": "bye"})

    target.disconnect.assert_awaited_once()
    connection.hangup.assert_awaited_once()
    assert transport._transfer is None


@pytest.mark.asyncio
@pytest.mark.parametrize("bridged", [False, True])
async def test_the_caller_hanging_up_ends_the_targets_call(bridged):
    if bridged:
        transport, connection, target = await _bridged_call_transfer()
    else:
        transport, connection, target = await _started_call_transfer()

    await transport._on_call_closed(connection, {**IN_PAYLOAD, "sessionId": "7"})

    target.disconnect.assert_awaited_once()
    connection.hangup.assert_not_awaited()  # the caller's call is already gone
    assert transport._transfer is None


@pytest.mark.asyncio
async def test_leaving_ends_a_call_transfer_in_progress():
    transport, connection, target = await _bridged_call_transfer()

    await transport._before_leave()

    target.disconnect.assert_awaited_once()
    assert transport._transfer is None


@pytest.mark.asyncio
async def test_the_bot_neither_speaks_into_nor_hears_a_call_transfer():
    from pipecat.transports.sip.transport import AUDIO_IN_DISCARD_BYTES, SIPInputTransport

    transport, connection, target = await _started_call_transfer()
    target.read_audio = Mock(return_value=b"")

    output = SIPOutputTransport(transport, connection, transport._params)
    connection.audio_info = Mock(return_value=tx_info(tx_sample_rate=8000))
    connection.write_audio = Mock(side_effect=lambda audio: len(audio))
    frame = OutputAudioRawFrame(audio=b"\x00" * 320, sample_rate=8000, num_channels=1)
    assert await output.write_frame(frame) is True
    connection.write_audio.assert_not_called()

    input_transport = SIPInputTransport(transport, connection, transport._params)
    input_transport._streaming = True
    input_transport._sample_rate = 8000
    input_transport.push_audio_frame = AsyncMock()
    connection.read_audio = Mock(side_effect=[b"\x01\x00" * 80, asyncio.CancelledError()])
    with pytest.raises(asyncio.CancelledError):
        await input_transport._receive_audio()
    input_transport.push_audio_frame.assert_not_awaited()
    connection.read_audio.assert_called_with(AUDIO_IN_DISCARD_BYTES)
    target.read_audio.assert_called_with(AUDIO_IN_DISCARD_BYTES)


@pytest.mark.asyncio
async def test_a_queued_call_transfer_starts_after_the_speech_before_it_is_sent():
    transport, connection, target = _in_a_call()
    output = SIPOutputTransport(transport, connection, transport._params)
    order = []
    # Two polls find speech still waiting to be sent, the third finds none.
    buffered = iter([320, 160, 0])

    def audio_info():
        left = next(buffered)
        order.append(f"buffered {left}")
        return tx_info(tx_buffered=left)

    connection.audio_info = Mock(side_effect=audio_info)
    target.dial = AsyncMock(side_effect=lambda *args, **kwargs: order.append("dial"))

    await output.write_frame(SIPCallTransferFrame(settings={"toEndPoint": "sip:9196@example.com"}))

    assert order == ["buffered 320", "buffered 160", "buffered 0", "dial"]
    assert transport._transfer is not None


@pytest.mark.asyncio
async def test_a_queued_call_transfer_that_cannot_start_is_an_error():
    transport, connection, target = _in_a_call()
    output = SIPOutputTransport(transport, connection, transport._params)
    output.push_error = AsyncMock()
    connection.audio_info = Mock(return_value=None)

    await output.write_frame(SIPCallTransferFrame(settings={"toEndPoint": "9196"}))

    error = output.push_error.await_args.args[0]
    assert error.startswith("Unable to transfer SIP call: toEndPoint: 9196 must start with")
    assert transport._transfer is None


@pytest.mark.asyncio
async def test_a_queued_call_transfer_does_not_wait_for_a_call_that_stopped_sending():
    transport, connection, target = _in_a_call()
    output = SIPOutputTransport(transport, connection, transport._params)
    # Audio is left in the buffer, but the call no longer sends: no waiting.
    connection.audio_info = Mock(return_value=tx_info(tx_buffered=320, tx_ready=False))

    await output.write_frame(SIPCallTransferFrame(settings={"toEndPoint": "sip:9196@example.com"}))

    connection.audio_info.assert_called_once()
    target.dial.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_queued_call_transfer_survives_the_caller_talking_over_the_bot():
    transport, connection, target = _in_a_call(audio_out_sample_rate=8000)
    # The call's transmit buffer drains in real time, so the speech plays at its own length.
    sent = {"bytes": 0, "at": asyncio.get_running_loop().time()}

    def buffered():
        now = asyncio.get_running_loop().time()
        sent["bytes"] = max(0, sent["bytes"] - int((now - sent["at"]) * 16000))
        sent["at"] = now
        return sent["bytes"]

    def write_audio(pcm):
        sent["bytes"] = buffered() + len(pcm)
        return len(pcm)

    connection.audio_info = Mock(side_effect=lambda: tx_info(tx_buffered=buffered()))
    connection.write_audio = Mock(side_effect=write_audio)
    output = SIPOutputTransport(transport, connection, transport._params)
    speech = TTSAudioRawFrame(audio=b"\x01\x00" * 4000, sample_rate=8000, num_channels=1)
    transfer = SIPCallTransferFrame(settings={"toEndPoint": "sip:9196@example.com"})

    # The caller talks a tenth of a second into the half-second sentence.
    await run_test(
        output,
        frames_to_send=[
            speech,
            transfer,
            SleepFrame(sleep=0.1),
            InterruptionFrame(),
            SleepFrame(sleep=0.6),
        ],
    )

    target.dial.assert_awaited_once()


@pytest.mark.asyncio
async def test_ring_tone_is_two_seconds_on_and_four_off():
    from pipecat.transports.sip.transport import _RingToneMixer

    mixer = _RingToneMixer()
    await mixer.start(8000)
    second = bytes(2 * 8000)
    heard = [np.frombuffer(await mixer.mix(second), dtype=np.int16) for _ in range(7)]

    assert [bool(np.abs(each).max() > 1000) for each in heard] == [True, True] + [False] * 4 + [
        True
    ]
    # The tone is 440 Hz and 480 Hz, and nothing else.
    spectrum = np.abs(np.fft.rfft(heard[0]))
    assert sorted(int(i) for i in np.argsort(spectrum)[-2:]) == [440, 480]
    # A chunk that crosses the end of a cycle carries on with the next one.
    await mixer.start(8000)
    await mixer.mix(bytes(2 * 8000 * 6 - 160))
    assert len(await mixer.mix(bytes(320))) == 320


@pytest.mark.asyncio
async def test_set_hold_music_plays_a_ring_tone_only_when_asked_and_no_mixer_is_set():
    from pipecat.transports.sip.transport import _RingToneMixer

    transport, connection = make_transport()
    output = SIPOutputTransport(transport, connection, transport._params)
    output._sample_rate = 8000
    connection.flush_tx = Mock()
    played = []

    async def play(mixer=None):
        played.append(mixer)
        await asyncio.sleep(3600)

    output._send_hold_music = play
    output.create_task = lambda coroutine: asyncio.ensure_future(coroutine)
    output.cancel_task = AsyncMock(side_effect=lambda task: task.cancel())

    # An attended transfer with no hold_mixer leaves the caller in silence.
    await output.set_hold_music(True)
    assert output._hold_music_task is None

    await output.set_hold_music(True, or_ring_tone=True)
    await asyncio.sleep(0)
    assert isinstance(played[0], _RingToneMixer)
    await output.set_hold_music(False)
    assert output._hold_music_task is None

    # With a hold_mixer the caller hears it, not the ring tone.
    output._hold_mixer = _ToneMixer()
    output._hold_mixer_started = True
    await output.set_hold_music(True, or_ring_tone=True)
    await asyncio.sleep(0)
    assert played[1] is output._hold_mixer
    await output.set_hold_music(False)


@pytest.mark.asyncio
async def test_call_transfer_plays_to_the_caller_only_while_the_target_rings():
    transport, connection, target = _in_a_call()
    transport._output = Mock(set_hold_music=AsyncMock())
    sound = transport._output.set_hold_music

    assert await transport.sip_call_transfer({"toEndPoint": "sip:9196@example.com"}) is None
    sound.assert_awaited_once_with(True, or_ring_tone=True)

    order = []
    sound.side_effect = lambda playing, **kwargs: order.append(f"sound {playing}")
    connection.bridge = AsyncMock(side_effect=lambda other: order.append("bridge"))
    await transport._on_transfer_target_answered(target, TARGET_PAYLOAD)
    assert order == ["sound False", "bridge"]

    # Once bridged there is no sound left to stop.
    await transport._on_transfer_target_closed(target, TARGET_PAYLOAD)
    assert order == ["sound False", "bridge"]


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["cannot be placed", "target fails", "caller hangs up"])
async def test_call_transfer_stops_the_sound_when_the_target_is_not_reached(outcome):
    transport, connection, target = _in_a_call()
    transport._output = Mock(set_hold_music=AsyncMock())
    sound = transport._output.set_hold_music
    if outcome == "cannot be placed":
        target.dial = AsyncMock(side_effect=RuntimeError("not connected"))
        assert "not connected" in await transport.sip_call_transfer({"toEndPoint": "sip:1@x.com"})
    else:
        assert await transport.sip_call_transfer({"toEndPoint": "sip:1@x.com"}) is None
        if outcome == "target fails":
            await transport._on_transfer_target_failed(target, {"message": "486 Busy Here"})
        else:
            await transport._on_call_closed(connection, {**IN_PAYLOAD, "sessionId": "7"})

    assert [call.args[0] for call in sound.await_args_list] == [True, False]


async def _reported(transport, action):
    """The call transfer and call-end events an action makes the transport fire."""
    events = record_events(transport, CALL_TRANSFER_EVENTS)
    await action
    await settle()
    return [(name, args[0]) for name, args in events]


@pytest.mark.asyncio
async def test_call_transfer_reports_each_stage_and_the_bots_call_as_ended():
    transport, connection, target = _in_a_call()
    participant = {"id": "7", "info": {"userName": "Bob"}}
    stopped = {k: v for k, v in CALLER_PAYLOAD.items() if k != "direction"}

    start = transport.sip_call_transfer({"toEndPoint": "sip:9196@example.com"})
    assert await _reported(transport, start) == [("on_call_transfer_initiated", TRANSFER)]

    # Bridged: the bot's call is reported as ended, the way Daily reports it.
    answered = transport._on_transfer_target_answered(target, TARGET_PAYLOAD)
    assert await _reported(transport, answered) == [
        ("on_dialin_stopped", {**stopped, "reason": "transferred"}),
        ("on_participant_left", participant),
        ("on_client_disconnected", participant),
        ("on_call_transfer_answered", TRANSFER),
    ]

    closed = transport._on_transfer_target_closed(target, {**TARGET_PAYLOAD, "reason": "bye"})
    assert await _reported(transport, closed) == [
        (
            "on_call_transfer_completed",
            {**TRANSFER, "completeStatus": "completed", "endedBy": "target"},
        )
    ]

    # The caller's call closing afterwards is not a second end of the bot's call.
    caller_closed = transport._on_call_closed(connection, {**CALLER_PAYLOAD, "established": True})
    assert await _reported(transport, caller_closed) == []
    # The next call on the transport is reported in full again.
    next_closed = transport._on_call_closed(connection, {**CALLER_PAYLOAD, "established": True})
    assert [name for name, _ in await _reported(transport, next_closed)] == [
        "on_dialin_stopped",
        "on_participant_left",
        "on_client_disconnected",
    ]


@pytest.mark.asyncio
async def test_call_transfer_reports_a_call_the_bot_placed_as_a_stopped_dialout():
    transport, connection, target = _in_a_call()
    transport._dial_in_session_id, transport._dial_out_session_id = "", "7"
    connection.call_data = Mock(return_value={**OUT_PAYLOAD, "established": True})
    assert await transport.sip_call_transfer({"toEndPoint": "sip:9196@example.com"}) is None

    answered = transport._on_transfer_target_answered(target, TARGET_PAYLOAD)
    events = await _reported(transport, answered)

    assert events[0][0] == "on_dialout_stopped"
    assert events[0][1]["reason"] == "transferred"
    assert events[0][1]["sessionId"] == "7"


@pytest.mark.asyncio
async def test_call_transfer_reports_who_ended_the_bridged_call():
    transport, connection, target = await _bridged_call_transfer()
    closed = transport._on_call_closed(connection, {**CALLER_PAYLOAD, "established": True})
    assert await _reported(transport, closed) == [
        (
            "on_call_transfer_completed",
            {**TRANSFER, "completeStatus": "completed", "endedBy": "caller"},
        )
    ]

    transport, connection, target = await _bridged_call_transfer()
    assert await _reported(transport, transport._before_leave()) == [
        (
            "on_call_transfer_completed",
            {**TRANSFER, "completeStatus": "completed", "endedBy": "application"},
        )
    ]


@pytest.mark.asyncio
async def test_call_transfer_reports_a_target_that_is_not_reached_as_failed():
    transport, connection, target = await _started_call_transfer()
    busy = {
        "sessionId": "8",
        "error": "CallBusy",
        "message": "call failed: 486 Busy Here",
        "sipStatusCode": 486,
        "sipReasonPhrase": "Busy Here",
    }

    failed = await _reported(transport, transport._on_transfer_target_failed(target, busy))

    assert failed == [
        (
            "on_call_transfer_completed",
            {
                **TRANSFER,
                "completeStatus": "failed",
                "errorMsg": "call failed: 486 Busy Here",
                "sipStatusCode": 486,
                "sipReasonPhrase": "Busy Here",
            },
        )
    ]
    # The caller's call, which the failure ended, is then reported as any call's end is.
    closed = transport._on_call_closed(connection, {**CALLER_PAYLOAD, "established": True})
    assert [name for name, _ in await _reported(transport, closed)] == [
        "on_dialin_stopped",
        "on_participant_left",
        "on_client_disconnected",
    ]


@pytest.mark.asyncio
async def test_call_transfer_reports_a_caller_who_hangs_up_while_the_target_rings():
    transport, connection, target = await _started_call_transfer()

    closed = transport._on_call_closed(connection, {**CALLER_PAYLOAD, "established": True})
    events = await _reported(transport, closed)

    assert events[0] == (
        "on_call_transfer_completed",
        {**TRANSFER, "completeStatus": "failed", "errorMsg": "the caller hung up"},
    )
    assert [name for name, _ in events[1:]] == [
        "on_dialin_stopped",
        "on_participant_left",
        "on_client_disconnected",
    ]


@pytest.mark.asyncio
async def test_call_transfer_that_cannot_be_placed_reports_nothing():
    transport, connection, target = _in_a_call()
    target.dial = AsyncMock(side_effect=RuntimeError("not connected"))
    start = transport.sip_call_transfer({"toEndPoint": "sip:9196@example.com"})
    assert await _reported(transport, start) == []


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
    reason, status, phrase
):
    transport, connection, target = await _started_call_transfer()
    closed = transport._on_transfer_target_closed(target, {**TARGET_PAYLOAD, "reason": reason})
    completed = (await _reported(transport, closed))[0][1]
    assert completed["errorMsg"] == reason
    assert completed.get("sipStatusCode") == status
    assert completed.get("sipReasonPhrase") == phrase


@pytest.mark.asyncio
async def test_call_transfer_returns_to_the_caller_on_failure_when_asked():
    transport, connection, target = await _started_call_transfer(returnOnFailure=True)
    transport._output = Mock(set_hold_music=AsyncMock())

    failed = transport._on_transfer_target_failed(target, {"message": "call failed: 603 Decline"})
    events = await _reported(transport, failed)

    target.disconnect.assert_awaited_once()
    connection.hangup.assert_not_awaited()
    transport._output.set_hold_music.assert_awaited_once_with(False, or_ring_tone=True)
    assert transport._transfer is None  # the bot hears and speaks to the caller again
    assert events == [
        (
            "on_call_transfer_completed",
            {
                **TRANSFER,
                "completeStatus": "failed",
                "errorMsg": "call failed: 603 Decline",
                "sipStatusCode": 603,
                "sipReasonPhrase": "Decline",
            },
        )
    ]
    # The bot can transfer the caller again.
    assert await transport.sip_call_transfer({"toEndPoint": "sip:9196@example.com"}) is None


@pytest.mark.asyncio
async def test_call_transfer_refuses_a_return_on_failure_that_is_not_a_boolean():
    transport, connection, target = _in_a_call()
    error = await transport.sip_call_transfer(
        {"toEndPoint": "sip:1@x.com", "returnOnFailure": "yes"}
    )
    assert error == "returnOnFailure must be true or false"


@pytest.mark.asyncio
async def test_bridged_call_forwards_dtmf_both_ways_and_keeps_it_from_the_bot():
    transport, connection, target = await _bridged_call_transfer()
    events = record_events(transport, ["on_dtmf_event"])

    await transport._on_dtmf(connection, SimpleNamespace(digit="5", duration_ms=100), "7")
    target.send_dtmf.assert_awaited_once_with("5")

    await transport._on_transfer_target_dtmf(
        target, SimpleNamespace(digit="#", duration_ms=100), "8"
    )
    connection.send_dtmf.assert_awaited_once_with("#")

    await settle()
    assert events == []
    transport._input.push_frame.assert_not_awaited()


@pytest.mark.asyncio
async def test_digits_pressed_while_the_target_rings_go_nowhere():
    transport, connection, target = await _started_call_transfer()

    await transport._on_dtmf(connection, SimpleNamespace(digit="5", duration_ms=100), "7")
    await transport._on_transfer_target_dtmf(
        target, SimpleNamespace(digit="#", duration_ms=100), "8"
    )

    target.send_dtmf.assert_not_awaited()
    connection.send_dtmf.assert_not_awaited()
    transport._input.push_frame.assert_not_awaited()


@pytest.mark.asyncio
async def test_forwarded_digits_keep_their_order():
    transport, connection, target = await _bridged_call_transfer()
    sent = []

    async def slow_send(digit):
        # The first digit takes longest to send.
        await asyncio.sleep(0.03 if digit == "1" else 0)
        sent.append(digit)

    target.send_dtmf = AsyncMock(side_effect=slow_send)
    await asyncio.gather(
        *(
            transport._on_dtmf(connection, SimpleNamespace(digit=d, duration_ms=100), "7")
            for d in "123"
        )
    )
    assert sent == ["1", "2", "3"]


@pytest.mark.asyncio
async def test_a_digit_that_cannot_be_forwarded_does_not_end_the_bridged_call():
    transport, connection, target = await _bridged_call_transfer()
    target.send_dtmf = AsyncMock(side_effect=RuntimeError("no active call"))
    await transport._on_dtmf(connection, SimpleNamespace(digit="5", duration_ms=100), "7")
    assert transport._transfer.bridged


def test_params_limit_a_transferred_call_to_two_hours_by_default():
    assert SIPParams().call_transfer_max_secs == 7200.0
    assert SIPParams(call_transfer_max_secs=None).call_transfer_max_secs is None


@pytest.mark.asyncio
async def test_bridged_call_ends_at_its_time_limit():
    transport, connection, target = _in_a_call(call_transfer_max_secs=0.05)
    assert await transport.sip_call_transfer({"toEndPoint": "sip:9196@example.com"}) is None
    events = record_events(transport, ["on_call_transfer_completed"])
    await transport._on_transfer_target_answered(target, TARGET_PAYLOAD)
    connection.hangup.assert_not_awaited()

    await asyncio.sleep(0.15)

    target.disconnect.assert_awaited_once()
    connection.hangup.assert_awaited_once()
    assert events[0][1][0]["endedBy"] == "time_limit"
    assert transport._transfer is None


@pytest.mark.asyncio
async def test_the_time_limit_counts_from_the_answer_and_is_dropped_with_the_call():
    transport, connection, target = _in_a_call(call_transfer_max_secs=0.05)
    assert await transport.sip_call_transfer({"toEndPoint": "sip:9196@example.com"}) is None
    transfer = transport._transfer
    # A target that rings longer than the limit is not ended by it.
    await asyncio.sleep(0.1)
    assert transport._transfer is transfer and transfer.limit is None

    await transport._on_transfer_target_answered(target, TARGET_PAYLOAD)
    await transport._on_transfer_target_closed(target, TARGET_PAYLOAD)
    assert transfer.limit.cancelled()
    await asyncio.sleep(0.1)
    connection.hangup.assert_awaited_once()  # by the target's hang-up alone


@pytest.mark.asyncio
async def test_no_time_limit_when_the_params_set_none():
    transport, connection, target = _in_a_call(call_transfer_max_secs=None)
    assert await transport.sip_call_transfer({"toEndPoint": "sip:9196@example.com"}) is None
    await transport._on_transfer_target_answered(target, TARGET_PAYLOAD)
    assert transport._transfer.limit is None


@pytest.mark.asyncio
async def test_end_call_transfer_hangs_both_calls_up():
    transport, connection, target = await _bridged_call_transfer()
    events = record_events(transport, ["on_call_transfer_completed"])

    assert await transport.sip_end_call_transfer() is None
    await settle()

    target.disconnect.assert_awaited_once()
    connection.hangup.assert_awaited_once()
    assert events[0][1][0] == {**TRANSFER, "completeStatus": "completed", "endedBy": "application"}
    assert await transport.sip_end_call_transfer() == "no call transfer is in progress"


@pytest.mark.asyncio
async def test_end_call_transfer_calls_off_a_transfer_whose_target_still_rings():
    # Even one that would return the bot to the caller on failure.
    transport, connection, target = await _started_call_transfer(returnOnFailure=True)
    events = record_events(transport, ["on_call_transfer_completed"])

    assert await transport.sip_end_call_transfer() is None
    await settle()

    target.disconnect.assert_awaited_once()
    connection.hangup.assert_awaited_once()
    assert events[0][1][0]["completeStatus"] == "failed"
    assert events[0][1][0]["errorMsg"] == "the application ended the transfer"


#
# A transferred call outlives the pipeline
#


@pytest.fixture
def no_carried_calls():
    from pipecat.transports.sip import transport as sip_transport

    sip_transport._CARRIED.clear()
    yield sip_transport._CARRIED
    sip_transport._CARRIED.clear()


def _processors(transport, connection):
    from pipecat.transports.sip.transport import SIPInputTransport

    return (
        SIPInputTransport(transport, connection, transport._params),
        SIPOutputTransport(transport, connection, transport._params),
    )


@pytest.mark.asyncio
async def test_the_pipelines_end_leaves_a_bridged_call_up(no_carried_calls):
    from pipecat.transports.sip.transport import wait_for_call_transfers

    transport, connection, target = await _bridged_call_transfer()
    events = record_events(transport, ["on_before_leave", "on_call_transfer_completed"])
    input_transport, output = _processors(transport, connection)

    # Each processor shuts down twice: when the pipeline stops and when it is cleaned up.
    for processor in (input_transport, output, input_transport, output):
        await processor._teardown()

    connection.disconnect.assert_not_awaited()
    connection.hangup.assert_not_awaited()
    target.disconnect.assert_not_awaited()
    assert transport._transfer.bridged and transport in no_carried_calls
    assert events == []

    waiting = asyncio.ensure_future(wait_for_call_transfers())
    await settle()
    assert not waiting.done()

    # The target hangs up: the call is over and the transport lets go of the connection.
    await transport._on_transfer_target_closed(target, {**TARGET_PAYLOAD, "reason": "bye"})
    await asyncio.wait_for(waiting, 1)

    connection.hangup.assert_awaited_once()
    assert connection.disconnect.await_count == 2  # once for each processor
    assert [name for name, _ in events] == ["on_call_transfer_completed", "on_before_leave"]
    assert not no_carried_calls and transport._carrying is None

    # What the pipeline's cleanup does afterwards changes nothing.
    await output._teardown()
    assert [name for name, _ in events] == ["on_call_transfer_completed", "on_before_leave"]


@pytest.mark.asyncio
async def test_the_pipelines_end_ends_a_transfer_whose_target_still_rings(no_carried_calls):
    transport, connection, target = await _started_call_transfer()
    events = record_events(transport, ["on_call_transfer_completed"])
    input_transport, output = _processors(transport, connection)

    await input_transport._teardown()
    await output._teardown()
    await settle()

    target.disconnect.assert_awaited_once()
    assert connection.disconnect.await_count == 2
    assert events[0][1][0]["completeStatus"] == "failed"
    assert not no_carried_calls


@pytest.mark.asyncio
async def test_wait_for_call_transfers_returns_at_once_with_nothing_to_wait_for(no_carried_calls):
    from pipecat.transports.sip.transport import wait_for_call_transfers

    await asyncio.wait_for(wait_for_call_transfers(), 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["signal", "cancel"])
async def test_a_stop_hangs_both_parties_of_a_carried_call_up(no_carried_calls, stop):
    import os
    import signal

    from pipecat.transports.sip.transport import wait_for_call_transfers

    transport, connection, target = await _bridged_call_transfer()
    events = record_events(transport, ["on_call_transfer_completed"])
    input_transport, output = _processors(transport, connection)
    await input_transport._teardown()
    await output._teardown()

    waiting = asyncio.ensure_future(wait_for_call_transfers())
    await settle()
    if stop == "signal":
        os.kill(os.getpid(), signal.SIGTERM)
        await asyncio.wait_for(waiting, 1)
    else:
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(waiting, 1)

    target.disconnect.assert_awaited_once()
    connection.hangup.assert_awaited_once()
    assert connection.disconnect.await_count == 2
    await settle()
    assert events[0][1][0] == {**TRANSFER, "completeStatus": "completed", "endedBy": "shutdown"}
    assert not no_carried_calls
    # The signal handlers are the process's own again.
    assert asyncio.get_running_loop().remove_signal_handler(signal.SIGTERM) is False


@pytest.mark.asyncio
async def test_a_wait_that_does_not_handle_signals_leaves_them_alone(no_carried_calls):
    import signal

    from pipecat.transports.sip.transport import wait_for_call_transfers

    def servers_handler(signum, frame):
        pass

    previous = {
        stop: signal.signal(stop, servers_handler) for stop in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        transport, connection, target = await _bridged_call_transfer()
        events = record_events(transport, ["on_call_transfer_completed"])
        input_transport, output = _processors(transport, connection)
        await input_transport._teardown()
        await output._teardown()

        waiting = asyncio.ensure_future(wait_for_call_transfers(handle_signals=False))
        await settle()
        assert signal.getsignal(signal.SIGINT) is servers_handler
        assert signal.getsignal(signal.SIGTERM) is servers_handler

        # The server's shutdown cancels the wait, which still hangs both parties up.
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(waiting, 1)

        target.disconnect.assert_awaited_once()
        connection.hangup.assert_awaited_once()
        await settle()
        assert events[0][1][0] == {**TRANSFER, "completeStatus": "completed", "endedBy": "shutdown"}
        assert signal.getsignal(signal.SIGINT) is servers_handler
        assert signal.getsignal(signal.SIGTERM) is servers_handler
    finally:
        for stop, handler in previous.items():
            signal.signal(stop, handler)


@pytest.mark.asyncio
async def test_a_carried_call_still_ends_at_its_time_limit(no_carried_calls):
    from pipecat.transports.sip.transport import wait_for_call_transfers

    transport, connection, target = _in_a_call(call_transfer_max_secs=0.1)
    assert await transport.sip_call_transfer({"toEndPoint": "sip:9196@example.com"}) is None
    await transport._on_transfer_target_answered(target, TARGET_PAYLOAD)
    input_transport, output = _processors(transport, connection)
    await input_transport._teardown()
    await output._teardown()

    await asyncio.wait_for(wait_for_call_transfers(), 1)

    connection.hangup.assert_awaited_once()
    assert connection.disconnect.await_count == 2


#
# A steered attended transfer completed by bridging
#


async def _answered_steered_transfer():
    transport, connection, consult, events = await _started_transfer()
    connection.bridge = AsyncMock()
    connection.hangup = AsyncMock()
    connection.call_data = Mock(return_value={**CALLER_PAYLOAD, "established": True})
    consult.send_dtmf = AsyncMock()
    await transport._on_agent_answered(consult, AGENT_PAYLOAD)
    return transport, connection, consult


@pytest.mark.asyncio
async def test_complete_attended_transfer_by_bridge_connects_the_calls_in_the_transport():
    transport, connection, consult = await _answered_steered_transfer()
    transport._output = Mock(set_hold_music=AsyncMock())
    await transport.sip_brief_attended_transfer()
    events = record_events(transport, CALL_TRANSFER_EVENTS + ["on_attended_transfer_failed"])

    assert await transport.sip_complete_attended_transfer(bridge=True) is None
    await settle()

    connection.bridge.assert_awaited_once_with(consult)
    connection.attended_transfer.assert_not_awaited()  # no REFER
    consult.disconnect.assert_not_awaited()  # the target's call stays up
    assert transport._output.set_hold_music.await_args_list[-1].args == (False,)
    # The steered transfer is over and the transport carries a bridged call.
    assert transport._agent is None and transport._media_connection() is connection
    assert transport._transfer.bridged and transport._transfer.target is consult
    assert [name for name, _ in events] == [
        "on_dialin_stopped",
        "on_participant_left",
        "on_client_disconnected",
        "on_call_transfer_answered",
    ]
    assert events[0][1][0]["reason"] == "transferred"
    assert events[3][1][0] == TRANSFER

    # From here it is a bridged call like any other.
    await transport._on_dtmf(connection, SimpleNamespace(digit="5", duration_ms=100), "7")
    consult.send_dtmf.assert_awaited_once_with("5")
    await transport._on_transfer_target_closed(consult, {**AGENT_PAYLOAD, "reason": "bye"})
    await settle()
    consult.disconnect.assert_awaited_once()
    connection.hangup.assert_awaited_once()
    assert events[-1] == (
        "on_call_transfer_completed",
        ({**TRANSFER, "completeStatus": "completed", "endedBy": "target"},),
    )
    assert "on_attended_transfer_failed" not in [name for name, _ in events]


@pytest.mark.asyncio
async def test_complete_attended_transfer_by_bridge_that_fails_returns_to_the_caller():
    transport, connection, consult = await _answered_steered_transfer()
    connection.bridge = AsyncMock(side_effect=RuntimeError("the calls cannot be converted"))
    await transport.sip_brief_attended_transfer()

    error = await transport.sip_complete_attended_transfer(bridge=True)

    assert "cannot be converted" in error
    consult.disconnect.assert_awaited_once()
    connection.resume.assert_not_awaited()  # the caller was never put on hold
    assert transport._transfer is None and transport._agent is None
    assert transport._media_connection() is connection


@pytest.mark.asyncio
async def test_complete_attended_transfer_by_bridge_needs_an_answered_target():
    transport, connection, consult, events = await _started_transfer()
    connection.bridge = AsyncMock()
    error = await transport.sip_complete_attended_transfer(bridge=True)
    assert error == "the transfer target has not answered"
    connection.bridge.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_slipping_bridge_is_logged_and_not_reported():
    from loguru import logger

    transport, connection, target = await _bridged_call_transfer()
    events = record_events(transport, ["on_dialin_warning", "on_dialout_warning"])
    lines = []
    sink = logger.add(lambda message: lines.append(str(message)), level="WARNING")
    slipped = SimpleNamespace(direction="bridge", message="bridge: audio slipped (4 frames)")
    starved = SimpleNamespace(direction="tx", message="tx: the application is slow")
    try:
        await transport._on_audio_warning(connection, slipped, "in", "7")
        await transport._on_transfer_target_audio_warning(target, slipped, "out", "8")
        await transport._on_transfer_target_audio_warning(target, starved, "out", "8")
        await settle()
    finally:
        logger.remove(sink)

    assert events == []
    assert len(lines) == 2 and all("audio slipped (4 frames)" in line for line in lines)

    # Any other warning on the bot's own call is reported as before.
    await transport._on_audio_warning(connection, starved, "in", "7")
    await settle()
    assert [name for name, _ in events] == ["on_dialin_warning"]


@pytest.mark.asyncio
async def test_a_target_reported_as_answered_twice_at_once_is_bridged_once():
    transport, connection, target = await _started_call_transfer()
    events = record_events(transport, ["on_call_transfer_answered"])
    setting_up = asyncio.Event()
    target.wait_established = AsyncMock(side_effect=setting_up.wait)

    first = asyncio.ensure_future(transport._on_transfer_target_answered(target, TARGET_PAYLOAD))
    second = asyncio.ensure_future(transport._on_transfer_target_answered(target, TARGET_PAYLOAD))
    await settle()
    setting_up.set()
    await asyncio.gather(first, second)
    await settle()

    connection.bridge.assert_awaited_once_with(target)
    assert len(events) == 1


#
# Races in a call transfer
#


async def _completions(transport, connection, target, *actions):
    """Run actions at once; return the completed events and settle."""
    events = record_events(transport, ["on_call_transfer_completed"])
    await asyncio.gather(*actions)
    await settle()
    return [args[0] for _, args in events]


@pytest.mark.asyncio
async def test_the_caller_hanging_up_while_the_bridge_is_set_up_ends_the_transfer_once():
    transport, connection, target = await _started_call_transfer()
    setting_up = asyncio.Event()
    target.wait_established = AsyncMock(side_effect=setting_up.wait)
    events = record_events(transport, CALL_TRANSFER_EVENTS)

    answering = asyncio.ensure_future(
        transport._on_transfer_target_answered(target, TARGET_PAYLOAD)
    )
    await settle()
    await transport._on_call_closed(connection, {**CALLER_PAYLOAD, "established": True})
    setting_up.set()
    await answering
    await settle()

    connection.bridge.assert_not_awaited()  # the caller's call is gone
    names = [name for name, _ in events]
    assert names.count("on_call_transfer_completed") == 1
    assert "on_call_transfer_answered" not in names
    assert names.count("on_dialin_stopped") == 1
    target.disconnect.assert_awaited_once()
    assert transport._transfer is None


@pytest.mark.asyncio
async def test_a_target_that_answers_and_hangs_up_at_once_fails_the_transfer_once():
    transport, connection, target = await _started_call_transfer()
    setting_up = asyncio.Event()
    target.wait_established = AsyncMock(side_effect=setting_up.wait)

    answering = asyncio.ensure_future(
        transport._on_transfer_target_answered(target, TARGET_PAYLOAD)
    )
    await settle()
    completed = await _completions(
        transport,
        connection,
        target,
        transport._on_transfer_target_closed(target, {**TARGET_PAYLOAD, "reason": "bye"}),
    )
    setting_up.set()
    await answering
    await settle()

    assert [c["completeStatus"] for c in completed] == ["failed"]
    connection.bridge.assert_not_awaited()  # nothing is left to bridge
    connection.hangup.assert_awaited_once()
    assert transport._transfer is None and not transport._call_end_reported


@pytest.mark.asyncio
@pytest.mark.parametrize("other", ["target hangs up", "caller hangs up", "time limit", "leave"])
async def test_a_bridged_call_ended_two_ways_at_once_completes_once(other):
    transport, connection, target = await _bridged_call_transfer()
    transfer = transport._transfer
    second = {
        "target hangs up": lambda: transport._on_transfer_target_closed(target, TARGET_PAYLOAD),
        "caller hangs up": lambda: transport._on_call_closed(
            connection, {**CALLER_PAYLOAD, "established": True}
        ),
        "time limit": lambda: transport._end_call_transfer(
            transfer, hang_up_caller=True, ended_by="time_limit"
        ),
        "leave": lambda: transport._before_leave(),
    }[other]

    completed = await _completions(
        transport, connection, target, transport.sip_end_call_transfer(), second()
    )

    assert len(completed) == 1 and completed[0]["completeStatus"] == "completed"
    target.disconnect.assert_awaited_once()
    assert transport._transfer is None and transfer.over.is_set()
