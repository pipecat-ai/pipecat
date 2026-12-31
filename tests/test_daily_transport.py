#
# Copyright (c) 2024–2025, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the Daily transport."""

import asyncio
import threading
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pipecat import version as pipecat_version
from pipecat.audio.dtmf.types import KeypadEntry
from pipecat.frames.frames import (
    BotConnectedFrame,
    InputDTMFFrame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
    STTMetadataFrame,
)
from pipecat.pipeline.worker import WorkerParams
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.services.stt_latency import DEEPGRAM_TTFS_P99
from pipecat.transports.daily.transport import DailyOutputDTMFFrame
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.daily_transport_helpers import ROOM_URL, WAIT_TIMEOUT_SECS, DailyCall, wait_until

DISCONNECTED = f"Disconnected from {ROOM_URL}; app messages will not be sent"


def _make_client_session(
    *, status: int = 200, body: str = "", error: Exception | None = None
) -> tuple[MagicMock, MagicMock]:
    """An aiohttp ``ClientSession`` factory result, and the session it opens."""
    response = MagicMock(status=status)
    response.text = AsyncMock(return_value=body)
    response.__aenter__ = AsyncMock(return_value=response)
    response.__aexit__ = AsyncMock(return_value=None)

    session = MagicMock()
    if error:
        session.post.side_effect = error
    else:
        session.post.return_value = response

    context = MagicMock()
    context.__aenter__ = AsyncMock(return_value=session)
    context.__aexit__ = AsyncMock(return_value=None)
    return context, session


def _dialin_call() -> DailyCall:
    return DailyCall(
        api_key="test-api-key",
        dialin_settings={"call_id": "test-call", "call_domain": "test-domain"},
    )


def _patch_client_session(context: MagicMock):
    return patch("pipecat.transports.daily.transport.aiohttp.ClientSession", return_value=context)


def _message(n: int) -> OutputTransportMessageUrgentFrame:
    return OutputTransportMessageUrgentFrame(message={"n": n})


def _signalling(event: str) -> dict:
    return {"connection": "signalling", "event": event}


@pytest.mark.asyncio
async def test_joining_pushes_stt_metadata_after_bot_connected_when_transcription_starts():
    daily = DailyCall(transcription_enabled=True)

    async with daily.running():
        await wait_until(lambda: daily.downstream.of_type(STTMetadataFrame), "STT metadata")

    assert len(daily.call_client.calls_to("start_transcription")) == 1
    types = [type(frame) for frame in daily.downstream.frames]
    assert types.index(BotConnectedFrame) < types.index(STTMetadataFrame)
    (frame,) = daily.downstream.of_type(STTMetadataFrame)
    assert frame.service_name == daily.transport.input().name
    assert frame.ttfs_p99_latency == DEEPGRAM_TTFS_P99


@pytest.mark.asyncio
async def test_joining_skips_stt_metadata_when_transcription_fails():
    daily = DailyCall(transcription_enabled=True)
    daily.call_client.respond("start_transcription", ("some error",))

    async with daily.running():
        await wait_until(daily.errors, "the transcription error")

    assert daily.errors() == ["Unable to start transcription: some error"]
    assert len(daily.downstream.of_type(BotConnectedFrame)) == 1
    assert not daily.downstream.of_type(STTMetadataFrame)


@pytest.mark.asyncio
async def test_joining_skips_stt_metadata_when_transcription_disabled():
    daily = DailyCall()

    async with daily.running():
        await daily.send()

    assert not daily.call_client.calls_to("start_transcription")
    assert len(daily.downstream.of_type(BotConnectedFrame)) == 1
    assert not daily.downstream.of_type(STTMetadataFrame)


@pytest.mark.asyncio
async def test_dialin_ready_reports_http_error_and_ready_event():
    daily = _dialin_call()
    daily.record("on_dialin_ready")
    context, _ = _make_client_session(status=503, body="service unavailable")

    with _patch_client_session(context):
        async with daily.running():
            await daily.fire("on_dialin_ready", "sip:test@example.com")
            await wait_until(lambda: daily.recorded("on_dialin_ready"), "on_dialin_ready")

    assert daily.errors() == [
        "Unable to handle dialin-ready event (status: 503, error: service unavailable)"
    ]
    assert daily.recorded("on_dialin_ready") == [("sip:test@example.com",)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "data",
    [
        "sip:test@example.com",
        {"provider": "signalwire", "sipEndpoint": "sip:test@example.com"},
    ],
)
async def test_dialin_ready_accepts_string_and_mapping(data):
    daily = _dialin_call()
    daily.record("on_dialin_ready")
    context, session = _make_client_session()

    with _patch_client_session(context):
        async with daily.running():
            await daily.fire("on_dialin_ready", data)
            await wait_until(lambda: daily.recorded("on_dialin_ready"), "on_dialin_ready")

    assert session.post.call_args.kwargs["json"]["sipUri"] == "sip:test@example.com"
    assert daily.recorded("on_dialin_ready") == [("sip:test@example.com",)]
    assert daily.errors() == []


@pytest.mark.asyncio
async def test_dialin_ready_reports_missing_sip_endpoint():
    daily = _dialin_call()
    daily.record("on_dialin_ready")
    context, session = _make_client_session()

    with _patch_client_session(context):
        async with daily.running():
            await daily.fire("on_dialin_ready", {"provider": "signalwire"})
            await daily.settle()

    session.post.assert_not_called()
    assert daily.recorded("on_dialin_ready") == []
    assert daily.errors() == ["Dial-in ready event has no SIP endpoint: {'provider': 'signalwire'}"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error, expected",
    [
        (
            TimeoutError(),
            "Timeout handling dialin-ready event "
            "(https://api.daily.co/v1/dialin/pinlessCallUpdate)",
        ),
        (
            RuntimeError("connection failed"),
            "Error handling dialin-ready event "
            "(https://api.daily.co/v1/dialin/pinlessCallUpdate): connection failed",
        ),
    ],
)
async def test_dialin_ready_reports_failed_update(error, expected):
    daily = _dialin_call()
    context, _ = _make_client_session(error=error)

    with _patch_client_session(context):
        async with daily.running():
            await daily.fire("on_dialin_ready", "sip:test@example.com")
            await wait_until(daily.errors, "the dial-in error")

    assert daily.errors() == [expected]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "dial_out, dial_in, expected",
    [
        (None, "dial-in-session", "dial-in-session"),
        ("dial-out-session", "dial-in-session", "dial-out-session"),
    ],
    ids=["dial_in", "dial_out_first"],
)
async def test_send_dtmf_uses_the_current_session(dial_out, dial_in, expected):
    daily = DailyCall()

    async with daily.running():
        if dial_out:
            await daily.fire("on_dialout_connected", {"sessionId": dial_out})
        await daily.fire("on_dialin_connected", {"sessionId": dial_in})
        error = await daily.transport.send_dtmf({"tones": "1"})

    assert error is None
    (call,) = daily.call_client.calls_to("send_dtmf")
    assert call.args[0]["sessionId"] == expected


@pytest.mark.asyncio
async def test_sip_refer_keeps_explicit_session_id():
    daily = DailyCall()

    async with daily.running():
        await daily.fire("on_dialout_connected", {"sessionId": "dial-out-session"})
        error = await daily.transport.sip_refer(
            {"sessionId": "explicit-session", "toEndPoint": "sip:agent@example.com"}
        )

    assert error is None
    (call,) = daily.call_client.calls_to("sip_refer")
    assert call.args[0]["sessionId"] == "explicit-session"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method, settings, expected",
    [
        ("send_dtmf", {"tones": "1"}, "Can't send DTMF if 'sessionId' is not set"),
        (
            "sip_refer",
            {"toEndPoint": "sip:agent@example.com"},
            "Can't perform SIP REFER if 'sessionId' is not set",
        ),
        (
            "sip_call_transfer",
            {"toEndPoint": "+15551234567"},
            "Can't transfer SIP call if 'sessionId' is not set",
        ),
    ],
)
async def test_session_calls_error_without_any_session_id(method, settings, expected):
    daily = DailyCall()

    async with daily.running():
        error = await getattr(daily.transport, method)(settings)

    assert error == expected
    assert not daily.call_client.calls_to(method)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method, settings",
    [
        ("send_dtmf", {"tones": "1"}),
        ("sip_refer", {"toEndPoint": "sip:agent@example.com"}),
        ("sip_call_transfer", {"toEndPoint": "+15551234567"}),
    ],
)
async def test_reused_settings_follow_the_current_session(method, settings):
    daily = DailyCall()

    async with daily.running():
        await daily.fire("on_dialin_connected", {"sessionId": "first-session"})
        assert await getattr(daily.transport, method)(settings) is None
        await daily.fire("on_dialin_connected", {"sessionId": "second-session"})
        assert await getattr(daily.transport, method)(settings) is None

    assert "sessionId" not in settings
    first, second = daily.call_client.calls_to(method)
    assert first.args[0]["sessionId"] == "first-session"
    assert second.args[0]["sessionId"] == "second-session"


@pytest.mark.asyncio
async def test_dtmf_event_pushes_input_dtmf_frame():
    daily = DailyCall()
    daily.record("on_dtmf_event")

    async with daily.running():
        await daily.fire("on_dtmf_event", {"sessionId": "s", "tone": "5"})
        await wait_until(lambda: daily.downstream.of_type(InputDTMFFrame), "the DTMF frame")

    assert daily.recorded("on_dtmf_event") == [({"sessionId": "s", "tone": "5"},)]
    (frame,) = daily.downstream.of_type(InputDTMFFrame)
    assert frame.button == KeypadEntry.FIVE


@pytest.mark.asyncio
@pytest.mark.parametrize("tone", ["A", "D"])
async def test_dtmf_event_ignores_tone_outside_keypad(tone):
    daily = DailyCall()
    daily.record("on_dtmf_event")

    async with daily.running():
        with patch("pipecat.transports.daily.transport.logger") as log:
            await daily.fire("on_dtmf_event", {"sessionId": "s", "tone": tone})
            await daily.fire("on_dtmf_event", {"sessionId": "s", "tone": "5"})
            await wait_until(lambda: daily.downstream.of_type(InputDTMFFrame), "the DTMF frame")

    log.exception.assert_not_called()
    assert f"Ignoring unsupported DTMF tone: {tone!r}" in log.warning.call_args.args[0]
    assert len(daily.recorded("on_dtmf_event")) == 2
    assert [f.button for f in daily.downstream.of_type(InputDTMFFrame)] == [KeypadEntry.FIVE]


@pytest.mark.asyncio
async def test_daily_callbacks_return_while_event_loop_is_busy():
    daily = DailyCall()
    daily.record("on_app_message")

    def send_messages():
        handler = daily.call_client.event_handler
        handler.on_app_message("first", "sender")
        handler.on_app_message("second", "sender")

    async with daily.running():
        # Daily's release waits for callback threads while the event loop is occupied.
        thread = threading.Thread(target=send_messages)
        thread.start()
        thread.join(timeout=WAIT_TIMEOUT_SECS)
        returned_while_busy = not thread.is_alive()
        assert daily.recorded("on_app_message") == []

        # Let a blocked callback complete before tearing down the pipeline.
        await asyncio.to_thread(thread.join, timeout=WAIT_TIMEOUT_SECS)
        assert returned_while_busy
        await daily.settle()

    assert daily.recorded("on_app_message") == [("first", "sender"), ("second", "sender")]


@pytest.mark.asyncio
async def test_failing_event_keeps_daily_events_flowing():
    daily = DailyCall()

    async with daily.running():
        # A transcription message without text fails while it's handled.
        await daily.fire("on_transcription_message", {"participantId": "p"})
        await daily.fire("on_dtmf_event", {"sessionId": "s", "tone": "5"})
        await wait_until(lambda: daily.downstream.of_type(InputDTMFFrame), "the DTMF frame")


@pytest.mark.asyncio
async def test_dtmf_frame_pushes_error_when_send_fails():
    daily = DailyCall()

    async with daily.running():
        await daily.send(DailyOutputDTMFFrame(button=KeypadEntry.ONE))

    assert daily.errors() == ["Unable to send DTMF: Can't send DTMF if 'sessionId' is not set"]


@pytest.mark.asyncio
async def test_dtmf_frame_pushes_no_error_when_send_succeeds():
    daily = DailyCall()

    async with daily.running():
        await daily.fire("on_dialin_connected", {"sessionId": "dial-in-session"})
        await daily.send(DailyOutputDTMFFrame(button=KeypadEntry.ONE))

    (call,) = daily.call_client.calls_to("send_dtmf")
    assert call.args[0] == {"tones": "1", "sessionId": "dial-in-session"}
    assert daily.errors() == []


@pytest.mark.asyncio
async def test_transcription_events_reach_handlers():
    daily = DailyCall()
    daily.record("on_transcription_stopped", "on_transcription_error")

    async with daily.running():
        await daily.fire("on_transcription_stopped", "bot", False)
        await daily.fire("on_transcription_error", "boom")
        await wait_until(lambda: len(daily.events) == 2, "the transcription events")

    assert daily.events == [
        ("on_transcription_stopped", ("bot", False)),
        ("on_transcription_error", ("boom",)),
    ]


@pytest.mark.asyncio
async def test_join_identifies_pipecat_to_daily():
    daily = DailyCall()

    async with daily.running():
        await wait_until(lambda: daily.call_client.calls_to("join"), "join")

    (join,) = daily.call_client.calls_to("join")
    assert join.kwargs["client_settings"]["aboutClient"] == {
        "library": "pipecat-ai",
        "library_version": pipecat_version(),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("bitrate", [2_500_000, None])
async def test_join_sets_initial_receive_bitrate(bitrate):
    daily = DailyCall(initial_receive_bitrate=bitrate)

    async with daily.running():
        pass

    (join,) = daily.call_client.calls_to("join")
    client_settings = join.kwargs["client_settings"]
    if bitrate:
        assert client_settings["connection"] == {"initialReceiveBitrate": bitrate}
    else:
        assert "connection" not in client_settings


@pytest.mark.asyncio
async def test_messages_before_joining_are_sent_once_joined():
    daily = DailyCall()
    await daily.transport.output().write_frame(_message(0))

    async with daily.running():
        await daily.send(_message(1))

    assert daily.call_client.sent_messages() == [{"n": 0}, {"n": 1}]


@pytest.mark.asyncio
async def test_send_message_sends_while_connected():
    daily = DailyCall()

    async with daily.running():
        await daily.send(_message(1))

    assert daily.call_client.sent_messages() == [{"n": 1}]
    assert daily.errors() == []


class _BlockedSetup(FrameProcessor):
    async def setup(self, setup):
        await super().setup(setup)
        await asyncio.Event().wait()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "frame_type", [OutputTransportMessageFrame, OutputTransportMessageUrgentFrame]
)
@pytest.mark.parametrize("join_blocks", [False, True], ids=["joined", "join_blocks"])
async def test_sends_after_setup_timeout_are_dropped(join_blocks, frame_type):
    daily = DailyCall(
        processors=[] if join_blocks else [_BlockedSetup()],
        worker_kwargs={"setup_timeout_secs": 0.5},
    )
    call_client = daily.call_client
    output = daily.transport.output()
    if join_blocks:
        call_client.blocked.add("join")
        await output.write_frame(frame_type(message={"n": 0}))
    setup_timed_out = asyncio.Event()

    @daily.worker.event_handler("on_setup_timeout")
    async def on_setup_timeout(worker):
        setup_timed_out.set()

    await asyncio.wait_for(daily.worker.run(WorkerParams(task_manager=TaskManager())), timeout=10)

    assert setup_timed_out.is_set()
    assert len(call_client.calls_to("join")) == 1
    # The pipeline never started, so the client was released without leave().
    assert not call_client.calls_to("leave")
    assert len(call_client.calls_to("release")) == 1

    await output.write_frame(frame_type(message={"n": 1}))
    error = await daily.transport.send_prebuilt_chat_message("hello")

    assert call_client.sent_messages() == []
    assert error == "Can't send message if not joined"
    assert not call_client.calls_to("send_prebuilt_chat_message")


@pytest.mark.asyncio
async def test_call_ending_without_leave_reports_once_and_drops_messages():
    daily = DailyCall()
    daily.record("on_call_state_updated")

    async with daily.running():
        await daily.fire("on_call_state_updated", "left")
        await daily.fire("on_call_state_updated", "left")
        await daily.settle()
        await daily.send(_message(0), _message(1), _message(2))

    assert daily.errors() == [DISCONNECTED]
    assert daily.recorded("on_call_state_updated") == [("left",), ("left",)]
    assert daily.call_client.sent_messages() == []


@pytest.mark.asyncio
async def test_left_while_leaving_is_not_an_error():
    daily = DailyCall()
    daily.record("on_left", "on_call_state_updated")
    daily.call_client.fire_during("leave", "on_call_state_updated", "left")

    async with daily.running():
        await daily.end()

    assert len(daily.call_client.calls_to("leave")) == 1
    assert daily.recorded("on_left") == [()]
    assert daily.recorded("on_call_state_updated") == [("left",)]
    assert daily.errors() == []


@pytest.mark.asyncio
async def test_leave_after_call_ends_skips_daily_leave():
    daily = DailyCall()
    daily.record("on_before_leave", "on_left")

    async with daily.running():
        await daily.fire("on_call_state_updated", "left")
        await daily.settle()
        await daily.end()

    assert not daily.call_client.calls_to("leave")
    assert daily.recorded("on_before_leave") == [()]
    assert daily.recorded("on_left") == [()]
    assert daily.errors() == [DISCONNECTED]


@pytest.mark.asyncio
async def test_messages_after_leave_are_dropped():
    daily = DailyCall()

    async with daily.running():
        await daily.end()
    await daily.transport.output().write_frame(_message(1))

    assert daily.call_client.sent_messages() == []
    assert daily.errors() == []


@pytest.mark.asyncio
async def test_other_call_states_keep_messages_flowing():
    daily = DailyCall()

    async with daily.running():
        await daily.fire("on_call_state_updated", "leaving")
        await daily.settle()
        await daily.send(_message(1))

    assert daily.errors() == []
    assert daily.call_client.sent_messages() == [{"n": 1}]


@pytest.mark.asyncio
async def test_transcription_started_leaves_unmanaged_session_alone():
    daily = DailyCall(transcription_enabled=False)

    async with daily.running():
        await daily.fire("on_transcription_started", {})
        await daily.settle()

    assert not daily.call_client.calls_to("update_transcription")


@pytest.mark.asyncio
async def test_transcription_started_scopes_to_captured_participants():
    daily = DailyCall(transcription_enabled=True)
    await daily.transport.capture_participant_transcription("user-1")

    async with daily.running():
        await daily.fire("on_transcription_started", {})
        await daily.settle()

    (call,) = daily.call_client.calls_to("update_transcription")
    assert call.args[0] == ["user-1"]


@pytest.mark.asyncio
async def test_signalling_interruption_warns_once_and_drops_messages():
    daily = DailyCall()
    daily.record("on_network_connection_status_updated")

    async with daily.running():
        with patch("pipecat.transports.daily.transport.logger") as log:
            await daily.fire("on_network_connection_status_updated", _signalling("interrupted"))
            await daily.fire("on_network_connection_status_updated", _signalling("interrupted"))
            await daily.settle()
        await daily.send(_message(0), _message(1), _message(2))

    log.warning.assert_called_once()
    assert daily.errors() == []
    assert len(daily.recorded("on_network_connection_status_updated")) == 2
    assert daily.call_client.sent_messages() == []


@pytest.mark.asyncio
async def test_signalling_reconnect_resumes_messages():
    daily = DailyCall()

    async with daily.running():
        await daily.fire("on_network_connection_status_updated", _signalling("interrupted"))
        await daily.fire("on_network_connection_status_updated", _signalling("connected"))
        await daily.settle()
        await daily.send(_message(1))

    assert daily.call_client.sent_messages() == [{"n": 1}]


@pytest.mark.asyncio
async def test_signalling_flaps_follow_the_latest_event():
    daily = DailyCall()
    daily.record("on_network_connection_status_updated")

    async with daily.running():
        for event in ("interrupted", "connected", "interrupted"):
            await daily.fire("on_network_connection_status_updated", _signalling(event))
        await daily.settle()
        await daily.send(_message(1))
        await daily.fire("on_network_connection_status_updated", _signalling("connected"))
        await daily.settle()
        await daily.send(_message(2))

    assert daily.errors() == []
    assert len(daily.recorded("on_network_connection_status_updated")) == 4
    assert daily.call_client.sent_messages() == [{"n": 2}]


@pytest.mark.asyncio
async def test_call_ending_during_signalling_interruption_is_an_error():
    daily = DailyCall()

    async with daily.running():
        await daily.fire("on_network_connection_status_updated", _signalling("interrupted"))
        await daily.fire("on_call_state_updated", "left")
        await daily.settle()
        await daily.send(_message(1))

    assert daily.errors() == [DISCONNECTED]
    assert daily.call_client.sent_messages() == []


@pytest.mark.asyncio
async def test_signalling_connected_while_connected_is_not_reported():
    daily = DailyCall()
    daily.record("on_network_connection_status_updated")

    async with daily.running():
        await daily.fire("on_network_connection_status_updated", _signalling("connected"))
        await daily.settle()

    assert daily.errors() == []
    assert daily.recorded("on_network_connection_status_updated") == [(_signalling("connected"),)]


@pytest.mark.asyncio
async def test_media_transport_interruption_keeps_messages_flowing():
    daily = DailyCall()

    async with daily.running():
        await daily.fire(
            "on_network_connection_status_updated",
            {"connection": "sendTransport", "event": "interrupted"},
        )
        await daily.settle()
        await daily.send(_message(1))

    assert daily.errors() == []
    assert daily.call_client.sent_messages() == [{"n": 1}]


@pytest.mark.asyncio
async def test_output_reports_failed_sends_once_until_one_succeeds():
    daily = DailyCall()
    daily.call_client.respond(
        "send_app_message", ("Disconnected",), ("Disconnected",), (None,), ("Disconnected",)
    )

    async with daily.running():
        await daily.send(*(_message(n) for n in range(4)))

    assert len(daily.errors()) == 2


@pytest.mark.asyncio
async def test_transcription_capture_continues_during_signalling_interruption():
    daily = DailyCall(transcription_enabled=True)

    async with daily.running():
        await daily.fire("on_transcription_started", {"transcriptId": "t"})
        await daily.fire("on_network_connection_status_updated", _signalling("interrupted"))
        await daily.settle()
        await daily.transport.capture_participant_transcription("participant")

    first, second = daily.call_client.calls_to("update_transcription")
    assert first.args[0] == []
    assert second.args[0] == ["participant"]
