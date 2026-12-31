# Copyright (c) 2024-2026, Daily
# SPDX-License-Identifier: BSD 2-Clause License

"""Native LiveKit DTMF sequences and observable send failures."""

import asyncio

import pytest
from livekit import rtc

from pipecat.audio.dtmf.types import KeypadEntry
from pipecat.frames.frames import ErrorFrame, OutputDTMFFrame, OutputDTMFUrgentFrame
from tests.livekit_transport_helpers import LiveKitCall, wait_until

FRAME_TYPES = [OutputDTMFFrame, OutputDTMFUrgentFrame]


def _published(call: LiveKitCall) -> list[tuple[int, str]]:
    return [(c.kwargs["code"], c.kwargs["digit"]) for c in call.room.calls_to("publish_dtmf")]


@pytest.mark.asyncio
@pytest.mark.parametrize("frame_type", FRAME_TYPES)
async def test_every_digit_is_published_in_order_with_its_code(frame_type):
    call = LiveKitCall()

    async with call.running():
        await call.send(frame_type(buttons=[KeypadEntry.ONE, KeypadEntry.TWO, KeypadEntry.POUND]))
        await call.send(frame_type(buttons=[KeypadEntry.STAR]))

    assert _published(call) == [(1, "1"), (2, "2"), (11, "#"), (10, "*")]
    assert call.errors() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("frame_type", FRAME_TYPES)
async def test_failure_stops_remaining_digits_and_is_pushed_as_an_error(frame_type):
    call = LiveKitCall()
    failure = OSError("gateway unavailable")
    call.room.fail("publish_dtmf", None, failure)

    async with call.running():
        await call.send(frame_type(buttons=[KeypadEntry.ONE, KeypadEntry.TWO, KeypadEntry.POUND]))
        await wait_until(call.errors, "the DTMF error")

    assert _published(call) == [(1, "1"), (2, "2")]
    (error,) = call.upstream.of_type(ErrorFrame)
    assert error.error == "Error sending DTMF: gateway unavailable"
    assert error.exception is failure


@pytest.mark.asyncio
async def test_cancelled_send_is_not_reported_as_a_publication_failure():
    call = LiveKitCall()
    call.room.fail("publish_dtmf", asyncio.CancelledError())

    async with call.running():
        frame = OutputDTMFFrame(buttons=[KeypadEntry.ONE, KeypadEntry.TWO])
        with pytest.raises(asyncio.CancelledError):
            await call.transport.output().write_frame(frame)
        await call.send()

    assert _published(call) == [(1, "1")]
    assert call.errors() == []


@pytest.mark.asyncio
async def test_disconnected_room_reports_an_error_instead_of_publishing():
    call = LiveKitCall()

    async with call.running():
        call.fire("disconnected", rtc.DisconnectReason.SERVER_SHUTDOWN)
        await wait_until(lambda: call.recorded("on_disconnected"), "on_disconnected")
        await call.send(OutputDTMFFrame(button=KeypadEntry.ONE))
        await wait_until(call.errors, "the DTMF error")

    assert _published(call) == []
    assert call.errors() == ["Error sending DTMF: Cannot send DTMF before connecting to LiveKit"]
