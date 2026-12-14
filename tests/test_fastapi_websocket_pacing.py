#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import time
from unittest.mock import MagicMock

import pytest

from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketOutputTransport,
    FastAPIWebsocketParams,
)


def _output(skip: bool) -> FastAPIWebsocketOutputTransport:
    output = FastAPIWebsocketOutputTransport(
        MagicMock(), MagicMock(), FastAPIWebsocketParams(audio_out_skip_pacing=skip)
    )
    output._send_interval = 0.2
    output._next_send_time = time.monotonic() + 10
    return output


def test_audio_is_paced_at_realtime_by_default():
    assert FastAPIWebsocketParams().audio_out_skip_pacing is False


@pytest.mark.asyncio
async def test_skipping_pacing_sends_without_sleeping():
    start = time.monotonic()
    await _output(skip=True)._write_audio_sleep()
    assert time.monotonic() - start < 0.1


@pytest.mark.asyncio
async def test_pacing_waits_for_the_next_send_time():
    output = _output(skip=False)
    output._next_send_time = time.monotonic() + 0.15
    start = time.monotonic()
    await output._write_audio_sleep()
    assert time.monotonic() - start >= 0.1
