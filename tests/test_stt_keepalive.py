#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the STTService keepalive."""

import pytest
from websockets.exceptions import ConnectionClosedError

from pipecat.frames.frames import StartFrame
from pipecat.pipeline.worker import PipelineParams
from pipecat.services.stt_service import STTService
from pipecat.tests.utils import SleepFrame, run_test

KEEPALIVE_INTERVAL = 0.01


class KeepaliveSTTService(STTService):
    """Minimal STT service that keeps its connection alive while it runs."""

    def __init__(self, **kwargs):
        super().__init__(
            keepalive_timeout=KEEPALIVE_INTERVAL,
            keepalive_interval=KEEPALIVE_INTERVAL,
            **kwargs,
        )
        self.keepalives = 0
        self.failures_left = 0
        self.silences: list[bytes] = []

    async def start(self, frame: StartFrame):
        await super().start(frame)
        self._create_keepalive_task()

    async def run_stt(self, audio: bytes):
        yield None

    async def _send_keepalive(self, silence: bytes):
        if self.failures_left:
            self.failures_left -= 1
            raise ConnectionClosedError(None, None)
        self.keepalives += 1
        self.silences.append(silence)


@pytest.mark.asyncio
async def test_keepalive_survives_failed_send():
    """A failed send is logged and later keepalives still go out."""
    service = KeepaliveSTTService()
    service.failures_left = 2
    await run_test(service, frames_to_send=[SleepFrame(sleep=0.3)])
    assert service.failures_left == 0
    assert service.keepalives >= 2


@pytest.mark.asyncio
async def test_keepalive_silence_is_at_the_send_sample_rate(monkeypatch):
    """The silence goes straight to the provider, so it is built at the send rate."""
    monkeypatch.setattr(KeepaliveSTTService, "send_sample_rate", property(lambda self: 8000))
    service = KeepaliveSTTService()
    await run_test(
        service,
        frames_to_send=[SleepFrame(sleep=0.3)],
        pipeline_params=PipelineParams(audio_in_sample_rate=48000),
    )
    # 100 ms of 16-bit silence at 8 kHz.
    assert service.silences[0] == bytes(8000 * 2 // 10)
