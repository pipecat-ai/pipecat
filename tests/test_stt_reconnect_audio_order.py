#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Ordering guarantees of STTService's reconnect audio replay."""

import asyncio
from collections.abc import AsyncGenerator

import pytest

from pipecat.frames.frames import Frame, InputAudioRawFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.stt_service import STTService

DOWN = FrameDirection.DOWNSTREAM

R1 = b"\x01\x00" * 160
R2 = b"\x02\x00" * 160
LIVE = b"\x03\x00" * 160


def _frame(audio: bytes) -> InputAudioRawFrame:
    return InputAudioRawFrame(audio=audio, sample_rate=16000, num_channels=1)


class _OrderRecordingSTTService(STTService):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.order: list[bytes] = []
        self._sample_rate = 16000
        self._run_stt_calls = 0
        self.inside_reconnect = asyncio.Event()
        self.resume_reconnect = asyncio.Event()
        self.first_run_stt_started = asyncio.Event()
        self.release_first_run_stt = asyncio.Event()

    @property
    def send_sample_rate(self) -> int:
        return 16000

    async def _resample_audio_frame(self, frame: InputAudioRawFrame) -> bytes:
        return frame.audio

    async def _do_reconnect(self):
        self.inside_reconnect.set()
        await self.resume_reconnect.wait()

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
        self.order.append(audio)
        self._run_stt_calls += 1
        if self._run_stt_calls == 1:
            self.first_run_stt_started.set()
            await self.release_first_run_stt.wait()
        return
        yield


@pytest.mark.asyncio
async def test_live_audio_does_not_overtake_replayed_audio_during_reconnect():
    service = _OrderRecordingSTTService()

    reconnect = asyncio.create_task(service._reconnect())
    await service.inside_reconnect.wait()

    await service.process_audio_frame(_frame(R1), DOWN)
    await service.process_audio_frame(_frame(R2), DOWN)
    assert service.order == []

    service.resume_reconnect.set()

    await service.first_run_stt_started.wait()
    assert service.order == [R1]

    live = asyncio.create_task(service.process_audio_frame(_frame(LIVE), DOWN))
    await live

    service.release_first_run_stt.set()
    await reconnect

    assert service.order == [R1, R2, LIVE]


class _OverlapDetectingSTTService(STTService):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._sample_rate = 16000
        self.in_flight = 0
        self.max_in_flight = 0
        self.release = asyncio.Event()

    async def _do_reconnect(self):
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        await self.release.wait()
        self.in_flight -= 1

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
        return
        yield


@pytest.mark.asyncio
async def test_two_concurrent_reconnects_do_not_overlap():
    service = _OverlapDetectingSTTService()

    first = asyncio.create_task(service._reconnect())
    second = asyncio.create_task(service._reconnect())

    for _ in range(5):
        await asyncio.sleep(0)

    service.release.set()
    await first
    await second

    assert service.max_in_flight == 1


class _NestedRequestSTTService(STTService):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._sample_rate = 16000
        self._can_reconnect = True
        self.inside_reconnect = asyncio.Event()
        self.resume_reconnect = asyncio.Event()
        self._requested = False

    @property
    def send_sample_rate(self) -> int:
        return 16000

    async def _resample_audio_frame(self, frame: InputAudioRawFrame) -> bytes:
        return frame.audio

    async def _do_reconnect(self):
        self.inside_reconnect.set()
        await self.resume_reconnect.wait()

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
        if not self._requested:
            self._requested = True
            await self._request_reconnect()
        return
        yield


@pytest.mark.asyncio
async def test_nested_reconnect_request_during_replay_does_not_deadlock():
    service = _NestedRequestSTTService()

    reconnect = asyncio.create_task(service._reconnect())
    await service.inside_reconnect.wait()

    await service.process_audio_frame(_frame(R1), DOWN)
    service.resume_reconnect.set()

    await asyncio.wait_for(reconnect, timeout=2.0)

    assert service._reconnecting is False
    assert service._need_reconnect is True


@pytest.mark.asyncio
async def test_cancelled_reconnect_clears_state():
    service = _OrderRecordingSTTService()

    reconnect = asyncio.create_task(service._reconnect())
    await service.inside_reconnect.wait()

    await service.process_audio_frame(_frame(R1), DOWN)
    assert service._reconnecting is True

    reconnect.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reconnect

    assert service._reconnecting is False
    assert service._reconnect_audio_buffer == []
