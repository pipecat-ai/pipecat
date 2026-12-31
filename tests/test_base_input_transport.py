#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for frame-based audio handling in :class:`BaseInputTransport`."""

import asyncio
import unittest
import warnings
from types import SimpleNamespace
from unittest.mock import AsyncMock

from pipecat.audio.filters.base_audio_filter import BaseAudioFilter
from pipecat.clocks.system_clock import SystemClock
from pipecat.frames.frames import (
    ErrorFrame,
    FilterEnableFrame,
    FilterUpdateSettingsFrame,
    InputAudioRawFrame,
    InputTransportStartAudioStreamingFrame,
    StartFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_transport import TransportParams
from pipecat.utils.asyncio.task_manager import TaskManager


class _StreamingInputTransport(BaseInputTransport):
    """Input transport that counts the times it is asked to start streaming audio."""

    def __init__(self, params: TransportParams):
        super().__init__(params)
        self.streaming_starts = 0

    async def _start_audio_in_streaming(self):
        self.streaming_starts += 1


class TestBaseInputTransportFrameAudio(unittest.IsolatedAsyncioTestCase):
    def _transport(self) -> _StreamingInputTransport:
        return _StreamingInputTransport(TransportParams(audio_in_enabled=True))

    async def test_incoming_audio_frame_routed_to_push_audio_frame(self):
        transport = self._transport()
        transport.push_audio_frame = AsyncMock()
        transport.push_frame = AsyncMock()
        frame = InputAudioRawFrame(audio=b"\x00\x00", sample_rate=16000, num_channels=1)
        await transport.process_frame(frame, FrameDirection.DOWNSTREAM)
        # Fed into the VAD path, not forwarded as a plain frame.
        transport.push_audio_frame.assert_called_once_with(frame)

    async def test_start_audio_streaming_frame_triggers_streaming(self):
        transport = self._transport()
        await transport.process_frame(
            InputTransportStartAudioStreamingFrame(), FrameDirection.DOWNSTREAM
        )
        self.assertEqual(transport.streaming_starts, 1)

    async def test_start_audio_in_streaming_method_is_deprecated(self):
        transport = self._transport()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            await transport.start_audio_in_streaming()
        self.assertTrue(any(issubclass(w.category, DeprecationWarning) for w in caught))
        self.assertEqual(transport.streaming_starts, 1)


class TestBaseInputTransportFilterFrames(unittest.IsolatedAsyncioTestCase):
    async def test_filter_control_frames_go_to_input_filter(self):
        for frame in (FilterEnableFrame(enable=False), FilterUpdateSettingsFrame(settings={})):
            with self.subTest(frame=frame.name):
                audio_in_filter = AsyncMock(spec=BaseAudioFilter)
                transport = BaseInputTransport(TransportParams(audio_in_filter=audio_in_filter))
                transport.push_frame = AsyncMock()
                await transport.process_frame(frame, FrameDirection.DOWNSTREAM)
                audio_in_filter.process_frame.assert_called_once_with(frame)
                transport.push_frame.assert_not_called()

    async def test_set_audio_in_filter_replaces_the_filter(self):
        transport = BaseInputTransport(
            TransportParams(audio_in_filter=AsyncMock(spec=BaseAudioFilter))
        )
        audio_filter = AsyncMock(spec=BaseAudioFilter)
        transport.set_audio_in_filter(audio_filter)
        self.assertIs(transport.audio_in_filter, audio_filter)
        transport.push_frame = AsyncMock()
        frame = FilterEnableFrame(enable=False)
        await transport.process_frame(frame, FrameDirection.DOWNSTREAM)
        audio_filter.process_frame.assert_called_once_with(frame)


class TestBaseInputTransportAudioFilter(unittest.IsolatedAsyncioTestCase):
    """The input filter processes audio; a failing one is reported once and bypassed."""

    async def _transport(
        self, audio_in_filter: BaseAudioFilter | None, *, set_after_init: bool = False
    ) -> BaseInputTransport:
        transport = BaseInputTransport(
            TransportParams(
                audio_in_enabled=True, audio_in_filter=None if set_after_init else audio_in_filter
            )
        )
        if set_after_init:
            transport.set_audio_in_filter(audio_in_filter)
        transport.push_frame = AsyncMock()
        await transport.setup(
            FrameProcessorSetup(
                clock=SystemClock(),
                task_manager=TaskManager(),
                pipeline_worker=SimpleNamespace(app_resources=None),  # type: ignore[arg-type]
            )
        )
        return transport

    async def _send_audio(self, transport: BaseInputTransport, chunks: list[bytes]):
        """Push the chunks and wait until the transport has pushed each one downstream."""
        await transport.set_transport_ready(StartFrame())
        for audio in chunks:
            frame = InputAudioRawFrame(audio=audio, sample_rate=16000, num_channels=1)
            await transport.push_audio_frame(frame)

        async def all_pushed():
            pushed = self._pushed(transport, FrameDirection.DOWNSTREAM, InputAudioRawFrame)
            while len(pushed) < len(chunks):
                await asyncio.sleep(0.01)
                pushed = self._pushed(transport, FrameDirection.DOWNSTREAM, InputAudioRawFrame)

        await asyncio.wait_for(all_pushed(), timeout=1)

    def _pushed(self, transport: BaseInputTransport, direction: FrameDirection, frame_type):
        pushed = []
        for call in transport.push_frame.call_args_list:
            frame, *rest = call.args
            if (
                isinstance(frame, frame_type)
                and (rest or [FrameDirection.DOWNSTREAM])[0] == direction
            ):
                pushed.append(frame)
        return pushed

    async def test_filter_set_after_construction_filters_audio(self):
        audio_in_filter = AsyncMock(spec=BaseAudioFilter)
        audio_in_filter.filter.side_effect = lambda audio: audio.replace(b"\x01", b"\x09")
        transport = await self._transport(audio_in_filter, set_after_init=True)
        try:
            await self._send_audio(transport, [b"\x01\x00" * 160])

            audio_in_filter.start.assert_called_once()
            pushed = self._pushed(transport, FrameDirection.DOWNSTREAM, InputAudioRawFrame)
            self.assertEqual([frame.audio for frame in pushed], [b"\x09\x00" * 160])
            self.assertIs(transport.audio_in_filter, audio_in_filter)
        finally:
            await transport.cleanup()
        audio_in_filter.stop.assert_called_once()

    async def test_failing_filter_is_reported_and_audio_passes_through(self):
        audio_in_filter = AsyncMock(spec=BaseAudioFilter)
        audio_in_filter.filter.side_effect = RuntimeError("license rejected")
        transport = await self._transport(audio_in_filter)
        try:
            chunks = [b"\x01\x00" * 160, b"\x02\x00" * 160]
            await self._send_audio(transport, chunks)

            self.assertEqual(audio_in_filter.filter.call_count, 1)
            pushed = self._pushed(transport, FrameDirection.DOWNSTREAM, InputAudioRawFrame)
            self.assertEqual([frame.audio for frame in pushed], chunks)
            errors = self._pushed(transport, FrameDirection.UPSTREAM, ErrorFrame)
            self.assertEqual(len(errors), 1)
            self.assertIsInstance(errors[0].exception, RuntimeError)
            self.assertTrue(transport.is_usable)
            self.assertIsNone(transport.audio_in_filter)
        finally:
            await transport.cleanup()

    async def test_filter_that_fails_to_start_is_reported_and_never_used(self):
        audio_in_filter = AsyncMock(spec=BaseAudioFilter)
        audio_in_filter.start.side_effect = RuntimeError("license rejected")
        transport = await self._transport(audio_in_filter)
        try:
            self.assertEqual(len(self._pushed(transport, FrameDirection.UPSTREAM, ErrorFrame)), 1)
            self.assertTrue(transport.is_usable)

            chunks = [b"\x01\x00" * 160]
            await self._send_audio(transport, chunks)
            await transport.process_frame(FilterEnableFrame(enable=True), FrameDirection.DOWNSTREAM)

            audio_in_filter.filter.assert_not_called()
            audio_in_filter.process_frame.assert_not_called()
            pushed = self._pushed(transport, FrameDirection.DOWNSTREAM, InputAudioRawFrame)
            self.assertEqual([frame.audio for frame in pushed], chunks)
        finally:
            await transport.cleanup()
        # Stopped anyway, to release whatever start() acquired before failing.
        audio_in_filter.stop.assert_called_once()


if __name__ == "__main__":
    unittest.main()
