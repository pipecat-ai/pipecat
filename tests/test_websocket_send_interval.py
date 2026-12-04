#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Websocket output transports send audio in ``audio_out_channels`` channels at playback speed."""

import io
import struct
import unittest
import wave
from unittest.mock import AsyncMock

from pipecat.frames.frames import OutputAudioRawFrame
from pipecat.transports.websocket.client import (
    WebsocketClientOutputTransport,
    WebsocketClientParams,
)
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketOutputTransport,
    FastAPIWebsocketParams,
)
from pipecat.transports.websocket.server import (
    SingleClientWebsocketServerParams,
    SingleClientWebsocketServerTransport,
)
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup

_SAMPLE_RATE = 16000
_CHUNKS = 4


def _pcm(*samples: int) -> bytes:
    return struct.pack(f"<{len(samples)}h", *samples)


class TestWebsocketOutputAudio(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self._task_manager = TaskManager()

    async def _make_outputs(self, **kwargs) -> list:
        """Build one connected output per WebSocket transport, with its writes and sleeps mocked."""
        params = {
            "audio_out_enabled": True,
            "audio_out_sample_rate": _SAMPLE_RATE,
            "audio_out_10ms_chunks": _CHUNKS,
            "add_wav_header": False,
            **kwargs,
        }
        server = SingleClientWebsocketServerTransport(
            SingleClientWebsocketServerParams(**params)
        ).output()
        server._websocket = AsyncMock()
        connection = AsyncMock(is_closing=False, is_connected=True)
        outputs = [
            server,
            FastAPIWebsocketOutputTransport(
                AsyncMock(), connection, FastAPIWebsocketParams(**params)
            ),
            WebsocketClientOutputTransport(
                AsyncMock(), connection, WebsocketClientParams(**params)
            ),
        ]
        for output in outputs:
            await output.setup(
                frame_processor_setup(self._task_manager, audio_out_sample_rate=_SAMPLE_RATE)
            )
            output._write_frame = AsyncMock(return_value=True)
            output._write_audio_sleep = AsyncMock()
        return outputs

    async def _write(self, output, audio: bytes, num_channels: int) -> tuple:
        """Write audio to the output and return the frame it sent and the seconds it slept for."""
        frame = OutputAudioRawFrame(
            audio=audio, sample_rate=_SAMPLE_RATE, num_channels=num_channels
        )
        self.assertTrue(await output.write_audio_frame(frame))
        output._write_frame.assert_awaited_once()
        output._write_audio_sleep.assert_awaited_once()
        return output._write_frame.await_args.args[0], output._write_audio_sleep.await_args.args[0]

    async def test_mono_chunk_is_paced_for_its_duration(self):
        for output in await self._make_outputs(audio_out_channels=1):
            with self.subTest(output=type(output).__name__):
                self.assertEqual(output.audio_chunk_size, 1280)
                _, paced = await self._write(output, bytes(output.audio_chunk_size), 1)
                self.assertAlmostEqual(paced, 0.04)

    async def test_stereo_chunk_is_not_paced_for_twice_its_duration(self):
        for output in await self._make_outputs(audio_out_channels=2):
            with self.subTest(output=type(output).__name__):
                # 40ms of stereo is twice the bytes of mono, and the same amount of time.
                self.assertEqual(output.audio_chunk_size, 2560)
                _, paced = await self._write(output, bytes(output.audio_chunk_size), 2)
                self.assertAlmostEqual(paced, 0.04)

    async def test_mono_audio_is_copied_to_both_channels_of_a_stereo_transport(self):
        for output in await self._make_outputs(audio_out_channels=2):
            with self.subTest(output=type(output).__name__):
                sent, _ = await self._write(output, _pcm(100, -200), 1)
                self.assertEqual(sent.num_channels, 2)
                self.assertEqual(sent.audio, _pcm(100, 100, -200, -200))

    async def test_mono_chunk_on_a_stereo_transport_is_paced_for_its_duration(self):
        for output in await self._make_outputs(audio_out_channels=2):
            with self.subTest(output=type(output).__name__):
                # The chunk size assumes stereo, so a chunk of mono audio lasts twice as long.
                sent, paced = await self._write(output, bytes(output.audio_chunk_size), 1)
                self.assertEqual(len(sent.audio), 2 * output.audio_chunk_size)
                self.assertAlmostEqual(paced, 0.08)

    async def test_stereo_audio_is_mixed_down_for_a_mono_transport(self):
        for output in await self._make_outputs(audio_out_channels=1):
            with self.subTest(output=type(output).__name__):
                sent, paced = await self._write(output, _pcm(1000, 3000, -1000, 1000), 2)
                self.assertEqual(sent.num_channels, 1)
                self.assertEqual(sent.audio, _pcm(2000, 0))
                self.assertAlmostEqual(paced, 2 / _SAMPLE_RATE)

    async def test_wav_header_describes_the_converted_audio(self):
        for output in await self._make_outputs(audio_out_channels=2, add_wav_header=True):
            with self.subTest(output=type(output).__name__):
                sent, paced = await self._write(output, _pcm(100, -200), 1)
                with wave.open(io.BytesIO(sent.audio), "rb") as wav:
                    self.assertEqual(wav.getnchannels(), 2)
                    self.assertEqual(wav.readframes(wav.getnframes()), _pcm(100, 100, -200, -200))
                # The header takes no time to play.
                self.assertAlmostEqual(paced, 2 / _SAMPLE_RATE)
