#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import io
import struct
import unittest
import wave

from pipecat.audio.utils import convert_channels, mix_channels, pcm_to_wav, repeat_channels


class TestMixChannels(unittest.TestCase):
    def test_mono_is_unchanged(self):
        pcm = struct.pack("<3h", 1000, -2000, 3000)
        self.assertEqual(mix_channels(pcm, 1), pcm)

    def test_averages_each_frame(self):
        stereo = struct.pack("<4h", 1000, 3000, -1000, 1000)
        self.assertEqual(mix_channels(stereo, 2), struct.pack("<2h", 2000, 0))

        three = struct.pack("<6h", 100, 200, 300, -300, -300, -300)
        self.assertEqual(mix_channels(three, 3), struct.pack("<2h", 200, -300))

    def test_full_scale_does_not_overflow(self):
        stereo = struct.pack("<4h", 32767, 32767, -32768, -32768)
        self.assertEqual(mix_channels(stereo, 2), struct.pack("<2h", 32767, -32768))

    def test_drops_partial_trailing_frame(self):
        stereo = struct.pack("<3h", 1000, 3000, 500) + b"\x01"
        self.assertEqual(mix_channels(stereo, 2), struct.pack("<h", 2000))
        self.assertEqual(mix_channels(b"\x01", 1), b"")


class TestRepeatChannels(unittest.TestCase):
    def test_mono_is_unchanged(self):
        pcm = struct.pack("<3h", 1000, -2000, 3000)
        self.assertEqual(repeat_channels(pcm, 1), pcm)

    def test_repeats_each_sample(self):
        mono = struct.pack("<2h", 1000, -2000)
        self.assertEqual(repeat_channels(mono, 2), struct.pack("<4h", 1000, 1000, -2000, -2000))
        self.assertEqual(
            repeat_channels(mono, 3),
            struct.pack("<6h", 1000, 1000, 1000, -2000, -2000, -2000),
        )

    def test_mix_channels_undoes_it(self):
        mono = struct.pack("<3h", 32767, -32768, 7)
        self.assertEqual(mix_channels(repeat_channels(mono, 2), 2), mono)

    def test_drops_trailing_odd_byte(self):
        mono = struct.pack("<h", 1000) + b"\x01"
        self.assertEqual(repeat_channels(mono, 2), struct.pack("<2h", 1000, 1000))
        self.assertEqual(repeat_channels(b"\x01", 1), b"")
        self.assertEqual(repeat_channels(b"", 2), b"")


class TestConvertChannels(unittest.TestCase):
    def test_same_channel_count_is_unchanged(self):
        stereo = struct.pack("<4h", 1000, 3000, -1000, 1000)
        self.assertEqual(convert_channels(stereo, 2, 2), stereo)

    def test_mono_is_copied_to_every_channel(self):
        mono = struct.pack("<2h", 100, -200)
        self.assertEqual(convert_channels(mono, 1, 2), struct.pack("<4h", 100, 100, -200, -200))
        self.assertEqual(
            convert_channels(mono, 1, 3), struct.pack("<6h", 100, 100, 100, -200, -200, -200)
        )

    def test_channels_are_mixed_down_to_mono(self):
        stereo = struct.pack("<4h", 1000, 3000, -1000, 1000)
        self.assertEqual(convert_channels(stereo, 2, 1), struct.pack("<2h", 2000, 0))

    def test_other_counts_carry_the_mono_mix_on_every_channel(self):
        stereo = struct.pack("<4h", 1000, 3000, -1000, 1000)
        self.assertEqual(
            convert_channels(stereo, 2, 3), struct.pack("<6h", 2000, 2000, 2000, 0, 0, 0)
        )

    def test_drops_partial_trailing_frame(self):
        mono = struct.pack("<h", 100) + b""
        self.assertEqual(convert_channels(mono, 1, 2), struct.pack("<2h", 100, 100))


class TestPcmToWav(unittest.TestCase):
    def _read_wav(self, data: bytes):
        with wave.open(io.BytesIO(data), "rb") as wav_file:
            return (
                wav_file.getnchannels(),
                wav_file.getsampwidth(),
                wav_file.getframerate(),
                wav_file.readframes(wav_file.getnframes()),
            )

    def test_mono(self):
        pcm = b"\x01\x00" * 1600  # 0.1s of a constant sample at 16kHz
        wav = pcm_to_wav(pcm, 16000)
        num_channels, sample_width, sample_rate, frames = self._read_wav(wav)
        self.assertEqual(num_channels, 1)
        self.assertEqual(sample_width, 2)
        self.assertEqual(sample_rate, 16000)
        self.assertEqual(frames, pcm)

    def test_stereo(self):
        pcm = b"\x01\x00\x02\x00" * 2400  # 0.1s of interleaved stereo at 24kHz
        wav = pcm_to_wav(pcm, 24000, num_channels=2)
        num_channels, sample_width, sample_rate, frames = self._read_wav(wav)
        self.assertEqual(num_channels, 2)
        self.assertEqual(sample_width, 2)
        self.assertEqual(sample_rate, 24000)
        self.assertEqual(frames, pcm)

    def test_empty(self):
        wav = pcm_to_wav(b"", 16000)
        num_channels, sample_width, sample_rate, frames = self._read_wav(wav)
        self.assertEqual(sample_rate, 16000)
        self.assertEqual(frames, b"")

    def test_bytearray(self):
        pcm = bytearray(b"\x01\x00" * 1600)
        wav = pcm_to_wav(pcm, 16000)
        _, _, _, frames = self._read_wav(wav)
        self.assertEqual(frames, bytes(pcm))

    def test_typed_memoryview_preserves_complete_frames(self):
        for channels, samples in ((1, (1, -2, 3)), (2, (1, -2))):
            with self.subTest(channels=channels):
                pcm = struct.pack("<" + "h" * len(samples), *samples)
                wav = pcm_to_wav(memoryview(pcm).cast("h"), 16000, channels)
                num_channels, sample_width, sample_rate, frames = self._read_wav(wav)
                self.assertEqual(num_channels, channels)
                self.assertEqual(sample_width, 2)
                self.assertEqual(sample_rate, 16000)
                self.assertEqual(frames, pcm)

    def test_typed_memoryview_drops_only_partial_trailing_frame(self):
        pcm = struct.pack("<5h", 1, -2, 3, -4, 5)
        wav = pcm_to_wav(memoryview(pcm).cast("h"), 24000, num_channels=2)
        _, _, _, frames = self._read_wav(wav)
        self.assertEqual(frames, pcm[:-2])

    def test_byte_memoryview(self):
        pcm = b"\x01\x00\x02\x00\x03"
        wav = pcm_to_wav(memoryview(pcm), 16000)
        _, _, _, frames = self._read_wav(wav)
        self.assertEqual(frames, pcm[:-1])

    def test_drops_partial_trailing_frame(self):
        pcm = b"\x01\x00\x02\x00" * 100 + b"\x03\x00"  # stereo plus a lone sample
        wav = pcm_to_wav(pcm, 24000, num_channels=2)
        num_channels, _, _, frames = self._read_wav(wav)
        self.assertEqual(num_channels, 2)
        self.assertEqual(frames, pcm[:-2])


if __name__ == "__main__":
    unittest.main()
