#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for :class:`KoalaFilter`."""

import unittest
from unittest.mock import MagicMock, patch

try:
    from pipecat.audio.filters.koala_filter import KoalaFilter
except ImportError:
    KoalaFilter = None


def _mock_koala(sample_rate: int = 16000, frame_length: int = 256) -> MagicMock:
    koala = MagicMock()
    koala.sample_rate = sample_rate
    koala.frame_length = frame_length
    koala.process.side_effect = lambda pcm: pcm
    return koala


@unittest.skipIf(KoalaFilter is None, "pvkoala not installed")
class TestKoalaFilter(unittest.IsolatedAsyncioTestCase):
    def _filter(self, koala: MagicMock) -> "KoalaFilter":
        with patch("pipecat.audio.filters.koala_filter.pvkoala.create", return_value=koala):
            return KoalaFilter(access_key="test")

    async def test_wrong_sample_rate_is_raised_and_audio_passes_through(self):
        koala = _mock_koala()
        filter = self._filter(koala)

        with self.assertRaises(ValueError):
            await filter.start(sample_rate=24000)

        audio = b"\x01\x00" * 256
        self.assertEqual(await filter.filter(audio), audio)
        koala.process.assert_not_called()

    async def test_restart_at_the_right_sample_rate_filters_again(self):
        koala = _mock_koala()
        filter = self._filter(koala)

        with self.assertRaises(ValueError):
            await filter.start(sample_rate=24000)
        await filter.stop()
        await filter.start(sample_rate=16000)

        audio = b"\x01\x00" * 256
        self.assertEqual(await filter.filter(audio), audio)
        koala.process.assert_called_once()


if __name__ == "__main__":
    unittest.main()
