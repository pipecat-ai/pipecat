#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for VAD analysis across buffered audio windows."""

import unittest

from pipecat.audio.vad.vad_analyzer import VADAnalyzer, VADParams, VADState
from pipecat.audio.vad.vad_controller import VADController


class MarkerVADAnalyzer(VADAnalyzer):
    """Analyzer that treats nonzero windows as speech."""

    def num_frames_required(self) -> int:
        return 160

    def voice_confidence(self, buffer: bytes) -> float:
        return 1.0 if any(buffer) else 0.0

    def _get_smoothed_volume(self, audio: bytes) -> float:
        return 1.0 if any(audio) else 0.0


class TestVADAnalyzer(unittest.IsolatedAsyncioTestCase):
    def test_large_buffer_exposes_confirmed_speech_before_following_silence(self):
        analyzer = MarkerVADAnalyzer(
            sample_rate=16_000,
            params=VADParams(confidence=0.5, start_secs=0.03, stop_secs=0.03, min_volume=0.5),
        )
        analyzer.set_sample_rate(16_000)
        window_bytes = 160 * 2
        speech = b"\x01" * window_bytes
        silence = bytes(window_bytes)

        try:
            state = analyzer._run_analyzer(speech * 3 + silence * 2)
            self.assertEqual(state, VADState.SPEAKING)

            state = analyzer._run_analyzer(b"")
            self.assertEqual(state, VADState.STOPPING)

            state = analyzer._run_analyzer(silence)
            self.assertEqual(state, VADState.QUIET)
        finally:
            analyzer._executor.shutdown(wait=False)

    async def test_controller_observes_buffered_speech_start_and_stop(self):
        analyzer = MarkerVADAnalyzer(
            sample_rate=16_000,
            params=VADParams(confidence=0.5, start_secs=0.03, stop_secs=0.03, min_volume=0.5),
        )
        analyzer.set_sample_rate(16_000)
        controller = VADController(analyzer, audio_idle_timeout=0)
        events = []

        @controller.event_handler("on_speech_started")
        async def on_speech_started(_controller):
            events.append("started")

        @controller.event_handler("on_speech_stopped")
        async def on_speech_stopped(_controller):
            events.append("stopped")

        window_bytes = 160 * 2
        speech = b"\x01" * window_bytes
        silence = bytes(window_bytes)
        state = VADState.QUIET

        try:
            for audio in (speech * 3 + silence * 2, b"", silence):
                state = await controller._handle_vad(audio, state)

            self.assertEqual(events, ["started", "stopped"])
            self.assertEqual(state, VADState.QUIET)
        finally:
            await analyzer.cleanup()


if __name__ == "__main__":
    unittest.main()
