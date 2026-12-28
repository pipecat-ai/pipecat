#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for KrispVivaVadAnalyzer."""

import contextlib
import os
import unittest
from unittest.mock import patch

import numpy as np

# First: it imports Pipecat's Krisp modules with a stand-in krisp_audio.
from tests.krisp_helpers import install_fake_krisp, model_file  # isort: split

from pipecat.audio.vad.krisp_viva_vad import KrispVivaVadAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams, VADState
from pipecat.frames.frames import (
    InputAudioRawFrame,
    SpeechControlParamsFrame,
    UserSpeakingFrame,
    VADUserStartedSpeakingFrame,
)
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.tests.utils import WaitUntilFrame, run_test


def _samples(num_samples: int, start: int = 0) -> np.ndarray:
    """Distinct int16 samples."""
    return (np.arange(start, start + num_samples) % 20000 - 10000).astype(np.int16)


class TestKrispVivaVadAnalyzer(unittest.IsolatedAsyncioTestCase):
    """Test suite for KrispVivaVadAnalyzer."""

    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.model_path = stack.enter_context(model_file())
        self.krisp, self.sdk_manager = stack.enter_context(install_fake_krisp())
        self.krisp.probabilities["vad"] = 0.75

    def vad_sessions(self):
        return self.krisp.sessions_of("vad")

    def analyzer(self, **kwargs) -> KrispVivaVadAnalyzer:
        analyzer = KrispVivaVadAnalyzer(model_path=self.model_path, **kwargs)
        self.addAsyncCleanup(analyzer.cleanup)
        return analyzer

    def test_initialization_with_model_path(self):
        """The constructor acquires the SDK; the session waits for a sample rate."""
        analyzer = self.analyzer()

        self.assertEqual(self.sdk_manager.get_reference_count(), 1)
        self.assertEqual(self.vad_sessions(), [])

        analyzer.set_sample_rate(16000)
        [session] = self.vad_sessions()
        self.assertEqual(session.model_path, self.model_path)
        self.assertEqual(session.frame_duration, 10)  # Default frame duration

    def test_initialization_with_env_variable(self):
        """Test analyzer initialization using KRISP_VIVA_VAD_MODEL_PATH environment variable."""
        with patch.dict(os.environ, {"KRISP_VIVA_VAD_MODEL_PATH": self.model_path}):
            analyzer = KrispVivaVadAnalyzer()
        self.addAsyncCleanup(analyzer.cleanup)

        self.assertEqual(self.sdk_manager.get_reference_count(), 1)
        analyzer.set_sample_rate(16000)
        self.assertEqual(self.vad_sessions()[0].model_path, self.model_path)

    def test_initialization_without_model_path(self):
        """Test analyzer initialization fails without model path."""
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError) as context:
                KrispVivaVadAnalyzer()

        self.assertIn("Model path", str(context.exception))
        # A constructor that fails before acquiring holds no reference.
        self.assertEqual(self.sdk_manager.get_reference_count(), 0)
        self.assertFalse(self.sdk_manager.is_initialized())

    def test_initialization_with_invalid_extension(self):
        """Test analyzer initialization fails with non-.kef file."""
        with model_file(suffix=".txt") as path:
            with self.assertRaises(Exception) as context:
                KrispVivaVadAnalyzer(model_path=path)

        self.assertIn(".kef extension", str(context.exception))
        self.assertEqual(self.sdk_manager.get_reference_count(), 0)
        self.assertFalse(self.sdk_manager.is_initialized())

    def test_initialization_with_nonexistent_file(self):
        """Test analyzer initialization fails with non-existent model file."""
        with self.assertRaises(FileNotFoundError):
            KrispVivaVadAnalyzer(model_path="/nonexistent/path/model.kef")

        self.assertEqual(self.sdk_manager.get_reference_count(), 0)
        self.assertFalse(self.sdk_manager.is_initialized())

    def test_initialization_with_custom_frame_duration(self):
        """Test analyzer initialization with custom frame duration."""
        analyzer = self.analyzer(frame_duration=20)

        self.assertEqual(analyzer.num_frames_required(), 320)
        analyzer.set_sample_rate(16000)
        self.assertEqual(self.vad_sessions()[0].frame_duration, 20)

    def test_set_sample_rate_with_supported_rates(self):
        """Each supported rate gets a session at that rate and a matching frame size."""
        analyzer = self.analyzer()

        for sample_rate in [8000, 16000, 32000, 44100, 48000]:
            analyzer.set_sample_rate(sample_rate)

            session = self.vad_sessions()[-1]
            self.assertEqual(session.sample_rate, sample_rate)
            self.assertEqual(session.frame_duration, 10)
            self.assertEqual(session.model_path, self.model_path)
            self.assertEqual(analyzer.sample_rate, sample_rate)
            self.assertEqual(analyzer.num_frames_required(), sample_rate // 100)

        self.assertEqual(len(self.vad_sessions()), 5)

    def test_set_sample_rate_with_unsupported_rate(self):
        """Test setting sample rate with unsupported value raises ValueError."""
        analyzer = self.analyzer()

        for sample_rate in [12000, 24000]:
            with self.subTest(sample_rate=sample_rate):
                with self.assertRaises(ValueError) as context:
                    analyzer.set_sample_rate(sample_rate)

                self.assertIn("sample rate needs to be", str(context.exception))
                self.assertEqual(self.vad_sessions(), [])

    def test_set_sample_rate_reports_session_errors(self):
        """A session the SDK can't create is reported as a RuntimeError."""
        analyzer = self.analyzer(frame_duration=25)

        with self.assertRaisesRegex(RuntimeError, "Unsupported frame duration"):
            analyzer.set_sample_rate(16000)

        self.assertEqual(self.vad_sessions(), [])

    def test_num_frames_required(self):
        """The frame size follows the sample rate and frame duration."""
        test_cases = [
            (8000, 10, 80),
            (16000, 10, 160),
            (16000, 20, 320),
            (32000, 10, 320),
            (44100, 10, 441),
            (48000, 10, 480),
        ]

        for sample_rate, frame_duration, expected_frames in test_cases:
            with self.subTest(sample_rate=sample_rate, frame_duration=frame_duration):
                analyzer = self.analyzer(sample_rate=sample_rate, frame_duration=frame_duration)
                # Before any session, from the constructor's sample rate.
                self.assertEqual(analyzer.num_frames_required(), expected_frames)

                analyzer.set_sample_rate(sample_rate)
                self.assertEqual(analyzer.num_frames_required(), expected_frames)
                self.assertEqual(self.vad_sessions()[-1].frame_duration, frame_duration)

    def test_num_frames_required_fallback(self):
        """Without a sample rate, the frame size assumes 16 kHz."""
        analyzer = self.analyzer(frame_duration=10)

        self.assertEqual(analyzer.num_frames_required(), 160)

    def test_voice_confidence_with_valid_buffer(self):
        """The session's probability is returned for a frame of audio."""
        analyzer = self.analyzer()
        analyzer.set_sample_rate(16000)

        confidence = analyzer.voice_confidence(_samples(160).tobytes())

        self.assertEqual(confidence, 0.75)
        self.assertEqual(len(self.vad_sessions()[0].calls), 1)

    def test_voice_confidence_without_session(self):
        """Test voice_confidence when session is not initialized."""
        analyzer = self.analyzer()

        self.assertEqual(analyzer.voice_confidence(_samples(160).tobytes()), 0.0)
        self.assertEqual(self.vad_sessions(), [])

    def test_voice_confidence_error_handling(self):
        """Test voice_confidence handles processing errors gracefully."""
        analyzer = self.analyzer()
        analyzer.set_sample_rate(16000)
        self.krisp.process_error = Exception("Processing error")

        self.assertEqual(analyzer.voice_confidence(_samples(160).tobytes()), 0.0)
        self.assertEqual(len(self.vad_sessions()[0].calls), 1)

    def test_voice_confidence_audio_conversion(self):
        """int16 audio is given to the session as float32 in [-1, 1)."""
        analyzer = self.analyzer()
        analyzer.set_sample_rate(16000)
        samples = np.array([1000, -2000, 3000, -4000, 32767, -32768], dtype=np.int16)

        analyzer.voice_confidence(samples.tobytes())

        [frame] = self.vad_sessions()[0].frames
        self.assertEqual(frame.dtype, np.float32)
        np.testing.assert_array_equal(frame, samples.astype(np.float32) / 32768.0)

    def test_voice_confidence_different_buffer_sizes(self):
        """Every buffer goes to the session whole, whatever its size."""
        analyzer = self.analyzer()
        analyzer.set_sample_rate(16000)
        sizes = [80, 160, 320, 480]

        for i, size in enumerate(sizes):
            self.krisp.probabilities["vad"] = i / 10
            self.assertEqual(analyzer.voice_confidence(_samples(size).tobytes()), i / 10)

        self.assertEqual([len(frame) for frame in self.vad_sessions()[0].frames], sizes)

    async def test_analyze_audio_detects_speech(self):
        """Frames above the confidence threshold for start_secs turn the state to speaking.

        min_volume is disabled so the session's probability alone drives VAD.
        """
        analyzer = self.analyzer(
            params=VADParams(confidence=0.7, start_secs=0.03, stop_secs=0.02, min_volume=0.0)
        )
        analyzer.set_sample_rate(16000)

        self.krisp.probabilities["vad"] = 0.9
        states = [await analyzer.analyze_audio(_samples(160).tobytes()) for _ in range(3)]
        self.assertEqual(states, [VADState.STARTING, VADState.STARTING, VADState.SPEAKING])

        self.krisp.probabilities["vad"] = 0.5
        states = [await analyzer.analyze_audio(_samples(160).tobytes()) for _ in range(2)]
        self.assertEqual(states, [VADState.STOPPING, VADState.QUIET])

        session = self.vad_sessions()[0]
        self.assertEqual([len(frame) for frame in session.frames], [160] * 5)

    async def test_vad_processor_reports_speech(self):
        """In a VADProcessor the analyzer runs at the pipeline's rate and reports speech."""
        analyzer = self.analyzer(
            params=VADParams(confidence=0.7, start_secs=0.02, stop_secs=0.02, min_volume=0.0)
        )
        self.krisp.probabilities["vad"] = 0.9

        def audio() -> InputAudioRawFrame:
            return InputAudioRawFrame(
                audio=_samples(160).tobytes(), sample_rate=16000, num_channels=1
            )

        def analyzed(count: int):
            return lambda: len(self.vad_sessions()[0].calls) == count

        await run_test(
            VADProcessor(vad_analyzer=analyzer),
            frames_to_send=[
                audio(),
                WaitUntilFrame(analyzed(1)),
                audio(),
                WaitUntilFrame(analyzed(2)),
            ],
            expected_down_frames=[
                SpeechControlParamsFrame,
                InputAudioRawFrame,
                InputAudioRawFrame,
                VADUserStartedSpeakingFrame,
                UserSpeakingFrame,
            ],
        )

        [session] = self.vad_sessions()
        self.assertEqual(session.sample_rate, 16000)

    async def test_cleanup(self):
        """cleanup() releases the SDK reference and drops the session."""
        analyzer = self.analyzer()
        analyzer.set_sample_rate(16000)

        await analyzer.cleanup()

        self.assertEqual(self.sdk_manager.get_reference_count(), 0)
        [session] = self.vad_sessions()
        self.assertTrue(session.released)
        self.assertEqual(analyzer.voice_confidence(_samples(160).tobytes()), 0.0)
        self.assertEqual(session.calls, [])

    async def test_cleanup_is_idempotent(self):
        """Test that repeated cleanup releases the SDK reference only once."""
        self.sdk_manager.acquire()
        analyzer = self.analyzer()
        analyzer.set_sample_rate(16000)

        await analyzer.cleanup()
        await analyzer.cleanup()

        self.assertEqual(self.sdk_manager.get_reference_count(), 1)

    async def test_cleanup_clears_a_session_created_after_a_previous_cleanup(self):
        """Test that cleanup drops the session even once the SDK reference is gone.

        An analyzer reused across sessions gets a new session from
        set_sample_rate(), which cleanup() must release regardless of whether it
        still holds an SDK reference.
        """
        analyzer = self.analyzer()
        analyzer.set_sample_rate(16000)
        await analyzer.cleanup()

        analyzer.set_sample_rate(16000)
        self.assertFalse(self.vad_sessions()[1].released)

        await analyzer.cleanup()
        self.assertTrue(self.vad_sessions()[1].released)

    def test_initialization_with_vad_params(self):
        """Test analyzer initialization with VAD parameters."""
        params = VADParams(confidence=0.8, start_secs=0.3, stop_secs=0.9)
        analyzer = self.analyzer(sample_rate=16000, params=params)

        self.assertEqual(analyzer.params.confidence, 0.8)
        self.assertEqual(analyzer.params.start_secs, 0.3)
        self.assertEqual(analyzer.params.stop_secs, 0.9)

    def test_set_sample_rate_replaces_session(self):
        """A new sample rate creates a new session, and the old one is dropped."""
        analyzer = self.analyzer()

        analyzer.set_sample_rate(16000)
        analyzer.set_sample_rate(48000)

        first, second = self.vad_sessions()
        self.assertEqual((first.sample_rate, second.sample_rate), (16000, 48000))
        self.assertTrue(first.released)
        self.assertFalse(second.released)

        analyzer.voice_confidence(_samples(480).tobytes())
        self.assertEqual((len(first.calls), len(second.calls)), (0, 1))


if __name__ == "__main__":
    unittest.main()
