#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import tempfile
import unittest
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

pytest.importorskip("aic_sdk")

from pipecat.audio.vad.aic_quail_vad import (  # noqa: E402
    DEFAULT_QUAIL_VAD_MODEL_ID,
    AICQuailVADAnalyzer,
)
from pipecat.audio.vad.vad_analyzer import VADParams, VADState  # noqa: E402
from tests.aic_helpers import (  # noqa: E402
    PIPECAT_SDK_ID,
    SAMPLE_RATE,
    VAD_MODULE,
    FakeAICSDK,
    FakeConfig,
    LogRecorder,
    normalized,
    samples,
)

# One 10 ms window at 16 kHz.
WINDOW = samples(160).tobytes()

INFERENCE_ERROR = "AIC VAD inference error"
BUFFER_SIZE_WARNING = "AIC VAD buffer size"


class TestAICQuailVADAnalyzer(unittest.IsolatedAsyncioTestCase):
    """AICQuailVADAnalyzer, driven through its sample rate, analysis and cleanup."""

    def setUp(self):
        self.sdk = self.enterContext(FakeAICSDK().installed())
        self.model_dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.logs = self.enterContext(LogRecorder(VAD_MODULE).installed())

    def create_analyzer(self, **kwargs) -> AICQuailVADAnalyzer:
        kwargs = {"license_key": "test-key", "model_download_dir": self.model_dir, **kwargs}
        return AICQuailVADAnalyzer(**kwargs)

    def started_analyzer(self, **kwargs) -> AICQuailVADAnalyzer:
        analyzer = self.create_analyzer(**kwargs)
        analyzer.set_sample_rate(SAMPLE_RATE)
        return analyzer

    def failed_construction(self, **kwargs) -> tuple[MagicMock, Exception]:
        """Construct an analyzer that fails, and return its executor and the error."""
        executor = MagicMock(spec=ThreadPoolExecutor)
        with patch("pipecat.audio.vad.vad_analyzer.ThreadPoolExecutor", return_value=executor):
            with self.assertRaises(RuntimeError) as ctx:
                self.create_analyzer(**kwargs)
        return executor, ctx.exception

    # --- Construction --------------------------------------------------------

    def test_requires_model_id_or_path_before_setting_sdk_id(self):
        with self.assertRaises(ValueError) as ctx:
            self.create_analyzer(model_id=None, model_path=None)

        self.assertIn("model_id", str(ctx.exception))
        self.assertIn("model_path", str(ctx.exception))
        self.assertEqual(self.sdk.sdk_ids, [])

    def test_sets_sdk_id(self):
        self.create_analyzer()

        self.assertEqual(self.sdk.sdk_ids, [PIPECAT_SDK_ID])

    def test_failed_model_download_shuts_down_executor(self):
        self.sdk.errors["download"] = RuntimeError("CDN unreachable")

        executor, _ = self.failed_construction()

        executor.shutdown.assert_called_once_with(wait=False)

    def test_failed_executor_shutdown_keeps_original_error(self):
        self.sdk.errors["download"] = RuntimeError("CDN unreachable")
        executor = MagicMock(spec=ThreadPoolExecutor)
        executor.shutdown.side_effect = RuntimeError("shutdown nope")

        with patch("pipecat.audio.vad.vad_analyzer.ThreadPoolExecutor", return_value=executor):
            with self.assertRaises(RuntimeError) as ctx:
                self.create_analyzer()

        self.assertIn("CDN unreachable", str(ctx.exception))

    def test_failed_set_sdk_id_shuts_down_executor(self):
        self.sdk.errors["set_sdk_id"] = RuntimeError("telemetry registration failed")

        executor, _ = self.failed_construction()

        executor.shutdown.assert_called_once_with(wait=False)
        self.assertEqual(self.sdk.loads, [])

    def test_failed_vad_creation_at_construction_shuts_down_executor(self):
        self.sdk.errors["Vad"] = RuntimeError("license expired")

        executor, error = self.failed_construction(sample_rate=SAMPLE_RATE)

        executor.shutdown.assert_called_once_with(wait=False)
        self.assertIn("license expired", str(error))

    def test_default_model_is_downloaded_to_the_home_cache(self):
        with patch.object(Path, "home", return_value=self.model_dir):
            AICQuailVADAnalyzer(license_key="test-key")

        download_dir = self.model_dir / ".cache" / "pipecat" / "aic-models"
        self.assertEqual(DEFAULT_QUAIL_VAD_MODEL_ID, "vad-ms-2.1-xxs-16khz")
        self.assertEqual(self.sdk.downloads, [("vad-ms-2.1-xxs-16khz", str(download_dir))])
        self.assertEqual(self.sdk.loads, [str(download_dir / "vad-ms-2.1-xxs-16khz.aicmodel")])
        self.assertTrue(download_dir.is_dir())

    def test_custom_download_dir(self):
        custom = self.model_dir / "custom-cache"

        self.create_analyzer(model_download_dir=custom)

        self.assertEqual(self.sdk.downloads, [(DEFAULT_QUAIL_VAD_MODEL_ID, str(custom))])

    def test_model_path_skips_download(self):
        model_path = self.model_dir / "custom.aicmodel"

        self.create_analyzer(model_id=None, model_path=model_path)

        self.assertEqual(self.sdk.downloads, [])
        self.assertEqual(self.sdk.loads, [str(model_path)])

    def test_legacy_vad_params_warn_and_are_ignored(self):
        for param, value in (
            ("speech_hold_duration", 0.08),
            ("minimum_speech_duration", 0.05),
            ("sensitivity", 0.7),
        ):
            with self.subTest(param=param):
                with self.assertWarnsRegex(DeprecationWarning, param):
                    self.create_analyzer(sample_rate=SAMPLE_RATE, **{param: value})
                self.assertEqual(self.sdk.vad.context.parameters, [])
                self.assertEqual(self.sdk.vad.config, FakeConfig(SAMPLE_RATE, 160))

    def test_no_deprecation_warning_without_legacy_params(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            self.create_analyzer()

    def test_sample_rate_at_construction_creates_vad(self):
        analyzer = self.create_analyzer(sample_rate=SAMPLE_RATE)

        self.assertEqual(len(self.sdk.vads), 1)
        self.assertIs(self.sdk.vad.model, self.sdk.models[0])
        self.assertEqual(self.sdk.vad.license_key, "test-key")
        self.assertEqual(self.sdk.vad.config, FakeConfig(SAMPLE_RATE, 160))
        self.assertEqual(analyzer.num_frames_required(), 160)
        analyzer.voice_confidence(WINDOW)
        self.assertEqual(self.sdk.vad.blocks[0].shape, (160,))

    # --- set_sample_rate -----------------------------------------------------

    def test_set_sample_rate_creates_vad(self):
        analyzer = self.create_analyzer()
        self.assertEqual(self.sdk.vads, [])

        analyzer.set_sample_rate(SAMPLE_RATE)

        self.assertEqual(len(self.sdk.vads), 1)
        self.assertEqual(analyzer.sample_rate, SAMPLE_RATE)
        self.assertEqual(analyzer.num_frames_required(), 160)
        self.assertEqual(self.sdk.vad.config, FakeConfig(SAMPLE_RATE, 160))

    def test_set_sample_rate_does_not_reload_model(self):
        analyzer = self.create_analyzer()

        analyzer.set_sample_rate(SAMPLE_RATE)
        analyzer.set_sample_rate(SAMPLE_RATE)

        self.assertEqual(len(self.sdk.downloads), 1)
        self.assertEqual(len(self.sdk.loads), 1)
        self.assertEqual(len(self.sdk.vads), 2)

    def test_failed_vad_creation_raises_and_keeps_previous_vad(self):
        analyzer = self.create_analyzer()
        self.sdk.errors["Vad"] = RuntimeError("license expired")
        with self.assertRaises(RuntimeError):
            analyzer.set_sample_rate(SAMPLE_RATE)
        self.assertEqual(analyzer.voice_confidence(WINDOW), 0.0)

        del self.sdk.errors["Vad"]
        analyzer.set_sample_rate(SAMPLE_RATE)
        first = self.sdk.vad
        first.probability = 0.8
        self.sdk.errors["Vad"] = RuntimeError("license expired")
        with self.assertRaises(RuntimeError):
            analyzer.set_sample_rate(8000)

        self.assertEqual(len(self.logs.matching("failed to construct Vad", "ERROR")), 2)
        self.assertFalse(first.terminated)
        self.assertEqual(analyzer.sample_rate, SAMPLE_RATE)
        self.assertEqual(analyzer.num_frames_required(), 160)
        self.assertEqual(analyzer.voice_confidence(WINDOW), 0.8)
        self.assertEqual(len(first.blocks), 1)

    def test_failure_after_vad_creation_keeps_previous_window(self):
        analyzer = self.started_analyzer()
        self.sdk.errors["get_prediction_delay"] = RuntimeError("SDK error")

        with self.assertRaises(RuntimeError):
            analyzer.set_sample_rate(8000)

        self.assertEqual(len(self.sdk.vads), 2)
        self.assertEqual(analyzer.sample_rate, SAMPLE_RATE)
        self.assertEqual(analyzer.num_frames_required(), 160)

    def test_set_sample_rate_again_ends_previous_vad(self):
        analyzer = self.started_analyzer()
        first = self.sdk.vad

        analyzer.set_sample_rate(SAMPLE_RATE)

        self.assertTrue(first.terminated)
        self.assertFalse(self.sdk.vad.terminated)

    def test_set_sample_rate_again_tolerates_failure_to_end_previous_vad(self):
        analyzer = self.started_analyzer()
        self.sdk.vad.terminate_error = RuntimeError("flaky")

        analyzer.set_sample_rate(SAMPLE_RATE)

        self.sdk.vad.probability = 0.6
        self.assertEqual(analyzer.voice_confidence(WINDOW), 0.6)
        self.assertEqual(len(self.logs.matching("Old Vad termination failed", "DEBUG")), 1)

    async def test_analysis_window_follows_model_block_size(self):
        self.sdk.block_sizes[SAMPLE_RATE] = 240
        analyzer = self.started_analyzer()
        audio = samples(240)

        self.assertEqual(analyzer.num_frames_required(), 240)
        await analyzer.analyze_audio(audio.tobytes())

        self.assertEqual(len(self.sdk.vad.blocks), 1)
        np.testing.assert_array_equal(self.sdk.vad.blocks[0], normalized(audio))
        await analyzer.cleanup()

    # --- num_frames_required -------------------------------------------------

    async def test_num_frames_required_without_vad(self):
        self.sdk.block_sizes[24000] = 256
        analyzer = self.create_analyzer()
        self.assertEqual(analyzer.num_frames_required(), 160)

        analyzer.set_sample_rate(24000)
        self.assertEqual(analyzer.num_frames_required(), 256)

        # Without a VAD, 10 ms at the sample rate.
        await analyzer.cleanup()
        self.assertEqual(analyzer.num_frames_required(), 240)

    # --- voice_confidence ----------------------------------------------------

    def test_voice_confidence_before_vad_is_zero(self):
        analyzer = self.create_analyzer()

        self.assertEqual(analyzer.voice_confidence(WINDOW), 0.0)

    def test_voice_confidence_returns_raw_probability(self):
        analyzer = self.started_analyzer()
        self.sdk.vad.probability = 0.42
        audio = samples(160)

        self.assertEqual(analyzer.voice_confidence(audio.tobytes()), 0.42)

        self.assertEqual(len(self.sdk.vad.blocks), 1)
        np.testing.assert_array_equal(self.sdk.vad.blocks[0], normalized(audio))

    def test_voice_confidence_clamps_to_unit_range(self):
        analyzer = self.started_analyzer()

        for probability, expected in (
            (0.97, 0.97),
            (0.01, 0.01),
            (0.0, 0.0),
            (1.0, 1.0),
            (1.5, 1.0),
            (-0.2, 0.0),
        ):
            with self.subTest(probability=probability):
                self.sdk.vad.probability = probability
                self.assertEqual(analyzer.voice_confidence(WINDOW), expected)

    def test_processing_error_returns_zero_and_is_logged_once(self):
        analyzer = self.started_analyzer()
        self.sdk.vad.process_error = RuntimeError("boom")
        self.sdk.vad.probability = 0.9

        self.assertEqual(analyzer.voice_confidence(WINDOW), 0.0)
        self.assertEqual(analyzer.voice_confidence(WINDOW), 0.0)

        self.assertEqual(len(self.logs.matching(INFERENCE_ERROR, "ERROR")), 1)
        self.assertEqual(len(self.logs.matching(INFERENCE_ERROR, "DEBUG")), 1)

    def test_probability_error_returns_zero_and_is_logged(self):
        analyzer = self.started_analyzer()
        self.sdk.vad.probability_error = RuntimeError("boom")
        self.sdk.vad.probability = 0.9

        self.assertEqual(analyzer.voice_confidence(WINDOW), 0.0)

        self.assertEqual(len(self.sdk.vad.blocks), 1)
        self.assertEqual(len(self.logs.matching(f"{INFERENCE_ERROR}: boom", "ERROR")), 1)

    def test_successful_inference_logs_next_error_again(self):
        analyzer = self.started_analyzer()
        self.sdk.vad.probability = 0.5

        self.sdk.vad.process_error = RuntimeError("transient")
        analyzer.voice_confidence(WINDOW)
        self.sdk.vad.process_error = None
        self.assertEqual(analyzer.voice_confidence(WINDOW), 0.5)
        self.sdk.vad.process_error = RuntimeError("transient")
        analyzer.voice_confidence(WINDOW)

        self.assertEqual(len(self.logs.matching(INFERENCE_ERROR, "ERROR")), 2)
        self.assertEqual(self.logs.matching(INFERENCE_ERROR, "DEBUG"), [])

    def test_wrong_buffer_size_returns_zero_and_warns_once_per_vad(self):
        analyzer = self.started_analyzer()
        self.sdk.vad.probability = 0.9
        # One sample too many.
        wrong = samples(161).tobytes()

        self.assertEqual(analyzer.voice_confidence(wrong), 0.0)
        self.assertEqual(analyzer.voice_confidence(wrong), 0.0)
        self.assertEqual(self.sdk.vad.blocks, [])
        self.assertEqual(len(self.logs.matching(BUFFER_SIZE_WARNING, "WARNING")), 1)

        analyzer.set_sample_rate(SAMPLE_RATE)
        analyzer.voice_confidence(wrong)
        self.assertEqual(len(self.logs.matching(BUFFER_SIZE_WARNING, "WARNING")), 2)

    async def test_vad_params_decide_speech(self):
        params = VADParams(confidence=0.7, start_secs=0.05, stop_secs=0.05, min_volume=0.0)
        analyzer = self.started_analyzer(params=params)

        self.sdk.vad.probability = 0.9
        states = [await analyzer.analyze_audio(WINDOW) for _ in range(5)]
        self.assertEqual(states, [VADState.STARTING] * 4 + [VADState.SPEAKING])

        self.sdk.vad.probability = 0.6
        states = [await analyzer.analyze_audio(WINDOW) for _ in range(5)]
        self.assertEqual(states, [VADState.STOPPING] * 4 + [VADState.QUIET])
        await analyzer.cleanup()

    # --- Cleanup -------------------------------------------------------------

    async def test_cleanup_ends_vad_and_releases_model(self):
        analyzer = self.started_analyzer()
        vad = self.sdk.vad
        vad.probability = 0.9

        await analyzer.cleanup()

        self.assertEqual(vad.terminations, 1)
        self.assertEqual(analyzer.voice_confidence(WINDOW), 0.0)
        self.assertEqual(vad.blocks, [])
        # The model was released, so a new sample rate loads it again.
        analyzer.set_sample_rate(SAMPLE_RATE)
        self.assertEqual(len(self.sdk.loads), 2)
        self.assertEqual(vad.terminations, 1)

    async def test_cleanup_tolerates_failure_to_end_vad(self):
        analyzer = self.started_analyzer()
        self.sdk.vad.terminate_error = RuntimeError("nope")
        self.sdk.vad.probability = 0.9

        await analyzer.cleanup()

        self.assertEqual(analyzer.voice_confidence(WINDOW), 0.0)
        self.assertEqual(len(self.logs.matching("AIC VAD session termination failed", "DEBUG")), 1)

    async def test_cleanup_without_vad(self):
        analyzer = self.create_analyzer()

        await analyzer.cleanup()

        self.assertEqual(self.sdk.vads, [])


if __name__ == "__main__":
    unittest.main()
