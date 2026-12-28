#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

aic_sdk = pytest.importorskip("aic_sdk")

from pipecat.audio.filters.aic_filter import AICFilter, AICModelManager  # noqa: E402
from pipecat.frames.frames import FilterEnableFrame  # noqa: E402
from tests.aic_helpers import (  # noqa: E402
    FILTER_MODULE,
    PIPECAT_SDK_ID,
    SAMPLE_RATE,
    FakeAICSDK,
    FakeConfig,
    LogRecorder,
    enhanced,
    normalized,
    samples,
    wait_until,
)

BYPASS = aic_sdk.EnhancerParameter.Bypass
ENHANCEMENT_LEVEL = aic_sdk.EnhancerParameter.EnhancementLevel

# Samples in the fake model's 10 ms block at 16 kHz.
BLOCK = 160


class TestAICFilter(unittest.IsolatedAsyncioTestCase):
    """AICFilter, driven through start(), filter(), stop() and its control frames."""

    def setUp(self):
        self.sdk = self.enterContext(FakeAICSDK().installed())
        self.model_dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.logs = self.enterContext(LogRecorder(FILTER_MODULE).installed())

    def create_filter(self, **kwargs) -> AICFilter:
        kwargs = {
            "license_key": "test-key",
            "model_id": "test-model",
            "model_download_dir": self.model_dir,
            **kwargs,
        }
        return AICFilter(**kwargs)

    async def start_filter(self, **kwargs) -> AICFilter:
        audio_filter = self.create_filter(**kwargs)
        await audio_filter.start(SAMPLE_RATE)
        return audio_filter

    # --- Construction --------------------------------------------------------

    def test_requires_model_id_or_path(self):
        with self.assertRaises(ValueError) as ctx:
            AICFilter(license_key="test-key")

        self.assertIn("model_id", str(ctx.exception))
        self.assertIn("model_path", str(ctx.exception))

    def test_rejects_enhancement_level_out_of_range(self):
        for level in (1.5, -0.1):
            with self.subTest(level=level):
                with self.assertRaises(ValueError) as ctx:
                    self.create_filter(enhancement_level=level)
                self.assertIn("enhancement_level", str(ctx.exception))

    def test_sets_sdk_id(self):
        self.create_filter()

        self.assertEqual(self.sdk.sdk_ids, [PIPECAT_SDK_ID])

    # --- Start ---------------------------------------------------------------

    async def test_start_downloads_model_and_creates_enhancer(self):
        await self.start_filter()

        model_path = str(self.model_dir / "test-model.aicmodel")
        self.assertEqual(self.sdk.downloads, [("test-model", str(self.model_dir))])
        self.assertEqual(self.sdk.loads, [model_path])
        model = self.sdk.models[0]
        self.assertEqual(self.sdk.configs, [FakeConfig(SAMPLE_RATE, BLOCK, model)])
        self.assertEqual(len(self.sdk.enhancers), 1)
        self.assertIs(self.sdk.enhancer.model, model)
        self.assertEqual(self.sdk.enhancer.license_key, "test-key")
        self.assertIs(self.sdk.enhancer.config, self.sdk.configs[0])

    async def test_start_loads_model_from_path(self):
        model_path = self.model_dir / "local.aicmodel"

        for model_id in (None, "ignored-model"):
            with self.subTest(model_id=model_id):
                audio_filter = await self.start_filter(model_id=model_id, model_path=model_path)
                await audio_filter.stop()

        self.assertEqual(self.sdk.downloads, [])
        self.assertEqual(self.sdk.loads, [str(model_path)] * 2)

    async def test_default_download_dir_is_under_the_home_cache(self):
        with patch.object(Path, "home", return_value=self.model_dir):
            audio_filter = AICFilter(license_key="test-key", model_id="test-model")
        await audio_filter.start(SAMPLE_RATE)

        download_dir = self.model_dir / ".cache" / "pipecat" / "aic-models"
        self.assertEqual(self.sdk.downloads, [("test-model", str(download_dir))])
        self.assertTrue(download_dir.is_dir())
        await audio_filter.stop()

    async def test_start_without_enhancement_level_keeps_model_default(self):
        await self.start_filter()

        context = self.sdk.enhancer.context
        self.assertEqual(context.values(BYPASS), [0.0])
        self.assertEqual(context.values(ENHANCEMENT_LEVEL), [])
        self.assertEqual(len(self.logs.matching("using the model's default behavior")), 1)

    async def test_start_applies_enhancement_level(self):
        await self.start_filter(enhancement_level=0.65)

        context = self.sdk.enhancer.context
        self.assertEqual(context.values(BYPASS), [0.0])
        self.assertEqual(context.values(ENHANCEMENT_LEVEL), [0.65])
        self.assertEqual(self.logs.matching("using the model's default behavior"), [])

    async def test_unsupported_enhancement_level_is_tried_once(self):
        self.sdk.parameter_errors = [(ENHANCEMENT_LEVEL, aic_sdk.ParameterOutOfRangeError("range"))]
        audio_filter = await self.start_filter(enhancement_level=0.65)
        first = self.sdk.enhancer

        audio = samples(BLOCK)
        self.assertEqual(await audio_filter.filter(audio.tobytes()), enhanced(audio))
        self.assertEqual(len(self.logs.matching("out-of-range", "WARNING")), 1)

        await audio_filter.process_frame(FilterEnableFrame(enable=False))
        await audio_filter.process_frame(FilterEnableFrame(enable=True))
        await audio_filter.stop()
        await audio_filter.start(SAMPLE_RATE)

        self.assertEqual(first.context.values(ENHANCEMENT_LEVEL), [0.65])
        self.assertEqual(first.context.values(BYPASS), [0.0, 1.0, 0.0])
        self.assertEqual(self.sdk.enhancer.context.values(ENHANCEMENT_LEVEL), [])

    async def test_enhancer_creation_failure_raises_and_passes_audio_through(self):
        self.sdk.errors["Enhancer"] = RuntimeError("SDK init failed")
        audio_filter = self.create_filter()

        with self.assertRaises(RuntimeError):
            await audio_filter.start(SAMPLE_RATE)

        audio = samples(BLOCK).tobytes()
        self.assertEqual(await audio_filter.filter(audio), audio)
        self.assertEqual(self.sdk.enhancers, [])

    # --- Control frames ------------------------------------------------------

    async def test_disable_frame_bypasses_enhancement(self):
        audio_filter = await self.start_filter(enhancement_level=0.7)

        await audio_filter.process_frame(FilterEnableFrame(enable=False))

        context = self.sdk.enhancer.context
        self.assertEqual(context.values(BYPASS), [0.0, 1.0])
        self.assertEqual(context.values(ENHANCEMENT_LEVEL), [0.7, 0.7])

    async def test_enable_frame_restores_enhancement(self):
        audio_filter = await self.start_filter(enhancement_level=0.7)

        await audio_filter.process_frame(FilterEnableFrame(enable=False))
        await audio_filter.process_frame(FilterEnableFrame(enable=True))

        context = self.sdk.enhancer.context
        self.assertEqual(context.values(BYPASS), [0.0, 1.0, 0.0])
        self.assertEqual(context.values(ENHANCEMENT_LEVEL), [0.7, 0.7, 0.7])

    async def test_disable_frame_before_start_applies_at_start(self):
        audio_filter = self.create_filter()

        await audio_filter.process_frame(FilterEnableFrame(enable=False))
        await audio_filter.start(SAMPLE_RATE)

        self.assertEqual(self.sdk.enhancer.context.values(BYPASS), [1.0])

    async def test_enable_frame_parameter_failure_is_logged(self):
        audio_filter = await self.start_filter(enhancement_level=0.5)
        first = self.sdk.enhancer
        self.sdk.parameter_errors = [(BYPASS, RuntimeError("boom"))]

        await audio_filter.process_frame(FilterEnableFrame(enable=False))

        self.assertEqual(first.context.values(BYPASS), [0.0, 1.0])
        self.assertEqual(first.context.values(ENHANCEMENT_LEVEL), [0.5])
        self.assertEqual(len(self.logs.matching("AIC set_parameter failed: boom", "ERROR")), 1)

        # The frame still turned enhancement off.
        self.sdk.parameter_errors = []
        await audio_filter.stop()
        await audio_filter.start(SAMPLE_RATE)
        self.assertEqual(self.sdk.enhancer.context.values(BYPASS), [1.0])

    # --- Filtering -----------------------------------------------------------

    async def test_filter_passes_audio_through_before_start(self):
        audio_filter = self.create_filter()

        self.assertEqual(await audio_filter.filter(b"\x00\x01\x02\x03"), b"\x00\x01\x02\x03")

    async def test_filter_enhances_whole_blocks(self):
        audio_filter = await self.start_filter()
        audio = samples(3 * BLOCK)

        self.assertEqual(await audio_filter.filter(audio.tobytes()), enhanced(audio))

        blocks = self.sdk.enhancer.blocks
        self.assertEqual(len(blocks), 3)
        for i, block in enumerate(blocks):
            np.testing.assert_array_equal(block, normalized(audio[i * BLOCK : (i + 1) * BLOCK]))

    async def test_filter_buffers_partial_blocks(self):
        audio_filter = await self.start_filter()
        audio = samples(580)

        self.assertEqual(await audio_filter.filter(audio[:100].tobytes()), b"")
        self.assertEqual(await audio_filter.filter(audio[100:160].tobytes()), enhanced(audio[:160]))
        # One block and 90 samples: the 90 samples wait for the next audio.
        self.assertEqual(
            await audio_filter.filter(audio[160:410].tobytes()), enhanced(audio[160:320])
        )
        self.assertEqual(
            await audio_filter.filter(audio[410:480].tobytes()), enhanced(audio[320:480])
        )
        self.assertEqual(await audio_filter.filter(audio[480:].tobytes()), b"")

        self.assertEqual(len(self.sdk.enhancer.blocks), 3)

    async def test_stop_ends_session_and_releases_model(self):
        audio_filter = await self.start_filter()
        first = self.sdk.enhancer

        await audio_filter.stop()

        self.assertTrue(first.terminated)
        audio = samples(BLOCK).tobytes()
        self.assertEqual(await audio_filter.filter(audio), audio)
        self.assertEqual(first.blocks, [])
        # The model was released, so starting again loads it again.
        await audio_filter.start(SAMPLE_RATE)
        self.assertEqual(len(self.sdk.loads), 2)
        self.assertIsNot(self.sdk.enhancer, first)

    async def test_stop_releases_model_when_ending_session_fails(self):
        audio_filter = await self.start_filter()
        self.sdk.enhancer.terminate_error = RuntimeError("terminate failed")

        await audio_filter.stop()

        await audio_filter.start(SAMPLE_RATE)
        self.assertEqual(len(self.sdk.loads), 2)

    async def test_stop_without_start(self):
        audio_filter = self.create_filter()

        await audio_filter.stop()

        self.assertEqual(self.sdk.loads, [])

    async def test_stop_discards_buffered_audio(self):
        audio_filter = await self.start_filter()
        audio = samples(360)
        await audio_filter.filter(audio[:100].tobytes())

        await audio_filter.stop()
        await audio_filter.start(SAMPLE_RATE)

        self.assertEqual(await audio_filter.filter(audio[100:160].tobytes()), b"")
        self.assertEqual(await audio_filter.filter(audio[160:].tobytes()), enhanced(audio[100:260]))

    async def test_processing_error_is_raised_and_later_audio_passes_through(self):
        audio_filter = await self.start_filter()
        self.sdk.enhancer.fail(aic_sdk.ProcessingNotAllowedError("license rejected"), 2)

        # Three blocks and 50 samples: the first block is enhanced, the second fails.
        with self.assertRaises(aic_sdk.ProcessingNotAllowedError):
            await audio_filter.filter(samples(530).tobytes())

        later = samples(100, start=530).tobytes()
        self.assertEqual(await audio_filter.filter(later), later)
        self.assertEqual(len(self.sdk.enhancer.blocks), 2)

        # Starting again enhances again, without the audio buffered before the error.
        await audio_filter.start(SAMPLE_RATE)
        audio = samples(BLOCK, start=1000)
        self.assertEqual(await audio_filter.filter(audio[:100].tobytes()), b"")
        self.assertEqual(await audio_filter.filter(audio[100:].tobytes()), enhanced(audio))

    async def test_restart_after_processing_error_enhances_again(self):
        audio_filter = self.create_filter()
        taps = []
        audio_filter.set_pre_process_tap(lambda block, sample_rate: taps.append(sample_rate))
        await audio_filter.start(SAMPLE_RATE)
        self.sdk.enhancer.fail(aic_sdk.ProcessingNotAllowedError("license rejected"))
        audio = samples(BLOCK)

        with self.assertRaises(aic_sdk.ProcessingNotAllowedError):
            await audio_filter.filter(audio.tobytes())
        self.assertEqual(taps, [SAMPLE_RATE])

        # Passing through: neither the SDK nor the tap sees audio.
        self.assertEqual(await audio_filter.filter(audio.tobytes()), audio.tobytes())
        self.assertEqual(taps, [SAMPLE_RATE])
        self.assertEqual(len(self.sdk.enhancer.blocks), 1)

        await audio_filter.stop()
        await audio_filter.start(SAMPLE_RATE)

        self.assertEqual(await audio_filter.filter(audio.tobytes()), enhanced(audio))
        self.assertEqual(len(self.sdk.enhancer.blocks), 1)
        self.assertEqual(taps, [SAMPLE_RATE, SAMPLE_RATE])

    async def test_start_stop_cycles_at_each_sample_rate(self):
        audio_filter = self.create_filter()
        rates = [16000, 24000, 48000]

        for sample_rate in rates:
            with self.subTest(sample_rate=sample_rate):
                await audio_filter.start(sample_rate)
                audio = samples(sample_rate // 100)
                self.assertEqual(await audio_filter.filter(audio.tobytes()), enhanced(audio))
                await audio_filter.stop()
                self.assertTrue(self.sdk.enhancer.terminated)
                self.assertEqual(await audio_filter.filter(audio.tobytes()), audio.tobytes())

        self.assertEqual([c.sample_rate for c in self.sdk.configs], rates)
        self.assertEqual([c.block_size for c in self.sdk.configs], [160, 240, 480])

    async def test_concurrent_filter_calls(self):
        """Concurrent calls keep the blocks in order, also when a call holds several blocks."""
        audio_filter = await self.start_filter()
        # 1.5 blocks per call, so some calls hold two blocks.
        audio = samples(30 * BLOCK)
        chunks = np.split(audio, 20)

        results = await asyncio.gather(*(audio_filter.filter(c.tobytes()) for c in chunks))

        self.assertEqual(b"".join(results), enhanced(audio))
        blocks = np.split(audio, 30)
        for processed, block in zip(self.sdk.enhancer.blocks, blocks, strict=True):
            np.testing.assert_array_equal(processed, normalized(block))
        await audio_filter.stop()

    async def test_enhancer_runs_off_the_event_loop(self):
        audio_filter = await self.start_filter()

        await audio_filter.filter(samples(BLOCK).tobytes())
        await audio_filter.stop()

        threads = {thread for _, thread in self.sdk.enhancer.calls}
        self.assertEqual(len(threads), 1)
        self.assertIsNot(threads.pop(), threading.current_thread())

    async def test_stop_while_a_block_is_processed(self):
        """stop() waits for the running block without blocking the loop, then ends the session."""
        processing = threading.Event()
        release = threading.Event()

        def hold_processing():
            processing.set()
            release.wait(5)

        self.sdk.process_hook = hold_processing
        audio_filter = await self.start_filter()
        audio = samples(BLOCK)

        filter_task = asyncio.create_task(audio_filter.filter(audio.tobytes()))
        await wait_until(processing.is_set, "the block to be processed")
        stop_task = asyncio.create_task(audio_filter.stop())
        await asyncio.sleep(0.05)
        self.assertFalse(stop_task.done())
        self.assertFalse(self.sdk.enhancer.terminated)

        release.set()
        result = await filter_task
        await stop_task

        self.assertEqual(result, enhanced(audio))
        self.assertEqual(
            [name for name, _ in self.sdk.enhancer.calls], ["process", "terminate_session"]
        )

    # --- Pre-process tap -----------------------------------------------------

    async def test_tap_receives_blocks_before_enhancement(self):
        audio_filter = self.create_filter()
        calls = []
        audio_filter.set_pre_process_tap(lambda block, rate: calls.append((block.copy(), rate)))
        await audio_filter.start(SAMPLE_RATE)
        audio = samples(2 * BLOCK)

        await audio_filter.filter(audio.tobytes())

        self.assertEqual([rate for _, rate in calls], [SAMPLE_RATE, SAMPLE_RATE])
        np.testing.assert_array_equal(
            np.concatenate([block for block, _ in calls]), normalized(audio)
        )

    async def test_tap_removed_with_none(self):
        audio_filter = self.create_filter()
        calls = []
        audio_filter.set_pre_process_tap(lambda block, rate: calls.append(rate))
        await audio_filter.start(SAMPLE_RATE)

        audio_filter.set_pre_process_tap(None)
        await audio_filter.filter(samples(BLOCK).tobytes())

        self.assertEqual(calls, [])

    async def test_tap_kept_across_stop_and_start(self):
        audio_filter = self.create_filter()
        calls = []
        audio_filter.set_pre_process_tap(lambda block, rate: calls.append(rate))
        await audio_filter.start(SAMPLE_RATE)
        await audio_filter.stop()

        await audio_filter.start(SAMPLE_RATE)
        await audio_filter.filter(samples(BLOCK).tobytes())

        self.assertEqual(calls, [SAMPLE_RATE])


class TestAICModelManager(unittest.IsolatedAsyncioTestCase):
    """AICModelManager shares one model per path or ID until its last release."""

    def setUp(self):
        self.sdk = self.enterContext(FakeAICSDK().installed())
        self.model_dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.logs = self.enterContext(LogRecorder(FILTER_MODULE).installed())

    async def test_shares_model_until_last_release(self):
        model_path = self.model_dir / "shared.aicmodel"

        model, key = await AICModelManager.acquire(model_path=model_path)
        second, second_key = await AICModelManager.acquire(model_path=model_path)
        self.assertIs(second, model)
        self.assertEqual(second_key, key)

        AICModelManager.release(key)
        third, _ = await AICModelManager.acquire(model_path=model_path)
        self.assertIs(third, model)
        self.assertEqual(self.sdk.loads, [str(model_path)])

        AICModelManager.release(key)
        AICModelManager.release(key)
        reloaded, _ = await AICModelManager.acquire(model_path=model_path)
        self.assertIsNot(reloaded, model)
        self.assertEqual(self.sdk.loads, [str(model_path)] * 2)
        AICModelManager.release(key)

    async def test_concurrent_acquires_share_one_load(self):
        model_path = self.model_dir / "concurrent.aicmodel"
        self.sdk.load_gate = gate = threading.Event()

        acquires = [
            asyncio.create_task(AICModelManager.acquire(model_path=model_path)) for _ in range(3)
        ]
        await wait_until(self.sdk.loading.is_set, "the model to start loading")
        gate.set()
        results = await asyncio.gather(*acquires)

        self.assertEqual(len(self.sdk.loads), 1)
        model = self.sdk.models[0]
        self.assertEqual([m for m, _ in results], [model] * 3)
        key = results[0][1]
        self.assertEqual([k for _, k in results], [key] * 3)

        # Three references: two releases keep the model, the third evicts it.
        AICModelManager.release(key)
        AICModelManager.release(key)
        self.assertIs((await AICModelManager.acquire(model_path=model_path))[0], model)
        AICModelManager.release(key)
        AICModelManager.release(key)
        await AICModelManager.acquire(model_path=model_path)
        self.assertEqual(len(self.sdk.loads), 2)
        AICModelManager.release(key)

    async def test_acquire_by_model_id_downloads_model(self):
        download_dir = self.model_dir / "downloads"

        model, key = await AICModelManager.acquire(
            model_id="test-model-id", model_download_dir=download_dir
        )

        self.assertTrue(download_dir.is_dir())
        self.assertEqual(self.sdk.downloads, [("test-model-id", str(download_dir))])
        self.assertEqual(self.sdk.loads, [str(download_dir / "test-model-id.aicmodel")])
        self.assertIs(model, self.sdk.models[0])
        AICModelManager.release(key)

    async def test_acquire_requires_model_path_or_id_and_dir(self):
        with self.assertRaises(ValueError) as ctx:
            await AICModelManager.acquire()
        self.assertIn("model_path", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            await AICModelManager.acquire(model_id="x")
        self.assertIn("model_download_dir", str(ctx.exception))

        self.assertEqual(self.sdk.downloads, [])
        self.assertEqual(self.sdk.loads, [])

    def test_release_of_unknown_key_warns(self):
        AICModelManager.release("unknown-key")

        self.assertEqual(len(self.logs.matching("release unknown key='unknown-key'", "WARNING")), 1)


if __name__ == "__main__":
    unittest.main()
