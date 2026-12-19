#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("aic_sdk")

from pipecat.audio.filters.aic_filter import AICFilter, AICModelManager  # noqa: E402
from pipecat.frames.frames import (  # noqa: E402
    CancelFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
)
from pipecat.observers.aic_tyto_observer import (  # noqa: E402
    DEFAULT_TYTO_MODEL_ID,
    AICAudioQualityScores,
    AICTytoObserver,
)
from pipecat.observers.base_observer import FramePushed  # noqa: E402
from pipecat.processors.filters.identity_filter import IdentityFilter  # noqa: E402
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor  # noqa: E402
from pipecat.transports.base_transport import TransportParams  # noqa: E402
from pipecat.utils.asyncio.task_manager import TaskManager  # noqa: E402
from tests.aic_helpers import (  # noqa: E402
    FILTER_MODULE,
    OBSERVER_MODULE,
    PIPECAT_SDK_ID,
    SAMPLE_RATE,
    FakeAICSDK,
    FakeAnalysisResult,
    FakeConfig,
    InputTransport,
    LogRecorder,
    PipelineRun,
    audio_frame,
    normalized,
    samples,
    wait_until,
)


def scores(**values) -> AICAudioQualityScores:
    """Scores that are zero but for ``values``."""
    return AICAudioQualityScores(
        **{**dict.fromkeys(AICAudioQualityScores.model_fields, 0.0), **values}
    )


class CancelProbe(FrameProcessor):
    """Holds a CancelFrame until ``hold`` returns."""

    def __init__(self, hold):
        super().__init__()
        self.hold = hold

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, CancelFrame):
            await self.hold()
        await self.push_frame(frame, direction)


class AudioSink(FrameProcessor):
    """Records the audio frames that reach it."""

    def __init__(self):
        super().__init__()
        self.frames: list[InputAudioRawFrame] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, InputAudioRawFrame):
            self.frames.append(frame)
        await self.push_frame(frame, direction)


class TestAICTytoObserver(unittest.IsolatedAsyncioTestCase):
    """AICTytoObserver, run in a pipeline on a fake SDK."""

    def setUp(self):
        self.sdk = self.enterContext(FakeAICSDK().installed())
        self.model_dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.logs = self.enterContext(LogRecorder(OBSERVER_MODULE).installed())
        self.filter_logs = self.enterContext(LogRecorder(FILTER_MODULE).installed())
        self.results: list[tuple[AICAudioQualityScores, float]] = []
        self.summaries = []

    def create_observer(self, **kwargs) -> AICTytoObserver:
        kwargs = {"license_key": "test-key", "model_download_dir": self.model_dir, **kwargs}
        observer = AICTytoObserver(**kwargs)

        @observer.event_handler("on_analysis_result")
        async def on_analysis_result(observer, scores, audio_secs):
            self.results.append((scores, audio_secs))

        @observer.event_handler("on_call_summary")
        async def on_call_summary(observer, summary):
            self.summaries.append(summary)

        return observer

    def create_filter(self) -> AICFilter:
        return AICFilter(
            license_key="test-key", model_id="quail-test", model_download_dir=self.model_dir
        )

    def pipeline(self, observer: AICTytoObserver, *processors: FrameProcessor) -> PipelineRun:
        return PipelineRun(list(processors) or [IdentityFilter()], [observer])

    def filter_run(self, observer: AICTytoObserver, audio_filter: AICFilter) -> PipelineRun:
        """A pipeline whose input transport runs ``audio_filter`` on the audio it receives."""
        self.sink = AudioSink()
        transport = InputTransport(
            TransportParams(audio_in_enabled=True, audio_in_filter=audio_filter)
        )
        return PipelineRun([transport, self.sink], [observer])

    async def wait_results(self, count: int):
        await wait_until(lambda: len(self.results) == count, f"{count} analysis results")

    async def wait_buffered(self, blocks: int):
        """Wait until the observer has buffered ``blocks`` blocks of audio."""
        await wait_until(
            lambda: self.sdk.collectors and len(self.sdk.collectors[-1].blocks) == blocks,
            f"{blocks} blocks buffered",
        )

    async def push_directly(self, observer: AICTytoObserver, frame: Frame):
        """Tell the observer about a frame pushed downstream, outside a pipeline."""
        await observer.on_push_frame(
            FramePushed(
                source=IdentityFilter(),
                destination=IdentityFilter(),
                frame=frame,
                direction=FrameDirection.DOWNSTREAM,
                timestamp=0,
            )
        )

    # --- Construction --------------------------------------------------------

    def test_init_validation(self):
        with self.assertRaises(ValueError):
            AICTytoObserver(license_key="k", model_id=None, model_path=None)
        with self.assertRaises(ValueError):
            AICTytoObserver(license_key="k", degraded_threshold=1.5)

    def test_sets_sdk_id(self):
        self.create_observer()

        self.assertEqual(self.sdk.sdk_ids, [PIPECAT_SDK_ID])

    # --- Analysis ------------------------------------------------------------

    async def test_setup_loads_tyto_model(self):
        observer = self.create_observer()

        async with self.pipeline(observer).running() as run:
            await run.end()

        model_path = str(self.model_dir / f"{DEFAULT_TYTO_MODEL_ID}.aicmodel")
        self.assertEqual(self.sdk.downloads, [(DEFAULT_TYTO_MODEL_ID, str(self.model_dir))])
        self.assertEqual(self.sdk.loads, [model_path])
        self.assertEqual(self.sdk.pairs, [(self.sdk.models[0], "test-key")])

    async def test_no_analysis_before_window_is_full(self):
        observer = self.create_observer()

        async with self.pipeline(observer).running() as run:
            await run.send(audio_frame(3.0))
            await self.wait_buffered(300)
            await run.end()

        self.assertEqual(self.sdk.analyses, 0)
        self.assertEqual(self.results, [])
        self.assertEqual(self.summaries, [])

    async def test_analysis_runs_every_five_seconds_of_audio(self):
        observer = self.create_observer()

        async with self.pipeline(observer).running() as run:
            await run.send(*[audio_frame(1.0) for _ in range(5)])
            await self.wait_results(1)
            await run.send(*[audio_frame(1.0) for _ in range(5)])
            await self.wait_results(2)
            await run.send(audio_frame(1.0))
            await self.wait_buffered(1100)
            await run.end()

        self.assertEqual([audio_secs for _, audio_secs in self.results], [5.0, 10.0])
        self.assertEqual(self.sdk.analyses, 2)

    async def test_one_analysis_at_a_time(self):
        """Audio that completes a window during an analysis starts the next one after it."""
        observer = self.create_observer()
        self.sdk.analysis_gate = threading.Event()

        async with self.pipeline(observer).running() as run:
            await run.send(audio_frame(6.0))
            await wait_until(lambda: self.sdk.analyses == 1, "the first analysis to start")
            await run.send(audio_frame(5.0))
            await self.wait_buffered(1100)
            self.sdk.analysis_gate.set()
            await self.wait_results(1)
            await run.send(audio_frame(0.01))
            await self.wait_results(2)
            await run.end()

        self.assertEqual([round(secs, 2) for _, secs in self.results], [6.0, 11.01])

    async def test_no_analysis_after_the_call_ends(self):
        observer = self.create_observer()
        await observer.setup(TaskManager())
        await self.push_directly(observer, audio_frame(6.0))
        await self.wait_results(1)
        await self.push_directly(observer, EndFrame())
        await wait_until(lambda: self.summaries, "the call summary")

        await self.push_directly(observer, audio_frame(6.0))
        await observer.cleanup()
        await wait_until(lambda: self.sdk.analyses_done == self.sdk.analyses, "the analyses")

        self.assertEqual(self.sdk.analyses, 1)
        self.assertEqual(len(self.results), 1)

    async def test_each_run_starts_a_new_session(self):
        observer = self.create_observer()

        for count in (1, 2):
            async with self.pipeline(observer).running() as run:
                await run.send(audio_frame(6.0))
                await self.wait_results(count)
                await run.end()

        self.assertEqual([s.windows for s in self.summaries], [1, 1])
        self.assertEqual(len(self.sdk.collectors), 2)
        for collector in self.sdk.collectors:
            self.assertEqual(collector.configs, [FakeConfig(SAMPLE_RATE, 160)])

    async def test_window_result_event(self):
        self.sdk.analysis_results = [FakeAnalysisResult(risk_score=0.4, noise=0.6)]
        observer = self.create_observer()

        async with self.pipeline(observer).running() as run:
            await run.send(audio_frame(6.0))
            await self.wait_results(1)
            await run.end()

        self.assertEqual(self.results, [(scores(risk_score=0.4, noise=0.6), 6.0)])

    async def test_summary_on_end_frame(self):
        observer = self.create_observer()

        async with self.pipeline(observer).running() as run:
            await run.send(audio_frame(6.0))
            await self.wait_results(1)
            await run.end()

        self.assertEqual(len(self.summaries), 1)
        self.assertEqual(self.summaries[0].windows, 1)

    async def test_summary_on_cleanup(self):
        """Cleanup sends the summary when the observer never saw the call end."""
        observer = self.create_observer()
        await observer.setup(TaskManager())

        await self.push_directly(observer, audio_frame(6.0))
        await self.wait_results(1)
        self.assertEqual(self.summaries, [])
        await observer.cleanup()

        self.assertEqual(len(self.summaries), 1)
        self.assertEqual(self.summaries[0].windows, 1)

    async def test_summary_sent_once(self):
        observer = self.create_observer()
        await observer.setup(TaskManager())

        await self.push_directly(observer, audio_frame(6.0))
        await self.wait_results(1)
        await self.push_directly(observer, EndFrame())
        await wait_until(lambda: self.summaries, "the call summary")
        await self.push_directly(observer, CancelFrame())
        await observer.cleanup()

        self.assertEqual(len(self.summaries), 1)

    async def test_slow_summary_handler_completes_before_cleanup_returns(self):
        observer = self.create_observer()
        slow_summaries = []

        @observer.event_handler("on_call_summary")
        async def on_slow_call_summary(observer, summary):
            await asyncio.sleep(0.1)
            slow_summaries.append(summary)

        async with self.pipeline(observer).running() as run:
            await run.send(audio_frame(6.0))
            await self.wait_results(1)
            await run.end()

        self.assertEqual(len(slow_summaries), 1)

    async def test_summary(self):
        self.sdk.analysis_results = [
            FakeAnalysisResult(risk_score=0.2, noise=0.4, speaker_loudness=0.9),
            FakeAnalysisResult(risk_score=0.6, noise=0.2, speaker_loudness=0.9),
        ]
        observer = self.create_observer(degraded_threshold=0.6)

        async with self.pipeline(observer).running() as run:
            await run.send(audio_frame(5.0))
            await self.wait_results(1)
            await run.send(audio_frame(5.0))
            await self.wait_results(2)
            await run.end()

        self.assertEqual(len(self.summaries), 1)
        summary = self.summaries[0]
        self.assertEqual(summary.windows, 2)
        self.assertAlmostEqual(summary.mean.risk_score, 0.4)
        self.assertAlmostEqual(summary.mean.noise, 0.3)
        self.assertAlmostEqual(summary.mean.speaker_loudness, 0.9)
        self.assertAlmostEqual(summary.max.risk_score, 0.6)
        self.assertAlmostEqual(summary.max.noise, 0.4)
        self.assertAlmostEqual(summary.p95.risk_score, 0.58)
        self.assertEqual(summary.degraded_threshold, 0.6)
        # A window at the threshold is degraded.
        self.assertEqual(summary.degraded_fraction, 0.5)
        # speaker_loudness has the highest mean but is not a degradation.
        self.assertEqual(summary.dominant_dimension, "noise")

    async def test_standalone_mode_buffers_fixed_blocks(self):
        observer = self.create_observer()
        audio = samples(500)

        async with self.pipeline(observer).running() as run:
            await run.send(
                *[
                    InputAudioRawFrame(
                        audio=audio[i : i + 100].tobytes(), sample_rate=SAMPLE_RATE, num_channels=1
                    )
                    for i in range(0, 500, 100)
                ]
            )
            await self.wait_buffered(3)
            await run.end()

        collector = self.sdk.collectors[0]
        self.assertEqual(collector.configs, [FakeConfig(SAMPLE_RATE, 160)])
        self.assertEqual(len(collector.blocks), 3)
        np.testing.assert_array_equal(np.concatenate(collector.blocks), normalized(audio[:480]))

    async def test_analysis_error_stops_analysis(self):
        self.sdk.errors["analyze"] = RuntimeError("processing not allowed")
        observer = self.create_observer()

        async with self.pipeline(observer).running() as run:
            await run.send(audio_frame(6.0))
            await wait_until(
                lambda: self.logs.matching("Tyto analysis failed", "ERROR"), "the analysis error"
            )
            await run.send(audio_frame(6.0))
            await self.wait_buffered(1200)
            await run.end()

        self.assertEqual(self.sdk.analyses, 1)
        self.assertEqual(self.results, [])
        self.assertEqual(self.summaries, [])

    async def test_no_result_after_cancel_frame(self):
        observer = self.create_observer()

        async def hold():
            # The CancelFrame ends the call while the second analysis runs.
            await wait_until(lambda: self.summaries, "the call summary")
            self.sdk.analysis_gate.set()
            await wait_until(lambda: self.sdk.analyses_done == 2, "the second analysis")

        async with self.pipeline(observer, CancelProbe(hold)).running() as run:
            await run.send(audio_frame(6.0))
            await self.wait_results(1)
            self.sdk.analysis_gate = threading.Event()
            await run.send(audio_frame(5.0))
            await wait_until(lambda: self.sdk.analyses == 2, "the second analysis to start")
            await run.cancel()

        self.assertEqual([audio_secs for _, audio_secs in self.results], [6.0])
        self.assertEqual(self.summaries[0].windows, 1)

    # --- Filter mode ---------------------------------------------------------

    async def test_filter_mode_analyzes_the_audio_before_enhancement(self):
        audio_filter = self.create_filter()
        observer = self.create_observer(audio_filter=audio_filter)
        runs = [samples(320), samples(320, start=320)]

        for audio in runs:
            async with self.filter_run(observer, audio_filter).running() as run:
                await run.send(
                    InputAudioRawFrame(
                        audio=audio.tobytes(), sample_rate=SAMPLE_RATE, num_channels=1
                    )
                )
                await wait_until(lambda: len(self.sink.frames) == 1, "the filtered audio")
                await run.end()

        self.assertEqual(len(self.sdk.collectors), 2)
        for collector, audio in zip(self.sdk.collectors, runs):
            self.assertEqual(collector.configs, [FakeConfig(SAMPLE_RATE, 160)])
            self.assertEqual(len(collector.blocks), 2)
            np.testing.assert_array_equal(np.concatenate(collector.blocks), normalized(audio))

        # Cleanup removed the tap: the filter feeds the observer no more audio.
        await audio_filter.start(SAMPLE_RATE)
        await audio_filter.filter(samples(160).tobytes())
        await audio_filter.stop()
        self.assertEqual(len(self.sdk.collectors[-1].blocks), 2)

    async def test_filter_mode_analyzes_only_tapped_audio(self):
        audio_filter = self.create_filter()
        observer = self.create_observer(audio_filter=audio_filter)

        # A filter that fails to start passes audio through without the tap.
        self.sdk.errors["ProcessorAsync"] = RuntimeError("license rejected")
        async with self.filter_run(observer, audio_filter).running() as run:
            await run.send(audio_frame(6.0))
            await wait_until(lambda: len(self.sink.frames) == 1, "the audio")
            await run.end()

        self.assertEqual(self.sdk.analyses, 0)
        self.assertEqual(self.sdk.collectors[0].blocks, [])
        self.assertEqual(self.summaries, [])

        del self.sdk.errors["ProcessorAsync"]
        async with self.filter_run(observer, audio_filter).running() as run:
            await run.send(audio_frame(6.0))
            await self.wait_results(1)
            await run.end()

        self.assertEqual(self.sdk.analyses, 1)
        self.assertEqual(len(self.summaries), 1)

    # --- Setup and cleanup ---------------------------------------------------

    async def test_model_load_failure_skips_analysis(self):
        self.sdk.errors["download"] = RuntimeError("download failed")
        observer = self.create_observer()

        async with self.pipeline(observer).running() as run:
            await run.send(audio_frame(6.0))
            await run.end()

        self.assertEqual(self.sdk.pairs, [])
        self.assertEqual(self.sdk.analyses, 0)
        self.assertEqual(self.summaries, [])
        self.assertEqual(len(self.logs.matching("Tyto setup failed", "ERROR")), 1)
        self.assertEqual(self.filter_logs.matching("release unknown key", "WARNING"), [])

    async def test_analyzer_failure_releases_model(self):
        self.sdk.errors["analyzer_pair"] = RuntimeError("license rejected")
        observer = self.create_observer()

        async with self.pipeline(observer).running() as run:
            # Released at setup, before the call ends.
            await self.assert_model_released()
            await run.send(audio_frame(6.0))
            await run.end()

        self.assertEqual(self.sdk.analyses, 0)
        self.assertEqual(len(self.logs.matching("Tyto setup failed", "ERROR")), 1)

    async def test_cleanup_ends_session_and_releases_model(self):
        observer = self.create_observer()

        async with self.pipeline(observer).running() as run:
            await run.end()

        self.assertTrue(self.sdk.analyzers[0].terminated)
        await self.assert_model_released()

    async def assert_model_released(self):
        """Check that the observer's model is no longer held: acquiring it loads it again."""
        _, key = await AICModelManager.acquire(
            model_id=DEFAULT_TYTO_MODEL_ID, model_download_dir=self.model_dir
        )
        AICModelManager.release(key)
        self.assertEqual(len(self.sdk.loads), 2)


if __name__ == "__main__":
    unittest.main()
