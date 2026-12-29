#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A fake ai-coustics SDK for running the AIC filter, VAD and observer without a licence.

``FakeAICSDK`` stands in for the ``aic_sdk`` names the Pipecat AIC modules
import. It loads fake models, records what each SDK object is asked (models
loaded, configurations, parameters, audio, ended sessions) and returns scripted
results: enhanced audio, VAD probabilities and audio quality analyses. Errors
set in ``errors`` are raised by the SDK call they are keyed by, and those in
``parameter_errors`` when their parameter is set.

``PipelineRun`` runs processors and observers in a pipeline, ``InputTransport``
is an input transport that runs its audio filter, and ``LogRecorder`` records
what a module logs.
"""

import asyncio
import contextlib
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
from loguru import logger

from pipecat.frames.frames import EndFrame, Frame, InputAudioRawFrame, StartFrame
from pipecat.observers.base_observer import BaseObserver
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker, WorkerParams
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.transports.base_input import BaseInputTransport
from pipecat.utils.asyncio.task_manager import TaskManager

FILTER_MODULE = "pipecat.audio.filters.aic_filter"
VAD_MODULE = "pipecat.audio.vad.aic_quail_vad"
OBSERVER_MODULE = "pipecat.observers.aic_tyto_observer"

WAIT_TIMEOUT_SECS = 5

SAMPLE_RATE = 16000

# The telemetry ID Pipecat registers with the SDK.
PIPECAT_SDK_ID = 6

# What a fake enhancer multiplies each sample by.
ENHANCE_GAIN = 0.5


async def wait_until(predicate: Callable[[], Any], what: str):
    """Wait for ``predicate`` to hold, failing the test if it doesn't in time."""
    try:
        async with asyncio.timeout(WAIT_TIMEOUT_SECS):
            while not predicate():
                await asyncio.sleep(0.005)
    except TimeoutError:
        raise AssertionError(f"timed out waiting for {what}") from None


def samples(count: int, start: int = 0) -> np.ndarray:
    """``count`` distinct int16 samples, so every block of audio differs."""
    return (np.arange(start, start + count) * 37 % 65536 - 32768).astype(np.int16)


def normalized(audio: np.ndarray) -> np.ndarray:
    """int16 samples as the float32 samples, from -1 to 1, the SDK takes."""
    return audio.astype(np.float32) / 32768.0


def enhanced(audio: np.ndarray) -> bytes:
    """The int16 audio a filter returns for ``audio`` enhanced by a fake enhancer."""
    out = normalized(audio) * ENHANCE_GAIN * 32768.0
    return np.clip(out, -32768, 32767).astype(np.int16).tobytes()


def audio_frame(secs: float) -> InputAudioRawFrame:
    """An audio frame of ``secs`` seconds of silence."""
    audio = np.zeros(int(secs * SAMPLE_RATE), dtype=np.int16).tobytes()
    return InputAudioRawFrame(audio=audio, sample_rate=SAMPLE_RATE, num_channels=1)


@dataclass
class FakeConfig:
    """An ``AudioConfig``: the sample rate and block size of an SDK object."""

    sample_rate: int
    block_size: int
    model: "FakeModel | None" = None


class FakeModel:
    """A loaded ``Model``. Its block size is 10 ms, or as set in ``FakeAICSDK.block_sizes``."""

    def __init__(self, sdk: "FakeAICSDK", path: str):
        self.sdk = sdk
        self.path = path

    def get_id(self) -> str:
        return Path(self.path).stem

    def get_optimal_block_size(self, sample_rate: int) -> int:
        return self.sdk.block_sizes.get(sample_rate, sample_rate // 100)

    def get_optimal_sample_rate(self) -> int:
        return SAMPLE_RATE


class FakeModelLoader:
    """Stands in for the ``Model`` class, which downloads and loads models."""

    def __init__(self, sdk: "FakeAICSDK"):
        self.sdk = sdk

    def from_file(self, path: str) -> FakeModel:
        self.sdk.loads.append(path)
        self.sdk.loading.set()
        if self.sdk.load_gate is not None:
            self.sdk.load_gate.wait(WAIT_TIMEOUT_SECS)
        self.sdk.raise_error("from_file")
        model = FakeModel(self.sdk, path)
        self.sdk.models.append(model)
        return model

    def download(self, model_id: str, directory: str) -> str:
        self.sdk.downloads.append((model_id, directory))
        self.sdk.raise_error("download")
        return str(Path(directory) / f"{model_id}.aicmodel")

    async def download_async(self, model_id: str, directory: str) -> str:
        return self.download(model_id, directory)


class FakeConfigFactory:
    """Stands in for the ``AudioConfig`` class."""

    def __init__(self, sdk: "FakeAICSDK"):
        self.sdk = sdk

    def __call__(self, sample_rate: int, block_size: int) -> FakeConfig:
        config = FakeConfig(sample_rate, block_size)
        self.sdk.configs.append(config)
        return config

    def optimal(self, model: FakeModel, sample_rate: int) -> FakeConfig:
        config = FakeConfig(sample_rate, model.get_optimal_block_size(sample_rate), model)
        self.sdk.configs.append(config)
        return config


class FakeEnhancerContext:
    """An enhancer's ``EnhancerContext``. Records every parameter it is asked to set."""

    def __init__(self, sdk: "FakeAICSDK"):
        self.sdk = sdk
        self.parameters: list[tuple[Any, float]] = []

    def values(self, parameter: Any) -> list[float]:
        """The values ``parameter`` was set to, in order, failed attempts included."""
        return [value for p, value in self.parameters if p == parameter]

    def set_parameter(self, parameter: Any, value: float):
        self.parameters.append((parameter, value))
        for failing, error in self.sdk.parameter_errors:
            if failing == parameter:
                raise error

    def get_audio_delay(self) -> int:
        return 0


class FakeEnhancer:
    """An ``Enhancer``. Enhances audio by ``ENHANCE_GAIN`` and records each block.

    ``calls`` records each ``process`` and ``terminate_session`` call in order,
    with the thread that made it.
    """

    def __init__(self, sdk: "FakeAICSDK", model: FakeModel, license_key: str, config: FakeConfig):
        self.sdk = sdk
        self.model = model
        self.license_key = license_key
        self.config = config
        self.context = FakeEnhancerContext(sdk)
        self.blocks: list[np.ndarray] = []
        self.calls: list[tuple[str, threading.Thread]] = []
        self.terminated = False
        self.error: Exception | None = None
        self.error_from_block = 0
        self.terminate_error: Exception | None = None

    def fail(self, error: Exception, from_block: int = 1):
        """Raise ``error`` from the ``from_block``-th block on, counting from 1."""
        self.error = error
        self.error_from_block = from_block

    def get_context(self) -> FakeEnhancerContext:
        return self.context

    def process(self, block: np.ndarray) -> np.ndarray:
        self.calls.append(("process", threading.current_thread()))
        block = block.copy()
        self.blocks.append(block)
        if self.sdk.process_hook is not None:
            self.sdk.process_hook()
        if self.error is not None and len(self.blocks) >= self.error_from_block:
            raise self.error
        return block * ENHANCE_GAIN

    def terminate_session(self):
        self.calls.append(("terminate_session", threading.current_thread()))
        self.terminated = True
        if self.terminate_error is not None:
            raise self.terminate_error


class FakeVadContext:
    """A VAD's ``VadContext``. Returns the VAD's scripted probability."""

    def __init__(self, vad: "FakeVad"):
        self.vad = vad
        self.parameters: list[tuple[Any, float]] = []

    def raw_vad_probability(self) -> float:
        if self.vad.probability_error is not None:
            raise self.vad.probability_error
        return self.vad.probability

    def get_prediction_delay(self) -> int:
        if self.vad.prediction_delay_error is not None:
            raise self.vad.prediction_delay_error
        return 0

    def set_parameter(self, parameter: Any, value: float):
        self.parameters.append((parameter, value))


class FakeVad:
    """A ``Vad``. Records each block and reports ``probability`` for it."""

    def __init__(self, sdk: "FakeAICSDK", model: FakeModel, license_key: str, config: FakeConfig):
        self.model = model
        self.license_key = license_key
        self.config = config
        self.context = FakeVadContext(self)
        self.blocks: list[np.ndarray] = []
        self.probability = 0.0
        self.process_error: Exception | None = None
        self.probability_error: Exception | None = None
        self.prediction_delay_error = sdk.errors.get("get_prediction_delay")
        self.terminations = 0
        self.terminate_error: Exception | None = None

    @property
    def terminated(self) -> bool:
        return self.terminations > 0

    def get_context(self) -> FakeVadContext:
        return self.context

    def process(self, block: np.ndarray):
        self.blocks.append(block.copy())
        if self.process_error is not None:
            raise self.process_error

    def terminate_session(self):
        self.terminations += 1
        if self.terminate_error is not None:
            raise self.terminate_error


@dataclass
class FakeAnalysisResult:
    """An ``AnalysisResult``: the scores of one window."""

    risk_score: float = 0.0
    noise: float = 0.0
    speaker_reverb: float = 0.0
    speaker_loudness: float = 0.0
    interfering_speech: float = 0.0
    packet_loss: float = 0.0
    codec_degradation: float = 0.0


@dataclass
class FakeCollector:
    """A ``Collector``. Records its configurations and the blocks it buffers."""

    configs: list[FakeConfig] = field(default_factory=list)
    blocks: list[np.ndarray] = field(default_factory=list)

    def initialize(self, config: FakeConfig):
        self.configs.append(config)

    def buffer(self, block: np.ndarray):
        self.blocks.append(block.copy())


class FakeAnalyzer:
    """An ``Analyzer``. Returns the SDK's scripted analysis results."""

    def __init__(self, sdk: "FakeAICSDK"):
        self.sdk = sdk
        self.terminated = False

    def analyze_buffered(self) -> FakeAnalysisResult:
        return self.sdk.analyze()

    def terminate_session(self):
        self.terminated = True


class FakeAICSDK:
    """Stands in for the ``aic_sdk`` names the Pipecat AIC modules import.

    Everything the modules create through it is recorded: the SDK IDs set, the
    models downloaded and loaded, configurations, enhancers, VADs, collectors
    and analyzers. ``analysis_results`` are returned in order, the last one
    repeated. While ``analysis_gate`` or ``load_gate`` is set, an analysis or a
    model load waits for it.
    """

    def __init__(self):
        self.errors: dict[str, Exception] = {}
        # The SDK's parameters aren't hashable.
        self.parameter_errors: list[tuple[Any, Exception]] = []
        self.block_sizes: dict[int, int] = {}
        self.sdk_ids: list[int] = []
        self.downloads: list[tuple[str, str]] = []
        self.loads: list[str] = []
        self.models: list[FakeModel] = []
        self.configs: list[FakeConfig] = []
        self.enhancers: list[FakeEnhancer] = []
        self.vads: list[FakeVad] = []
        self.pairs: list[tuple[FakeModel, str]] = []
        self.collectors: list[FakeCollector] = []
        self.analyzers: list[FakeAnalyzer] = []
        self.analysis_results: list[FakeAnalysisResult] = [FakeAnalysisResult()]
        self.analysis_gate: threading.Event | None = None
        self.analyses = 0
        self.analyses_done = 0
        self.load_gate: threading.Event | None = None
        self.loading = threading.Event()
        self.process_hook: Callable[[], None] | None = None

    @property
    def enhancer(self) -> FakeEnhancer:
        return self.enhancers[-1]

    @property
    def vad(self) -> FakeVad:
        """The last VAD created."""
        return self.vads[-1]

    def raise_error(self, name: str):
        """Raise the error set for the SDK call ``name``, if any."""
        error = self.errors.get(name)
        if error is not None:
            raise error

    def set_sdk_id(self, sdk_id: int):
        self.sdk_ids.append(sdk_id)
        self.raise_error("set_sdk_id")

    def create_enhancer(self, model: FakeModel, license_key: str, config: FakeConfig):
        self.raise_error("Enhancer")
        enhancer = FakeEnhancer(self, model, license_key, config)
        self.enhancers.append(enhancer)
        return enhancer

    def create_vad(self, model: FakeModel, license_key: str, config: FakeConfig) -> FakeVad:
        self.raise_error("Vad")
        vad = FakeVad(self, model, license_key, config)
        self.vads.append(vad)
        return vad

    def analyzer_pair(self, model: FakeModel, license_key: str):
        self.pairs.append((model, license_key))
        self.raise_error("analyzer_pair")
        collector = FakeCollector()
        analyzer = FakeAnalyzer(self)
        self.collectors.append(collector)
        self.analyzers.append(analyzer)
        return collector, analyzer

    def analyze(self) -> FakeAnalysisResult:
        self.analyses += 1
        try:
            if self.analysis_gate is not None:
                self.analysis_gate.wait(WAIT_TIMEOUT_SECS)
            self.raise_error("analyze")
            if len(self.analysis_results) > 1:
                return self.analysis_results.pop(0)
            return self.analysis_results[0]
        finally:
            self.analyses_done += 1

    @contextlib.contextmanager
    def installed(self) -> Iterator["FakeAICSDK"]:
        """Patch this SDK into the filter, VAD and observer modules."""
        loader = FakeModelLoader(self)
        config = FakeConfigFactory(self)
        targets = {
            f"{FILTER_MODULE}.Model": loader,
            f"{FILTER_MODULE}.Enhancer": self.create_enhancer,
            f"{FILTER_MODULE}.AudioConfig": config,
            f"{FILTER_MODULE}.set_sdk_id": self.set_sdk_id,
            f"{VAD_MODULE}.Model": loader,
            f"{VAD_MODULE}.AudioConfig": config,
            f"{VAD_MODULE}.Vad": self.create_vad,
            f"{VAD_MODULE}.set_sdk_id": self.set_sdk_id,
            f"{OBSERVER_MODULE}.AudioConfig": config,
            f"{OBSERVER_MODULE}.analyzer_pair": self.analyzer_pair,
            f"{OBSERVER_MODULE}.set_sdk_id": self.set_sdk_id,
        }
        with contextlib.ExitStack() as stack:
            for target, fake in targets.items():
                stack.enter_context(patch(target, fake))
            yield self


class LogRecorder:
    """Records the messages a module logs, with their levels."""

    def __init__(self, module: str):
        self.module = module
        self.records: list[tuple[str, str]] = []

    def write(self, message):
        record = message.record
        if record["name"] == self.module:
            self.records.append((record["level"].name, record["message"]))

    def matching(self, text: str, level: str | None = None) -> list[str]:
        """The messages that contain ``text``, logged at ``level`` if given."""
        return [
            message
            for logged_level, message in self.records
            if text in message and (level is None or logged_level == level)
        ]

    @contextlib.contextmanager
    def installed(self) -> Iterator["LogRecorder"]:
        handler_id = logger.add(self.write, level="DEBUG")
        try:
            yield self
        finally:
            logger.remove(handler_id)


class InputTransport(BaseInputTransport):
    """An input transport that is ready to stream as soon as it starts."""

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self.set_transport_ready(frame)


class PipelineRun:
    """Runs processors in a pipeline, with observers.

    Args:
        processors: The pipeline's processors.
        observers: The worker's observers.
    """

    def __init__(self, processors: list[FrameProcessor], observers: list[BaseObserver]):
        self.worker = PipelineWorker(
            Pipeline(processors),
            observers=observers,
            enable_rtvi=False,
            cancel_on_idle_timeout=False,
        )
        self.run_task: asyncio.Task | None = None

    async def send(self, *frames: Frame):
        """Queue frames and wait until the pipeline has processed them."""
        for frame in frames:
            await self.worker.queue_frame(frame)
        assert await self.worker.flush_pipeline(), "the pipeline did not drain"

    async def end(self):
        """End the pipeline and wait for it to finish."""
        assert self.run_task
        await self.worker.queue_frame(EndFrame())
        await asyncio.wait_for(self.run_task, WAIT_TIMEOUT_SECS)

    async def cancel(self):
        """Cancel the pipeline and wait for it to finish."""
        assert self.run_task
        await self.worker.cancel()
        await asyncio.wait_for(self.run_task, WAIT_TIMEOUT_SECS)

    @contextlib.asynccontextmanager
    async def running(self) -> AsyncIterator["PipelineRun"]:
        """Run the pipeline in the background, cancelling it on the way out."""
        started = asyncio.Event()

        @self.worker.event_handler("on_pipeline_started")
        async def on_pipeline_started(worker, frame):
            started.set()

        self.run_task = asyncio.create_task(
            self.worker.run(WorkerParams(task_manager=TaskManager()))
        )
        try:
            await asyncio.wait_for(started.wait(), WAIT_TIMEOUT_SECS)
            yield self
        finally:
            if not self.run_task.done():
                await self.worker.cancel()
            await self.run_task
