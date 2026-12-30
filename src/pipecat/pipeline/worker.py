#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Pipeline worker implementation for managing frame processing pipelines.

This module provides the main PipelineWorker class that orchestrates pipeline
execution, frame routing, lifecycle management, and monitoring capabilities
including heartbeats, idle detection, and observer integration.
"""

import asyncio
import time
from collections.abc import AsyncIterable, Iterable, Iterator
from dataclasses import dataclass
from enum import Enum
from typing import Any, TypeVar

from loguru import logger
from pydantic import BaseModel, ConfigDict, Field

from pipecat.bus import (
    BusCancelWorkerMessage,
    BusEndWorkerMessage,
    BusFlushProgressMessage,
    BusFrameMessage,
    BusMessage,
    BusTTSSpeakMessage,
)
from pipecat.bus.bridge_processor import _BusEdgeProcessor
from pipecat.bus.ui.messages import (
    UI_CANCEL_JOB_GROUP_EVENT_NAME,
    UI_SNAPSHOT_EVENT_NAME,
    BusUICommandMessage,
    BusUIDataMessage,
    BusUIEventMessage,
    BusUIJobCompletedMessage,
    BusUIJobGroupCompletedMessage,
    BusUIJobGroupStartedMessage,
    BusUIJobUpdateMessage,
)
from pipecat.clocks.base_clock import BaseClock
from pipecat.clocks.system_clock import SystemClock
from pipecat.expressive.policy import ExpressionPolicy
from pipecat.frames.frames import (
    BotSpeakingFrame,
    CancelFrame,
    CancelWorkerFrame,
    EndFrame,
    EndWorkerFrame,
    ErrorFrame,
    Frame,
    HeartbeatFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    InterruptionWorkerFrame,
    MetricsFrame,
    PipelineFlushFrame,
    StartFrame,
    StopFrame,
    StopWorkerFrame,
    TranscriptionFrame,
    TTSSpeakFrame,
    UserSpeakingFrame,
    UserStartedSpeakingFrame,
)
from pipecat.metrics.metrics import ProcessingMetricsData, TTFBMetricsData
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.observers.turn_tracking_observer import TurnTrackingObserver
from pipecat.observers.user_bot_latency_observer import UserBotLatencyObserver
from pipecat.pipeline.base_pipeline import BasePipeline
from pipecat.pipeline.capabilities import BotCapabilities
from pipecat.pipeline.pipeline import Pipeline, PipelineSink, PipelineSource
from pipecat.pipeline.worker_observer import WorkerObserver
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor, FrameProcessorSetup
from pipecat.processors.frameworks.rtvi import RTVIObserver, RTVIObserverParams, RTVIProcessor
from pipecat.processors.frameworks.rtvi.frames import RTVIUICommandFrame, RTVIUIJobGroupFrame
from pipecat.processors.frameworks.rtvi.models import (
    UICancelJobGroupMessage,
    UIEventMessage,
    UIJobCompletedData,
    UIJobGroupCompletedData,
    UIJobGroupStartedData,
    UIJobUpdateData,
    UISnapshotMessage,
)
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.utils.asyncio.task_manager import BaseTaskManager
from pipecat.utils.deprecation import deprecated, warn_deprecated
from pipecat.utils.startup import run_setup_hook
from pipecat.utils.tracing.setup import is_tracing_available
from pipecat.utils.tracing.tracing_context import TracingContext
from pipecat.utils.tracing.turn_trace_observer import TurnTraceObserver
from pipecat.workers.base_worker import BaseWorker, WorkerActivationArgs, WorkerParams

HEARTBEAT_SECS = 1.0
HEARTBEAT_MONITOR_SECS = 10.0

# How often a pipeline answering someone else's flush says it is still working.
FLUSH_PROGRESS_PERIOD_SECS = 1.0

IDLE_TIMEOUT_SECS = 300

CANCEL_TIMEOUT_SECS = 20.0

SETUP_TIMEOUT_SECS = 20.0

START_TIMEOUT_SECS = 20.0


T = TypeVar("T")


class IdleFrameObserver(BaseObserver):
    """Idle timeout observer.

    This observer waits for specific frames being generated in the pipeline. If
    the frames are generated the given asyncio event is set. If the event is not
    set it means the pipeline is probably idle.

    """

    def __init__(self, *, idle_event: asyncio.Event, idle_timeout_frames: tuple[type[Frame], ...]):
        """Initialize the observer.

        Args:
            idle_event: The event to set if the idle timeout frames are being pushed.
            idle_timeout_frames: A tuple with the frames that should set the event when received
        """
        super().__init__(observe_every_push=False)
        self._idle_event = idle_event
        self._idle_timeout_frames = idle_timeout_frames

    async def on_push_frame(self, data: FramePushed):
        """Callback executed when a frame is pushed in the pipeline.

        Args:
            data: The frame push event data.
        """
        if isinstance(data.frame, StartFrame) or isinstance(data.frame, self._idle_timeout_frames):
            self._idle_event.set()


class ProcessorUnusablePolicy(Enum):
    """What a pipeline worker does when a processor can no longer do its job.

    An unusable processor keeps failing for as long as the pipeline keeps
    using it, so the pipeline has to decide whether it is still worth running.
    A processor becomes unusable through a permanent error category or through
    :meth:`FrameProcessor.push_error` with ``force_treat_as_permanent=True``.

    Parameters:
        CONTINUE: Report the error and keep running. The application can decide
            what to do, for example by failing over to another provider.
        END: End the pipeline gracefully, letting queued frames drain first.
        CANCEL: Cancel the pipeline immediately, abandoning queued frames.
    """

    CONTINUE = "continue"
    END = "end"
    CANCEL = "cancel"


class PipelineParams(BaseModel):
    """Configuration parameters for pipeline execution.

    These parameters are usually passed to all frame processors through
    StartFrame. For other generic pipeline worker parameters use PipelineWorker
    constructor arguments instead.

    Parameters:
        audio_in_sample_rate: Input audio sample rate in Hz.
        audio_out_sample_rate: Output audio sample rate in Hz.
        enable_expressive_conversation: Whether the agent takes part in an
            expressive conversation (alpha). TTS services then read the
            expression tags an LLM writes into its reply instead of speaking them.
        expression_policy: Which expression tags the LLMs are offered and when
            to use them, with expressive conversation on. Defaults to None,
            which offers every tag the TTS service performs, with no guidance.
            Part of expressive conversation (alpha).
        enable_heartbeats: Whether to enable heartbeat monitoring.
        enable_metrics: Whether to enable time-to-first-byte and processing
            metrics. Defaults to True.
        enable_usage_metrics: Whether to enable usage metrics, such as LLM
            tokens and TTS characters. Defaults to True.
        heartbeats_period_secs: Period between heartbeats in seconds.
        heartbeats_monitor_secs: Timeout (in seconds) before warning about
            missed heartbeats. Defaults to 10 seconds.
        report_only_initial_ttfb: Whether to report only initial time to first byte.
        send_initial_empty_metrics: Whether to send initial empty metrics.
        start_metadata: Additional metadata for pipeline start.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    audio_in_sample_rate: int = 16000
    audio_out_sample_rate: int = 24000
    enable_expressive_conversation: bool = False
    expression_policy: ExpressionPolicy | None = None
    enable_heartbeats: bool = False
    enable_metrics: bool = True
    enable_usage_metrics: bool = True
    heartbeats_period_secs: float = HEARTBEAT_SECS
    heartbeats_monitor_secs: float = HEARTBEAT_MONITOR_SECS
    report_only_initial_ttfb: bool = False
    send_initial_empty_metrics: bool = True
    start_metadata: dict[str, Any] = Field(default_factory=dict)


class PipelineWorker(BaseWorker):
    """Manages the execution of a pipeline, handling frame processing and worker lifecycle.

    This class orchestrates pipeline execution with comprehensive monitoring,
    event handling, and lifecycle management. It provides event handlers for
    various pipeline states and frame types, idle detection, heartbeat monitoring,
    and observer integration.

    Event handlers available:

    - on_frame_reached_upstream: Called when upstream frames reach the source
    - on_frame_reached_downstream: Called when downstream frames reach the sink
    - on_heartbeat_timeout: Called when a heartbeat frame is not received within the monitor timeout.
          Fires repeatedly every ``heartbeats_monitor_secs`` for as long as the stall persists.
    - on_idle_timeout: Called when pipeline is idle beyond timeout threshold.
          Not called again while a handler from an earlier call is still running.
    - on_pipeline_started: Called when pipeline starts with StartFrame
    - on_pipeline_finished: Called after the pipeline has reached any terminal state.
          This includes:

              - StopFrame: pipeline was stopped (processors keep connections open)
              - EndFrame: pipeline ended normally
              - CancelFrame: pipeline was cancelled

          Use this event for cleanup, logging, or post-processing tasks. Users can inspect
          the frame if they need to handle specific cases.

    - on_pipeline_flushed: Called when a flush has made its whole trip through this
          pipeline, so every frame queued ahead of it has been processed. The frame's
          ``flush_id`` tells flushes apart; pass a probe to :meth:`flush_pipeline` to
          know it beforehand.
    - on_pipeline_timeout: Called when a frame the worker was waiting on never
          reached the end of the pipeline, meaning a processor is blocked. Inspect
          the frame to tell the cases apart:

              - StartFrame: the pipeline never started and is being torn down
              - CancelFrame: the pipeline was cancelled but did not drain

          There is no EndFrame case: ending flushes whatever is queued, so the
          worker waits for it however long that takes.

    - on_pipeline_error: Called when an error occurs with ErrorFrame. Handler can read
          ``frame.processor.is_usable`` to distinguish between errors that end a
          processor's usability from those that don't.

    Example::

        @worker.event_handler("on_frame_reached_upstream")
        async def on_frame_reached_upstream(worker, frame):
            ...

        @worker.event_handler("on_heartbeat_timeout")
        async def on_pipeline_heartbeat_timeout(worker):
            ...

        @worker.event_handler("on_idle_timeout")
        async def on_pipeline_idle_timeout(worker):
            ...

        @worker.event_handler("on_pipeline_started")
        async def on_pipeline_started(worker, frame):
            ...

        @worker.event_handler("on_pipeline_finished")
        async def on_pipeline_finished(worker, frame):
            ...

        @worker.event_handler("on_pipeline_flushed")
        async def on_pipeline_flushed(worker, frame):
            ...

        @worker.event_handler("on_pipeline_timeout")
        async def on_pipeline_timeout(worker, frame):
            ...

        @worker.event_handler("on_pipeline_error")
        async def on_pipeline_error(worker, frame):
            ...

        @worker.event_handler("on_setup_timeout")
        async def on_setup_timeout(worker):
            ...
    """

    def __init__(
        self,
        pipeline: BasePipeline,
        *,
        active: bool = True,
        additional_span_attributes: dict | None = None,
        app_resources: Any = None,
        bridged: tuple[str, ...] | None = None,
        cancel_on_idle_timeout: bool = True,
        cancel_runner_on_idle_timeout: bool = True,
        cancel_timeout_secs: float = CANCEL_TIMEOUT_SECS,
        capabilities: BotCapabilities | None = None,
        check_dangling_tasks: bool = True,
        clock: BaseClock | None = None,
        conversation_id: str | None = None,
        enable_tracing: bool = False,
        enable_turn_tracking: bool = True,
        handle_flush_frame: bool | None = None,
        enable_rtvi: bool | None = None,
        exclude_frames: tuple[type[Frame], ...] | None = None,
        idle_timeout_frames: tuple[type[Frame], ...] = (
            BotSpeakingFrame,
            InterimTranscriptionFrame,
            TranscriptionFrame,
            UserSpeakingFrame,
            UserStartedSpeakingFrame,
        ),
        idle_timeout_secs: float | None = IDLE_TIMEOUT_SECS,
        name: str | None = None,
        observers: list[BaseObserver] | None = None,
        processor_unusable_policy: ProcessorUnusablePolicy = ProcessorUnusablePolicy.CONTINUE,
        params: PipelineParams | None = None,
        rtvi_processor: RTVIProcessor | None = None,
        rtvi_observer_params: RTVIObserverParams | None = None,
        setup_timeout_secs: float = SETUP_TIMEOUT_SECS,
        start_timeout_secs: float = START_TIMEOUT_SECS,
        task_manager: BaseTaskManager | None = None,
        tool_resources: Any = None,
    ):
        """Initialize the PipelineWorker.

        Args:
            pipeline: The pipeline to execute.
            active: Whether the worker starts active. Forwarded to
                :class:`BaseWorker`.
            additional_span_attributes: Optional dictionary of attributes to propagate as
                OpenTelemetry conversation span attributes.
            app_resources: Optional application-defined bag of anything your
                application code may want to share across this session (DB
                handles, HTTP clients, etc.), passed by reference. Pipecat
                passes it through untouched and exposes it on the worker itself
                as ``worker.app_resources`` and passes it to tool handlers as
                ``FunctionCallParams.app_resources``. The framework never
                copies or clears this object; the caller retains their handle
                and can read any mutations after the worker finishes.
            bridged: Bridge configuration. ``None`` means the pipeline
                is not bridged. An empty tuple ``()`` wraps the pipeline
                with bus edge processors that accept frames from all
                bridges. A tuple of names like ``("voice",)`` accepts
                only frames from those bridges. The bus comes from
                :meth:`attach` (called by the runner).
            handle_flush_frame: Whether this worker answers a flush probe,
                bouncing it at the sink and completing it at the source.
                Defaults to whether the pipeline is unbridged, so a worker
                wired into someone else's topology leaves the probe to
                travel on and be completed by the pipeline that owns the
                transport. A bridged worker with no such peer never
                completes a flush and every
                :meth:`flush_pipeline` call waits out its timeout.
            cancel_on_idle_timeout: Whether reaching the idle timeout should
                cancel the pipeline worker. When ``False``, the idle event
                still fires ``on_idle_timeout`` but the worker is left alone
                (and ``cancel_runner_on_idle_timeout`` is ignored too: opting
                out of local cancellation also opts out of the runner-wide
                cancel).
            cancel_runner_on_idle_timeout: When ``cancel_on_idle_timeout`` is
                also ``True``, whether reaching the idle timeout should also
                cancel the entire :class:`~pipecat.workers.runner.WorkerRunner`. The worker is
                always cancelled first; when this is ``True`` the worker also
                emits a ``BusCancelMessage`` so the runner broadcasts
                cancellation to every other root worker. Defaults to ``True``
                so a multi-worker bot's helpers shut down with the main
                pipeline; set to ``False`` for a sidecar ``PipelineWorker``
                that should self-cancel on idle without bringing down its
                peers.
            cancel_timeout_secs: Timeout (in seconds) to wait for cancellation to happen
                cleanly.
            capabilities: What the bot does, for fields the pipeline can't show.
                Its known fields replace the ones derived from the pipeline's
                transports and parameters. See :attr:`capabilities`.
            check_dangling_tasks: Whether to warn about tasks left running when
                the worker finishes. Only applies when the worker owns its task
                manager; otherwise the runner reports dangling tasks.
            clock: Clock implementation for timing operations.
            conversation_id: Optional custom ID for the conversation.
            enable_rtvi: Whether to automatically add RTVI support to the
                pipeline. ``None``, the default, adds it unless the pipeline
                is bridged: a bridged worker has no client of its own, and
                its RTVI would report every frame a second time as it
                crosses the bridge.
            enable_tracing: Whether to enable tracing.
            enable_turn_tracking: Whether to enable turn tracking.
            exclude_frames: When ``bridged`` is set, extra frame types
                that should not cross the bus (lifecycle frames are
                always excluded).
            idle_timeout_frames: A tuple with the frames that should trigger an idle
                timeout if not received within `idle_timeout_secs`. The default
                pairs the VAD-only `UserSpeakingFrame` with the turn and
                transcription frames a provider-driven pipeline reports instead.
            idle_timeout_secs: Timeout (in seconds) to consider pipeline idle or
                None. If a pipeline is idle the pipeline worker will be cancelled
                automatically.
            name: Optional worker name (used for worker-style addressing on the bus).
            observers: List of observers for monitoring pipeline execution.
            processor_unusable_policy: What to do when a processor reports an
                error that leaves it unable to do its job, such as a service
                whose API key was rejected. Defaults to
                :attr:`ProcessorUnusablePolicy.CONTINUE`, leaving the decision
                to ``on_pipeline_error`` handlers.
            params: Configuration parameters for the pipeline.
            rtvi_observer_params: The RTVI observer parameter to use if RTVI is enabled.
            rtvi_processor: The RTVI processor to add if RTVI is enabled.
            setup_timeout_secs: Timeout (in seconds) to wait for every processor
                to be set up. Processors connect while they are set up, so one
                that blocks connecting never lets the pipeline start, and the
                worker is torn down instead of waiting forever. The
                ``StartFrame`` is pushed while processors are still being set
                up, and each processor holds it only until its own setup is
                done, so processors ahead of a slow one start without it.
            start_timeout_secs: Timeout (in seconds) to wait for the ``StartFrame``
                to reach the end of the pipeline, counted from when every
                processor is set up. A processor that blocks while handling it
                never lets the pipeline start, so the worker is torn down
                instead of waiting forever.
            task_manager: Optional task manager for handling asyncio tasks.
            tool_resources: Deprecated alias for ``app_resources``.

                .. deprecated:: 1.2.0
                    Use ``app_resources`` instead. ``tool_resources`` will be
                    removed in 2.0.0.
        """
        super().__init__(
            name=name,
            active=active,
            task_manager=task_manager,
            check_dangling_tasks=check_dangling_tasks,
        )
        self._bridged = bridged
        self._handle_flush_frame = (
            handle_flush_frame if handle_flush_frame is not None else bridged is None
        )
        if tool_resources is not None:
            warn_deprecated(
                "`PipelineWorker(tool_resources=...)` is deprecated since 1.2.0 and will be "
                "removed in 2.0.0. Use `app_resources` instead.",
                stacklevel=2,
            )
            if app_resources is None:
                app_resources = tool_resources
        self._params = params or PipelineParams()
        if (
            self._params.expression_policy is not None
            and not self._params.enable_expressive_conversation
        ):
            logger.warning(
                f"{self}: expression_policy has no effect without "
                "enable_expressive_conversation=True"
            )
        self._capabilities_override = capabilities or BotCapabilities()
        self._additional_span_attributes = additional_span_attributes or {}
        self._cancel_on_idle_timeout = cancel_on_idle_timeout
        self._cancel_runner_on_idle_timeout = cancel_runner_on_idle_timeout
        self._cancel_timeout_secs = cancel_timeout_secs
        # Frames that have reached the sink. A flush watches this to tell a
        # pipeline that is still working from one that is stuck.
        self._frames_reaching_sink: int = 0
        # Probes from other workers that this pipeline is answering, by
        # flush id, and the progress reported back for our own.
        self._foreign_probes: dict[int, str] = {}
        self._flush_progress: dict[int, int] = {}
        self._flush_progress_sent: float = 0.0
        self._setup_timeout_secs = setup_timeout_secs
        self._start_timeout_secs = start_timeout_secs
        self._clock = clock or SystemClock()
        self._conversation_id = conversation_id
        self._enable_tracing = enable_tracing and is_tracing_available()
        self._enable_turn_tracking = enable_turn_tracking
        self._idle_timeout_secs = idle_timeout_secs
        self._app_resources = app_resources
        self._processor_unusable_policy = processor_unusable_policy
        # Processors the policy has already been applied for, so a service that
        # keeps failing is acted on once instead of on every frame it can't
        # handle.
        self._unusable_processors: set[FrameProcessor] = set()
        observers = observers or []
        self._turn_tracking_observer: TurnTrackingObserver | None = None
        self._user_bot_latency_observer: UserBotLatencyObserver | None = None
        self._turn_trace_observer: TurnTraceObserver | None = None
        self._tracing_context: TracingContext | None = None
        if self._enable_turn_tracking:
            self._turn_tracking_observer = TurnTrackingObserver()
            observers.append(self._turn_tracking_observer)
        if self._enable_tracing and self._turn_tracking_observer:
            # Create pipeline-scoped tracing context
            self._tracing_context = TracingContext()
            # Create latency observer for tracing
            self._user_bot_latency_observer = UserBotLatencyObserver()
            observers.append(self._user_bot_latency_observer)
            # Create turn trace observer with latency tracking
            self._turn_trace_observer = TurnTraceObserver(
                self._turn_tracking_observer,
                latency_tracker=self._user_bot_latency_observer,
                conversation_id=self._conversation_id,
                additional_span_attributes=self._additional_span_attributes,
                tracing_context=self._tracing_context,
            )
            observers.append(self._turn_trace_observer)

        self._finished = False
        self._cancelled = False

        # This queue is the queue used to push frames to the pipeline.
        self._push_queue = asyncio.Queue()
        self._process_push_task: asyncio.Task | None = None
        self._pipeline_setup_task: asyncio.Task | None = None
        self._pipeline_start_task: asyncio.Task | None = None
        self._setup_watch_task: asyncio.Task | None = None

        # This is the heartbeat queue. When a heartbeat frame is received in the
        # down queue we add it to the heartbeat queue for processing.
        self._heartbeat_queue = asyncio.Queue()
        self._heartbeat_push_task: asyncio.Task | None = None
        self._heartbeat_monitor_task: asyncio.Task | None = None

        # RTVI support
        if enable_rtvi is None:
            enable_rtvi = bridged is None
        self._rtvi = None
        prepend_rtvi = False
        external_rtvi = next(self._iter_processors(pipeline, RTVIProcessor), None)
        external_observer_found = any(isinstance(o, RTVIObserver) for o in observers)

        if external_rtvi and not external_observer_found:
            logger.error(
                f"{self}: RTVIProcessor found in pipeline but no RTVIObserver in observers. "
                "Make sure to add both."
            )
        elif not external_rtvi and external_observer_found:
            logger.error(
                f"{self}: RTVIObserver found in observers but no RTVIProcessor in pipeline. "
                "Make sure to add both."
            )
        elif external_rtvi and external_observer_found:
            logger.warning(
                f"{self}: RTVIProcessor and RTVIObserver found, skipping default ones. "
                "They are both added by default, no need to add them yourself."
            )
            self._rtvi = external_rtvi
        elif enable_rtvi:
            self._rtvi = rtvi_processor or RTVIProcessor()
            observers.append(self._rtvi.create_rtvi_observer(params=rtvi_observer_params))
            prepend_rtvi = True

        if self._rtvi:
            # Automatically call RTVIProcessor.set_bot_ready()
            @self.rtvi.event_handler("on_client_ready")
            async def on_client_ready(rtvi: RTVIProcessor):
                await rtvi.set_bot_ready()

            # Republish inbound client UI messages onto the bus so
            # UIWorker subscribers can dispatch them.
            @self.rtvi.event_handler("on_ui_message")
            async def on_ui_message(rtvi: RTVIProcessor, message):
                await self._republish_ui_message_on_bus(message)

        # This is the idle event. When selected frames are pushed from any
        # processor we consider the pipeline is not idle. We use an observer
        # which will be listening any part of the pipeline.
        self._idle_event = asyncio.Event()
        self._idle_monitor_task: asyncio.Task | None = None
        if self._idle_timeout_secs:
            idle_frame_observer = IdleFrameObserver(
                idle_event=self._idle_event,
                idle_timeout_frames=idle_timeout_frames,
            )
            observers.append(idle_frame_observer)

        # This event is used to indicate the StartFrame has been received at the
        # end of the pipeline.
        self._pipeline_start_event = asyncio.Event()

        # This event is used to indicate a finalize frame (e.g. EndFrame,
        # StopFrame) has been received at the end of the pipeline.
        self._pipeline_end_event = asyncio.Event()

        # When bridged, wrap the user pipeline with bus edge processors
        # so frames tee onto the bus at the source/sink and incoming bus
        # frames are injected back into the local pipeline. The edges
        # read the worker's bus lazily, so the bus only needs to be set
        # (via ``attach()``) before ``run()`` is called.
        if bridged is not None:
            edge_source = _BusEdgeProcessor(
                worker=self,
                direction=FrameDirection.UPSTREAM,
                exclude_frames=exclude_frames,
                name=f"{self}::EdgeSource",
            )
            edge_sink = _BusEdgeProcessor(
                worker=self,
                direction=FrameDirection.DOWNSTREAM,
                exclude_frames=exclude_frames,
                name=f"{self}::EdgeSink",
            )
            pipeline = Pipeline([edge_source, pipeline, edge_sink])

        # This is the final pipeline. It is composed of a source processor,
        # followed by the user pipeline, and ending with a sink processor. The
        # source allows us to receive and react to upstream frames, and the sink
        # allows us to receive and react to downstream frames.
        self._source = PipelineSource(self._source_push_frame, name=f"{self}::Source")
        self._sink = PipelineSink(self._sink_push_frame, name=f"{self}::Sink")
        # Only prepend the RTVIProcessor if we created it ourselves. When the
        # user already placed it inside their pipeline we must not insert it
        # again or it will appear twice in the frame chain.
        processors = [self._rtvi, pipeline] if prepend_rtvi else [pipeline]
        self._pipeline = Pipeline(processors, source=self._source, sink=self._sink)

        # The worker observer acts as a proxy to the provided observers. This way,
        # we only need to pass a single observer (using the StartFrame) which
        # then just acts as a proxy.
        self._observer = WorkerObserver(observers=observers)

        # These events can be used to check which frames make it to the source
        # or sink processors. Instead of calling the event handlers for every
        # frame the user needs to specify which events they are interested
        # in. This is mainly for efficiency reason because each event handler
        # creates a worker and most likely you only care about one or two frame
        # types.
        self._reached_upstream_types: set[type[Frame]] = set()
        self._reached_downstream_types: set[type[Frame]] = set()
        self._register_event_handler("on_frame_reached_upstream")
        self._register_event_handler("on_frame_reached_downstream")
        self._register_event_handler("on_heartbeat_timeout")
        self._register_event_handler("on_idle_timeout", skip_if_running=True)
        self._register_event_handler("on_pipeline_started")
        self._register_event_handler("on_pipeline_finished")
        self._register_event_handler("on_pipeline_flushed")
        self._register_event_handler("on_pipeline_timeout")
        self._register_event_handler("on_setup_timeout")
        self._register_event_handler("on_pipeline_error")

        # Bridge pipeline lifecycle to the BaseWorker lifecycle so the bus
        # registry sees this worker as ready/finished.
        @self.event_handler("on_pipeline_started")
        async def on_started(_task, _frame):
            await self.start()

        @self.event_handler("on_pipeline_finished")
        async def on_finished(_task, _frame):
            await self.stop()

    @property
    def params(self) -> PipelineParams:
        """Get the pipeline parameters for this worker.

        Returns:
            The pipeline parameters configuration.
        """
        return self._params

    @property
    def capabilities(self) -> BotCapabilities:
        """What the bot does in this session.

        Derived from the media the pipeline's transports send and receive and
        from :attr:`PipelineParams.enable_metrics`, with the ``capabilities``
        passed to the constructor applied on top. A field no transport reports
        is ``None`` (unknown). RTVI sends this to the client in ``bot-ready``.

        Returns:
            The bot's capabilities.
        """
        derived = BotCapabilities(metrics=self._params.enable_metrics)
        for processor in self._iter_processors(
            self._pipeline, (BaseInputTransport, BaseOutputTransport)
        ):
            derived = derived.combine(processor.capabilities)
        return derived.override(self._capabilities_override)

    @property
    def bridged(self) -> bool:
        """Whether this pipeline is bridged onto the bus."""
        return self._bridged is not None

    @property
    def app_resources(self) -> Any:
        """Get the application-defined resources passed to this worker.

        This is the same object passed to the constructor as
        ``app_resources``. Tool handlers can also access it via
        ``FunctionCallParams.app_resources``. The framework returns the
        original reference; mutations are visible to all callers.

        Returns:
            The application-defined resources, or ``None`` if none were
            passed.
        """
        return self._app_resources

    @property
    def pipeline(self) -> BasePipeline:
        """Get the full pipeline managed by this pipeline worker.

        This will also include any internal processors added by the pipeline worker.

        Returns:
            The pipeline managed by the pipeline worker.
        """
        return self._pipeline

    @property
    def turn_tracking_observer(self) -> TurnTrackingObserver | None:
        """Get the turn tracking observer if enabled.

        Returns:
            The turn tracking observer instance or None if not enabled.
        """
        return self._turn_tracking_observer

    @property
    def turn_trace_observer(self) -> TurnTraceObserver | None:
        """Get the turn trace observer if enabled.

        Returns:
            The turn trace observer instance or None if not enabled.
        """
        return self._turn_trace_observer

    @property
    def rtvi(self) -> RTVIProcessor:
        """Get the RTVI processor if RTVI is enabled.

        Returns:
            The RTVI processor added to the pipeline when RTVI is enabled.
        """
        if not self._rtvi:
            raise Exception(f"{self} RTVI is not enabled.")
        return self._rtvi

    @property
    def reached_upstream_types(self) -> tuple[type[Frame], ...]:
        """Get the currently configured upstream frame type filters.

        Returns:
            Tuple of frame types that trigger the on_frame_reached_upstream event.
        """
        return tuple(self._reached_upstream_types)

    @property
    def reached_downstream_types(self) -> tuple[type[Frame], ...]:
        """Get the currently configured downstream frame type filters.

        Returns:
            Tuple of frame types that trigger the on_frame_reached_downstream event.
        """
        return tuple(self._reached_downstream_types)

    def add_observer(self, observer: BaseObserver):
        """Add an observer to monitor pipeline execution.

        An observer added while the pipeline runs is set up before it gets any
        event. Adding an observer that is already added has no effect.

        Args:
            observer: The observer to add to the pipeline monitoring.
        """
        self._observer.add_observer(observer)

    async def remove_observer(self, observer: BaseObserver):
        """Remove an observer from pipeline monitoring.

        Args:
            observer: The observer to remove from pipeline monitoring.
        """
        await self._observer.remove_observer(observer)

    def set_reached_upstream_filter(self, types: tuple[type[Frame], ...]):
        """Set which frame types trigger the on_frame_reached_upstream event.

        Args:
            types: Tuple of frame types to monitor for upstream events.
        """
        self._reached_upstream_types = set(types)

    def set_reached_downstream_filter(self, types: tuple[type[Frame], ...]):
        """Set which frame types trigger the on_frame_reached_downstream event.

        Args:
            types: Tuple of frame types to monitor for downstream events.
        """
        self._reached_downstream_types = set(types)

    def add_reached_upstream_filter(self, types: tuple[type[Frame], ...]):
        """Add frame types to trigger the on_frame_reached_upstream event.

        Args:
            types: Tuple of frame types to add to upstream monitoring.
        """
        self._reached_upstream_types.update(types)

    def add_reached_downstream_filter(self, types: tuple[type[Frame], ...]):
        """Add frame types to trigger the on_frame_reached_downstream event.

        Args:
            types: Tuple of frame types to add to downstream monitoring.
        """
        self._reached_downstream_types.update(types)

    def has_finished(self) -> bool:
        """Check if the pipeline worker has finished execution.

        This indicates whether the worker has finished, meaning all processors
        have stopped.

        Returns:
            True if all processors have stopped and the worker is complete.
        """
        return self._finished

    async def stop_when_done(self):
        """Schedule the pipeline to stop after processing all queued frames.

        Sends an EndFrame to gracefully terminate the pipeline once all
        current processing is complete.
        """
        logger.debug(f"Task {self} scheduled to stop when done")
        await self.queue_frame(EndFrame())

    async def end(self, *, reason: str | None = None) -> None:
        """Request a graceful end of the session, draining the pipeline first.

        Whatever this worker has already pushed reaches the end of the
        pipeline before the session goes away, rather than being cut off
        wherever it happened to be.

        Args:
            reason: Optional human-readable reason for ending.
        """
        await self._drain_pipeline()
        await super().end(reason=reason)

    async def activate_worker(
        self,
        worker_name: str,
        *,
        args: WorkerActivationArgs | None = None,
        deactivate_self: bool = False,
    ) -> None:
        """Activate a worker by name, draining this pipeline when handing over.

        Deactivating this worker before its pipeline drains would let the
        target start producing while this worker's output is still in flight,
        and both would arrive interleaved. A worker that stays active is
        handing nothing over, so it doesn't wait: the first activation of a
        session would otherwise wait on the very worker it is about to wake.

        Args:
            worker_name: The name of the worker to activate.
            args: Optional ``WorkerActivationArgs`` forwarded to the
                target worker's ``on_activated``.
            deactivate_self: Whether to deactivate this worker before
                activating the target. Deactivating this worker drains its
                pipeline first; staying active does not. A worker that stays
                active and wants to drain anyway can call
                :meth:`flush_pipeline` before this.
        """
        if deactivate_self:
            await self._drain_pipeline()
        await super().activate_worker(worker_name, args=args, deactivate_self=deactivate_self)

    async def _drain_pipeline(self) -> None:
        """Wait for in-flight frames to be processed, if any can be.

        A pipeline that is not running has no one left to bounce the
        flush probe back, so waiting on it would only spend the flush
        timeout. ``_process_push_task`` is created with the worker's
        tasks and cleared once they are torn down, so it stands for
        whether there is a pipeline to drain.
        """
        if self._process_push_task is None or self.has_finished():
            return
        if not await self.flush_pipeline():
            logger.warning(
                f"{self}: proceeding without draining; whatever is still in flight will be cut off"
            )

    async def cancel(self, *, reason: str | None = None):
        """Request the running pipeline to cancel.

        Args:
            reason: Optional reason to indicate why the pipeline is being cancelled.
        """
        if not self._finished:
            await self._cancel(reason=reason)

    async def run(self, params: WorkerParams):
        """Start and manage the pipeline execution until completion or cancellation.

        Args:
            params: Configuration parameters for pipeline execution.
        """
        if self.has_finished():
            return

        try:
            # Set the worker up and start setting processors up. Processors
            # are set up in the background, see _watch_pipeline_setup().
            if not await self._setup_within_timeout(params):
                # Nothing was pushed into the pipeline, so there is nothing to
                # drain: release whatever was set up and give up.
                await self._cleanup(cleanup_pipeline=True)
                return

            # Create the worker's tasks and wait for the push task, which
            # feeds frames to the very beginning of our pipeline (i.e. to
            # our controlled source processor).
            await self._create_tasks()

            try:
                # Wait for pipeline to finish.
                await self._wait_for_pipeline_finished()
            except asyncio.CancelledError:
                logger.debug(f"Pipeline worker {self} got cancelled from outside...")
                # We have been cancelled from outside, let's just cancel everything.
                await self._cancel()
                # Wait again for pipeline to finish. This time we have really
                # cancelled, so it should really finish.
                await self._wait_for_pipeline_finished()
                # Re-raise in case there's more cleanup to do.
                raise
        finally:
            # We can reach this point for different reasons:
            #
            # 1. The pipeline worker has finished (try case).
            # 2. By an asyncio worker cancellation (except case).
            logger.debug(f"Pipeline worker {self} is finishing...")
            await self._cancel_tasks()
            self._print_dangling_tasks()
            await self._cancel_children()
            self._finished = True
            logger.debug(f"Pipeline worker {self} has finished")

    async def queue_frame(
        self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM
    ):
        """Queue a single frame to be pushed through the pipeline.

        Downstream frames are pushed from the beginning of the pipeline.
        Upstream frames are pushed from the end of the pipeline.

        Args:
            frame: The frame to be processed.
            direction: The direction to push the frame. Defaults to downstream.
        """
        if direction == FrameDirection.DOWNSTREAM:
            await self._push_queue.put(frame)
        else:
            await self._sink.queue_frame(frame, direction)

    async def queue_frames(
        self,
        frames: Iterable[Frame] | AsyncIterable[Frame],
        direction: FrameDirection = FrameDirection.DOWNSTREAM,
    ):
        """Queue multiple frames to be pushed through the pipeline.

        Downstream frames are pushed from the beginning of the pipeline.
        Upstream frames are pushed from the end of the pipeline.

        Args:
            frames: An iterable or async iterable of frames to be processed.
            direction: The direction to push the frames. Defaults to downstream.
        """
        if isinstance(frames, AsyncIterable):
            async for frame in frames:
                await self.queue_frame(frame, direction)
        elif isinstance(frames, Iterable):
            for frame in frames:
                await self.queue_frame(frame, direction)

    async def flush_pipeline(
        self,
        positional_timeout: float | None = None,
        /,
        *,
        probe: PipelineFlushFrame | None = None,
        timeout: float = 5.0,
    ) -> bool:
        """Flush all in-flight frames from the pipeline and wait for it to drain.

        Pushes a :class:`~pipecat.frames.frames.PipelineFlushFrame` downstream
        to the sink, then a new probe back up to the source and a third down to
        the sink again, and waits for that last one to arrive. By then every
        frame queued ahead of the flush has been processed, along with anything
        a processor started by pushing upstream. The first probe goes on the
        worker's push queue, behind whatever is already waiting there, and
        bypasses any ``queue_frame`` override (e.g. tool-call deferral).

        Args:
            positional_timeout: ``timeout`` passed positionally.

                .. deprecated:: 1.17.0
                    Use ``timeout=`` instead. Will be removed in 2.0.0.

            probe: The probe to push, so the caller knows its ``flush_id`` (e.g. to
                match it in ``on_pipeline_flushed``). Its ``event`` and ``origin``
                are set here. A new probe is made if not given.
            timeout: Seconds of no progress before giving up. Progress is a
                frame reaching this worker's sink, or a report from the
                pipeline answering the probe when it crossed into another
                worker. A pipeline still working keeps the wait alive, however
                long it takes; one that is stuck, or that nobody will answer,
                gives up after this much quiet. On giving up a warning is
                logged and ``False`` is returned rather than blocking forever.

        Returns:
            True if the pipeline drained, False if it went quiet first.
        """
        if positional_timeout is not None:
            warn_deprecated(
                "`flush_pipeline(timeout)` is deprecated since 1.17.0 and will be removed in "
                "2.0.0. Use `flush_pipeline(timeout=...)` instead.",
                stacklevel=2,
            )
            timeout = positional_timeout

        probe = probe if probe else PipelineFlushFrame()
        event = asyncio.Event()
        probe.event = event
        probe.origin = self.name

        logger.debug(f"{self}: pushing {probe} downstream")

        self._flush_progress[probe.flush_id] = 0
        try:
            await self._push_queue.put(probe)
            while True:
                frames, reports = self._frames_reaching_sink, self._flush_progress[probe.flush_id]
                try:
                    await asyncio.wait_for(event.wait(), timeout)
                    return True
                except TimeoutError:
                    reported = self._flush_progress[probe.flush_id] != reports
                    if self._frames_reaching_sink == frames and not reported:
                        logger.warning(
                            f"{self}: pipeline flush gave up after {timeout}s of no progress"
                        )
                        return False
                    if reported:
                        logger.debug(f"{self}: flush still in flight, whoever has it is working")
        finally:
            self._flush_progress.pop(probe.flush_id, None)

    def track_flush_probe(self, frame: PipelineFlushFrame) -> None:
        """Report progress on a probe from another worker while we hold it.

        Called by whoever brings the probe into this pipeline, since only they
        know it is really coming in: every worker on the bus sees it, but most
        of them have nowhere to put it.

        Args:
            frame: The flush probe entering this pipeline.
        """
        if self._handle_flush_frame and frame.origin and frame.origin != self.name:
            self._foreign_probes[frame.flush_id] = frame.origin

    async def on_bus_message(self, message: BusMessage) -> None:
        """Handle outbound bus messages: TTS playback and RTVI UI translation.

        Runs the base lifecycle/job dispatch first. A ``BusTTSSpeakMessage``
        targeted at this worker is queued as a ``TTSSpeakFrame`` (pipelines
        without a TTS service let it flow through). When this worker owns the
        RTVI processor, UI carriers produced by a ``UIWorker``
        (``BusUIDataMessage`` subclasses) are translated into RTVI frames by
        ``_handle_ui_bus_message``; other workers skip the translation.
        """
        await super().on_bus_message(message)

        # ``BaseWorker.on_bus_message`` already drops targeted messages for
        # other workers, but it returns early before reaching here -- re-apply
        # the filter before queueing pipeline frames.
        if message.target and message.target != self.name:
            return

        if isinstance(message, BusFrameMessage):
            await self._queue_bridged_frame(message)
        elif isinstance(message, BusFlushProgressMessage):
            if message.flush_id in self._flush_progress:
                self._flush_progress[message.flush_id] += 1
        elif isinstance(message, BusTTSSpeakMessage):
            await self.queue_frame(
                TTSSpeakFrame(text=message.text, append_to_context=message.append_to_context)
            )
        elif self._rtvi and isinstance(message, BusUIDataMessage):
            await self._handle_ui_bus_message(message)

    async def _queue_bridged_frame(self, message: BusFrameMessage) -> None:
        """Queue a frame that reached this worker over the bus.

        Queued rather than pushed from the edge that captured the
        outbound direction, so bus inbound serialises with the frames
        this worker queues itself (e.g. those a flow framework enqueues
        from ``set_node``).

        Args:
            message: The frame carrier to inject.
        """
        if self._bridged is None:
            return
        if message.source == self.name:
            return
        if self._bridged and message.bridge not in self._bridged:
            return
        await self.queue_frame(message.frame, message.direction)

    async def _handle_ui_bus_message(self, message: BusUIDataMessage) -> None:
        """Translate a UI carrier into the matching RTVI frame and queue it.

        Called only when this worker owns the RTVI processor. The
        ``RTVIObserver`` later wraps the queued frame into a typed
        ``ui-command`` / ``ui-job-group`` envelope for the client. Inbound
        carriers (e.g. ``BusUIEventMessage``) match no branch and are ignored.
        """
        frame: Frame | None = None
        if isinstance(message, BusUICommandMessage):
            frame = RTVIUICommandFrame(
                command=message.command_name,
                payload=message.payload,
            )
        elif isinstance(message, BusUIJobGroupStartedMessage):
            frame = RTVIUIJobGroupFrame(
                data=UIJobGroupStartedData(
                    job_id=message.job_id,
                    workers=list(message.workers or []),
                    label=message.label,
                    cancellable=message.cancellable,
                    at=message.at,
                )
            )
        elif isinstance(message, BusUIJobUpdateMessage):
            frame = RTVIUIJobGroupFrame(
                data=UIJobUpdateData(
                    job_id=message.job_id,
                    worker_name=message.worker_name,
                    data=message.data,
                    at=message.at,
                )
            )
        elif isinstance(message, BusUIJobCompletedMessage):
            frame = RTVIUIJobGroupFrame(
                data=UIJobCompletedData(
                    job_id=message.job_id,
                    worker_name=message.worker_name,
                    status=message.status,
                    response=message.response,
                    at=message.at,
                )
            )
        elif isinstance(message, BusUIJobGroupCompletedMessage):
            frame = RTVIUIJobGroupFrame(
                data=UIJobGroupCompletedData(
                    job_id=message.job_id,
                    at=message.at,
                )
            )

        if frame is not None:
            await self.queue_frame(frame)

    async def _republish_ui_message_on_bus(
        self, message: UIEventMessage | UISnapshotMessage | UICancelJobGroupMessage
    ) -> None:
        """Republish an inbound client UI message onto the bus.

        Translates a typed RTVI UI message from the client
        (``UIEventMessage``, ``UISnapshotMessage``, or
        ``UICancelJobGroupMessage``) into a single ``BusUIEventMessage``
        carrier so ``UIWorker`` subscribers can dispatch it. This is the
        inbound counterpart of :meth:`on_bus_message`. Unrecognized
        message types are ignored.
        """
        if isinstance(message, UIEventMessage):
            event_name = message.data.event
            payload = message.data.payload
        elif isinstance(message, UISnapshotMessage):
            event_name = UI_SNAPSHOT_EVENT_NAME
            payload = message.data.tree.model_dump(exclude_none=True)
        elif isinstance(message, UICancelJobGroupMessage):
            event_name = UI_CANCEL_JOB_GROUP_EVENT_NAME
            payload = {
                "job_id": message.data.job_id,
                "reason": message.data.reason,
            }
        else:
            return
        await self.send_bus_message(
            BusUIEventMessage(
                source=self.name,
                target=None,
                event_name=event_name,
                payload=payload,
            )
        )

    async def _cancel_pipeline_setup(self):
        """Stop processors still setting up; they keep holding the StartFrame."""
        if self._pipeline_setup_task and not self._pipeline_setup_task.done():
            await self.cancel_task(self._pipeline_setup_task)

    async def _cancel_pipeline_start(self):
        """Stop waiting for the pipeline to start, so it is only cleaned up."""
        if self._pipeline_start_task and not self._pipeline_start_task.done():
            await self.cancel_task(self._pipeline_start_task)

    async def _cancel(self, *, reason: str | None = None):
        """Internal cancellation logic for the pipeline worker.

        Args:
            reason: Optional reason to indicate why the pipeline is being cancelled.
        """
        if not self._cancelled:
            logger.debug(f"Cancelling pipeline worker {self}")
            self._cancelled = True
            # Only pushed into a started pipeline: if the StartFrame hasn't
            # reached the end, cancelling the start task below means the
            # pipeline is only cleaned up and this CancelFrame is never pushed.
            await self.queue_frame(CancelFrame(reason=reason))
            # Only request them: a processor's setup() may be what is
            # cancelling, and awaiting the setup task from inside it never
            # returns.
            if self._pipeline_setup_task and not self._pipeline_setup_task.done():
                self._pipeline_setup_task.cancel()
            if (
                self._pipeline_start_task
                and not self._pipeline_start_task.done()
                and not self._pipeline_start_event.is_set()
            ):
                self._pipeline_start_task.cancel()

    async def _create_tasks(self):
        """Create and start all pipeline processing tasks."""
        self._process_push_task = self.create_task(self._process_push_queue())
        self._setup_watch_task = self.create_task(self._watch_pipeline_setup())
        return self._process_push_task

    async def _watch_pipeline_setup(self):
        """Give up on a pipeline whose processors don't finish setting up.

        Setting up is cancelled, so the processors still being set up keep
        holding the StartFrame: the pipeline never starts and is only cleaned
        up, as when setting the worker up times out.
        """
        if not self._pipeline_setup_task:
            return
        try:
            await asyncio.wait_for(
                asyncio.shield(self._pipeline_setup_task), timeout=self._setup_timeout_secs
            )
        except TimeoutError:
            logger.error(
                f"{self}: timeout setting the pipeline up "
                "(a processor blocked while connecting?), stopping the pipeline."
            )
            await self._call_event_handler("on_setup_timeout")
            # Not _cancel(), which does nothing if the worker was cancelled
            # before setting up began.
            await self._cancel_pipeline_setup()
            await self._cancel_pipeline_start()

    def _maybe_start_heartbeat_tasks(self):
        """Start heartbeat tasks if heartbeats are enabled and not already running."""
        if self._params.enable_heartbeats and self._heartbeat_push_task is None:
            self._heartbeat_push_task = self.create_task(self._heartbeat_push_handler())
            self._heartbeat_monitor_task = self.create_task(self._heartbeat_monitor_handler())

    def _maybe_start_idle_task(self):
        """Start idle monitoring worker if idle timeout is configured."""
        if self._idle_timeout_secs:
            self._idle_monitor_task = self.create_task(self._idle_monitor_handler())

    async def _cancel_tasks(self):
        """Cancel all running pipeline tasks."""
        await self._cancel_pipeline_setup()
        await self._cancel_pipeline_start()
        if self._setup_watch_task:
            await self.cancel_task(self._setup_watch_task)
            self._setup_watch_task = None
        if self._process_push_task:
            await self.cancel_task(self._process_push_task)
            self._process_push_task = None

        await self._maybe_cancel_heartbeat_tasks()
        await self._maybe_cancel_idle_task()

    async def _maybe_cancel_heartbeat_tasks(self):
        """Cancel heartbeat tasks if they are running."""
        if not self._params.enable_heartbeats:
            return

        if self._heartbeat_push_task:
            await self.cancel_task(self._heartbeat_push_task)
            self._heartbeat_push_task = None

        if self._heartbeat_monitor_task:
            await self.cancel_task(self._heartbeat_monitor_task)
            self._heartbeat_monitor_task = None

    async def _maybe_cancel_idle_task(self):
        """Cancel idle monitoring worker if it is running."""
        if self._idle_monitor_task:
            await self.cancel_task(self._idle_monitor_task)
            self._idle_monitor_task = None

    def _initial_metrics_frame(self) -> MetricsFrame:
        """Create an initial metrics frame with zero values for all processors."""
        processors = self._pipeline.processors_with_metrics()
        data = []
        for p in processors:
            data.append(TTFBMetricsData(processor=p.name, value=0.0))
            data.append(ProcessingMetricsData(processor=p.name, value=0.0))
        return MetricsFrame(data=data)

    async def _start_pipeline(self) -> bool:
        """Push the StartFrame and wait for the pipeline to start.

        Pushing it waits too, while the pipeline is still held, so cancelling
        this task gives up on both.

        Returns:
            Whether the pipeline started; see :meth:`_wait_for_pipeline_start`.
        """
        # Processors read the pipeline configuration from FrameProcessorSetup,
        # but the deprecated StartFrame fields carry it until they are removed,
        # so that a processor still reading one gets the configured value.
        frame = StartFrame(
            audio_in_sample_rate=self._params.audio_in_sample_rate,
            audio_out_sample_rate=self._params.audio_out_sample_rate,
            enable_metrics=self._params.enable_metrics,
            enable_tracing=self._enable_tracing,
            enable_usage_metrics=self._params.enable_usage_metrics,
            report_only_initial_ttfb=self._params.report_only_initial_ttfb,
            tracing_context=self._tracing_context,
        )
        frame.metadata = self._create_start_metadata()
        await self._pipeline.queue_frame(frame)
        return await self._wait_for_pipeline_start(frame)

    async def _wait_for_start_task(self) -> bool:
        """Wait for the start task, and return whether it started the pipeline (a cancelled one didn't)."""
        if not self._pipeline_start_task:
            return False
        await asyncio.wait([self._pipeline_start_task])
        if self._pipeline_start_task.cancelled():
            return False
        return bool(self._pipeline_start_task.result())

    async def _wait_for_pipeline_start(self, frame: Frame) -> bool:
        """Wait for the specified start frame to reach the end of the pipeline.

        Returns:
            Whether the pipeline started. A pipeline that doesn't start within
            ``start_timeout_secs`` is torn down, since nothing pushed into it
            afterwards would be processed.
        """
        logger.debug(f"{self}: Starting. Waiting for {frame} to reach the end of the pipeline...")
        # Setting up has its own timeout, so the start timeout only counts from
        # the moment every processor is set up.
        if self._pipeline_setup_task:
            await asyncio.wait([self._pipeline_setup_task])
        try:
            await asyncio.wait_for(
                self._pipeline_start_event.wait(), timeout=self._start_timeout_secs
            )
        except TimeoutError:
            logger.error(
                f"{self}: timeout waiting for {frame} to reach the end of the pipeline "
                "(being blocked somewhere?), stopping the pipeline."
            )
            await self._call_event_handler("on_pipeline_timeout", frame)
            return False
        self._pipeline_start_event.clear()
        logger.debug(f"{self}: {frame} reached the end of the pipeline, pipeline is now ready.")
        return True

    async def _wait_for_pipeline_end(self, frame: Frame) -> Frame:
        """Wait for the specified frame to reach the end of the pipeline.

        Returns:
            The frame that ended the pipeline: ``frame`` itself, or a
            ``CancelFrame`` queued while waiting for an ``EndFrame`` or
            ``StopFrame``.
        """

        async def wait_for_cancel(frame: CancelFrame):
            try:
                await asyncio.wait_for(
                    self._pipeline_end_event.wait(), timeout=self._cancel_timeout_secs
                )
                logger.debug(f"{self}: {frame} reached the end of the pipeline.")
            except TimeoutError:
                logger.warning(
                    f"{self}: timeout waiting for {frame} to reach the end of the pipeline (being blocked somewhere?)."
                )
                await self._call_event_handler("on_pipeline_timeout", frame)
            finally:
                await self._call_event_handler("on_pipeline_finished", frame)

        logger.debug(f"{self}: Closing. Waiting for {frame} to reach the end of the pipeline...")

        if isinstance(frame, CancelFrame):
            await wait_for_cancel(frame)
        else:
            # Ending flushes what is queued, so cutting the wait short would
            # drop the audio the EndFrame exists to play out. A processor that
            # could hold it up watches for that itself. A cancel doesn't wait
            # its turn, though: it goes straight into the pipeline.
            cancel_frame = await self._wait_for_end_or_cancel()
            if cancel_frame:
                logger.debug(f"{self}: {cancel_frame} overtakes {frame}")
                frame = cancel_frame
                await self._pipeline.queue_frame(frame)
                await wait_for_cancel(frame)
            else:
                logger.debug(
                    f"{self}: {frame} reached the end of the pipeline, pipeline is closing."
                )

        self._pipeline_end_event.clear()

        # We are really done. Setting ``_finished_event`` makes
        # ``BaseWorker.wait()`` resolve for callers awaiting this worker.
        self._finished_event.set()

        return frame

    async def _wait_for_end_or_cancel(self) -> CancelFrame | None:
        """Wait for the pipeline to end, or for a ``CancelFrame`` to be queued.

        Nothing is pushed after an ending frame, so any other frame queued
        meanwhile is discarded.

        Returns:
            The queued ``CancelFrame``, or None if the pipeline ended first.
        """

        async def next_cancel_frame() -> CancelFrame:
            while True:
                frame = await self._push_queue.get()
                self._push_queue.task_done()
                if isinstance(frame, CancelFrame):
                    return frame

        end_task = self.create_task(self._pipeline_end_event.wait(), "wait_for_end")
        cancel_task = self.create_task(next_cancel_frame(), "wait_for_cancel")
        try:
            await asyncio.wait({end_task, cancel_task}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            await self.cancel_task(end_task)
            await self.cancel_task(cancel_task)

        if end_task.done() and not end_task.cancelled():
            return None
        return cancel_task.result()

    async def _wait_for_pipeline_finished(self):
        await self._finished_event.wait()
        # Make sure we wait for the push task to complete.
        if self._process_push_task:
            await self._process_push_task
            self._process_push_task = None

    async def _setup_within_timeout(self, params: WorkerParams) -> bool:
        """Set up the pipeline worker, bounded by a timeout.

        Processors are only started being set up here; their setup is bounded
        separately by :meth:`_watch_pipeline_setup`.

        Returns:
            Whether the worker was set up. Setup files and observers that block
            never let the pipeline start, so setting up is abandoned once
            ``setup_timeout_secs`` elapses.
        """
        try:
            await asyncio.wait_for(self._setup(params), timeout=self._setup_timeout_secs)
            return True
        except TimeoutError:
            logger.error(
                f"{self}: timeout setting the pipeline up "
                "(a processor blocked while connecting?), stopping the pipeline."
            )
            await self._call_event_handler("on_setup_timeout")
            return False

    async def _setup(self, params: WorkerParams):
        """Set up the pipeline worker and all processors."""
        # Processors connect while they are set up and push frames as they do,
        # so the clock runs from here rather than from the StartFrame, which
        # would leave those frames timestamped zero.
        self._clock.start()

        await super().setup(self._task_manager or params.task_manager)

        # Do any additional pipeline worker setup externally.
        await self._load_setup_files()

        # Start worker observer.
        await self._observer.setup(self.task_manager)

        # Setup processors
        setup = FrameProcessorSetup(
            audio_in_sample_rate=self._params.audio_in_sample_rate,
            audio_out_sample_rate=self._params.audio_out_sample_rate,
            clock=self._clock,
            enable_expressive_conversation=self._params.enable_expressive_conversation,
            enable_metrics=self._params.enable_metrics,
            enable_tracing=self._enable_tracing,
            enable_usage_metrics=self._params.enable_usage_metrics,
            expression_policy=self._params.expression_policy,
            observer=self._observer,
            pipeline_worker=self,
            report_only_initial_ttfb=self._params.report_only_initial_ttfb,
            task_manager=self.task_manager,
            tracing_context=self._tracing_context,
            # Populate the deprecated `tool_resources` field for backwards
            # compatibility with custom FrameProcessor subclasses whose
            # ``setup()`` overrides still read it. Reading the field emits a
            # DeprecationWarning; new code should read
            # ``setup.pipeline_worker.app_resources`` instead.
            tool_resources=self._app_resources,
        )
        self._pipeline._setup_started()
        self._pipeline_setup_task = self.create_task(self._pipeline.setup(setup))
        # The StartFrame is pushed right away and each processor holds it until
        # its own setup is done (see BasePipeline._setup_processors()).
        self._pipeline_setup_task.add_done_callback(self._pipeline_setup_done)
        # Created together, so a cancel always finds both: with the setup
        # cancelled but no start task to cancel, the start would wait forever
        # on a pipeline that is never released.
        self._pipeline_start_task = self.create_task(self._start_pipeline())

    def _pipeline_setup_done(self, task: asyncio.Task):
        """Release the pipeline once it is set up, unless setting up was abandoned.

        A cancelled setup (timed out, or the worker was cancelled) keeps the
        StartFrame held, so the pipeline never starts and is only cleaned up.
        """
        if not task.cancelled():
            self._pipeline._setup_finished()

    async def _cleanup(self, cleanup_pipeline: bool):
        """Clean up the pipeline worker and processors."""
        # Cleanup base object.
        await self.cleanup()

        # Cleanup observers.
        await self._observer.cleanup()

        # End conversation tracing if it's active - this will also close any active turn span
        if self._enable_tracing and self._turn_trace_observer:
            self._turn_trace_observer.end_conversation_tracing()

        # Cleanup pipeline processors.
        if cleanup_pipeline:
            await self._pipeline.cleanup()

        # Nothing left to answer a probe we are still holding.
        self._foreign_probes.clear()

    async def _cancel_children(self) -> None:
        """Cancel the children once this worker's pipeline is over.

        A pipeline that ends on its own (an ``EndFrame`` it queued itself, an
        idle timeout, a fatal error) is never told to end over the bus, so
        nothing has passed the end on to its children. A child that has
        already finished takes no notice.
        """
        for child in self._children:
            await self.send_bus_message(
                BusCancelWorkerMessage(
                    source=self.name, target=child.name, reason=f"{self.name} finished"
                )
            )

    async def _handle_worker_end(self, message: BusEndWorkerMessage) -> None:
        """End the pipeline after propagating end to children.

        Drives shutdown through the pipeline (``EndFrame``) so
        ``_finished_event`` fires once the frame drains through the
        sink, rather than calling ``stop()`` directly.
        """
        logger.debug(f"Worker '{self}': received end")
        await self._propagate_end_to_children(message)
        await self.queue_frame(EndFrame(reason=message.reason))

    async def _handle_worker_cancel(self, message: BusCancelWorkerMessage) -> None:
        """Cancel the pipeline after propagating cancel to children.

        Drives shutdown through the pipeline (``CancelFrame``) so
        ``_finished_event`` fires once the frame drains, rather than
        calling ``stop()`` directly.

        Children are told whatever state this worker is in: one that
        cancelled itself earlier, on an idle timeout or a fatal error,
        still has to pass the runner's cancel on.
        """
        logger.debug(f"Worker '{self}': received cancel")
        await self._propagate_cancel_to_children(message)
        await self.cancel(reason=message.reason)

    async def _process_push_queue(self):
        """Process frames from the push queue and send them through the pipeline.

        Once the start task has started the pipeline, it pushes the frames
        queued by the user. It runs until the worker is cancelled or stopped
        (e.g. with an EndFrame).
        """
        # No other frame goes in before the pipeline has started; one that
        # hasn't started is only cleaned up.
        running = await self._wait_for_start_task()

        if running:
            self._maybe_start_idle_task()

        if running and self._params.enable_metrics and self._params.send_initial_empty_metrics:
            await self._pipeline.queue_frame(self._initial_metrics_frame())

        # A pipeline that never started can't process anything we push into it,
        # so skip straight to cleanup.
        cleanup_pipeline = True
        while running:
            frame = await self._push_queue.get()
            await self._pipeline.queue_frame(frame)
            if isinstance(frame, (CancelFrame, EndFrame, StopFrame)):
                frame = await self._wait_for_pipeline_end(frame)
            running = not isinstance(frame, (CancelFrame, EndFrame, StopFrame))
            cleanup_pipeline = not isinstance(frame, StopFrame)
            self._push_queue.task_done()
        await self._cleanup(cleanup_pipeline)

    async def _advance_flush_probe(self, frame: PipelineFlushFrame, at_sink: bool) -> None:
        """Move a flush probe along its trip, settling it once it is done.

        The probe travels down to the sink, back up to the source, then down
        again, and only the second arrival at the sink settles it. The extra
        leg is what makes the probe wait for work a processor starts by
        pushing upstream: an ``LLMContextFrame`` pushed up after a function
        call result, say, whose response only comes back down afterwards. A
        probe that stopped at the source would return while that response was
        still being generated, or still being synthesized. Each leg is pushed
        as a new probe with the same ``flush_id``.

        Args:
            frame: The probe, carrying the event its initiator awaits.
            at_sink: Whether the probe has arrived at the sink or the source.
        """
        if not at_sink:
            logger.debug(f"{self}: {frame} reached source, sending it down again")
            probe = PipelineFlushFrame(
                event=frame.event, origin=frame.origin, flush_id=frame.flush_id, returning=True
            )
            await self._source.push_frame(probe, FrameDirection.DOWNSTREAM)
        elif not frame.returning:
            logger.debug(f"{self}: {frame} reached sink, bouncing upstream")
            probe = PipelineFlushFrame(
                event=frame.event, origin=frame.origin, flush_id=frame.flush_id
            )
            await self._sink.push_frame(probe, FrameDirection.UPSTREAM)
        else:
            logger.debug(f"{self}: {frame} reached sink again, pipeline drained")
            self._foreign_probes.pop(frame.flush_id, None)
            await self._call_event_handler("on_pipeline_flushed", frame)
            if frame.event:
                frame.event.set()

    async def _report_flush_progress(self) -> None:
        """Tell whoever is waiting on a probe we hold that we are still working.

        Their own sink sees nothing while we drain, so without this they can
        only conclude the pipeline has gone quiet. Sent no more than once a
        second: it says the flush is alive, not how much is left.
        """
        now = time.monotonic()
        if now - self._flush_progress_sent < FLUSH_PROGRESS_PERIOD_SECS:
            return
        self._flush_progress_sent = now
        # Over a snapshot: sending suspends on a network bus, and a probe
        # arriving meanwhile would resize the dict under the loop.
        for flush_id, origin in list(self._foreign_probes.items()):
            await self.bus.send(
                BusFlushProgressMessage(source=self.name, target=origin, flush_id=flush_id)
            )

    async def _source_push_frame(self, frame: Frame, direction: FrameDirection):
        """Process frames coming upstream from the pipeline.

        This is the worker that processes frames coming upstream from the
        pipeline. These frames might indicate, for example, that we want the
        pipeline to be stopped (e.g. EndWorkerFrame) in which case we would send
        an EndFrame down the pipeline.
        """
        if isinstance(frame, tuple(self._reached_upstream_types)):
            await self._call_event_handler("on_frame_reached_upstream", frame)

        if isinstance(frame, EndWorkerFrame):
            # Tell the worker we should end nicely.
            logger.debug(f"{self}: received end worker frame upstream {frame}")
            await self.queue_frame(EndFrame(reason=frame.reason))
        elif isinstance(frame, CancelWorkerFrame):
            # Tell the worker we should end right away.
            logger.debug(f"{self}: received cancel worker frame upstream {frame}")
            await self.queue_frame(CancelFrame(reason=frame.reason))
        elif isinstance(frame, StopWorkerFrame):
            # Tell the worker we should stop nicely.
            logger.debug(f"{self}: received stop worker frame upstream {frame}")
            await self.queue_frame(StopFrame())
        elif isinstance(frame, InterruptionWorkerFrame):
            # Tell the worker we should interrupt the pipeline. Note that we are
            # bypassing the push queue and directly queue into the
            # pipeline. This is in case the push worker is blocked waiting for a
            # pipeline-ending frame to finish traversing the pipeline.
            logger.debug(f"{self}: received interruption worker frame upstream {frame}")
            await self._pipeline.queue_frame(InterruptionFrame())
        elif isinstance(frame, ErrorFrame):
            await self._call_event_handler("on_pipeline_error", frame)
            # The deprecated `fatal` flag cancels whatever the unusable policy
            # says. It goes away in 2.0.0, leaving the policy to decide alone.
            if frame.fatal:
                logger.error(f"A fatal error occurred: {frame}")
                await self._cancel(reason=f"fatal error: {frame.error}")
            elif frame.processor and not frame.processor.is_usable:
                await self._handle_unusable_processor(frame.processor)
            else:
                logger.warning(f"{self}: Something went wrong: {frame}")
        elif isinstance(frame, PipelineFlushFrame) and self._handle_flush_frame:
            await self._advance_flush_probe(frame, at_sink=False)

    async def _handle_unusable_processor(self, processor: FrameProcessor):
        """Apply the unusable-processor policy, once per processor.

        A processor that can no longer do its job keeps failing for as long as
        the pipeline keeps using it, so the policy is applied to the first
        error that says so and not to the ones that follow.

        Args:
            processor: The processor that can no longer do its job.
        """
        if processor in self._unusable_processors:
            return
        self._unusable_processors.add(processor)

        logger.error(f"{self}: {processor} can no longer do its job")

        if self._processor_unusable_policy is ProcessorUnusablePolicy.END:
            await self.stop_when_done()
        elif self._processor_unusable_policy is ProcessorUnusablePolicy.CANCEL:
            await self._cancel(reason=f"{processor} can no longer do its job")

    async def _sink_push_frame(self, frame: Frame, direction: FrameDirection):
        """Process frames coming downstream from the pipeline.

        This tasks process frames coming downstream from the pipeline. For
        example, heartbeat frames or an EndFrame which would indicate all
        processors have handled the EndFrame and therefore we can exit the worker
        cleanly.
        """
        if isinstance(frame, tuple(self._reached_downstream_types)):
            await self._call_event_handler("on_frame_reached_downstream", frame)

        # Heartbeats don't count: they arrive whether or not the pipeline is
        # doing anything, so counting them would make it always look busy.
        if not isinstance(frame, HeartbeatFrame):
            self._frames_reaching_sink += 1
            if self._foreign_probes:
                await self._report_flush_progress()

        if isinstance(frame, StartFrame):
            await self._call_event_handler("on_pipeline_started", frame)
            await self._observer.on_pipeline_started()

            # Start heartbeat tasks now that StartFrame has been processed
            # by all processors in the pipeline
            self._maybe_start_heartbeat_tasks()

            self._pipeline_start_event.set()
        elif isinstance(frame, EndFrame):
            await self._call_event_handler("on_pipeline_finished", frame)
            self._pipeline_end_event.set()
        elif isinstance(frame, StopFrame):
            await self._call_event_handler("on_pipeline_finished", frame)
            self._pipeline_end_event.set()
        elif isinstance(frame, CancelFrame):
            self._pipeline_end_event.set()
        elif isinstance(frame, HeartbeatFrame):
            await self._heartbeat_queue.put(frame)
        elif isinstance(frame, EndWorkerFrame):
            logger.debug(f"{self}: received end worker frame downstream {frame}")
            await self.queue_frame(EndWorkerFrame(reason=frame.reason), FrameDirection.UPSTREAM)
        elif isinstance(frame, StopWorkerFrame):
            logger.debug(f"{self}: received stop worker frame downstream {frame}")
            await self.queue_frame(StopWorkerFrame(), FrameDirection.UPSTREAM)
        elif isinstance(frame, CancelWorkerFrame):
            logger.debug(f"{self}: received cancel worker frame downstream {frame}")
            await self.queue_frame(CancelWorkerFrame(reason=frame.reason), FrameDirection.UPSTREAM)
        elif isinstance(frame, InterruptionWorkerFrame):
            logger.debug(f"{self}: received interruption worker frame downstream {frame}")
            await self.queue_frame(InterruptionWorkerFrame(), FrameDirection.UPSTREAM)
        elif isinstance(frame, PipelineFlushFrame) and self._handle_flush_frame:
            await self._advance_flush_probe(frame, at_sink=True)

    async def _heartbeat_push_handler(self):
        """Push heartbeat frames at regular intervals."""
        while True:
            # Don't use `queue_frame()` because if an EndFrame is queued the
            # worker will just stop waiting for the pipeline to finish not
            # allowing more frames to be pushed.
            await self._pipeline.queue_frame(HeartbeatFrame(timestamp=self._clock.get_time()))
            await asyncio.sleep(self._params.heartbeats_period_secs)

    async def _heartbeat_monitor_handler(self):
        """Monitor heartbeat frames for processing time and timeout detection.

        Logs the time each heartbeat takes to traverse the pipeline. If no
        heartbeat arrives within ``heartbeats_monitor_secs``, logs a warning
        and fires ``on_heartbeat_timeout``. The event fires repeatedly every
        ``heartbeats_monitor_secs`` for as long as the stall persists.
        """
        wait_time = self._params.heartbeats_monitor_secs
        while True:
            try:
                frame = await asyncio.wait_for(self._heartbeat_queue.get(), timeout=wait_time)
                process_time = (self._clock.get_time() - frame.timestamp) / 1_000_000_000
                logger.trace(f"{self}: heartbeat frame processed in {process_time} seconds")
                self._heartbeat_queue.task_done()
            except TimeoutError:
                logger.warning(
                    f"{self}: heartbeat frame not received for more than {wait_time} seconds"
                )
                await self._call_event_handler("on_heartbeat_timeout")

    async def _idle_monitor_handler(self):
        """Monitor pipeline activity and detect idle conditions.

        Tracks frame activity and triggers idle timeout events when the
        pipeline hasn't received relevant frames within the timeout period.

        Note: Heartbeats are excluded from idle detection.
        """
        running = True
        while running:
            try:
                await asyncio.wait_for(self._idle_event.wait(), timeout=self._idle_timeout_secs)
                self._idle_event.clear()
            except TimeoutError:
                running = await self._idle_timeout_detected()

    async def _idle_timeout_detected(self) -> bool:
        """Handle idle timeout detection and optional cancellation.

        Returns:
            Whether the pipeline worker should continue running.
        """
        # If we are cancelling, just exit the worker.
        if self._cancelled:
            return False

        logger.warning("Idle timeout detected.")
        await self._call_event_handler("on_idle_timeout")
        if not self._cancel_on_idle_timeout:
            return True

        logger.warning("Idle pipeline detected, cancelling pipeline worker...")
        await self.cancel(reason="idle timeout")
        if self._cancel_runner_on_idle_timeout:
            logger.warning("...and cancelling the runner.")
            # ``BaseWorker.cancel`` sends ``BusCancelMessage`` on the bus
            # so the runner broadcasts cancellation to every other root
            # worker too. This worker's pipeline is already cancelling
            # from the call above.
            await BaseWorker.cancel(self, reason="idle timeout")
        return False

    async def _load_setup_files(self):
        """Run ``setup_pipeline_worker`` from each file in ``PIPECAT_SETUP_FILES``.

        A setup file may define ``setup_pipeline_worker(worker)`` to attach event
        handlers, observers, or other per-worker wiring. The legacy name
        ``setup_pipeline_task`` is still recognized but emits a
        ``DeprecationWarning``.
        """
        await run_setup_hook(
            target=self,
            function_name="setup_pipeline_worker",
            deprecated_function_name="setup_pipeline_task",
        )

    def _create_start_metadata(self) -> dict[str, Any]:
        """Build and return start metadata including user-provided values."""
        start_metadata = {}

        # Update with user provided metadata.
        start_metadata.update(self._params.start_metadata)

        return start_metadata

    def _iter_processors(
        self, processor: FrameProcessor, processor_type: type[T] | tuple[type[T], ...]
    ) -> Iterator[T]:
        """Recursively yield the processors of the given type(s) in the pipeline."""
        if isinstance(processor, processor_type):
            yield processor
        for p in processor.processors:
            yield from self._iter_processors(p, processor_type)


@deprecated(
    "`PipelineTask` is deprecated since 1.3.0 and will be removed in 2.0.0. "
    "Use `PipelineWorker` instead."
)
class PipelineTask(PipelineWorker):
    """Deprecated alias for :class:`PipelineWorker`.

    .. deprecated:: 1.3.0
        Use :class:`PipelineWorker` instead. :class:`PipelineTask` will be removed
        in 2.0.0.
    """

    pass


@deprecated(
    "`PipelineTaskParams` is deprecated since 1.3.0 and will be removed in 2.0.0. "
    "Use `WorkerParams` instead."
)
@dataclass
class PipelineTaskParams(WorkerParams):
    """Deprecated alias for :class:`~pipecat.workers.base_worker.WorkerParams`.

    .. deprecated:: 1.3.0
        Use :class:`~pipecat.workers.base_worker.WorkerParams` instead.
        Will be removed in 2.0.0.
    """

    pass
