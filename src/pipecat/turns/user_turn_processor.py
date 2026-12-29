#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Frame processor for managing the user turn lifecycle."""

from loguru import logger

from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    StartFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    UserTurnIdleFrame,
    UserTurnResponseCancelFrame,
    UserWaitingFrame,
)
from pipecat.processors.frame_processor import (
    FrameDirection,
    FrameProcessor,
    FrameProcessorSetup,
)
from pipecat.turns.types import UserTurnResumedParams, UserTurnSpeculation
from pipecat.turns.user_idle_controller import UserIdleController
from pipecat.turns.user_start import BaseUserTurnStartStrategy, UserTurnStartedParams
from pipecat.turns.user_stop import BaseUserTurnStopStrategy, UserTurnStoppedParams
from pipecat.turns.user_turn_controller import UserTurnController, _ProposedTurnStartMarkerFrame
from pipecat.turns.user_turn_strategies import UserTurnStrategies, UserTurnStrategiesParams


class UserTurnProcessor(FrameProcessor):
    """Frame processor for managing the user turn lifecycle.

    This processor uses a turn controller to determine when a user turn starts
    or stops. The actual frames emitted (e.g., UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame) or interruptions depend on the configured
    strategies.

    Event handlers available:

    - on_user_turn_started: Emitted when a user turn starts.
    - on_user_turn_inference_triggered: Emitted when enough signal exists to
      start LLM inference. Fires together with `on_user_turn_stopped` for
      most strategies; fires alone when the turn's end waits for a decision
      on the inference, or for an eager end of turn to be confirmed.
    - on_user_turn_stopped: Emitted when a user turn is semantically final.
    - on_user_turn_resumed: Emitted when the user starts speaking again in
      an open turn, after they stopped or after the turn's inference was
      triggered. Its `UserTurnResumedParams` say whether the turn interrupts
      the bot and whether that inference was triggered.
    - on_user_turn_stop_timeout: Emitted when the stop timeout ends a user turn
      its stop strategies didn't end.
    - on_user_turn_idle: Emitted when the user has been idle, with no background
      work in progress, for the configured timeout. A ``UserTurnIdleFrame`` is
      broadcast with it.
    - on_user_waiting: Emitted when the user has waited quietly on background
      work for the configured timeout. A ``UserWaitingFrame`` is broadcast with it.

    Example::

        @processor.event_handler("on_user_turn_started")
        async def on_user_turn_started(processor, strategy: BaseUserTurnStartStrategy):
            ...

        @processor.event_handler("on_user_turn_inference_triggered")
        async def on_user_turn_inference_triggered(processor, strategy: BaseUserTurnStopStrategy):
            ...

        @processor.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(processor, strategy: BaseUserTurnStopStrategy):
            ...

        @processor.event_handler("on_user_turn_resumed")
        async def on_user_turn_resumed(processor, params: UserTurnResumedParams):
            ...

        @processor.event_handler("on_user_turn_stop_timeout")
        async def on_user_turn_stop_timeout(processor):
            ...

        @processor.event_handler("on_user_turn_idle")
        async def on_user_turn_idle(processor):
            ...

    """

    def __init__(
        self,
        *,
        user_turn_strategies: UserTurnStrategies | None = None,
        user_turn_strategies_params: UserTurnStrategiesParams | None = None,
        user_turn_stop_timeout: float = 5.0,
        user_idle_timeout: float = 0,
        user_waiting_timeout: float = 0,
        user_idle_on_client_connected: bool = False,
        **kwargs,
    ):
        """Initialize the user turn processor.

        Args:
            user_turn_strategies: Configured strategies for starting and stopping user turns.
            user_turn_strategies_params: How the strategies decide. Defaults to
                :class:`~pipecat.turns.user_turn_strategies.UserTurnStrategiesParams`.
            user_turn_stop_timeout: Seconds without user activity before an open
                user turn is ended, unless a stop strategy has a decision scheduled.
            user_idle_timeout: Seconds of quiet, while no background work is in
                progress (see `user_waiting_timeout`), before the processor emits
                an `on_user_turn_idle` event: it is the user's turn, and they have
                said nothing. Set to 0 to disable idle detection.
            user_waiting_timeout: Seconds of quiet, while background work is in
                progress (e.g. an asynchronous function call, or a task delegated
                to an `LLMWithBackend` backend), before the processor emits an
                `on_user_waiting` event. Set to 0 to disable waiting detection.
            user_idle_on_client_connected: Whether the wait for the user also
                starts when a client connects, for a conversation that opens on
                the user's turn. A bot that speaks first cancels it.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(**kwargs)

        self._register_event_handler("on_user_turn_started")
        self._register_event_handler("on_user_turn_stopped")
        self._register_event_handler("on_user_turn_resumed")
        self._register_event_handler("on_user_turn_stop_timeout")
        self._register_event_handler("on_user_turn_idle")
        self._register_event_handler("on_user_waiting")
        self._register_event_handler("on_user_turn_inference_triggered")

        self._user_turn_controller = UserTurnController(
            user_turn_strategies=user_turn_strategies or UserTurnStrategies(),
            user_turn_strategies_params=user_turn_strategies_params,
            user_turn_stop_timeout=user_turn_stop_timeout,
        )
        self._user_turn_controller.add_event_handler("on_push_frame", self._on_push_frame)
        self._user_turn_controller.add_event_handler("on_broadcast_frame", self._on_broadcast_frame)
        self._user_turn_controller.add_event_handler(
            "on_user_turn_speculation_cancelled", self._on_user_turn_speculation_cancelled
        )
        self._user_turn_controller.add_event_handler(
            "on_user_turn_started", self._on_user_turn_started
        )
        self._user_turn_controller.add_event_handler(
            "on_user_turn_stopped", self._on_user_turn_stopped
        )
        self._user_turn_controller.add_event_handler(
            "on_user_turn_resumed", self._on_user_turn_resumed
        )
        self._user_turn_controller.add_event_handler(
            "on_user_turn_stop_timeout", self._on_user_turn_stop_timeout
        )
        self._user_turn_controller.add_event_handler(
            "on_user_turn_inference_triggered", self._on_user_turn_inference_triggered
        )

        self._user_idle_controller = UserIdleController(
            user_idle_timeout=user_idle_timeout,
            user_waiting_timeout=user_waiting_timeout,
            user_idle_on_client_connected=user_idle_on_client_connected,
        )
        self._user_idle_controller.add_event_handler("on_user_turn_idle", self._on_user_turn_idle)
        self._user_idle_controller.add_event_handler("on_user_waiting", self._on_user_waiting)

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the processor.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        await self._user_turn_controller.setup(setup)
        await self._user_idle_controller.setup(setup)

    async def cleanup(self):
        """Clean up processor resources."""
        await super().cleanup()
        await self._cleanup()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process an incoming frame to detect user turn start or stop.

        The frame is passed to the user turn controlled which is responsible for
        deciding when a user turn starts or stops and emitting the corresponding
        events.

        Args:
            frame: The frame to be processed.
            direction: The direction of the incoming frame.

        """
        await super().process_frame(frame, direction)

        if isinstance(frame, _ProposedTurnStartMarkerFrame):
            await self._user_turn_controller.process_frame(frame)
            return

        if isinstance(frame, StartFrame):
            await self.push_frame(frame, direction)
            await self._user_turn_controller.start()
        elif isinstance(frame, EndFrame):
            # Push EndFrame before stop(), because stop() waits on the task to
            # finish and the task finishes when EndFrame is processed.
            await self.push_frame(frame, direction)
            await self._stop(frame)
        elif isinstance(frame, CancelFrame):
            await self._cancel(frame)
            await self.push_frame(frame, direction)
        elif isinstance(frame, ProposedUserStartedSpeakingFrame):
            # A proposal is resolved once. Forwarding one our own strategies
            # resolve would let a resolver further down the pipeline decide the
            # same turn a second time.
            if not self._user_turn_controller.resolves_proposed_turn_start_frames:
                await self.push_frame(frame, direction)
        elif isinstance(frame, ProposedUserStoppedSpeakingFrame):
            if not self._user_turn_controller.resolves_proposed_turn_stop_frames:
                await self.push_frame(frame, direction)
        else:
            await self.push_frame(frame, direction)

        marker = await self._user_turn_controller.process_frame(frame)
        if marker is not None:
            await self.queue_frame(marker, direction)

        await self._user_idle_controller.process_frame(frame)

    async def _stop(self, frame: EndFrame):
        await self._stop_controllers()

    async def _cancel(self, frame: CancelFrame):
        await self._stop_controllers()

    async def _stop_controllers(self):
        # Session end stops the controllers' timers; what they hold may be
        # shared, so releasing it waits for cleanup().
        await self._user_turn_controller.stop()
        await self._user_idle_controller.stop()

    async def _cleanup(self):
        await self._user_turn_controller.cleanup()
        await self._user_idle_controller.cleanup()

    async def _on_push_frame(
        self, controller, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM
    ):
        await self.push_frame(frame, direction)

    async def _on_broadcast_frame(self, controller, frame_cls: type[Frame], **kwargs):
        await self.broadcast_frame(frame_cls, **kwargs)

    async def _on_user_turn_speculation_cancelled(self, controller):
        await self.broadcast_frame(UserTurnResponseCancelFrame)

    async def _on_user_turn_started(
        self,
        controller: UserTurnController,
        strategy: BaseUserTurnStartStrategy,
        params: UserTurnStartedParams,
    ):
        logger.debug(f"{self}: User started speaking (strategy: {strategy})")

        if params.enable_user_speaking_frames:
            await self.broadcast_frame(UserStartedSpeakingFrame)

        await self._user_idle_controller.process_frame(UserStartedSpeakingFrame())

        if params.enable_interruptions:
            await self.broadcast_interruption()

        await self._call_event_handler("on_user_turn_started", strategy)

    async def _on_user_turn_stopped(
        self,
        controller: UserTurnController,
        strategy: BaseUserTurnStopStrategy,
        params: UserTurnStoppedParams,
    ):
        logger.debug(f"{self}: User stopped speaking (strategy: {strategy})")

        if params.enable_user_speaking_frames:
            await self.broadcast_frame(UserStoppedSpeakingFrame)

        await self._user_idle_controller.process_frame(UserStoppedSpeakingFrame())

        await self._call_event_handler("on_user_turn_stopped", strategy)

    async def _on_user_turn_resumed(self, controller, params: UserTurnResumedParams):
        await self._call_event_handler("on_user_turn_resumed", params)

    async def _on_user_turn_stop_timeout(self, controller):
        await self._call_event_handler("on_user_turn_stop_timeout")

    async def _on_user_turn_idle(self, controller: UserIdleController):
        await self.broadcast_frame(UserTurnIdleFrame, quiet_secs=controller.quiet_secs)
        await self._call_event_handler("on_user_turn_idle")

    async def _on_user_waiting(self, controller: UserIdleController):
        await self.broadcast_frame(UserWaitingFrame, quiet_secs=controller.quiet_secs)
        await self._call_event_handler("on_user_waiting")

    async def _on_user_turn_inference_triggered(
        self,
        controller: UserTurnController,
        strategy: BaseUserTurnStopStrategy,
        speculation: UserTurnSpeculation | None,
    ):
        logger.debug(f"{self}: User turn inference triggered (strategy: {strategy})")
        await self._call_event_handler("on_user_turn_inference_triggered", strategy)
