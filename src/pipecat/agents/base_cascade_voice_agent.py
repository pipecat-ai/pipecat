#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The base of the cascade voice agents: hearing the user with an STT service."""

from abc import abstractmethod
from dataclasses import replace
from typing import Any

from pipecat.agents.base_voice_agent import BaseVoiceAgent
from pipecat.agents.config import CascadeProcessors, CascadeServices, Features, FirstTurn, Turns
from pipecat.frames.frames import TTSSpeakFrame
from pipecat.pipeline.service_switcher import ServiceSwitcher, ServiceSwitcherStrategyFailover
from pipecat.processors.aggregators.llm_context import LLMContext, LLMContextMessage
from pipecat.processors.aggregators.llm_response_universal import (
    LLMAssistantAggregator,
    LLMAssistantAggregatorParams,
    LLMContextAggregatorPair,
    LLMUserAggregator,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.transports.base_transport import BaseTransport
from pipecat.turns.user_turn_strategies import (
    FilterIncompleteUserTurnStrategies,
    MergeMode,
    UserTurnStrategiesParams,
)
from pipecat.workers.base_worker import BaseWorker


def failover(services: FrameProcessor | list[FrameProcessor]) -> FrameProcessor:
    """One service, or a failover switcher for a list of them.

    Args:
        services: A service, or services in failover order.

    Returns:
        The service, or a ``ServiceSwitcher`` that moves to the next service
        when the active one stops working.
    """
    if not isinstance(services, list):
        return services
    if len(services) == 1:
        return services[0]
    return ServiceSwitcher(services=services, strategy_type=ServiceSwitcherStrategyFailover)


class BaseCascadeVoiceAgent(BaseVoiceAgent):
    """A voice agent that hears the user with an STT service.

    Holds what every cascade agent shares: the STT service, the conversation,
    the user and assistant aggregators, turn-taking, and the slots around them.
    A subclass decides what answers the user, between the user aggregator and
    the output. Use :class:`CascadeVoiceAgent` or
    :class:`CascadeMultiAgentVoiceAgent`.

    The defaults chosen here, on top of :class:`BaseVoiceAgent`'s:

    - VAD: the user aggregator's default Silero VAD, unless ``turns.vad`` is
      given.
    - Turn detection: smart turn, with incomplete user turns filtered. An STT
      service with its own turn detection keeps it, with the incomplete-turn
      filter added to it.
    """

    def __init__(
        self,
        *,
        transport: BaseTransport,
        services: CascadeServices,
        messages: list[LLMContextMessage] | None = None,
        context: LLMContext | None = None,
        first_turn: FirstTurn | None = None,
        turns: Turns | None = None,
        features: Features | None = None,
        processors: CascadeProcessors | None = None,
        workers: list[BaseWorker] | None = None,
        user_params: LLMUserAggregatorParams | None = None,
        assistant_params: LLMAssistantAggregatorParams | None = None,
        **kwargs: Any,
    ):
        """Initialize the cascade voice agent.

        Args:
            transport: The transport the user talks over.
            services: The services. A list gives ordered failover.
            messages: The conversation so far, to start a new context with.
            context: A context to use as the conversation, e.g. one shared
                with other code. Give ``messages`` or ``context``, not both.
            first_turn: What happens when the client connects. When None, the
                user speaks first.
            turns: How the agent decides when the user starts and stops a
                turn. The defaults when None.
            features: Behaviors the agent adds to the conversation. The
                defaults when None.
            processors: Processors of your own, in the agent's pipeline.
            workers: Workers that run alongside the agent for the session,
                such as one its tools send jobs to.
            user_params: Parameters for the user aggregator. ``turns`` takes
                precedence over the same settings here.
            assistant_params: Parameters for the assistant aggregator.
            **kwargs: Additional arguments passed to ``PipelineWorker``.

        Raises:
            ValueError: If both ``messages`` and ``context`` are given.
        """
        self._services = services
        self._stt = failover(services.stt)
        if context is not None and messages is not None:
            raise ValueError("Give messages or context, not both.")
        self._context = context if context is not None else LLMContext(list(messages or []))
        self._turns = turns or Turns()
        self._processors = processors or CascadeProcessors()
        self._user_params = user_params
        self._assistant_params = assistant_params
        super().__init__(
            transport=transport,
            first_turn=first_turn,
            features=features,
            workers=workers,
            **kwargs,
        )
        if self._features.idle:
            self.user_aggregator.add_event_handler("on_user_turn_idle", self._on_user_turn_idle)

    @property
    def stt(self) -> FrameProcessor:
        """The speech-to-text service, or the failover switcher for several."""
        return self._stt

    @property
    def context(self) -> LLMContext:
        """The conversation."""
        return self._context

    @property
    def user_aggregator(self) -> LLMUserAggregator:
        """The aggregator that writes the user's turns to the context."""
        return self._aggregators.user()

    @property
    def assistant_aggregator(self) -> LLMAssistantAggregator:
        """The aggregator that writes the bot's turns to the context."""
        return self._aggregators.assistant()

    def _input_stages(self, after_stt: list[FrameProcessor] | None = None) -> list[FrameProcessor]:
        """The pipeline up to what answers the user: input, STT, user aggregator.

        Args:
            after_stt: The agent's own processors after the user's
                ``after_stt`` slot, before the user aggregator.
        """
        slots = self._processors
        return [
            self._transport.input(),
            *slots.before_stt,
            self._stt,
            *slots.after_stt,
            *(after_stt or []),
            self.user_aggregator,
            *slots.before_llm,
        ]

    def _output_stages(self) -> list[FrameProcessor]:
        """The pipeline after what answers the user: output, assistant aggregator."""
        slots = self._processors
        return [self._transport.output(), *slots.after_output, self.assistant_aggregator]

    @abstractmethod
    def _resolve_answering_defaults(
        self, user_params: LLMUserAggregatorParams, worker_kwargs: dict[str, Any]
    ):
        """Choose the defaults of what answers the user.

        Called after VAD and turn strategies are resolved, before the
        aggregators are created.

        Args:
            user_params: The user aggregator's parameters, as resolved.
            worker_kwargs: The arguments passed on to ``PipelineWorker``.
        """
        pass

    def _resolve_defaults(self, worker_kwargs: dict[str, Any]):
        user_params = replace(self._user_params) if self._user_params else LLMUserAggregatorParams()
        self._resolve_vad(user_params)
        self._resolve_turn_strategies(user_params)
        if self._turns.mute:
            user_params.user_mute_strategies = list(self._turns.mute)
        if self._features.idle:
            user_params.user_idle_timeout = self._features.idle.after_secs
            self._record_default("idle", f"after {self._features.idle.after_secs}s", "given")
        self._resolve_answering_defaults(user_params, worker_kwargs)
        self._aggregators = LLMContextAggregatorPair(
            self._context, user_params=user_params, assistant_params=self._assistant_params
        )

    def _resolve_vad(self, user_params: LLMUserAggregatorParams):
        if self._turns.vad:
            user_params.vad_analyzer = self._turns.vad
            self._record_default("VAD", type(self._turns.vad).__name__, "given")
        elif user_params.vad_analyzer:
            choice = type(user_params.vad_analyzer).__name__
            self._record_default("VAD", choice, "from user_params")
        else:
            self._record_default(
                "VAD", "SileroVADAnalyzer", "default; stops if a service detects turns itself"
            )

    def _resolve_turn_strategies(self, user_params: LLMUserAggregatorParams):
        if self._turns.strategies:
            user_params.user_turn_strategies = self._turns.strategies
            self._record_default("turn strategies", type(self._turns.strategies).__name__, "given")
            return
        if user_params.user_turn_strategies:
            choice = type(user_params.user_turn_strategies).__name__
            self._record_default("turn strategies", choice, "from user_params")
            return

        user_params.user_turn_strategies = FilterIncompleteUserTurnStrategies()
        # An STT service with its own turn detection keeps it: the LLM gate
        # joins the service's strategies instead of replacing them.
        if user_params.user_turn_strategies_params == UserTurnStrategiesParams():
            user_params.user_turn_strategies_params = UserTurnStrategiesParams(
                start_merge_mode=MergeMode.EXTEND, stop_merge_mode=MergeMode.EXTEND
            )
        self._record_default("turn strategies", "smart turn + filter incomplete turns", "default")

    async def _on_user_turn_idle(self, aggregator: LLMUserAggregator):
        if self._features.idle:
            await aggregator.push_frame(TTSSpeakFrame(self._features.idle.message))
