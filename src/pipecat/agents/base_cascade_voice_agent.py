#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The base of the cascade voice agents: hearing the user with an STT service."""

from abc import abstractmethod
from dataclasses import replace
from typing import Any

from pipecat.agents.base_voice_agent import BaseVoiceAgent, VoiceAgentProfile
from pipecat.audio.filters.base_audio_filter import BaseAudioFilter
from pipecat.audio.vad.vad_analyzer import VADAnalyzer
from pipecat.processors.aggregators.llm_context import LLMContext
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
    UserTurnStrategies,
    UserTurnStrategiesParams,
)
from pipecat.utils.types import NOT_GIVEN, NotGiven
from pipecat.workers.base_worker import BaseWorker


class BaseCascadeVoiceAgent(BaseVoiceAgent):
    """A voice agent that hears the user with an STT service.

    Holds what every cascade agent shares: the STT service, the conversation,
    the user and assistant aggregators, VAD and turn detection, and the slots
    around them. A subclass decides what answers the user, between the user
    aggregator and the output. Use :class:`CascadeVoiceAgent` or
    :class:`CascadeMultiAgentVoiceAgent`.

    The defaults chosen here, on top of :class:`BaseVoiceAgent`'s:

    - VAD: the user aggregator's default Silero VAD, unless ``vad`` is given.
    - Turn detection: smart turn, with incomplete user turns filtered
      (``RECOMMENDED``). An STT service with its own turn detection keeps it,
      with the incomplete-turn filter added to it.
    """

    def __init__(
        self,
        *,
        transport: BaseTransport,
        stt: FrameProcessor,
        greeting: str | None = None,
        context: LLMContext | None = None,
        workers: list[BaseWorker] | None = None,
        profile: VoiceAgentProfile = VoiceAgentProfile.RECOMMENDED,
        noise_filter: BaseAudioFilter | None | NotGiven = NOT_GIVEN,
        vad: VADAnalyzer | None = None,
        filter_incomplete_turns: bool | None = None,
        turn_strategies: UserTurnStrategies | None = None,
        user_params: LLMUserAggregatorParams | None = None,
        assistant_params: LLMAssistantAggregatorParams | None = None,
        before_stt: list[FrameProcessor] | None = None,
        after_stt: list[FrameProcessor] | None = None,
        before_llm: list[FrameProcessor] | None = None,
        after_output: list[FrameProcessor] | None = None,
        **kwargs: Any,
    ):
        """Initialize the cascade voice agent.

        Args:
            transport: The transport the user talks over.
            stt: The speech-to-text service, or any processor in its place.
            greeting: An instruction for the LLM's first reply when the client
                connects. When None, the bot waits for the user to speak first.
            context: The conversation. A new, empty one when None.
            workers: Workers that run alongside the agent for the session,
                such as one its tools send jobs to.
            profile: Which defaults to use for what isn't given.
            noise_filter: The filter for the user's audio, or None for none.
                When not given, the transport's own input filter is kept, and
                without one the profile decides.
            vad: The VAD analyzer. When None, the one in ``user_params``, or
                the user aggregator's default Silero VAD.
            filter_incomplete_turns: Whether the LLM marks incomplete user
                turns so the bot waits for the rest. When None, the profile
                decides. Can't be combined with ``turn_strategies``.
            turn_strategies: The user turn strategies, replacing the
                profile's.
            user_params: Parameters for the user aggregator. ``vad`` and
                ``turn_strategies`` take precedence over the same settings here.
            assistant_params: Parameters for the assistant aggregator.
            before_stt: Processors for the user's audio, before speech-to-text,
                e.g. to record or analyze it.
            after_stt: Processors for the transcriptions, before the user
                aggregator, e.g. to filter or redact them.
            before_llm: Processors for the context, before each inference,
                e.g. to add retrieved documents or check the input.
            after_output: Processors for what was sent to the user, before the
                assistant aggregator, e.g. an audio recorder.
            **kwargs: Additional arguments passed to ``PipelineWorker``.

        Raises:
            ValueError: If ``filter_incomplete_turns`` is combined with turn
                strategies.
        """
        self._stt = stt
        self._context = context or LLMContext()
        self._vad = vad
        self._filter_incomplete_turns = filter_incomplete_turns
        self._turn_strategies = turn_strategies
        self._user_params = user_params
        self._assistant_params = assistant_params
        self._before_stt = list(before_stt or [])
        self._after_stt = list(after_stt or [])
        self._before_llm = list(before_llm or [])
        self._after_output = list(after_output or [])
        super().__init__(
            transport=transport,
            profile=profile,
            noise_filter=noise_filter,
            greeting=greeting,
            workers=workers,
            **kwargs,
        )

    @property
    def stt(self) -> FrameProcessor:
        """The speech-to-text service, or the processor in its place."""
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

    def _input_stages(self) -> list[FrameProcessor]:
        """The pipeline up to what answers the user: input, STT, user aggregator."""
        return [
            self._transport.input(),
            *self._before_stt,
            self._stt,
            *self._after_stt,
            self.user_aggregator,
            *self._before_llm,
        ]

    def _output_stages(self) -> list[FrameProcessor]:
        """The pipeline after what answers the user: output, assistant aggregator."""
        return [self._transport.output(), *self._after_output, self.assistant_aggregator]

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
        self._resolve_answering_defaults(user_params, worker_kwargs)
        self._aggregators = LLMContextAggregatorPair(
            self._context, user_params=user_params, assistant_params=self._assistant_params
        )

    def _resolve_vad(self, user_params: LLMUserAggregatorParams):
        if self._vad:
            user_params.vad_analyzer = self._vad
            self._record_default("VAD", type(self._vad).__name__, "given")
        elif user_params.vad_analyzer:
            choice = type(user_params.vad_analyzer).__name__
            self._record_default("VAD", choice, "from user_params")
        else:
            self._record_default(
                "VAD", "SileroVADAnalyzer", "default; stops if a service detects turns itself"
            )

    def _resolve_turn_strategies(self, user_params: LLMUserAggregatorParams):
        given = self._turn_strategies or user_params.user_turn_strategies
        if given and self._filter_incomplete_turns is not None:
            raise ValueError(
                "filter_incomplete_turns can't be combined with turn strategies; pass "
                "FilterIncompleteUserTurnStrategies(...) as the turn strategies instead."
            )

        if self._turn_strategies:
            user_params.user_turn_strategies = self._turn_strategies
            self._record_default("turn strategies", type(given).__name__, "given")
            return
        if user_params.user_turn_strategies:
            self._record_default("turn strategies", type(given).__name__, "from user_params")
            return

        if self._filter_incomplete_turns is not None:
            enabled, reason = self._filter_incomplete_turns, "given"
        else:
            enabled = self._profile is VoiceAgentProfile.RECOMMENDED
            reason = f"{self._profile.value} profile"

        if not enabled:
            self._record_default("turn strategies", "smart turn", reason)
            return

        user_params.user_turn_strategies = FilterIncompleteUserTurnStrategies()
        # An STT service with its own turn detection keeps it: the LLM gate
        # joins the service's strategies instead of replacing them.
        if user_params.user_turn_strategies_params == UserTurnStrategiesParams():
            user_params.user_turn_strategies_params = UserTurnStrategiesParams(
                start_merge_mode=MergeMode.EXTEND, stop_merge_mode=MergeMode.EXTEND
            )
        self._record_default("turn strategies", "smart turn + filter incomplete turns", reason)
