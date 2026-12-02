#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A voice agent with separate speech-to-text, LLM and text-to-speech services."""

from dataclasses import replace
from typing import Any

from pipecat.agents.base_voice_agent import BaseVoiceAgent, VoiceAgentProfile
from pipecat.audio.filters.base_audio_filter import BaseAudioFilter
from pipecat.audio.vad.vad_analyzer import VADAnalyzer
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMAssistantAggregator,
    LLMAssistantAggregatorParams,
    LLMContextAggregatorPair,
    LLMUserAggregator,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.processors.frameworks.rtvi import RTVIFunctionCallReportLevel, RTVIObserverParams
from pipecat.services.llm_service import LLMService
from pipecat.transports.base_transport import BaseTransport
from pipecat.turns.user_turn_strategies import (
    FilterIncompleteUserTurnStrategies,
    MergeMode,
    UserTurnStrategies,
    UserTurnStrategiesParams,
)
from pipecat.utils.types import NOT_GIVEN, NotGiven


class CascadeVoiceAgent(BaseVoiceAgent):
    """A voice agent that hears with an STT service, thinks with an LLM and speaks with a TTS service.

    Builds the pipeline::

        transport.input() → stt → user aggregator → llm → tts → transport.output() → assistant aggregator

    The services can be any frame processor, such as a ``ServiceSwitcher``.
    ``llm`` can also be an ``LLMWithBackend``; anything the agent sets on the
    LLM then goes to its frontend. A realtime (speech-to-speech) LLM service
    isn't accepted.

    The defaults chosen here, on top of :class:`BaseVoiceAgent`'s:

    - VAD: the user aggregator's default Silero VAD, unless ``vad`` is given.
    - Turn detection: smart turn, with incomplete user turns filtered
      (``RECOMMENDED``). An STT service with its own turn detection keeps it,
      with the incomplete-turn filter added to it.
    - With an ``LLMWithBackend`` (``RECOMMENDED``): a wait reassurance on the
      frontend, so the bot says something while the backend works, and RTVI
      reports the backend's function calls instead of the ``delegate`` call.

    Example::

        agent = CascadeVoiceAgent(
            transport=transport,
            stt=DeepgramSTTService(...),
            llm=OpenAILLMService(...),
            tts=CartesiaTTSService(...),
        )
    """

    def __init__(
        self,
        *,
        transport: BaseTransport,
        stt: FrameProcessor,
        llm: FrameProcessor,
        tts: FrameProcessor,
        context: LLMContext | None = None,
        profile: VoiceAgentProfile = VoiceAgentProfile.RECOMMENDED,
        noise_filter: BaseAudioFilter | None | NotGiven = NOT_GIVEN,
        vad: VADAnalyzer | None = None,
        filter_incomplete_turns: bool | None = None,
        turn_strategies: UserTurnStrategies | None = None,
        user_params: LLMUserAggregatorParams | None = None,
        assistant_params: LLMAssistantAggregatorParams | None = None,
        **kwargs: Any,
    ):
        """Initialize the cascade voice agent.

        Args:
            transport: The transport the user talks over.
            stt: The speech-to-text service, or any processor in its place.
            llm: The LLM service, an ``LLMWithBackend``, or any processor in
                their place. Not a realtime (speech-to-speech) service.
            tts: The text-to-speech service, or any processor in its place.
            context: The conversation. A new, empty one when None.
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
            **kwargs: Additional arguments passed to ``PipelineWorker``.

        Raises:
            ValueError: If ``llm`` is a realtime service, or if
                ``filter_incomplete_turns`` is combined with turn strategies.
        """
        self._stt = stt
        self._llm = llm
        self._tts = tts
        self._context = context or LLMContext()
        self._vad = vad
        self._filter_incomplete_turns = filter_incomplete_turns
        self._turn_strategies = turn_strategies
        self._user_params = user_params
        self._assistant_params = assistant_params
        self._frontend = self._find_frontend(llm)
        super().__init__(transport=transport, profile=profile, noise_filter=noise_filter, **kwargs)

    @property
    def stt(self) -> FrameProcessor:
        """The speech-to-text service, or the processor in its place."""
        return self._stt

    @property
    def llm(self) -> FrameProcessor:
        """The LLM service, ``LLMWithBackend``, or the processor in their place."""
        return self._llm

    @property
    def tts(self) -> FrameProcessor:
        """The text-to-speech service, or the processor in its place."""
        return self._tts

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

    def build_pipeline(self) -> Pipeline:
        """Build ``input → stt → user aggregator → llm → tts → output → assistant aggregator``.

        Returns:
            The agent's pipeline.
        """
        return Pipeline(
            [
                self._transport.input(),
                self._stt,
                self.user_aggregator,
                self._llm,
                self._tts,
                self._transport.output(),
                self.assistant_aggregator,
            ]
        )

    @staticmethod
    def _find_frontend(llm: FrameProcessor) -> LLMService | None:
        """The LLM service the agent configures: the LLM itself, or a backend pairing's frontend."""
        from pipecat.pipeline.llm_with_backend import LLMWithBackend

        frontend = llm.frontend if isinstance(llm, LLMWithBackend) else llm
        if not isinstance(frontend, LLMService):
            return None
        if frontend.service_metadata_frame().is_realtime_service:
            raise ValueError(
                f"{type(frontend).__name__} is a realtime (speech-to-speech) service. "
                "CascadeVoiceAgent needs a text LLM with separate STT and TTS services; "
                "build the pipeline for a realtime service with PipelineWorker."
            )
        return frontend

    def _resolve_defaults(self, worker_kwargs: dict[str, Any]):
        user_params = replace(self._user_params) if self._user_params else LLMUserAggregatorParams()
        self._resolve_vad(user_params)
        self._resolve_turn_strategies(user_params)
        self._resolve_backend_defaults(worker_kwargs)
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

    def _resolve_backend_defaults(self, worker_kwargs: dict[str, Any]):
        from pipecat.pipeline.llm_with_backend import LLMWithBackend
        from pipecat.turns.wait_reassurance.llm_extension import WaitReassuranceLLMExtension

        if not isinstance(self._llm, LLMWithBackend) or not self._frontend:
            return

        if self._frontend.get_extension(WaitReassuranceLLMExtension):
            self._record_default("wait reassurance", "on", "given on the frontend")
        elif self._profile is VoiceAgentProfile.RECOMMENDED:
            self._frontend.add_extension(WaitReassuranceLLMExtension())
            self._record_default("wait reassurance", "on", "recommended with a backend")
        else:
            self._record_default("wait reassurance", "off", "minimal profile")

        if "rtvi_observer_params" in worker_kwargs:
            self._record_default("RTVI function call reports", "given", "given")
        elif self._profile is VoiceAgentProfile.RECOMMENDED:
            worker_kwargs["rtvi_observer_params"] = RTVIObserverParams(
                function_call_report_level={
                    "*": RTVIFunctionCallReportLevel.FULL,
                    self._llm.tool.name: RTVIFunctionCallReportLevel.DISABLED,
                }
            )
            self._record_default(
                "RTVI function call reports",
                f"backend's calls, not {self._llm.tool.name}",
                "recommended with a backend",
            )
