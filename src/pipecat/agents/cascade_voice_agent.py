#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A voice agent with separate speech-to-text, LLM and text-to-speech services."""

from collections.abc import Callable
from dataclasses import replace
from typing import Any

from pipecat.adapters.llm.schemas.direct_function import DirectFunction, tool_options
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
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
from pipecat.utils.types import NOT_GIVEN, NotGiven, is_given
from pipecat.workers.base_worker import BaseWorker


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
    - With an ``LLMWithBackend`` or other workers (``RECOMMENDED``): a wait
      reassurance on the LLM, so the bot says something while background work
      runs. With an ``LLMWithBackend``, RTVI also reports the backend's
      function calls instead of the ``delegate`` call.

    Tools are direct functions, given with ``tools`` or :meth:`tool`. With an
    ``LLMWithBackend`` they go to the backend, which does the work.

    Processors of your own go in slots between the agent's, each a list::

        input → [before_stt] → stt → [after_stt] → user aggregator → [before_llm] → llm
              → [before_tts] → tts → [after_tts] → output → [after_output] → assistant aggregator

    For a pipeline of another shape, subclass the agent and override
    :meth:`build_pipeline`.

    Example::

        agent = CascadeVoiceAgent(
            transport=transport,
            stt=DeepgramSTTService(...),
            llm=OpenAILLMService(...),
            tts=CartesiaTTSService(...),
            instructions="You are a helpful assistant.",
            greeting="Greet the user and ask how you can help.",
        )

        @agent.tool
        async def get_weather(params: FunctionCallParams, location: str):
            # The function's docstring tells the LLM what it does and what
            # each argument is.
            await params.result_callback({"conditions": "sunny"})
    """

    def __init__(
        self,
        *,
        transport: BaseTransport,
        stt: FrameProcessor,
        llm: FrameProcessor,
        tts: FrameProcessor,
        instructions: str | None = None,
        greeting: str | None = None,
        tools: list[DirectFunction] | None = None,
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
        before_tts: list[FrameProcessor] | None = None,
        after_tts: list[FrameProcessor] | None = None,
        after_output: list[FrameProcessor] | None = None,
        **kwargs: Any,
    ):
        """Initialize the cascade voice agent.

        Args:
            transport: The transport the user talks over.
            stt: The speech-to-text service, or any processor in its place.
            llm: The LLM service, an ``LLMWithBackend``, or any processor in
                their place. Not a realtime (speech-to-speech) service.
            tts: The text-to-speech service, or any processor in its place.
            instructions: What the LLM is told about its job, added to its
                system instruction (after the LLM's own, if it has one).
            greeting: An instruction for the LLM's first reply when the client
                connects. When None, the bot waits for the user to speak first.
            tools: Direct functions the LLM can call. With an
                ``LLMWithBackend``, they go to the backend.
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
            before_tts: Processors for the LLM's text, before text-to-speech,
                e.g. to change pronunciation.
            after_tts: Processors for the synthesized audio, before the output,
                e.g. an avatar's video service.
            after_output: Processors for what was sent to the user, before the
                assistant aggregator, e.g. an audio recorder.
            **kwargs: Additional arguments passed to ``PipelineWorker``.

        Raises:
            ValueError: If ``llm`` is a realtime service, if
                ``filter_incomplete_turns`` is combined with turn strategies, if
                ``instructions`` or ``tools`` are given for an LLM the agent
                can't configure, or if tools are given for a backend that runs
                elsewhere.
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
        self._instructions = instructions
        self._initial_tools = list(tools or [])
        self._slots = {
            "before_stt": list(before_stt or []),
            "after_stt": list(after_stt or []),
            "before_llm": list(before_llm or []),
            "before_tts": list(before_tts or []),
            "after_tts": list(after_tts or []),
            "after_output": list(after_output or []),
        }
        self._frontend = self._find_frontend(llm)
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

    def add_tool(self, function: DirectFunction):
        """Give the LLM a direct function to call.

        Add tools before the agent runs. With an ``LLMWithBackend``, the tool
        goes to the backend.

        Args:
            function: The function, documented with a Google-style docstring.

        Raises:
            ValueError: If the backend runs elsewhere, or the LLM isn't one the
                agent can give tools to.
        """
        self._add_tools_to_context(self._tool_context(), [function])

    def tool(
        self, function: DirectFunction | None = None, **options: Any
    ) -> DirectFunction | Callable[[DirectFunction], DirectFunction]:
        """Decorator that gives the LLM a direct function to call.

        Use it bare, or with the options of ``tool_options``::

            @agent.tool
            async def get_weather(params: FunctionCallParams, location: str): ...

            @agent.tool(cancel_on_interruption=False)
            async def book_table(params: FunctionCallParams, time: str): ...

        Args:
            function: The function, when used bare.
            **options: ``cancel_on_interruption``, ``timeout_secs`` or
                ``cancellable_by_llm``.

        Returns:
            The function, or a decorator when called with options.
        """

        def register(f: DirectFunction) -> DirectFunction:
            if options:
                f = tool_options(**options)(f)
            self.add_tool(f)
            return f

        return register(function) if function else register

    def build_pipeline(self) -> Pipeline:
        """Build ``input → stt → user aggregator → llm → tts → output → assistant aggregator``.

        The processors given for each slot go in their place.

        Returns:
            The agent's pipeline.
        """
        slots = self._slots
        return Pipeline(
            [
                self._transport.input(),
                *slots["before_stt"],
                self._stt,
                *slots["after_stt"],
                self.user_aggregator,
                *slots["before_llm"],
                self._llm,
                *slots["before_tts"],
                self._tts,
                *slots["after_tts"],
                self._transport.output(),
                *slots["after_output"],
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
        self._resolve_instructions()
        for function in self._initial_tools:
            self.add_tool(function)
        self._resolve_wait_reassurance()
        self._resolve_rtvi_reports(worker_kwargs)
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

    def _resolve_instructions(self):
        if not self._instructions:
            return
        if not self._frontend:
            raise ValueError(
                "instructions need an LLMService or an LLMWithBackend as the llm; set the "
                "system instruction on the processor given as llm instead."
            )
        self._frontend.append_system_instruction(self._instructions)

    def _tool_context(self) -> LLMContext:
        """The context the tools are advertised in: the agent's, or a local backend's."""
        from pipecat.pipeline.llm_with_backend import LLMWithBackend
        from pipecat.workers.llm.llm_context_worker import LLMContextWorker

        if not isinstance(self._llm, LLMWithBackend):
            if not self._frontend:
                raise ValueError(
                    "tools need an LLMService or an LLMWithBackend as the llm; give them to "
                    "the processor given as llm instead."
                )
            return self._context
        backend = self._llm.backend
        if isinstance(backend, LLMContextWorker):
            return backend.context
        raise ValueError(
            f"The backend {backend!r} runs elsewhere, so the agent can't give it tools; "
            "give them to that worker instead."
        )

    @staticmethod
    def _add_tools_to_context(context: LLMContext, functions: list[DirectFunction]):
        current = context.tools
        standard = list(current.standard_tools) if is_given(current) else []
        direct = [w.function for w in current.direct_functions] if is_given(current) else []
        custom = current.custom_tools if is_given(current) else None
        context.set_tools(
            ToolsSchema(standard_tools=[*standard, *direct, *functions], custom_tools=custom)
        )

    def _resolve_wait_reassurance(self):
        from pipecat.pipeline.llm_with_backend import LLMWithBackend
        from pipecat.turns.wait_reassurance.llm_extension import WaitReassuranceLLMExtension

        has_backend = isinstance(self._llm, LLMWithBackend)
        if not self._frontend or not (has_backend or self._workers):
            return

        if self._frontend.get_extension(WaitReassuranceLLMExtension):
            self._record_default("wait reassurance", "on", "given on the LLM")
        elif self._profile is VoiceAgentProfile.RECOMMENDED:
            self._frontend.add_extension(WaitReassuranceLLMExtension())
            reason = "a backend" if has_backend else "other workers"
            self._record_default("wait reassurance", "on", f"recommended with {reason}")
        else:
            self._record_default("wait reassurance", "off", "minimal profile")

    def _resolve_rtvi_reports(self, worker_kwargs: dict[str, Any]):
        from pipecat.pipeline.llm_with_backend import LLMWithBackend

        if not isinstance(self._llm, LLMWithBackend) or not self._frontend:
            return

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
