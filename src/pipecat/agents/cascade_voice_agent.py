#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A voice agent with separate speech-to-text, LLM and text-to-speech services."""

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from pipecat.adapters.llm.schemas.direct_function import DirectFunction, tool_options
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.agents.base_cascade_voice_agent import BaseCascadeVoiceAgent, failover
from pipecat.agents.config import CascadeServices
from pipecat.frames.frames import EndWorkerFrame, TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregatorParams
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.processors.frameworks.rtvi import RTVIFunctionCallReportLevel, RTVIObserverParams
from pipecat.services.llm_service import LLMService
from pipecat.transports.base_transport import BaseTransport
from pipecat.utils.types import is_given

if TYPE_CHECKING:
    from pipecat.extensions.voicemail.voicemail_detector import VoicemailDetector

Tool = DirectFunction | FunctionSchema


class CascadeVoiceAgent(BaseCascadeVoiceAgent):
    """A voice agent that hears with an STT service, thinks with an LLM and speaks with a TTS service.

    Builds the pipeline::

        transport.input() → stt → user aggregator → llm → tts → transport.output() → assistant aggregator

    The services can be any frame processor, and a list of them gives ordered
    failover. ``services.llm`` can also be an ``LLMWithBackend``; anything the
    agent sets on the LLM then goes to its frontend. A realtime
    (speech-to-speech) LLM service isn't accepted.

    The defaults chosen here, on top of :class:`BaseCascadeVoiceAgent`'s:

    - With background work: a wait reassurance on the LLM, so the bot says
      something while it runs. Background work is an asynchronous tool
      (``cancel_on_interruption=False``), an ``LLMWithBackend``, or other
      workers. With an ``LLMWithBackend``, RTVI also reports the backend's
      function calls instead of the ``delegate`` call.

    Tools are direct functions, or ``FunctionSchema`` s with a handler, given
    with ``tools`` or :meth:`tool`. With an ``LLMWithBackend`` they go to the
    backend, which does the work. With ``features.voicemail``, the first turn
    waits until the call reaches a person, and a voicemail gets the message.

    For a pipeline of another shape, subclass the agent and override
    :meth:`build_pipeline`.

    Example::

        agent = CascadeVoiceAgent(
            transport=transport,
            services=CascadeServices(
                stt=DeepgramSTTService(...),
                llm=OpenAILLMService(...),
                tts=CartesiaTTSService(...),
            ),
            system_instruction="You are a helpful assistant.",
            first_turn=FirstTurn.llm("Greet the user and ask how you can help."),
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
        services: CascadeServices,
        system_instruction: str | None = None,
        tools: list[Tool] | None = None,
        **kwargs: Any,
    ):
        """Initialize the cascade voice agent.

        Args:
            transport: The transport the user talks over.
            services: The STT, LLM and TTS services. A list gives ordered
                failover. The LLM is not a realtime (speech-to-speech) service.
            system_instruction: What the LLM is told about its job, added to
                each LLM's system instruction (after its own, if it has one).
            tools: Functions the LLM can call. With an ``LLMWithBackend``, they
                go to the backend.
            **kwargs: Additional arguments passed to
                :class:`BaseCascadeVoiceAgent`, such as ``first_turn``,
                ``turns``, ``features`` and ``processors``, and on to
                ``PipelineWorker``.

        Raises:
            ValueError: If ``services`` has no LLM or TTS, if an LLM is a
                realtime service, if ``system_instruction`` or ``tools`` are
                given for an LLM the agent can't configure, or if tools are
                given for a backend that runs elsewhere.
        """
        if services.llm is None or services.tts is None:
            raise ValueError("CascadeVoiceAgent needs services.llm and services.tts.")
        self._system_instruction = system_instruction
        self._initial_tools = list(tools or [])
        self._llm = self._build_llm(services.llm)
        self._tts = failover(services.tts)
        self._frontends = self._find_frontends(services.llm)
        self._wait_reassurance_resolved = False
        self._voicemail: VoicemailDetector | None = None
        super().__init__(transport=transport, services=services, **kwargs)

    @property
    def llm(self) -> FrameProcessor:
        """The LLM service, ``LLMWithBackend``, or the failover switcher for several."""
        return self._llm

    @property
    def tts(self) -> FrameProcessor:
        """The text-to-speech service, or the failover switcher for several."""
        return self._tts

    def add_tool(self, function: Tool):
        """Give the LLM a function to call.

        Add tools before the agent runs. With an ``LLMWithBackend``, the tool
        goes to the backend. An asynchronous tool (``cancel_on_interruption=False``)
        on the agent's LLM brings a wait reassurance.

        Args:
            function: A direct function documented with a Google-style
                docstring, or a ``FunctionSchema`` with a handler.

        Raises:
            ValueError: If the backend runs elsewhere, or the LLM isn't one the
                agent can give tools to.
        """
        context = self._tool_context()
        self._add_tools_to_context(context, [function])
        handler = function.handler if isinstance(function, FunctionSchema) else function
        is_async = getattr(handler, "_pipecat_cancel_on_interruption", True) is False
        if is_async and context is self._context:
            self._resolve_wait_reassurance("an asynchronous tool")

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

        The processors given for each slot go in their place, and with
        ``features.voicemail`` the voicemail detector and its TTS gate too.

        Returns:
            The agent's pipeline.
        """
        slots = self._processors
        voicemail = self._voicemail
        return Pipeline(
            [
                *self._input_stages(after_stt=[voicemail.detector()] if voicemail else None),
                self._llm,
                *slots.before_tts,
                self._tts,
                *([voicemail.gate()] if voicemail else []),
                *slots.after_tts,
                *self._output_stages(),
            ]
        )

    async def on_client_connected(self, client: Any):
        """Called when the client connects: starts the first turn, if there is one.

        With ``features.voicemail``, the first turn waits until the call is
        known to have reached a person.

        Args:
            client: The transport's client.
        """
        if self._voicemail:
            return
        await super().on_client_connected(client)

    @staticmethod
    def _build_llm(llm: FrameProcessor | list[FrameProcessor]) -> FrameProcessor:
        if not isinstance(llm, list) or len(llm) == 1:
            return failover(llm)
        from pipecat.pipeline.llm_switcher import LLMSwitcher
        from pipecat.pipeline.service_switcher import ServiceSwitcherStrategyFailover

        return LLMSwitcher(llms=llm, strategy_type=ServiceSwitcherStrategyFailover)  # type: ignore[arg-type]

    @staticmethod
    def _find_frontends(llm: FrameProcessor | list[FrameProcessor]) -> list[LLMService]:
        """The LLM services the agent configures: each LLM, or a backend pairing's frontend."""
        from pipecat.pipeline.llm_with_backend import LLMWithBackend

        frontends = []
        for item in llm if isinstance(llm, list) else [llm]:
            frontend = item.frontend if isinstance(item, LLMWithBackend) else item
            if not isinstance(frontend, LLMService):
                continue
            if frontend.service_metadata_frame().is_realtime_service:
                raise ValueError(
                    f"{type(frontend).__name__} is a realtime (speech-to-speech) service. "
                    "CascadeVoiceAgent needs a text LLM with separate STT and TTS services; "
                    "build the pipeline for a realtime service with PipelineWorker."
                )
            frontends.append(frontend)
        return frontends

    def _resolve_answering_defaults(
        self, user_params: LLMUserAggregatorParams, worker_kwargs: dict[str, Any]
    ):
        from pipecat.pipeline.llm_with_backend import LLMWithBackend

        self._resolve_system_instruction()
        for function in self._initial_tools:
            self.add_tool(function)
        if isinstance(self._llm, LLMWithBackend):
            self._resolve_wait_reassurance("a backend")
        elif self._workers:
            self._resolve_wait_reassurance("other workers")
        self._resolve_rtvi_reports(worker_kwargs)
        self._resolve_voicemail()

    def _resolve_system_instruction(self):
        if not self._system_instruction:
            return
        if not self._frontends:
            raise ValueError(
                "system_instruction needs an LLMService or an LLMWithBackend as the llm; set "
                "it on the processor given as the llm instead."
            )
        for frontend in self._frontends:
            frontend.append_system_instruction(self._system_instruction)

    def _tool_context(self) -> LLMContext:
        """The context the tools are advertised in: the agent's, or a local backend's."""
        from pipecat.pipeline.llm_with_backend import LLMWithBackend
        from pipecat.workers.llm.llm_context_worker import LLMContextWorker

        if not isinstance(self._llm, LLMWithBackend):
            if not self._frontends:
                raise ValueError(
                    "tools need an LLMService or an LLMWithBackend as the llm; give them to "
                    "the processor given as the llm instead."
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
    def _add_tools_to_context(context: LLMContext, functions: list[Tool]):
        current = context.tools
        existing: list[Tool] = []
        custom = None
        if is_given(current):
            # Schemas of direct functions are listed in standard_tools too; keep
            # the function itself so its handler stays with it.
            direct = {w.name: w.function for w in current.direct_functions}
            existing = [direct.get(s.name, s) for s in current.standard_tools]
            custom = current.custom_tools
        context.set_tools(ToolsSchema(standard_tools=[*existing, *functions], custom_tools=custom))

    def _resolve_wait_reassurance(self, background_work: str):
        """Give each LLM a wait reassurance for ``background_work``, unless turned off."""
        from pipecat.turns.wait_reassurance.llm_extension import WaitReassuranceLLMExtension

        if not self._frontends or self._wait_reassurance_resolved:
            return
        self._wait_reassurance_resolved = True
        if not self._features.wait_reassurance:
            self._record_default("wait reassurance", "off", "turned off")
            return
        for frontend in self._frontends:
            if not frontend.get_extension(WaitReassuranceLLMExtension):
                frontend.add_extension(WaitReassuranceLLMExtension())
        self._record_default("wait reassurance", "on", f"default with {background_work}")

    def _resolve_rtvi_reports(self, worker_kwargs: dict[str, Any]):
        from pipecat.pipeline.llm_with_backend import LLMWithBackend

        if not isinstance(self._llm, LLMWithBackend) or not self._frontends:
            return

        if "rtvi_observer_params" in worker_kwargs:
            self._record_default("RTVI function call reports", "given", "given")
        else:
            worker_kwargs["rtvi_observer_params"] = RTVIObserverParams(
                function_call_report_level={
                    "*": RTVIFunctionCallReportLevel.FULL,
                    self._llm.tool.name: RTVIFunctionCallReportLevel.DISABLED,
                }
            )
            self._record_default(
                "RTVI function call reports",
                f"backend's calls, not {self._llm.tool.name}",
                "default with a backend",
            )

    def _resolve_voicemail(self):
        voicemail = self._features.voicemail
        if not voicemail:
            return
        from pipecat.extensions.voicemail.voicemail_detector import VoicemailDetector

        self._voicemail = VoicemailDetector(classifier=voicemail.classifier)
        self._voicemail.add_event_handler(
            "on_conversation_detected", self._on_conversation_detected
        )
        self._voicemail.add_event_handler("on_voicemail_detected", self._on_voicemail_detected)
        self._record_default("voicemail", "on", "given; the first turn waits for a person")

    async def _on_conversation_detected(self, detector: FrameProcessor):
        await self._start_first_turn()

    async def _on_voicemail_detected(self, detector: FrameProcessor):
        voicemail = self._features.voicemail
        if voicemail:
            await detector.push_frame(TTSSpeakFrame(voicemail.message))
        # The message is left, so the call is over.
        await detector.push_frame(EndWorkerFrame())
