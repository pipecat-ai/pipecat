#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A voice agent with separate speech-to-text, LLM and text-to-speech services."""

from collections.abc import Callable
from typing import Any

from pipecat.adapters.llm.schemas.direct_function import DirectFunction, tool_options
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.agents.base_cascade_voice_agent import BaseCascadeVoiceAgent
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregatorParams
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.processors.frameworks.rtvi import RTVIFunctionCallReportLevel, RTVIObserverParams
from pipecat.services.llm_service import LLMService
from pipecat.transports.base_transport import BaseTransport
from pipecat.utils.types import is_given


class CascadeVoiceAgent(BaseCascadeVoiceAgent):
    """A voice agent that hears with an STT service, thinks with an LLM and speaks with a TTS service.

    Builds the pipeline::

        transport.input() → stt → user aggregator → llm → tts → transport.output() → assistant aggregator

    The services can be any frame processor, such as a ``ServiceSwitcher``.
    ``llm`` can also be an ``LLMWithBackend``; anything the agent sets on the
    LLM then goes to its frontend. A realtime (speech-to-speech) LLM service
    isn't accepted.

    The defaults chosen here, on top of :class:`BaseCascadeVoiceAgent`'s:

    - With background work: a wait reassurance on the LLM,
      so the bot says something while it runs. Background work is an
      asynchronous tool (``cancel_on_interruption=False``), an
      ``LLMWithBackend``, or other workers. With an ``LLMWithBackend``, RTVI
      also reports the backend's function calls instead of the ``delegate``
      call.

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
        tools: list[DirectFunction] | None = None,
        before_tts: list[FrameProcessor] | None = None,
        after_tts: list[FrameProcessor] | None = None,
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
            tools: Direct functions the LLM can call. With an
                ``LLMWithBackend``, they go to the backend.
            before_tts: Processors for the LLM's text, before text-to-speech,
                e.g. to change pronunciation.
            after_tts: Processors for the synthesized audio, before the output,
                e.g. an avatar's video service.
            **kwargs: Additional arguments passed to
                :class:`BaseCascadeVoiceAgent`, such as ``greeting``,
                ``context``, ``workers`` and the other slots, and
                on to ``PipelineWorker``.

        Raises:
            ValueError: If ``llm`` is a realtime service, if
                ``filter_incomplete_turns`` is combined with turn strategies, if
                ``instructions`` or ``tools`` are given for an LLM the agent
                can't configure, or if tools are given for a backend that runs
                elsewhere.
        """
        self._llm = llm
        self._tts = tts
        self._instructions = instructions
        self._initial_tools = list(tools or [])
        self._before_tts = list(before_tts or [])
        self._after_tts = list(after_tts or [])
        self._frontend = self._find_frontend(llm)
        self._wait_reassurance_resolved = False
        super().__init__(transport=transport, stt=stt, **kwargs)

    @property
    def llm(self) -> FrameProcessor:
        """The LLM service, ``LLMWithBackend``, or the processor in their place."""
        return self._llm

    @property
    def tts(self) -> FrameProcessor:
        """The text-to-speech service, or the processor in its place."""
        return self._tts

    def add_tool(self, function: DirectFunction):
        """Give the LLM a direct function to call.

        Add tools before the agent runs. With an ``LLMWithBackend``, the tool
        goes to the backend. An asynchronous tool (``cancel_on_interruption=False``)
        on the agent's LLM brings a wait reassurance.

        Args:
            function: The function, documented with a Google-style docstring.

        Raises:
            ValueError: If the backend runs elsewhere, or the LLM isn't one the
                agent can give tools to.
        """
        context = self._tool_context()
        self._add_tools_to_context(context, [function])
        is_async = getattr(function, "_pipecat_cancel_on_interruption", True) is False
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

        The processors given for each slot go in their place.

        Returns:
            The agent's pipeline.
        """
        return Pipeline(
            [
                *self._input_stages(),
                self._llm,
                *self._before_tts,
                self._tts,
                *self._after_tts,
                *self._output_stages(),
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

    def _resolve_answering_defaults(
        self, user_params: LLMUserAggregatorParams, worker_kwargs: dict[str, Any]
    ):
        self._resolve_instructions()
        for function in self._initial_tools:
            self.add_tool(function)
        from pipecat.pipeline.llm_with_backend import LLMWithBackend

        if isinstance(self._llm, LLMWithBackend):
            self._resolve_wait_reassurance("a backend")
        elif self._workers:
            self._resolve_wait_reassurance("other workers")
        self._resolve_rtvi_reports(worker_kwargs)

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

    def _resolve_wait_reassurance(self, background_work: str):
        """Give the LLM a wait reassurance for ``background_work``, unless it has one."""
        from pipecat.turns.wait_reassurance.llm_extension import WaitReassuranceLLMExtension

        if not self._frontend or self._wait_reassurance_resolved:
            return
        self._wait_reassurance_resolved = True
        if self._frontend.get_extension(WaitReassuranceLLMExtension):
            self._record_default("wait reassurance", "on", "given on the LLM")
        else:
            self._frontend.add_extension(WaitReassuranceLLMExtension())
            self._record_default("wait reassurance", "on", f"default with {background_work}")

    def _resolve_rtvi_reports(self, worker_kwargs: dict[str, Any]):
        from pipecat.pipeline.llm_with_backend import LLMWithBackend

        if not isinstance(self._llm, LLMWithBackend) or not self._frontend:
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
