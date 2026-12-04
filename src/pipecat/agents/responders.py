#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""What answers the user in a voice agent.

A responder is the part of :class:`~pipecat.agents.voice_agent.VoiceAgent`
between the user aggregator and the output. ``VoiceAgent`` picks one from
what it's given, and every difference between the shapes it builds lives in
its responder. Responders are internal to the agents package.
"""

import asyncio
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from pipecat.adapters.llm.schemas.direct_function import DirectFunction, tool_options
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.agents.config import CascadeServices
from pipecat.bus import BusBridgeProcessor
from pipecat.frames.frames import (
    EndWorkerFrame,
    FunctionCallResultProperties,
    LLMRunFrame,
    TTSSpeakFrame,
)
from pipecat.pipeline.service_switcher import ServiceSwitcher, ServiceSwitcherStrategyFailover
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregatorParams
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.processors.frameworks.rtvi import RTVIFunctionCallReportLevel, RTVIObserverParams
from pipecat.services.llm_service import FunctionCallParams, LLMService
from pipecat.turns.user_stop.llm_turn_completion.llm_extension import (
    LLMTurnCompletionLLMExtension,
)
from pipecat.turns.user_turn_strategies import FilterIncompleteUserTurnStrategies
from pipecat.utils.types import is_given
from pipecat.workers.llm import LLMWorker, LLMWorkerActivationArgs

if TYPE_CHECKING:
    from pipecat.agents.voice_agent import VoiceAgent
    from pipecat.extensions.voicemail.voicemail_detector import VoicemailDetector

Tool = DirectFunction | FunctionSchema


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


class Responder(ABC):
    """What answers the user, between the user aggregator and the output."""

    def validate(self, agent: "VoiceAgent"):
        """Reject arguments this shape can't use.

        Args:
            agent: The agent being built.

        Raises:
            ValueError: If an argument doesn't fit this shape.
        """
        pass

    @abstractmethod
    def resolve_defaults(
        self,
        agent: "VoiceAgent",
        user_params: LLMUserAggregatorParams,
        worker_kwargs: dict[str, Any],
    ):
        """Choose this shape's defaults, before the aggregators are created.

        Args:
            agent: The agent being built.
            user_params: The user aggregator's parameters, as resolved.
            worker_kwargs: The arguments passed on to ``PipelineWorker``.
        """
        pass

    def attach(self, agent: "VoiceAgent"):
        """Connect to the agent's events, once the agent's worker exists.

        Args:
            agent: The agent.
        """
        pass

    def llm_services(self) -> list[LLMService]:
        """The LLM services whose function calls the agent reports."""
        return []

    def after_stt(self) -> list[FrameProcessor]:
        """Processors this shape places between the STT and the user aggregator."""
        return []

    @abstractmethod
    def stages(self) -> list[FrameProcessor]:
        """The processors between the user aggregator and the output."""
        pass

    def waits_for_person(self) -> bool:
        """Whether the first turn waits until a person is known to be on the call."""
        return False

    @abstractmethod
    async def start_first_turn(self, agent: "VoiceAgent"):
        """Start the conversation, as the agent's ``first_turn`` says.

        Args:
            agent: The running agent.
        """
        pass

    def add_tool(self, agent: "VoiceAgent", function: Tool):
        """Give the LLM a function to call.

        Args:
            agent: The agent.
            function: A direct function, or a ``FunctionSchema`` with a handler.

        Raises:
            ValueError: If this shape takes no tools.
        """
        raise ValueError(
            "Each agent has its own tools; give them to the agents instead of the VoiceAgent."
        )


def add_tools_to_context(context: LLMContext, functions: list[Tool]):
    """Add tools to a context, keeping those it already has.

    Args:
        context: The context to advertise the tools in.
        functions: Direct functions, or ``FunctionSchema`` s with a handler.
    """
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


class CascadeResponder(Responder):
    """An LLM answers and a TTS service speaks.

    Builds ``llm → tts`` (with voicemail, a detector after the STT and a gate
    after the TTS). The LLM can be an ``LLMWithBackend``; anything aimed at the
    LLM then goes to its frontend, and the tools to its backend.
    """

    def __init__(self, services: CascadeServices, system_instruction: str | None):
        """Initialize the responder.

        Args:
            services: The agent's services, with an LLM and a TTS.
            system_instruction: Added to each LLM's system instruction.

        Raises:
            ValueError: If an LLM or the TTS is missing, or an LLM is a
                realtime service.
        """
        if services.llm is None or services.tts is None:
            raise ValueError(
                "VoiceAgent needs services.llm and services.tts, or agents to answer the user."
            )
        self._system_instruction = system_instruction
        self._llm = self._build_llm(services.llm)
        self._tts = failover(services.tts)
        self._frontends = self._find_frontends(services.llm)
        self._wait_reassurance_resolved = False
        self._voicemail: VoicemailDetector | None = None

    def llm_services(self) -> list[LLMService]:
        """The LLM services the agent configures: each LLM, or a backend's frontend."""
        return list(self._frontends)

    def resolve_defaults(
        self,
        agent: "VoiceAgent",
        user_params: LLMUserAggregatorParams,
        worker_kwargs: dict[str, Any],
    ):
        """Choose the system instruction, tools, wait reassurance, RTVI reports and voicemail."""
        from pipecat.pipeline.llm_with_backend import LLMWithBackend

        self._resolve_system_instruction()
        if isinstance(self._llm, LLMWithBackend):
            self._resolve_wait_reassurance(agent, "a backend")
        elif agent._workers:
            self._resolve_wait_reassurance(agent, "other workers")
        self._resolve_rtvi_reports(agent, worker_kwargs)
        self._resolve_voicemail(agent)
        self._resolve_end_call(agent)

    def after_stt(self) -> list[FrameProcessor]:
        """The voicemail detector, with voicemail on."""
        return [self._voicemail.detector()] if self._voicemail else []

    def stages(self) -> list[FrameProcessor]:
        """``llm → tts``, with the voicemail gate after the TTS."""
        gate = [self._voicemail.gate()] if self._voicemail else []
        return [self._llm, self._tts, *gate]

    def waits_for_person(self) -> bool:
        """With voicemail on, the first turn waits for a person."""
        return self._voicemail is not None

    async def start_first_turn(self, agent: "VoiceAgent"):
        """Speak the greeting, or run the LLM with the first turn's instruction."""
        first_turn = agent._first_turn
        if not first_turn:
            return
        if first_turn.type == "greeting":
            await agent.queue_frame(TTSSpeakFrame(first_turn.text or ""))
            return
        if first_turn.instruction:
            agent._context.add_message({"role": "developer", "content": first_turn.instruction})
        await agent.queue_frame(LLMRunFrame())

    def add_tool(self, agent: "VoiceAgent", function: Tool):
        """Add a tool to the LLM's context, or a local backend's.

        An asynchronous tool (``cancel_on_interruption=False``) on the agent's
        LLM brings a wait reassurance.
        """
        context = self._tool_context(agent)
        add_tools_to_context(context, [function])
        handler = function.handler if isinstance(function, FunctionSchema) else function
        is_async = getattr(handler, "_pipecat_cancel_on_interruption", True) is False
        if is_async and context is agent._context:
            self._resolve_wait_reassurance(agent, "an asynchronous tool")

    @staticmethod
    def _build_llm(llm: FrameProcessor | list[FrameProcessor]) -> FrameProcessor:
        if not isinstance(llm, list) or len(llm) == 1:
            return failover(llm)
        from pipecat.pipeline.llm_switcher import LLMSwitcher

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
                    "VoiceAgent needs a text LLM with separate STT and TTS services; "
                    "build the pipeline for a realtime service with PipelineWorker."
                )
            frontends.append(frontend)
        return frontends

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

    def _tool_context(self, agent: "VoiceAgent") -> LLMContext:
        """The context the tools are advertised in: the agent's, or a local backend's."""
        from pipecat.pipeline.llm_with_backend import LLMWithBackend
        from pipecat.workers.llm.llm_context_worker import LLMContextWorker

        if not isinstance(self._llm, LLMWithBackend):
            if not self._frontends:
                raise ValueError(
                    "tools need an LLMService or an LLMWithBackend as the llm; give them to "
                    "the processor given as the llm instead."
                )
            return agent._context
        backend = self._llm.backend
        if isinstance(backend, LLMContextWorker):
            return backend.context
        raise ValueError(
            f"The backend {backend!r} runs elsewhere, so the agent can't give it tools; "
            "give them to that worker instead."
        )

    def _resolve_wait_reassurance(self, agent: "VoiceAgent", background_work: str):
        """Give each LLM a wait reassurance for ``background_work``, unless turned off."""
        from pipecat.turns.wait_reassurance.llm_extension import WaitReassuranceLLMExtension

        if not self._frontends or self._wait_reassurance_resolved:
            return
        self._wait_reassurance_resolved = True
        if not agent._features.wait_reassurance:
            agent._record_default("wait reassurance", "off", "turned off")
            return
        for frontend in self._frontends:
            if not frontend.get_extension(WaitReassuranceLLMExtension):
                frontend.add_extension(WaitReassuranceLLMExtension())
        agent._record_default("wait reassurance", "on", f"default with {background_work}")

    def _resolve_rtvi_reports(self, agent: "VoiceAgent", worker_kwargs: dict[str, Any]):
        from pipecat.pipeline.llm_with_backend import LLMWithBackend

        if not isinstance(self._llm, LLMWithBackend) or not self._frontends:
            return
        if "rtvi_observer_params" in worker_kwargs:
            agent._record_default("RTVI function call reports", "given", "given")
            return
        worker_kwargs["rtvi_observer_params"] = RTVIObserverParams(
            function_call_report_level={
                "*": RTVIFunctionCallReportLevel.FULL,
                self._llm.tool.name: RTVIFunctionCallReportLevel.DISABLED,
            }
        )
        agent._record_default(
            "RTVI function call reports",
            f"backend's calls, not {self._llm.tool.name}",
            "default with a backend",
        )

    def _resolve_voicemail(self, agent: "VoiceAgent"):
        voicemail = agent._features.phone.voicemail
        if not voicemail:
            return
        from pipecat.extensions.voicemail.voicemail_detector import VoicemailDetector

        detector = VoicemailDetector(classifier=voicemail.classifier)

        async def on_conversation_detected(detector: FrameProcessor):
            await agent._call_event_handler("on_conversation_detected")
            await self.start_first_turn(agent)

        async def on_voicemail_detected(detector: FrameProcessor):
            await agent._call_event_handler("on_voicemail_detected")
            await detector.push_frame(TTSSpeakFrame(voicemail.message))
            # The message is left, so the call is over.
            await detector.push_frame(EndWorkerFrame())

        detector.add_event_handler("on_conversation_detected", on_conversation_detected)
        detector.add_event_handler("on_voicemail_detected", on_voicemail_detected)
        self._voicemail = detector
        agent._record_default("voicemail", "on", "given; the first turn waits for a person")

    def _resolve_end_call(self, agent: "VoiceAgent"):
        end_call = agent._features.end_call
        if not end_call:
            return
        if not self._frontends:
            raise ValueError("end_call needs an LLMService or an LLMWithBackend as the llm.")
        message = end_call.message

        # Not cancelled by an interruption: the bot's own goodbye can trigger
        # one, and the call must still end.
        @tool_options(cancel_on_interruption=False)
        async def end_call_handler(params: FunctionCallParams):
            await params.result_callback(
                {"ended": True}, properties=FunctionCallResultProperties(run_llm=False)
            )
            if message:
                await params.llm.push_frame(TTSSpeakFrame(message))
            # Downstream, after the goodbye, so it is spoken before the call ends.
            await params.llm.push_frame(EndWorkerFrame())

        description = (
            "End the call when the conversation is over."
            if message
            else "End the call when the conversation is over. Say goodbye first."
        )
        schema = FunctionSchema(
            name="end_call",
            description=description,
            properties={},
            required=[],
            handler=end_call_handler,
        )
        # The frontend ends the call, even with a backend that holds the other tools.
        add_tools_to_context(agent._context, [schema])
        agent._record_default("end call", "end_call tool", "given")


class AgentsResponder(Responder):
    """Bridged agents answer, each with its own LLM and TTS.

    A bus bridge takes the place of the LLM and TTS. Every active agent
    receives the conversation, and whatever an active agent says reaches the
    user. ``start_with`` is activated when the client connects and takes the
    first turn.
    """

    def __init__(self, agents: list[LLMWorker], start_with: str | None):
        """Initialize the responder.

        Args:
            agents: Bridged ``LLMWorker`` s that answer the user.
            start_with: The agent activated when the client connects. The
                first of ``agents`` when None.

        Raises:
            ValueError: If an agent isn't bridged, or ``start_with`` isn't one
                of them.
        """
        for agent in agents:
            if not agent.bridged:
                raise ValueError(
                    f"Agent '{agent.name}' isn't bridged; create it with bridged=() so it "
                    "receives the conversation."
                )
        names = [agent.name for agent in agents]
        self._start_with = start_with or names[0]
        if self._start_with not in names:
            raise ValueError(f"start_with '{self._start_with}' isn't one of the agents: {names}.")
        self._agents = list(agents)
        self._start_agent_ready = asyncio.Event()

    @property
    def agents(self) -> list[LLMWorker]:
        """The agents that answer the user."""
        return list(self._agents)

    @property
    def start_with(self) -> str:
        """The agent activated when the client connects."""
        return self._start_with

    def validate(self, agent: "VoiceAgent"):
        """Reject what runs in each agent instead: an LLM, TTS, tools, voicemail, end_call."""
        services = agent._services
        if services.llm is not None or services.tts is not None:
            raise ValueError(
                "Each agent has its own LLM and TTS; with agents, give services.stt only."
            )
        if agent._system_instruction:
            raise ValueError(
                "Each agent has its own system instruction; set it on the agents' LLMs."
            )
        if agent._initial_tools:
            raise ValueError("Each agent has its own tools; give them to the agents.")
        if agent._features.phone.voicemail:
            raise ValueError(
                "Voicemail detection gates the TTS, which runs in each agent; it isn't "
                "available with agents."
            )
        if agent._features.end_call:
            raise ValueError("Each agent has its own tools; give the agents an end-call tool.")

    def resolve_defaults(
        self,
        agent: "VoiceAgent",
        user_params: LLMUserAggregatorParams,
        worker_kwargs: dict[str, Any],
    ):
        """Install the turn-completion extension on every agent's LLM, with filtering on."""
        # The filter configures the LLM with a settings frame at start, which
        # only reaches the agents active then; an agent activated later would
        # answer without the markers the filter needs.
        strategies = user_params.user_turn_strategies
        if not isinstance(strategies, FilterIncompleteUserTurnStrategies):
            return
        for child in self._agents:
            if not child.llm.get_extension(LLMTurnCompletionLLMExtension):
                child.llm.add_extension(LLMTurnCompletionLLMExtension(strategies.config))
        names = ", ".join(child.name for child in self._agents)
        agent._record_default("turn completion", f"on {names}", "filtering incomplete turns")

    def attach(self, agent: "VoiceAgent"):
        """Watch for ``start_with`` being ready, and report each agent's activation."""
        agent.add_event_handler("on_worker_ready", self._on_worker_ready)
        for child in self._agents:
            child.add_event_handler("on_activated", self._make_on_activated(agent, child.name))

    def llm_services(self) -> list[LLMService]:
        """Each agent's LLM."""
        return [child.llm for child in self._agents if isinstance(child.llm, LLMService)]

    def stages(self) -> list[FrameProcessor]:
        """A bus bridge, in place of the LLM and TTS."""
        return [BusBridgeProcessor()]

    async def start_first_turn(self, agent: "VoiceAgent"):
        """Activate ``start_with`` once it's ready, and have it take the first turn."""
        await self._start_agent_ready.wait()
        first_turn = agent._first_turn
        messages = None
        if first_turn and first_turn.type == "llm":
            instruction = first_turn.instruction or "Start the conversation."
            messages = [{"role": "developer", "content": instruction}]
        await agent.activate_worker(
            self._start_with, args=LLMWorkerActivationArgs(messages=messages)
        )
        if first_turn and first_turn.type == "greeting":
            # Through the bridge to the agent just activated, which speaks it.
            await agent.queue_frame(TTSSpeakFrame(first_turn.text or ""))

    async def _on_worker_ready(self, worker, data):
        if data.worker_name == self._start_with:
            self._start_agent_ready.set()

    @staticmethod
    def _make_on_activated(agent: "VoiceAgent", name: str):
        async def on_activated(worker, args):
            await agent._call_event_handler("on_agent_activated", name)

        return on_activated
