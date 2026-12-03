#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A pipeline worker that builds a voice pipeline and chooses its own defaults."""

import asyncio
import datetime
import os
import wave
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from loguru import logger

from pipecat.adapters.llm.schemas.direct_function import DirectFunction, tool_options
from pipecat.agents.config import CascadeServices, Features, FirstTurn, TranscriptMessage, Turns
from pipecat.agents.responders import (
    AgentsResponder,
    CascadeResponder,
    Responder,
    Tool,
    failover,
)
from pipecat.audio.filters.krisp_viva_availability import krisp_viva_filter_if_available
from pipecat.frames.frames import Frame, TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext, LLMContextMessage
from pipecat.processors.aggregators.llm_response_universal import (
    AssistantTurnStoppedMessage,
    LLMAssistantAggregator,
    LLMAssistantAggregatorParams,
    LLMContextAggregatorPair,
    LLMUserAggregator,
    LLMUserAggregatorParams,
    UserTurnStoppedMessage,
)
from pipecat.processors.audio.audio_buffer_processor import AudioBufferProcessor
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_transport import BaseTransport
from pipecat.turns.user_turn_strategies import (
    FilterIncompleteUserTurnStrategies,
    MergeMode,
    UserTurnStrategiesParams,
)
from pipecat.workers.base_worker import BaseWorker
from pipecat.workers.llm import LLMWorker


def _append_line(path: str, line: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a") as f:
        f.write(line)


def _write_wav(path: str, audio: bytes, sample_rate: int, num_channels: int):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with wave.open(path, "wb") as wf:
        wf.setsampwidth(2)
        wf.setnchannels(num_channels)
        wf.setframerate(sample_rate)
        wf.writeframes(audio)


@dataclass
class VoiceAgentDefault:
    """A choice a voice agent made for one feature, and why.

    Parameters:
        feature: What the choice is about, e.g. ``"noise suppression"``.
        choice: What the agent uses.
        reason: Why: given by the user, the agent's default, or a fallback.
    """

    feature: str
    choice: str
    reason: str


class VoiceAgent(PipelineWorker):
    """A voice agent: a pipeline worker that builds a voice bot from its services.

    The agent hears the user with an STT service, keeps the conversation, and
    decides when the user has finished a turn. What answers depends on what
    it's given:

    - ``services`` with an LLM and a TTS: the LLM answers and the TTS speaks::

        input → stt → user aggregator → llm → tts → output → assistant aggregator

    - ``services`` with the STT only, and ``agents``: bridged ``LLMWorker`` s,
      each with its own LLM and TTS, answer and hand the conversation between
      them::

        input → stt → user aggregator → bus bridge → output → assistant aggregator
                                            ⇅
                              active agents (llm → tts)

    The agent chooses good defaults for what it isn't given and logs each
    choice with its reason when it's created; anything given explicitly wins.
    It is configured through its sections (``services``, ``first_turn``,
    ``turns``, ``features``) and reports what happens through its events.

    The defaults:

    - Noise suppression: Krisp, when it's installed and has a model file,
      unless the transport already has an input filter.
    - VAD: a Silero VAD, unless ``turns.vad`` is given.
    - Turn detection: smart turn, with incomplete user turns filtered. An STT
      service with its own turn detection keeps it, with the filter added.
    - Wait reassurance: with background work (an asynchronous tool, an
      ``LLMWithBackend`` or other workers), the bot says something while it runs.
    - Processor unusable policy: ``ProcessorUnusablePolicy.END``, so a call
      ends instead of going silent when a service stops working.

    Event handlers available:

    - on_client_connected(agent, client): The client connected.
    - on_client_disconnected(agent, client): The client disconnected; the
      agent then ends.
    - on_user_turn_started(agent): The user started a turn.
    - on_user_turn_stopped(agent, message): The user finished a turn.
    - on_user_idle(agent): The user has been quiet for ``features.idle``.
    - on_bot_turn_started(agent): The bot started a reply.
    - on_bot_turn_stopped(agent, message): The bot finished or was interrupted.
    - on_function_calls_started(agent, function_calls): The LLM called tools.
    - on_transcript(agent, message): A line of the conversation, user or bot,
      as a :class:`TranscriptMessage`. With ``features.transcript``.
    - on_recording(agent, audio, sample_rate, num_channels): The call's audio.
      With ``features.recording``.
    - on_voicemail_detected(agent) / on_conversation_detected(agent): The
      voicemail check decided. With ``features.voicemail``.
    - on_agent_activated(agent, name): An agent took over. With ``agents``.

    Example::

        agent = VoiceAgent(
            transport=transport,
            services=CascadeServices(
                stt=DeepgramSTTService(...),
                llm=OpenAILLMService(...),
                tts=CartesiaTTSService(...),
            ),
            system_instruction="You are a helpful assistant.",
            first_turn=FirstTurn.llm("Greet the user and ask how you can help."),
            features=Features(transcript=Transcript(save_to="transcripts")),
        )

        @agent.tool
        async def get_weather(params: FunctionCallParams, location: str):
            # The function's docstring tells the LLM what it does and what
            # each argument is.
            await params.result_callback({"conditions": "sunny"})

        @agent.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(agent, message):
            ...
    """

    def __init__(
        self,
        *,
        transport: BaseTransport,
        services: CascadeServices,
        agents: list[LLMWorker] | None = None,
        start_with: str | None = None,
        system_instruction: str | None = None,
        messages: list[LLMContextMessage] | None = None,
        context: LLMContext | None = None,
        first_turn: FirstTurn | None = None,
        tools: list[Tool] | None = None,
        turns: Turns | None = None,
        features: Features | None = None,
        workers: list[BaseWorker] | None = None,
        user_params: LLMUserAggregatorParams | None = None,
        assistant_params: LLMAssistantAggregatorParams | None = None,
        **kwargs: Any,
    ):
        """Initialize the voice agent.

        Args:
            transport: The transport the user talks over.
            services: The services. A list gives ordered failover. With
                ``agents``, the STT only.
            agents: Bridged ``LLMWorker`` s that answer the user instead of an
                LLM and TTS, each with its own. They run alongside the agent.
            start_with: With ``agents``, the agent activated when the client
                connects. The first of ``agents`` when None.
            system_instruction: What the LLM is told about its job, added to
                each LLM's system instruction (after its own, if it has one).
            messages: The conversation so far, to start a new context with.
            context: A context to use as the conversation, e.g. one shared
                with other code. Give ``messages`` or ``context``, not both.
            first_turn: What happens when the client connects. When None, the
                user speaks first.
            tools: Functions the LLM can call. With an ``LLMWithBackend``, they
                go to the backend.
            turns: How the agent decides when the user starts and stops a
                turn. The defaults when None.
            features: Behaviors the agent adds to the conversation. The
                defaults when None.
            workers: Workers that run alongside the agent for the session,
                such as one its tools send jobs to. They're added as the
                agent's children when its pipeline starts, and end with it.
            user_params: Parameters for the user aggregator. ``turns`` and
                ``features`` take precedence over the same settings here.
            assistant_params: Parameters for the assistant aggregator.
            **kwargs: Additional arguments passed to ``PipelineWorker``.

        Raises:
            ValueError: If both ``messages`` and ``context`` are given, or an
                argument doesn't fit what answers the user.
        """
        if context is not None and messages is not None:
            raise ValueError("Give messages or context, not both.")
        self._transport = transport
        self._services = services
        self._system_instruction = system_instruction
        self._initial_tools = list(tools or [])
        self._context = context if context is not None else LLMContext(list(messages or []))
        self._first_turn = first_turn
        self._turns = turns or Turns()
        self._features = features or Features()
        self._user_params = user_params
        self._assistant_params = assistant_params
        self._defaults: list[VoiceAgentDefault] = []
        self._call = datetime.datetime.now().strftime("call_%Y%m%d_%H%M%S_%f")

        self._responder: Responder
        if agents is not None:
            if not agents:
                raise ValueError("agents needs at least one agent.")
            self._responder = AgentsResponder(agents, start_with)
        else:
            if start_with is not None:
                raise ValueError("start_with needs agents.")
            self._responder = CascadeResponder(services, system_instruction)
        self._workers = [*(workers or []), *(agents or [])]
        self._responder.validate(self)

        self._stt = failover(services.stt)
        self._recorder = (
            AudioBufferProcessor(auto_start_recording=True) if self._features.recording else None
        )

        self._resolve_noise_suppression()
        self._resolve_processor_unusable_policy(kwargs)
        self._resolve_aggregators(kwargs)
        for function in self._initial_tools:
            self.add_tool(function)

        super().__init__(self._build_pipeline(), **kwargs)

        for event in (
            "on_client_connected",
            "on_client_disconnected",
            "on_user_turn_started",
            "on_user_turn_stopped",
            "on_user_idle",
            "on_bot_turn_started",
            "on_bot_turn_stopped",
            "on_function_calls_started",
            "on_transcript",
            "on_recording",
            "on_voicemail_detected",
            "on_conversation_detected",
            "on_agent_activated",
        ):
            self._register_event_handler(event)

        self._responder.attach(self)
        self._forward_events()
        transport.add_event_handler("on_client_connected", self._on_client_connected)
        transport.add_event_handler("on_client_disconnected", self._on_client_disconnected)
        if self._workers:
            self.add_event_handler("on_pipeline_started", self._on_pipeline_started)

        self._log_defaults()

    @property
    def resolved_defaults(self) -> list[VoiceAgentDefault]:
        """Every choice the agent made, with its reason, in the order made."""
        return list(self._defaults)

    def add_tool(self, function: Tool):
        """Give the LLM a function to call.

        Add tools before the agent runs. With an ``LLMWithBackend``, the tool
        goes to the backend. An asynchronous tool (``cancel_on_interruption=False``)
        on the agent's LLM brings a wait reassurance.

        Args:
            function: A direct function documented with a Google-style
                docstring, or a ``FunctionSchema`` with a handler.

        Raises:
            ValueError: With ``agents``, which have their own tools; if the
                backend runs elsewhere; or if the LLM isn't one the agent can
                give tools to.
        """
        self._responder.add_tool(self, function)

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

    def _build_pipeline(self) -> Pipeline:
        user_aggregator = self._aggregators.user()
        assistant_aggregator = self._aggregators.assistant()
        return Pipeline(
            [
                self._transport.input(),
                self._stt,
                *self._responder.after_stt(),
                user_aggregator,
                *self._responder.stages(),
                self._transport.output(),
                *([self._recorder] if self._recorder else []),
                assistant_aggregator,
            ]
        )

    def _record_default(self, feature: str, choice: str, reason: str):
        self._defaults.append(VoiceAgentDefault(feature=feature, choice=choice, reason=reason))

    def _resolve_noise_suppression(self):
        transport_input = self._transport.input()
        if not isinstance(transport_input, BaseInputTransport):
            self._record_default("noise suppression", "none", "the transport input takes no filter")
            return

        noise_suppression = self._features.noise_suppression
        if noise_suppression is False:
            transport_input.audio_in_filter = None
            self._record_default("noise suppression", "none", "turned off")
        elif noise_suppression is not True:
            transport_input.audio_in_filter = noise_suppression
            self._record_default("noise suppression", type(noise_suppression).__name__, "given")
        elif transport_input.audio_in_filter:
            choice = type(transport_input.audio_in_filter).__name__
            self._record_default("noise suppression", choice, "from the transport params")
        elif krisp := krisp_viva_filter_if_available():
            transport_input.audio_in_filter = krisp
            self._record_default("noise suppression", "Krisp", "default, and available")
        else:
            self._record_default(
                "noise suppression", "none", "Krisp isn't installed or has no model file"
            )

    def _resolve_processor_unusable_policy(self, worker_kwargs: dict[str, Any]):
        if "processor_unusable_policy" in worker_kwargs:
            policy = worker_kwargs["processor_unusable_policy"]
            self._record_default("processor unusable policy", policy.name, "given")
        else:
            worker_kwargs["processor_unusable_policy"] = ProcessorUnusablePolicy.END
            self._record_default(
                "processor unusable policy", "END", "default: end the call, not go silent"
            )

    def _resolve_aggregators(self, worker_kwargs: dict[str, Any]):
        user_params = replace(self._user_params) if self._user_params else LLMUserAggregatorParams()
        self._resolve_vad(user_params)
        self._resolve_turn_strategies(user_params)
        if self._turns.mute:
            user_params.user_mute_strategies = list(self._turns.mute)
        if self._features.idle:
            user_params.user_idle_timeout = self._features.idle.after_secs
            self._record_default("idle", f"after {self._features.idle.after_secs}s", "given")
        if self._features.recording:
            self._record_default("recording", "on", "given")
        if self._features.transcript:
            self._record_default("transcript", "on", "given")
        self._responder.resolve_defaults(self, user_params, worker_kwargs)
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

    def _forward_events(self):
        """Fire the agent's events from the parts that report them."""
        user: LLMUserAggregator = self._aggregators.user()
        assistant: LLMAssistantAggregator = self._aggregators.assistant()

        @user.event_handler("on_user_turn_started")
        async def on_user_turn_started(aggregator, strategy):
            await self._call_event_handler("on_user_turn_started")

        @user.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(aggregator, strategy, message: UserTurnStoppedMessage):
            await self._call_event_handler("on_user_turn_stopped", message)
            if message.content:
                await self._add_transcript_line(
                    TranscriptMessage("user", message.content, message.timestamp)
                )

        @user.event_handler("on_user_turn_idle")
        async def on_user_turn_idle(aggregator):
            await self._call_event_handler("on_user_idle")
            if self._features.idle:
                await aggregator.push_frame(TTSSpeakFrame(self._features.idle.message))

        @assistant.event_handler("on_assistant_turn_started")
        async def on_assistant_turn_started(aggregator):
            await self._call_event_handler("on_bot_turn_started")

        @assistant.event_handler("on_assistant_turn_stopped")
        async def on_assistant_turn_stopped(aggregator, message: AssistantTurnStoppedMessage):
            await self._call_event_handler("on_bot_turn_stopped", message)
            if message.content:
                await self._add_transcript_line(
                    TranscriptMessage(
                        "assistant", message.content, message.timestamp, message.interrupted
                    )
                )

        async def on_function_calls_started(service, function_calls):
            await self._call_event_handler("on_function_calls_started", function_calls)

        for llm in self._responder.llm_services():
            llm.add_event_handler("on_function_calls_started", on_function_calls_started)

        if self._recorder:

            @self._recorder.event_handler("on_audio_data")
            async def on_audio_data(buffer, audio: bytes, sample_rate: int, num_channels: int):
                await self._on_recording(audio, sample_rate, num_channels)

    async def _add_transcript_line(self, message: TranscriptMessage):
        transcript = self._features.transcript
        if not transcript:
            return
        await self._call_event_handler("on_transcript", message)
        if transcript.save_to:
            path = os.path.join(transcript.save_to, f"{self._call}.txt")
            line = f"{message.timestamp} {message.role}: {message.content}\n"
            await asyncio.to_thread(_append_line, path, line)

    async def _on_recording(self, audio: bytes, sample_rate: int, num_channels: int):
        recording = self._features.recording
        if not recording or not audio:
            return
        await self._call_event_handler("on_recording", audio, sample_rate, num_channels)
        if recording.save_to:
            path = os.path.join(recording.save_to, f"{self._call}.wav")
            await asyncio.to_thread(_write_wav, path, audio, sample_rate, num_channels)
            logger.info(f"{self}: recording saved to {path}")

    def _log_defaults(self):
        logger.info(f"{self}: defaults")
        for default in self._defaults:
            logger.info(f"{self}:   {default.feature}: {default.choice} ({default.reason})")

    async def _on_client_connected(self, transport: BaseTransport, client: Any):
        await self._call_event_handler("on_client_connected", client)
        if not self._responder.waits_for_person():
            await self._responder.start_first_turn(self)

    async def _on_client_disconnected(self, transport: BaseTransport, client: Any):
        await self._call_event_handler("on_client_disconnected", client)
        await self.cancel(reason="client disconnected")

    async def _on_pipeline_started(self, worker: PipelineWorker, frame: Frame):
        await self.add_workers(*self._workers)
