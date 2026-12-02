#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A voice agent that hears the user and lets other agents answer."""

import asyncio
from typing import Any

from pipecat.agents.base_cascade_voice_agent import BaseCascadeVoiceAgent
from pipecat.bus import BusBridgeProcessor
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregatorParams
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.registry.types import WorkerReadyData
from pipecat.transports.base_transport import BaseTransport
from pipecat.turns.user_stop.llm_turn_completion.llm_extension import (
    LLMTurnCompletionLLMExtension,
)
from pipecat.turns.user_turn_strategies import FilterIncompleteUserTurnStrategies
from pipecat.workers.base_worker import BaseWorker
from pipecat.workers.llm import LLMWorker, LLMWorkerActivationArgs


class CascadeMultiAgentVoiceAgent(BaseCascadeVoiceAgent):
    """A voice agent that hears the user with an STT service and lets other agents answer.

    The agents are bridged ``LLMWorker`` s, each with its own LLM and, to
    speak, its own TTS. A bus bridge takes the place of the LLM and TTS::

        transport.input() → stt → user aggregator → bus bridge → transport.output() → assistant aggregator
                                                        ⇅
                                          active agents (llm → tts)

    Every active agent receives the conversation, and whatever an active
    agent says reaches the user. The agents decide who is active with
    ``activate_worker``: to hand the conversation to each other, or for a
    router to pick a specialist. Only one agent should speak at a time, or
    their answers overlap; an agent that only listens, such as a note-taker,
    can be created with ``active=True``. ``start_with`` (the first agent, by
    default) is activated when the client connects, with the greeting as its
    first instruction.

    The agents share the agent's conversation. The defaults chosen here, on
    top of :class:`BaseCascadeVoiceAgent`'s:

    - With incomplete user turns filtered: the turn-completion extension on
      each agent's LLM, so an agent activated later marks its answers too.

    Example::

        agent = CascadeMultiAgentVoiceAgent(
            transport=transport,
            stt=DeepgramSTTService(...),
            agents=[greeter, support],
            greeting="Welcome the user and ask how you can help.",
        )
    """

    def __init__(
        self,
        *,
        transport: BaseTransport,
        stt: FrameProcessor,
        agents: list[LLMWorker],
        start_with: str | None = None,
        **kwargs: Any,
    ):
        """Initialize the multi-agent voice agent.

        Args:
            transport: The transport the user talks over.
            stt: The speech-to-text service, or any processor in its place.
            agents: Bridged ``LLMWorker`` s that answer the user, each with its
                own LLM and TTS. They run alongside the agent for the session.
            start_with: The name of the agent activated when the client
                connects. The first of ``agents`` when None.
            **kwargs: Additional arguments passed to
                :class:`BaseCascadeVoiceAgent`, such as ``greeting``,
                ``context``, ``workers``, ``profile`` and the slots, and on to
                ``PipelineWorker``.

        Raises:
            ValueError: If there are no agents, an agent isn't bridged,
                ``start_with`` isn't one of them, or ``filter_incomplete_turns``
                is combined with turn strategies.
        """
        if not agents:
            raise ValueError("CascadeMultiAgentVoiceAgent needs at least one agent.")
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

        workers = [*(kwargs.pop("workers", None) or []), *self._agents]
        super().__init__(transport=transport, stt=stt, workers=workers, **kwargs)
        self.add_event_handler("on_worker_ready", self._on_agent_ready)

    @property
    def agents(self) -> list[LLMWorker]:
        """The agents that answer the user."""
        return list(self._agents)

    @property
    def start_with(self) -> str:
        """The name of the agent activated when the client connects."""
        return self._start_with

    def build_pipeline(self) -> Pipeline:
        """Build ``input → stt → user aggregator → bus bridge → output → assistant aggregator``.

        The processors given for each slot go in their place.

        Returns:
            The agent's pipeline.
        """
        return Pipeline([*self._input_stages(), BusBridgeProcessor(), *self._output_stages()])

    async def on_client_connected(self, client: Any):
        """Called when the client connects: activates ``start_with`` once it's ready.

        The greeting, if there is one, is the agent's first instruction.

        Args:
            client: The transport's client.
        """
        await self._start_agent_ready.wait()
        messages = [{"role": "developer", "content": self._greeting}] if self._greeting else None
        await self.activate_worker(
            self._start_with, args=LLMWorkerActivationArgs(messages=messages)
        )

    def _resolve_answering_defaults(
        self, user_params: LLMUserAggregatorParams, worker_kwargs: dict[str, Any]
    ):
        # The filter configures the LLM with a settings frame at start, which
        # only reaches the agents active then; an agent activated later would
        # answer without the markers the filter needs.
        strategies = user_params.user_turn_strategies
        if not isinstance(strategies, FilterIncompleteUserTurnStrategies):
            return
        for agent in self._agents:
            if not agent.llm.get_extension(LLMTurnCompletionLLMExtension):
                agent.llm.add_extension(LLMTurnCompletionLLMExtension(strategies.config))
        names = ", ".join(agent.name for agent in self._agents)
        self._record_default("turn completion", f"on {names}", "filtering incomplete turns")

    async def _on_agent_ready(self, worker: BaseWorker, data: WorkerReadyData):
        if data.worker_name == self._start_with:
            self._start_agent_ready.set()
