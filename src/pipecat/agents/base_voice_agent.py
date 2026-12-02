#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The base of Pipecat's voice agents: a pipeline worker that chooses its own defaults."""

from abc import abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any

from loguru import logger

from pipecat.audio.filters.base_audio_filter import BaseAudioFilter
from pipecat.audio.filters.krisp_viva_availability import krisp_viva_filter_if_available
from pipecat.frames.frames import Frame, LLMRunFrame
from pipecat.pipeline.base_pipeline import BasePipeline
from pipecat.pipeline.worker import PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_transport import BaseTransport
from pipecat.utils.types import NOT_GIVEN, NotGiven
from pipecat.workers.base_worker import BaseWorker


class VoiceAgentProfile(Enum):
    """Which set of defaults a voice agent uses for what it isn't given.

    Parameters:
        RECOMMENDED: The defaults for the best conversation Pipecat can offer:
            Krisp noise reduction when it's available, filtering of incomplete
            user turns, and ending the call when a service stops working.
        MINIMAL: Only the defaults every Pipecat pipeline has: Silero VAD and
            smart turn detection.
    """

    RECOMMENDED = "recommended"
    MINIMAL = "minimal"


@dataclass
class VoiceAgentDefault:
    """A choice a voice agent made for one feature, and why.

    Parameters:
        feature: What the choice is about, e.g. ``"noise filter"``.
        choice: What the agent uses.
        reason: Why: given by the user, from the profile, or a fallback.
    """

    feature: str
    choice: str
    reason: str


class BaseVoiceAgent(PipelineWorker):
    """A pipeline worker that builds a voice pipeline and chooses its defaults.

    A voice agent is a :class:`~pipecat.pipeline.worker.PipelineWorker`, so it
    runs with :class:`~pipecat.workers.runner.WorkerRunner` like any other
    worker. A subclass builds the pipeline for its kind of model; this base
    chooses the defaults the kinds share, logs every choice with its reason
    when the agent is created, and ends the agent when the client disconnects.
    It can also greet the user on connect and run other workers alongside it,
    such as one its tools send jobs to.

    Anything given explicitly wins over the profile. Arguments a subclass
    doesn't take are passed on to ``PipelineWorker``. For more control,
    subclass the agent and override :meth:`build_pipeline`,
    :meth:`on_client_connected` or :meth:`on_client_disconnected`.

    The defaults chosen here:

    - Noise filter: Krisp, when it's installed and has a model file
      (``RECOMMENDED``), unless the transport already has an input filter.
    - Processor unusable policy: ``ProcessorUnusablePolicy.END``
      (``RECOMMENDED``), so a call ends instead of going silent when a
      service stops working.
    """

    def __init__(
        self,
        *,
        transport: BaseTransport,
        profile: VoiceAgentProfile = VoiceAgentProfile.RECOMMENDED,
        noise_filter: BaseAudioFilter | None | NotGiven = NOT_GIVEN,
        greeting: str | None = None,
        workers: list[BaseWorker] | None = None,
        **kwargs: Any,
    ):
        """Initialize the voice agent.

        Args:
            transport: The transport the user talks over.
            profile: Which defaults to use for what isn't given.
            noise_filter: The filter for the user's audio, or None for none.
                When not given, the transport's own input filter is kept, and
                without one the profile decides.
            greeting: An instruction for the LLM's first reply when the client
                connects, e.g. ``"Greet the user and ask how you can help."``.
                When None, the bot waits for the user to speak first.
            workers: Workers that run alongside the agent for the session,
                such as one its tools send jobs to. They're added as the
                agent's children when its pipeline starts, and end with it.
            **kwargs: Additional arguments passed to ``PipelineWorker``.
        """
        self._transport = transport
        self._profile = profile
        self._greeting = greeting
        self._workers = list(workers or [])
        self._defaults: list[VoiceAgentDefault] = []

        self._resolve_noise_filter(noise_filter)
        self._resolve_processor_unusable_policy(kwargs)
        self._resolve_defaults(kwargs)

        super().__init__(self.build_pipeline(), **kwargs)

        transport.add_event_handler("on_client_connected", self._handle_client_connected)
        transport.add_event_handler("on_client_disconnected", self._handle_client_disconnected)
        if self._workers:
            self.add_event_handler("on_pipeline_started", self._on_pipeline_started)

        self._log_defaults()

    @property
    def transport(self) -> BaseTransport:
        """The transport the user talks over."""
        return self._transport

    @property
    def profile(self) -> VoiceAgentProfile:
        """The profile the agent's defaults come from."""
        return self._profile

    @property
    @abstractmethod
    def context(self) -> LLMContext:
        """The conversation."""
        pass

    @property
    def workers(self) -> list[BaseWorker]:
        """The workers that run alongside the agent."""
        return list(self._workers)

    @property
    def resolved_defaults(self) -> list[VoiceAgentDefault]:
        """Every choice the agent made, with its reason, in the order made."""
        return list(self._defaults)

    @abstractmethod
    def build_pipeline(self) -> BasePipeline:
        """Build the agent's pipeline.

        Called once, from ``__init__``, after the defaults are resolved.
        Override it in a subclass to build a pipeline of a different shape
        from the agent's parts.

        Returns:
            The pipeline the worker runs.
        """
        pass

    async def on_client_connected(self, client: Any):
        """Called when the client connects: runs the greeting, if there is one.

        Override it in a subclass to start the conversation differently.

        Args:
            client: The transport's client.
        """
        if self._greeting:
            self.context.add_message({"role": "developer", "content": self._greeting})
            await self.queue_frame(LLMRunFrame())

    async def on_client_disconnected(self, client: Any):
        """Called when the client disconnects: cancels the agent.

        Override it in a subclass to end the session differently.

        Args:
            client: The transport's client.
        """
        await self.cancel(reason="client disconnected")

    @abstractmethod
    def _resolve_defaults(self, worker_kwargs: dict[str, Any]):
        """Choose the defaults of the agent's kind of model.

        Called before :meth:`build_pipeline`. May add arguments for
        ``PipelineWorker`` to ``worker_kwargs``, when the caller didn't pass them.

        Args:
            worker_kwargs: The arguments passed on to ``PipelineWorker``.
        """
        pass

    def _record_default(self, feature: str, choice: str, reason: str):
        self._defaults.append(VoiceAgentDefault(feature=feature, choice=choice, reason=reason))

    def _resolve_noise_filter(self, noise_filter: BaseAudioFilter | None | NotGiven):
        transport_input = self._transport.input()
        if not isinstance(transport_input, BaseInputTransport):
            self._record_default("noise filter", "none", "the transport input takes no filter")
            return

        if not isinstance(noise_filter, NotGiven):
            transport_input.audio_in_filter = noise_filter
            choice = type(noise_filter).__name__ if noise_filter else "none"
            self._record_default("noise filter", choice, "given")
        elif transport_input.audio_in_filter:
            choice = type(transport_input.audio_in_filter).__name__
            self._record_default("noise filter", choice, "from the transport params")
        elif self._profile is VoiceAgentProfile.RECOMMENDED:
            krisp = krisp_viva_filter_if_available()
            if krisp:
                transport_input.audio_in_filter = krisp
                self._record_default("noise filter", "Krisp", "recommended, and available")
            else:
                self._record_default(
                    "noise filter", "none", "Krisp isn't installed or has no model file"
                )
        else:
            self._record_default("noise filter", "none", "minimal profile")

    def _resolve_processor_unusable_policy(self, worker_kwargs: dict[str, Any]):
        if "processor_unusable_policy" in worker_kwargs:
            policy = worker_kwargs["processor_unusable_policy"]
            self._record_default("processor unusable policy", policy.name, "given")
        elif self._profile is VoiceAgentProfile.RECOMMENDED:
            worker_kwargs["processor_unusable_policy"] = ProcessorUnusablePolicy.END
            self._record_default(
                "processor unusable policy", "END", "recommended: end the call, not go silent"
            )

    def _log_defaults(self):
        logger.info(f"{self}: {self._profile.value} profile")
        for default in self._defaults:
            logger.info(f"{self}:   {default.feature}: {default.choice} ({default.reason})")

    async def _handle_client_connected(self, transport: BaseTransport, client: Any):
        await self.on_client_connected(client)

    async def _handle_client_disconnected(self, transport: BaseTransport, client: Any):
        await self.on_client_disconnected(client)

    async def _on_pipeline_started(self, worker: PipelineWorker, frame: Frame):
        await self.add_workers(*self._workers)
