#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Inworld Realtime LLM service implementation with WebSocket support.

Based on Inworld's Realtime API documentation:
https://docs.inworld.ai/api-reference/realtimeAPI/realtime/realtime-websocket
"""

import base64
import json
import time
import urllib.parse
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from dataclasses import fields as dataclass_fields
from typing import Any, Literal, Self, cast

from loguru import logger
from typing_extensions import override
from websockets.asyncio.client import connect as websocket_connect

from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.adapters.llm.services.inworld_realtime_adapter import InworldRealtimeLLMAdapter
from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    Frame,
    FunctionCallCancelFrame,
    FunctionCallResultFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMContextRealtimeMessageWrittenFrame,
    LLMContextRealtimePreSeedFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
    LLMMessagesTransformFrame,
    LLMMessagesUpdateFrame,
    LLMServiceMetadataFrame,
    LLMSetToolsFrame,
    LLMTextFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    TextType,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import LLMTokenUsage
from pipecat.processors.aggregators import async_tool_messages
from pipecat.processors.aggregators.llm_context import (
    LLMContext,
    LLMContextMessage,
    LLMSpecificMessage,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.llm_service import FunctionCallFromLLM, LLMService, LLMWithBackendRole
from pipecat.services.realtime_context_sync import RealtimeContextSync
from pipecat.services.settings import LLMSettings
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.tracing.service_decorators import traced_realtime_llm
from pipecat.utils.types import NOT_GIVEN, NotGiven, assert_given, is_given

from . import events


@dataclass
class CurrentAudioResponse:
    """Tracks the current audio response from the assistant.

    Parameters:
        item_id: Unique identifier for the audio response item.
        content_index: Index of the audio content within the item.
        start_time_ms: Timestamp when the audio response started in milliseconds.
        total_size: Total size of audio data received in bytes. Defaults to 0.
    """

    item_id: str
    content_index: int
    start_time_ms: int
    total_size: int = 0


@dataclass
class InworldRealtimeLLMSettings(LLMSettings):
    """Settings for InworldRealtimeLLMService.

    Parameters:
        session_properties: Inworld Realtime session properties (audio config,
            tools, etc.).  ``model`` and ``instructions`` are synced
            bidirectionally with the top-level ``model`` and
            ``system_instruction`` fields.
    """

    session_properties: events.SessionProperties | NotGiven = field(
        default_factory=lambda: NOT_GIVEN
    )

    # -- Bidirectional sync helpers ------------------------------------------

    @staticmethod
    def _sync_top_level_to_sp(settings: "InworldRealtimeLLMService.Settings"):
        """Push top-level ``model``/``system_instruction``/``temperature`` into SP."""
        if not is_given(settings.session_properties):
            return
        sp = settings.session_properties
        if is_given(settings.model) and settings.model is not None:
            sp.model = settings.model
        if is_given(settings.system_instruction):
            sp.instructions = settings.system_instruction
        if is_given(settings.temperature) and settings.temperature is not None:
            sp.temperature = settings.temperature

    # -- apply_update override -----------------------------------------------

    def apply_update(self, delta: Self) -> dict[str, Any]:
        """Merge a delta, keeping ``model``/``system_instruction`` in sync with SP.

        When the delta contains ``session_properties``, it **replaces** the
        stored SP wholesale (matching legacy behaviour).  Top-level field
        values always take precedence over conflicting SP values.
        """
        changed = super().apply_update(delta)

        if "session_properties" in changed and is_given(self.session_properties):
            sp = self.session_properties
            if "model" not in changed and sp.model is not None:
                old_model = self.model
                self.model = sp.model
                if old_model != self.model:
                    changed["model"] = old_model
            if "system_instruction" not in changed and sp.instructions is not None:
                old_si = self.system_instruction
                self.system_instruction = sp.instructions
                if old_si != self.system_instruction:
                    changed["system_instruction"] = old_si

        self._sync_top_level_to_sp(self)

        return changed

    # -- from_mapping override -----------------------------------------------

    @classmethod
    def from_mapping(
        cls: type["InworldRealtimeLLMService.Settings"], settings: Mapping[str, Any]
    ) -> "InworldRealtimeLLMService.Settings":
        """Build a delta from a plain dict, routing SP keys into ``session_properties``.

        Keys that correspond to ``SessionProperties`` fields are collected into
        a nested ``session_properties`` value.  ``model`` is always routed to
        the top-level field.  Unknown keys go to ``extra``.
        """
        own_field_names = {f.name for f in dataclass_fields(cls)} - {"extra"}

        top: dict[str, Any] = {}
        sp_dict: dict[str, Any] = {}
        extra: dict[str, Any] = {}

        sp_keys = set(events.SessionProperties.model_fields.keys()) - {"model"}

        for key, value in settings.items():
            canonical = cls._aliases.get(key, key)
            if canonical in own_field_names:
                top[canonical] = value
            elif canonical in sp_keys:
                sp_dict[canonical] = value
            else:
                extra[key] = value

        if sp_dict:
            top["session_properties"] = events.SessionProperties(**sp_dict)

        instance = cls(**top)
        instance.extra = extra
        return instance


# Error codes that are non-fatal and should not exit the receive loop.
_NON_FATAL_ERROR_CODES = {
    "response_cancel_not_active",
    "conversation_already_has_active_response",
}

# The API refused one change to the conversation because it names an item the
# conversation doesn't hold. The session carries on.
_REFUSED_CONVERSATION_CHANGE_ERROR_CODES = {"item_not_found"}


@traced_realtime_llm
class InworldRealtimeLLMService(LLMService[InworldRealtimeLLMAdapter]):
    """Inworld Realtime LLM service for real-time audio and text communication.

    Implements the Inworld Realtime API with WebSocket communication for
    low-latency bidirectional audio and text interactions. The API operates
    as a cascade STT/LLM/TTS pipeline under the hood, with built-in semantic
    voice activity detection (VAD) for turn management.

    Supports function calling, conversation management, and real-time
    transcription.

    Proposes turn boundaries from Inworld's server-side VAD events, which the
    recommended external user turn strategies resolve into
    ``UserStartedSpeakingFrame`` / ``UserStoppedSpeakingFrame``.
    ``LLMContextAggregatorPair`` auto-detects
    this realtime service and decouples context writes from those frames. If
    you wire local VAD (``LLMUserAggregatorParams.vad_analyzer``) on top of
    this service, disable Inworld's server-side turn detection first via
    ``turn_detection=None`` (manual mode); otherwise both sources
    broadcast duplicate user-turn frames. See
    ``examples/realtime/realtime-inworld-locally-driven-turns.py``.

    Context edits: the model answers from the provider's own conversation, so
    this service applies an ``LLMMessagesAppendFrame``, an
    ``LLMMessagesUpdateFrame`` or an ``LLMMessagesTransformFrame`` there as
    well as to the ``LLMContext``.
    ``docs/architecture/realtime-context-edits/README.md`` has the details for
    every realtime service.

    Example::

        llm = InworldRealtimeLLMService(
            api_key=os.getenv("INWORLD_API_KEY"),
            llm_model="openai/gpt-4.1-mini",
            voice="Sarah",
            tts_model="inworld-tts-2",
        )

    For full control over session properties (note: ``session_properties``
    **replaces** all defaults, so provide a complete config)::

        from pipecat.services.inworld.realtime.events import *

        llm = InworldRealtimeLLMService(
            api_key=os.getenv("INWORLD_API_KEY"),
            settings=InworldRealtimeLLMService.Settings(
                session_properties=SessionProperties(
                    model="openai/gpt-4.1-mini",
                    temperature=0.7,
                    audio=AudioConfiguration(
                        input=AudioInput(
                            format=PCMAudioFormat(rate=24000),
                            turn_detection=TurnDetection(
                                type="semantic_vad",
                                eagerness="low",
                            ),
                        ),
                        output=AudioOutput(
                            format=PCMAudioFormat(rate=24000),
                            voice="Sarah",
                            model="inworld-tts-2",
                        ),
                    ),
                ),
            ),
        )
    """

    Settings = InworldRealtimeLLMSettings
    _settings: Settings

    adapter_class = InworldRealtimeLLMAdapter

    # Target ~60ms audio chunks when sending to Inworld (16-bit mono).
    _AUDIO_CHUNK_TARGET_MS = 60

    def __init__(
        self,
        *,
        api_key: str,
        llm_model: str | None = None,
        voice: str | None = None,
        tts_model: str | None = None,
        stt_model: str | None = None,
        base_url: str = "wss://api.inworld.ai/api/v1/realtime/session",
        auth_type: Literal["basic", "bearer"] = "basic",
        settings: Settings | None = None,
        start_audio_paused: bool = False,
        **kwargs,
    ):
        """Initialize the Inworld Realtime LLM service.

        Args:
            api_key: Inworld API key for authentication.
            llm_model: LLM model to use (e.g. "openai/gpt-4.1-mini").
                Shorthand for ``session_properties.model``.
            voice: Voice ID for TTS output (e.g. "Sarah", "Clive").
                Shorthand for ``session_properties.audio.output.voice``.
            tts_model: TTS model to use (e.g. "inworld-tts-2").
                Shorthand for ``session_properties.audio.output.model``.
            stt_model: STT model for input transcription
                (e.g. "inworld/inworld-stt-1"). Defaults to ``"inworld/inworld-stt-1"``;
                pass ``stt_model=`` to override. Shorthand for
                ``session_properties.audio.input.transcription.model``.
            base_url: WebSocket base URL for the realtime API.
            auth_type: Authentication type. ``"basic"`` for server-side API key
                auth, ``"bearer"`` for client-side JWT auth.
            settings: Full settings for fine-grained control. When
                ``session_properties`` is provided in settings, it **replaces**
                all defaults wholesale — provide a complete ``SessionProperties``
                in that case.
            start_audio_paused: Whether to start with audio input paused.
            **kwargs: Additional arguments passed to parent LLMService.
        """
        default_model = llm_model or "openai/gpt-4.1-mini"
        default_voice = voice or "Clive"
        default_tts_model = tts_model or "inworld-tts-2"
        default_stt_model = stt_model or "inworld/inworld-stt-1"

        default_settings = self.Settings(
            model=default_model,
            system_instruction=None,
            temperature=None,
            max_tokens=None,
            top_p=None,
            top_k=None,
            frequency_penalty=None,
            presence_penalty=None,
            seed=None,
            filter_incomplete_user_turns=False,
            user_turn_completion_config=None,
            session_properties=events.SessionProperties(
                model=default_model,
                output_modalities=["audio", "text"],
                audio=events.AudioConfiguration(
                    input=events.AudioInput(
                        format=events.PCMAudioFormat(rate=24000),
                        transcription=events.InputTranscription(model=default_stt_model),
                        turn_detection=events.TurnDetection(
                            type="semantic_vad",
                            eagerness="low",
                            create_response=True,
                            interrupt_response=True,
                        ),
                    ),
                    output=events.AudioOutput(
                        format=events.PCMAudioFormat(rate=24000),
                        model=default_tts_model,
                        voice=default_voice,
                    ),
                ),
            ),
        )

        self.Settings._sync_top_level_to_sp(default_settings)

        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            base_url=base_url,
            settings=default_settings,
            **kwargs,
        )

        self.api_key = api_key
        self.base_url = base_url
        self._auth_type = auth_type

        self._audio_input_paused = start_audio_paused
        self._audio_buffer = b""
        self._audio_send_logged = False
        self._interim_transcription_text = ""
        self._websocket = None
        self._receive_task = None

        self._llm_needs_conversation_setup = True

        self._disconnecting = False
        self._api_session_ready = False
        self._run_llm_when_api_session_ready = False

        self._current_assistant_response = None
        self._current_audio_response = None

        self._messages_added_manually = {}
        self._pending_function_calls = {}
        self._async_tool_warning_logged: bool = False
        # Calls the API is waiting on, by call_id: only these can be answered
        # with a function_call_output. Cleared on disconnect, since a reconnect
        # replays the conversation as text and the API no longer knows the ids.
        self._open_function_calls: set[str] = set()
        # A response was asked for while one was already running, and is owed
        # once that one is done.
        self._response_create_owed = False
        self._response_active = False
        # Keeps the API's conversation in sync with appended messages, function
        # call results, updates and transforms as their frames pass, and says
        # when the assistant aggregator wants a response. It asks this service
        # to act through the `_on_context_sync_*` handlers.
        self._context_sync = RealtimeContextSync(service_name=self.name)
        self._context_sync.add_event_handler("on_seed_session", self._on_context_sync_seed_session)
        self._context_sync.add_event_handler(
            "on_append_messages", self._on_context_sync_append_messages
        )
        self._context_sync.add_event_handler(
            "on_send_function_call_result", self._on_context_sync_send_function_call_result
        )
        self._context_sync.add_event_handler(
            "on_settle_function_call", self._on_context_sync_settle_function_call
        )
        self._context_sync.add_event_handler(
            "on_request_response", self._on_context_sync_request_response
        )
        self._context_sync.add_event_handler(
            "on_delete_provider_item", self._on_context_sync_delete_provider_item
        )
        self._context_sync.add_event_handler(
            "on_insert_message", self._on_context_sync_insert_message
        )

        self._register_event_handler("on_conversation_item_created")
        self._register_event_handler("on_conversation_item_updated")

    def can_generate_metrics(self) -> bool:
        """Check if the service can generate usage metrics."""
        return True

    @property
    def _conversation_is_set_up(self) -> bool:
        """Whether the API holds the session's conversation, so it can take changes to it."""
        return self._api_session_ready and not self._llm_needs_conversation_setup

    @property
    def _context(self) -> LLMContext | None:
        """The ``LLMContext`` the pipeline records the conversation in.

        Known once the first context frame arrives. To read the conversation,
        use the context sync's ``current_context``.
        """
        return self._context_sync.recorded_context

    def set_audio_input_paused(self, paused: bool):
        """Set whether audio input is paused.

        Args:
            paused: True to pause audio input, False to resume.
        """
        self._audio_input_paused = paused

    def _get_configured_sample_rate(self, direction: str) -> int | None:
        """Get manually configured sample rate for input or output.

        Args:
            direction: Either "input" or "output".

        Returns:
            Configured sample rate or None if not manually configured.
            For PCMU/PCMA formats, returns 8000 Hz (G.711 standard).
        """
        session_properties = assert_given(self._settings.session_properties)
        if not session_properties.audio:
            return None

        audio_config = (
            session_properties.audio.input
            if direction == "input"
            else session_properties.audio.output
        )

        if audio_config and audio_config.format:
            # PCM format has configurable rate
            if isinstance(audio_config.format, events.PCMAudioFormat):
                return audio_config.format.rate
            # PCMU/PCMA formats are fixed at 8000 Hz (G.711 standard)
            elif audio_config.format.type in ("audio/pcmu", "audio/pcma"):
                return 8000

        return None

    def _get_output_sample_rate(self) -> int:
        """Get the output sample rate.

        Returns:
            Output sample rate in Hz, defaulting to 24000.
        """
        rate = self._get_configured_sample_rate("output")
        if rate is not None:
            return rate
        return getattr(self, "_output_sample_rate", 24000)

    def _is_manual_turn_detection(self) -> bool:
        """Whether server-side turn detection is disabled (manual mode)."""
        session_properties = assert_given(self._settings.session_properties)
        return bool(
            session_properties.audio
            and session_properties.audio.input
            and session_properties.audio.input.turn_detection is None
        )

    def llm_with_backend_role_objection(self, role: LLMWithBackendRole) -> str | None:
        """Decline the frontend role: the model calls a tool again when told a result beside it."""
        if role == "frontend":
            return (
                "InworldRealtimeLLMService cannot be an LLMWithBackend frontend: given a "
                "message beside an open tool call, its model calls the tool again instead of "
                "taking the message in"
            )
        return None

    @property
    def accepts_intermediate_function_call_results(self) -> bool:
        """Intermediate results don't reach the model here.

        The API takes one output per function call, and the model behind it
        does not act on a result put in beside the call: given one it calls the
        tool again rather than telling the user about it. This is the same
        model that makes ``cancel_on_interruption=False`` unreliable here.
        """
        return False

    def service_metadata_frame(self) -> LLMServiceMetadataFrame:
        """Realtime service; recommends external turn strategies when server-side VAD is active."""
        # In manual mode the server doesn't emit VAD events, so there are no turn frames.
        emits_turn_frames = not self._is_manual_turn_detection()
        self._warn_if_realtime_service_emits_no_turn_frames(emits_turn_frames)
        return LLMServiceMetadataFrame(
            service_name=self.name,
            is_realtime_service=True,
            user_turn_strategies=ExternalUserTurnStrategies() if emits_turn_frames else None,
        )

    async def _handle_interruption(self):
        """Handle user interruption of assistant speech.

        Server-side VAD handles response cancellation and buffer cleanup
        automatically; in manual mode the client must send the cancel
        and clear events explicitly.
        """
        if self._is_manual_turn_detection():
            await self.send_client_event(events.InputAudioBufferClearEvent())
            await self.send_client_event(events.ResponseCancelEvent())
        await self._truncate_current_audio_response()
        await self.stop_all_metrics()
        # Whatever the interrupted response was going to say is moot, and so is
        # a response owed behind it: the user's turn makes one of its own.
        self._response_create_owed = False

        if self._current_assistant_response:
            await self.push_frame(LLMFullResponseEndFrame())
            await self.push_frame(TTSStoppedFrame())

    async def _handle_user_started_speaking(self, frame):
        """Handle user started speaking event."""
        pass

    async def _handle_user_stopped_speaking(self, frame):
        """Handle user stopped speaking event.

        Server-side VAD handles commit and response creation
        automatically; in manual mode the client must send them
        explicitly. Metrics are started in _handle_evt_speech_stopped
        in the server-VAD path.
        """
        if self._is_manual_turn_detection():
            await self.start_ttfb_metrics()
            await self.start_processing_metrics()
            await self.send_client_event(events.InputAudioBufferCommitEvent())
            await self.send_client_event(events.ResponseCreateEvent())

    async def _handle_bot_stopped_speaking(self):
        """Handle bot stopped speaking event."""
        self._current_audio_response = None

    async def _truncate_current_audio_response(self):
        """Truncates the current audio response (best-effort cleanup)."""
        self._current_audio_response = None

    #
    # Standard AIService frame handling
    #

    def _ensure_audio_config(self, input_sample_rate: int, output_sample_rate: int):
        """Ensure session_properties.audio has input and output configs.

        Preserves Inworld-specific fields (turn_detection, voice, model) and
        syncs the PCM format sample rates with the transport's actual rates so
        Inworld knows the correct input/output sample rates. The G.711 formats
        are fixed at 8000 Hz and carry no rate to sync.

        Args:
            input_sample_rate: Sample rate for audio input (Hz).
            output_sample_rate: Sample rate for audio output (Hz).
        """
        self._input_sample_rate = input_sample_rate
        self._output_sample_rate = output_sample_rate
        props = assert_given(self._settings.session_properties)
        if not props.audio:
            props.audio = events.AudioConfiguration()
        if not props.audio.input:
            props.audio.input = events.AudioInput()
        if not props.audio.output:
            props.audio.output = events.AudioOutput()
        if not props.audio.input.format:
            props.audio.input.format = events.PCMAudioFormat()
        if not props.audio.output.format:
            props.audio.output.format = events.PCMAudioFormat()
        if isinstance(props.audio.input.format, events.PCMAudioFormat):
            props.audio.input.format.rate = cast(events.SUPPORTED_SAMPLE_RATES, input_sample_rate)
        if isinstance(props.audio.output.format, events.PCMAudioFormat):
            props.audio.output.format.rate = cast(events.SUPPORTED_SAMPLE_RATES, output_sample_rate)

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the service and connect.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        self._ensure_audio_config(setup.audio_in_sample_rate, setup.audio_out_sample_rate)
        await self._connect()

    async def cleanup(self):
        """Release resources on teardown."""
        await super().cleanup()
        await self._disconnect()

    async def stop(self, frame: EndFrame):
        """Stop the service and close WebSocket connection."""
        await super().stop(frame)
        await self._disconnect()

    async def cancel(self, frame: CancelFrame):
        """Cancel the service and close WebSocket connection."""
        await super().cancel(frame)
        await self._disconnect()

    #
    # Frame processing
    #

    @override
    def _service_tools(self) -> "ToolsSchema | list[Any] | None":
        """Return the tools configured on ``session_properties``, if any."""
        return assert_given(self._settings.session_properties).tools

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process incoming frames from the pipeline."""
        await super().process_frame(frame, direction)

        if isinstance(frame, TranscriptionFrame):
            pass
        elif isinstance(frame, LLMContextFrame):
            await self._handle_context(frame.context, direction)
        elif isinstance(frame, LLMContextRealtimePreSeedFrame):
            self._context_sync.handle_pre_seed_context(frame)
        elif isinstance(frame, LLMMessagesAppendFrame):
            await self._handle_messages_append(frame)
        elif isinstance(frame, LLMMessagesUpdateFrame):
            await self._handle_messages_update(frame)
        elif isinstance(frame, LLMMessagesTransformFrame):
            await self._handle_messages_transform(frame)
        elif isinstance(frame, LLMContextRealtimeMessageWrittenFrame):
            self._context_sync.handle_message_written(frame)
        elif isinstance(frame, InputAudioRawFrame):
            if not self._audio_input_paused:
                await self._send_user_audio(frame)
        elif isinstance(frame, InterruptionFrame):
            await self._handle_interruption()
        elif isinstance(frame, UserStartedSpeakingFrame):
            await self._handle_user_started_speaking(frame)
        elif isinstance(frame, UserStoppedSpeakingFrame):
            await self._handle_user_stopped_speaking(frame)
        elif isinstance(frame, BotStoppedSpeakingFrame):
            await self._handle_bot_stopped_speaking()
        elif isinstance(frame, LLMSetToolsFrame):
            # Continuous session: no fresh context frame per turn, so sync the
            # registered tool handlers to the new tool set here (the base service
            # only does this on LLMContextFrame).
            self._sync_registered_tool_handlers(frame.tools)
            await self._send_session_update()

        await self.push_frame(frame, direction)

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        """Push a frame, delivering function call outcomes to the API on the way.

        Function call results and cancellations are broadcast by the base
        service; the downstream copy is observed here and sent to the API as it
        is produced, intermediate results included. The frames travel on to the
        assistant aggregator, which records them in the context and decides when
        inference should run.

        Args:
            frame: The frame to push.
            direction: The direction of frame pushing.
        """
        if direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, FunctionCallResultFrame):
                await self._handle_function_call_result(frame)
            elif isinstance(frame, FunctionCallCancelFrame):
                await self._handle_function_call_cancel(frame)
        await super().push_frame(frame, direction)

    async def _handle_function_call_result(self, frame: FunctionCallResultFrame):
        """Have the context sync send a function call's final result to the API.

        An intermediate result is dropped: the API takes one output per call,
        and the model doesn't act on a result put in beside the call (see
        :attr:`accepts_intermediate_function_call_results`).
        """
        is_final = frame.properties.is_final if frame.properties else True
        if not is_final:
            logger.warning(
                f"{self}: Inworld Realtime does not act on a tool's intermediate results; "
                f"dropping the one for {frame.function_name}"
            )
            return
        await self._context_sync.handle_function_call_result(frame)

    async def _on_context_sync_send_function_call_result(
        self, context_sync: RealtimeContextSync, frame: FunctionCallResultFrame
    ):
        """Send a function call's final result to the API, as the context sync asks.

        The result answers the call, unless a reconnect has left the API
        without the id to answer, in which case it goes in as a message.
        """
        result = (
            json.dumps(frame.result, ensure_ascii=False)
            if frame.result is not None
            else "COMPLETED"
        )
        if frame.tool_call_id in self._open_function_calls:
            await self._send_tool_result(frame.tool_call_id, result)
        else:
            message = async_tool_messages.build_final_result_message(frame.tool_call_id, result)
            item = self.get_llm_adapter().message_item(
                cast(str, message.get("content", "")), "user"
            )
            # The API will report the item back as added. Make sure we don't
            # treat that as the model starting a response.
            self._messages_added_manually[item.id] = True
            await self.send_client_event(events.ConversationItemCreateEvent(item=item))
            self._context_sync.record_function_call_provider_item(item.id, frame.tool_call_id)

    async def _handle_function_call_cancel(self, frame: FunctionCallCancelFrame):
        """Settle a cancelled call, so the API isn't left waiting on it."""
        if frame.tool_call_id not in self._open_function_calls:
            return
        await self._context_sync.handle_function_call_cancel(frame)

    async def _on_context_sync_settle_function_call(
        self, context_sync: RealtimeContextSync, tool_call_id: str, result: str | None
    ):
        """Settle a function call with a result, as the context sync asks."""
        await self._send_tool_result(tool_call_id, result)

    async def _handle_context(self, context: LLMContext, direction: FrameDirection):
        """Handle LLM context updates."""
        await self._warn_if_async_tools_unsupported(context)
        await self._context_sync.handle_context(context, direction)

    async def _on_context_sync_seed_session(self, context_sync: RealtimeContextSync):
        """Start the session from its first context, as the context sync asks."""
        # The response creates the conversation from the context on its way.
        await self._create_response()

    async def _on_context_sync_request_response(self, context_sync: RealtimeContextSync):
        """Create the response the context sync asks for."""
        await self._create_response()

    async def _handle_messages_append(self, frame: LLMMessagesAppendFrame):
        """Put appended messages into the conversation as items, for the model to take in.

        Whether the model answers them is the aggregator's call: an append
        that asks to run comes back to this service as the context frame the
        assistant aggregator pushes upstream, which creates the response (see
        :meth:`_handle_context`).

        The messages are taken from this frame, not read from the context.
        :class:`~pipecat.services.realtime_context_sync.RealtimeContextSync`
        explains why.
        """
        await self._context_sync.handle_messages_append(frame)

    async def _on_context_sync_append_messages(
        self,
        context_sync: RealtimeContextSync,
        messages: list[LLMContextMessage],
        run_llm: bool | None,
    ):
        """Put messages into the conversation as items, as the context sync asks.

        Before the session's conversation is set up, nothing is sent: the setup
        sends the context sync's current context, which holds the messages.
        """
        if not self._conversation_is_set_up:
            return
        for message in messages:
            await self._send_message(message)

    async def _handle_messages_update(self, frame: LLMMessagesUpdateFrame):
        """Have the context sync carry an update's changes to the API's conversation and the context."""
        await self._context_sync.handle_messages_update(frame)

    async def _handle_messages_transform(self, frame: LLMMessagesTransformFrame):
        """Have the context sync carry a transform's changes to the API's conversation and the context."""
        await self._context_sync.handle_messages_transform(frame)

    async def _on_context_sync_delete_provider_item(
        self, context_sync: RealtimeContextSync, item_id: str
    ):
        """Delete an item from the conversation, as the context sync asks."""
        await self.send_client_event(events.ConversationItemDeleteEvent(item_id=item_id))

    async def _on_context_sync_insert_message(
        self,
        context_sync: RealtimeContextSync,
        message: LLMContextMessage,
        previous_item_id: str | None,
    ):
        """Put a message into the conversation after an item, as the context sync asks."""
        # The API's name for the start of the conversation is "root".
        await self._send_message(message, previous_item_id=previous_item_id or "root")

    async def _send_message(
        self, message: LLMContextMessage, *, previous_item_id: str | None = None
    ):
        """Put a context message into the conversation as the items that carry it.

        The items go after the one named, each after the one before it, or at
        the end. The adapter decides the items: one for the message's text,
        one for each function call it makes, one for a function call's result.
        """
        for item in self.get_llm_adapter().to_conversation_items(message):
            await self._send_context_item(item, message, previous_item_id=previous_item_id)
            if previous_item_id is not None:
                previous_item_id = item.id

    async def _send_context_item(
        self,
        item: events.ConversationItem,
        message: LLMContextMessage,
        *,
        previous_item_id: str | None = None,
    ):
        """Put an item that carries a context message into the conversation.

        The item goes after the one named, or at the end. The context sync is
        told which message, or which function call, the item stands for.
        """
        # The API will report the item back as added. Make sure we don't
        # treat that as the model starting a response or calling a function.
        self._messages_added_manually[item.id] = True
        await self.send_client_event(
            events.ConversationItemCreateEvent(item=item, previous_item_id=previous_item_id)
        )
        if item.call_id:
            self._context_sync.record_function_call_provider_item(item.id, item.call_id)
        else:
            self._context_sync.record_provider_item(item.id, message)

    #
    # WebSocket communication
    #

    async def send_client_event(self, event: events.ClientEvent):
        """Send a client event to the Inworld Realtime API.

        Args:
            event: The client event to send.
        """
        message = event.model_dump(exclude_none=True, by_alias=True)
        if isinstance(event, events.SessionUpdateEvent):
            logger.debug(f"{self} sending session.update: {json.dumps(message)}")
        await self._ws_send(message)

    async def _connect(self):
        """Establish WebSocket connection to Inworld."""
        try:
            if self._websocket:
                return

            if self._auth_type == "bearer":
                auth_header = f"Bearer {self.api_key}"
            else:
                auth_header = f"Basic {self.api_key}"

            # Inworld requires key and protocol query parameters
            session_key = f"pipecat-realtime-{uuid.uuid4().hex}"
            params = urllib.parse.urlencode({"key": session_key, "protocol": "realtime"})
            separator = "&" if "?" in self.base_url else "?"
            uri = f"{self.base_url}{separator}{params}"

            self._websocket = await websocket_connect(
                uri=uri,
                additional_headers={
                    "Authorization": auth_header,
                },
            )
            self._receive_task = self.create_task(self._receive_task_handler())
        except Exception as e:
            await self.push_error(error_msg=f"Error connecting to Inworld: {e}", exception=e)
            self._websocket = None

    async def _disconnect(self):
        """Close WebSocket connection."""
        try:
            self._disconnecting = True
            self._api_session_ready = False
            await self.stop_all_metrics()

            if self._websocket:
                await self._websocket.close()
                self._websocket = None

            if self._receive_task:
                await self.cancel_task(self._receive_task, timeout=1.0)
                self._receive_task = None

            self._context_sync.session_ended()
            # A new session knows none of the old call ids, and no response is
            # running in it.
            self._open_function_calls = set()
            self._response_active = False
            self._response_create_owed = False
            self._async_tool_warning_logged = False
            self._audio_buffer = b""
            self._interim_transcription_text = ""
            self._disconnecting = False
        except Exception as e:
            await self.push_error(error_msg=f"Error disconnecting: {e}", exception=e)

    async def _ws_send(self, realtime_message):
        """Send a message over the WebSocket connection."""
        try:
            if not self._disconnecting and self._websocket:
                await self._websocket.send(json.dumps(realtime_message))
        except Exception as e:
            if self._disconnecting or not self._websocket:
                return
            await self.push_error(error_msg=f"Error sending client event: {e}", exception=e)

    async def _update_settings(self, delta):
        """Apply a settings delta, sending a session update when needed."""
        input_rate = self._get_configured_sample_rate("input")
        output_rate = self._get_configured_sample_rate("output")

        changed = await super()._update_settings(delta)

        if "session_properties" in changed and input_rate and output_rate:
            self._ensure_audio_config(input_rate, output_rate)

        handled = {"session_properties", "system_instruction", "model", "temperature"}
        if changed.keys() & handled:
            await self._send_session_update()
        self._warn_unhandled_updated_settings(changed.keys() - handled)
        return changed

    async def _send_session_update(self):
        """Update session settings on the server."""
        # Mutate a copy: the stored session_properties is read elsewhere (e.g.
        # _service_tools) and must stay intact.
        settings = assert_given(self._settings.session_properties).model_copy()
        adapter = self.get_llm_adapter()

        context = self._context_sync.current_context
        if context:
            llm_invocation_params = await adapter.get_llm_invocation_params(
                context,
                system_instruction=assert_given(self._settings.system_instruction),
                service_tools=settings.tools,
            )

            # The adapter resolves conflicts between init-provided and
            # context-provided system instructions (preferring init-provided).
            if llm_invocation_params["system_instruction"]:
                settings.instructions = llm_invocation_params["system_instruction"]

            # The adapter settles the tools too: the context's own when it has
            # any, else the init-provided ones; built-in tools ride along either way.
            settings.tools = cast(list[events.InworldTool], llm_invocation_params["tools"])
        else:
            # No context yet: the init-provided tools; built-in tools ride along.
            settings.tools = cast(
                list[events.InworldTool], adapter.from_standard_tools(settings.tools)
            )

        provider_data = dict(settings.provider_data or {})
        metadata = dict(provider_data.get("metadata") or {})
        metadata["sdk"] = "pipecat-realtime"
        provider_data["metadata"] = metadata
        provider_data["auto_tool_response"] = (
            False  # Set to false because Pipecat creates a tool response from client
        )
        settings.provider_data = provider_data

        await self.send_client_event(events.SessionUpdateEvent(session=settings))

    #
    # Inbound server event handling
    #

    async def _receive_task_handler(self):
        """Handle incoming WebSocket messages."""
        assert self._websocket is not None

        async for message in self._websocket:
            try:
                raw = json.loads(message)
                event_type = raw.get("type", "")
            except Exception:
                logger.warning(f"Failed to decode server message: {message[:200]}")
                continue

            try:
                evt = events.parse_server_event(message)
            except Exception as e:
                logger.warning(f"Failed to parse server event: {e}")
                continue

            # Unrecognized event type (e.g. newer realtime server events without a
            # model, like response.output_text.done). Benign — log quietly and skip.
            if evt is None:
                logger.debug(f"{self} ignoring unhandled server event: {event_type}")
                continue

            if evt.type == "ping":
                pass
            elif evt.type == "session.created":
                await self._handle_evt_session_created(evt)
            elif evt.type == "session.updated":
                await self._handle_evt_session_updated(evt)
            elif evt.type == "response.created":
                await self._handle_evt_response_created(evt)
            elif evt.type == "response.output_audio.delta":
                await self._handle_evt_audio_delta(evt)
            elif evt.type == "response.output_audio.done":
                await self._handle_evt_audio_done(evt)
            elif evt.type in ("response.content_part.added", "response.content_part.done"):
                pass
            elif evt.type == "response.output_item.added":
                await self._handle_evt_conversation_item_added(evt)
            elif evt.type == "response.output_item.done":
                pass
            elif evt.type == "conversation.item.added":
                await self._handle_evt_conversation_item_added(evt)
            elif evt.type == "conversation.item.input_audio_transcription.delta":
                await self._handle_evt_input_audio_transcription_delta(evt)
            elif evt.type == "conversation.item.input_audio_transcription.completed":
                await self._handle_evt_input_audio_transcription_completed(evt)
            elif evt.type == "response.done":
                await self._handle_evt_response_done(evt)
            elif evt.type == "input_audio_buffer.speech_started":
                await self._handle_evt_speech_started(evt)
            elif evt.type == "input_audio_buffer.speech_stopped":
                await self._handle_evt_speech_stopped(evt)
            elif evt.type == "response.output_audio_transcript.delta":
                await self._handle_evt_audio_transcript_delta(evt)
            elif evt.type == "response.function_call_arguments.delta":
                pass
            elif evt.type == "response.function_call_arguments.done":
                await self._handle_evt_function_call_arguments_done(evt)
            elif evt.type == "error":
                if evt.error.code in _NON_FATAL_ERROR_CODES:
                    logger.debug(f"{self} {evt.error.message}")
                elif evt.error.code in _REFUSED_CONVERSATION_CHANGE_ERROR_CODES:
                    logger.warning(f"{self} {evt.error.message}")
                else:
                    await self._handle_evt_error(evt)
                    return
            else:
                logger.debug(f"{self} received known but undispatched server event: {evt.type}")

    async def _handle_evt_session_created(self, evt):
        """Handle session.created event — first event after connecting."""
        await self._send_session_update()

    async def _handle_evt_session_updated(self, evt):
        """Handle session.updated event."""
        self._api_session_ready = True
        if self._run_llm_when_api_session_ready:
            self._run_llm_when_api_session_ready = False
            await self._create_response()

    async def _handle_evt_audio_delta(self, evt):
        """Handle audio delta event — streaming audio from assistant."""
        await self.stop_ttfb_metrics()

        if self._current_audio_response and self._current_audio_response.item_id != evt.item_id:
            logger.warning(
                "Received a new audio delta for an already completed audio response before receiving the BotStoppedSpeakingFrame."
            )
            logger.debug("Forcing previous audio response to None")
            self._current_audio_response = None

        if not self._current_audio_response:
            self._current_audio_response = CurrentAudioResponse(
                item_id=evt.item_id,
                content_index=evt.content_index,
                start_time_ms=int(time.time() * 1000),
            )
            await self.push_frame(TTSStartedFrame())

        audio = base64.b64decode(evt.delta)
        self._current_audio_response.total_size += len(audio)

        frame = TTSAudioRawFrame(
            audio=audio,
            sample_rate=self._get_output_sample_rate(),
            num_channels=1,
        )
        await self.push_frame(frame)

    async def _handle_evt_audio_done(self, evt):
        """Handle audio done event."""
        if self._current_audio_response:
            await self.push_frame(TTSStoppedFrame())

    async def _handle_evt_conversation_item_added(self, evt):
        """Handle conversation.item.added event."""
        # A function call the model makes. One the service set the conversation
        # up with is recorded there.
        if evt.item.type == "function_call" and evt.item.id not in self._messages_added_manually:
            self._context_sync.record_function_call_provider_item(evt.item.id, evt.item.call_id)
            if evt.item.call_id not in self._pending_function_calls:
                self._pending_function_calls[evt.item.call_id] = evt.item
            else:
                logger.debug(f"Function call {evt.item.call_id} already tracked, skipping")

        await self._call_event_handler("on_conversation_item_created", evt.item.id, evt.item)

        if self._messages_added_manually.get(evt.item.id):
            del self._messages_added_manually[evt.item.id]
            return

        if evt.item.role == "assistant":
            self._current_assistant_response = evt.item
            await self.push_frame(LLMFullResponseStartFrame())
        elif evt.item.role == "user":
            # What the user said. An update that arrives before an aggregator
            # writes the turn to the context deletes this item too.
            self._context_sync.record_user_speech_provider_item(evt.item.id)

    async def _handle_evt_input_audio_transcription_delta(self, evt):
        """Handle streaming input audio transcription delta.

        Accumulates deltas per item and pushes the running text as an
        InterimTranscriptionFrame so the UI shows the full partial transcript.
        """
        if evt.delta:
            self._interim_transcription_text += evt.delta
            await self.push_frame(
                InterimTranscriptionFrame(self._interim_transcription_text, "", time_now_iso8601()),
                FrameDirection.UPSTREAM,
            )

    async def _handle_evt_input_audio_transcription_completed(self, evt):
        """Handle input audio transcription completed event."""
        self._interim_transcription_text = ""
        await self._call_event_handler("on_conversation_item_updated", evt.item_id, None)

        transcript = evt.transcript.strip() if evt.transcript else ""
        if transcript:
            frame = TranscriptionFrame(transcript, "", time_now_iso8601(), result=evt)
            frame.realtime_provider_item_id = evt.item_id
            await self.push_frame(frame, FrameDirection.UPSTREAM)

    async def _handle_evt_response_done(self, evt):
        """Handle response.done event."""
        self._response_active = False
        # A response asked for while this one was running is owed now, unless
        # this one took in what it was for.
        if self._response_create_owed:
            self._response_create_owed = False
            if self._context_sync.has_unanswered_content:
                await self._create_response()

        usage = evt.usage or evt.response.usage
        if usage and usage.total_tokens:
            tokens = LLMTokenUsage(
                prompt_tokens=usage.input_tokens or 0,
                completion_tokens=usage.output_tokens or 0,
                total_tokens=usage.total_tokens or 0,
            )
            await self.start_llm_usage_metrics(tokens)

        await self.stop_processing_metrics()
        await self.push_frame(LLMFullResponseEndFrame())
        self._current_assistant_response = None

        if evt.response.status == "failed":
            error_msg = "Response failed"
            if evt.response.status_details:
                error_msg = str(evt.response.status_details)
            await self.push_error(error_msg=error_msg)
            return

        for item in evt.response.output:
            await self._call_event_handler("on_conversation_item_updated", item.id, item)

    async def _handle_evt_audio_transcript_delta(self, evt):
        """Handle audio transcript delta event."""
        if evt.delta:
            await self._push_output_transcript_text_frames(evt.delta, evt.item_id)

    async def _push_output_transcript_text_frames(self, text: str, item_id: str):
        # Push LLMTextFrame for RTVI "bot-llm-text" events (not appended to context
        # to avoid duplication since the realtime API manages its own context).
        llm_text_frame = LLMTextFrame(text)
        llm_text_frame.append_to_context = False
        llm_text_frame.realtime_provider_item_id = item_id
        await self.push_frame(llm_text_frame)

        # Push TTSTextFrame for output aggregation
        tts_text_frame = TTSTextFrame(text, text_type=TextType.SENTENCE)
        tts_text_frame.includes_inter_frame_spaces = True
        tts_text_frame.realtime_provider_item_id = item_id
        await self.push_frame(tts_text_frame)

    async def _handle_evt_function_call_arguments_done(self, evt):
        """Handle function call arguments done event."""
        try:
            args = json.loads(evt.arguments)

            function_call_item = self._pending_function_calls.get(evt.call_id)
            if function_call_item:
                del self._pending_function_calls[evt.call_id]

                # The API is waiting on this call now, so its id can be answered
                # with a function_call_output.
                self._open_function_calls.add(evt.call_id)

                # Inworld may omit `name` from the done event — resolve from
                # the tracked function call item.
                function_name = evt.name or function_call_item.name
                if not function_name:
                    logger.warning(f"No function name for call_id: {evt.call_id}")
                    return

                function_calls = [
                    FunctionCallFromLLM(
                        context=self._context,
                        tool_call_id=evt.call_id,
                        function_name=function_name,
                        arguments=args,
                    )
                ]

                await self.run_function_calls(function_calls)
                logger.debug(f"Processed function call: {function_name}")
            else:
                logger.warning(f"No tracked function call found for call_id: {evt.call_id}")

        except Exception as e:
            logger.error(f"Failed to process function call arguments: {e}")

    async def _handle_evt_response_created(self, evt):
        """Note the response, which takes in everything delivered before it."""
        self._response_active = True
        self._context_sync.response_started()

    async def _handle_evt_speech_started(self, evt):
        """Handle speech started event from server-side VAD."""
        if self._is_manual_turn_detection():
            # In manual mode, the client is responsible for broadcasting user turn frames
            return

        self._response_create_owed = False
        await self._truncate_current_audio_response()
        await self.broadcast_frame(ProposedUserStartedSpeakingFrame)

    async def _handle_evt_speech_stopped(self, evt):
        """Handle speech stopped event from server-side VAD."""
        if self._is_manual_turn_detection():
            # In manual mode, the client is responsible for broadcasting user turn frames
            return

        await self.start_ttfb_metrics()
        await self.start_processing_metrics()
        await self.broadcast_frame(ProposedUserStoppedSpeakingFrame)

    async def _handle_evt_error(self, evt):
        """Handle fatal error event."""
        await self.push_error(error_msg=f"Inworld Realtime Error: {evt.error.message}")

    #
    # Response creation
    #

    async def reset_conversation(self):
        """Reset the conversation by disconnecting and reconnecting.

        This fully resets the server-side conversation state. Audio buffers,
        pending function calls, and conversation history are cleared.
        """
        logger.debug("Resetting Inworld conversation")
        await self._disconnect()

        self._llm_needs_conversation_setup = True
        await self._context_sync.settle_context_function_calls(send_new_results=False)

        await self._connect()

    async def _create_response(self):
        """Create an assistant response."""
        if not self._api_session_ready:
            self._run_llm_when_api_session_ready = True
            return

        if self._response_active:
            # The API refuses a second response while one is running. Hold this
            # one for response.done rather than losing it to that error.
            logger.debug("Response already active — holding the next one until it is done")
            self._response_create_owed = True
            return

        adapter = self.get_llm_adapter()

        if self._llm_needs_conversation_setup:
            context = self._context_sync.current_context
            assert context is not None
            self._log_llm_conversation_setup(context)

            llm_invocation_params = await adapter.get_llm_invocation_params(
                context,
                system_instruction=assert_given(self._settings.system_instruction),
            )
            for item, message in zip(
                llm_invocation_params["messages"], llm_invocation_params["item_messages"]
            ):
                await self._send_context_item(item, message)
            self._context_sync.conversation_set_up()

            await self._send_session_update()
            self._llm_needs_conversation_setup = False

        logger.debug("Creating Inworld response")

        await self.start_processing_metrics()
        await self.start_ttfb_metrics()

        modalities = assert_given(self._settings.session_properties).output_modalities or [
            "text",
            "audio",
        ]
        await self.send_client_event(
            events.ResponseCreateEvent(response=events.ResponseProperties(modalities=modalities))
        )

    async def _warn_if_async_tools_unsupported(self, context: LLMContext):
        """Report, once per session, an async tool, which Inworld Realtime doesn't handle reliably.

        For a function registered with ``cancel_on_interruption=False`` the
        aggregator writes async-tool messages into the context, and the
        model doesn't act reliably on the delayed result.
        """
        if self._async_tool_warning_logged:
            return
        for message in context.get_messages():
            if isinstance(message, LLMSpecificMessage):
                continue
            if async_tool_messages.parse_message(message) is not None:
                logger.error(
                    f"{self}: cancel_on_interruption=False is not reliably "
                    f"supported by Inworld Realtime as of this writing. "
                    f"Use cancel_on_interruption=True (the default), or "
                    f"consider another LLM service if your tool needs the "
                    f"async semantics."
                )
                await self.push_error(
                    error_msg=(
                        "cancel_on_interruption=False is not reliably supported "
                        "by Inworld Realtime as of this writing."
                    ),
                )
                self._async_tool_warning_logged = True
                break

    async def _send_user_audio(self, frame):
        """Send user audio to Inworld, buffered to ~60ms chunks."""
        if self._llm_needs_conversation_setup:
            return

        if not self._audio_send_logged:
            logger.debug(
                f"Streaming audio to Inworld: {frame.sample_rate}Hz, "
                f"{frame.num_channels}ch, {len(frame.audio)}B/frame"
            )
            self._audio_send_logged = True

        # Compute chunk size from actual sample rate (16-bit mono = 2 bytes/sample)
        chunk_bytes = int(frame.sample_rate * 2 * self._AUDIO_CHUNK_TARGET_MS / 1000)

        # Accumulate and send in chunks
        self._audio_buffer += frame.audio
        while len(self._audio_buffer) >= chunk_bytes:
            chunk = self._audio_buffer[:chunk_bytes]
            self._audio_buffer = self._audio_buffer[chunk_bytes:]
            payload = base64.b64encode(chunk).decode("utf-8")
            await self.send_client_event(events.InputAudioBufferAppendEvent(audio=payload))

    async def _send_tool_result(self, tool_call_id: str, result: str | None):
        """Send a tool call result to Inworld."""
        self._open_function_calls.discard(tool_call_id)
        item = events.ConversationItem(
            type="function_call_output",
            call_id=tool_call_id,
            output=result,
        )
        await self.send_client_event(events.ConversationItemCreateEvent(item=item))
        self._context_sync.record_function_call_provider_item(item.id, tool_call_id)
