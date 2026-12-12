#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Grok Realtime Voice Agent LLM service implementation with WebSocket support.

Based on xAI's Grok Voice Agent API documentation:
https://docs.x.ai/docs/guides/voice/agent
"""

import base64
import json
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from dataclasses import fields as dataclass_fields
from typing import Any, Self, cast
from urllib.parse import quote

from loguru import logger
from typing_extensions import override
from websockets.asyncio.client import connect as websocket_connect

from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.adapters.llm.services.grok_realtime_adapter import GrokRealtimeLLMAdapter
from pipecat.audio.dtmf.types import KeypadEntry
from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    Frame,
    FunctionCallCancelFrame,
    FunctionCallResultFrame,
    InputAudioRawFrame,
    InputDTMFFrame,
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
    LLMStandardMessage,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.llm_service import FunctionCallFromLLM, LLMService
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
class GrokRealtimeLLMSettings(LLMSettings):
    """Settings for GrokRealtimeLLMService.

    Parameters:
        session_properties: Grok Realtime session properties (voice, audio config,
            tools, etc.).  ``instructions`` is synced bidirectionally with the
            top-level ``system_instruction`` field.
    """

    session_properties: events.SessionProperties | NotGiven = field(
        default_factory=lambda: NOT_GIVEN
    )

    # -- Bidirectional sync helpers ------------------------------------------

    @staticmethod
    def _sync_top_level_to_sp(settings: "GrokRealtimeLLMService.Settings"):
        """Push top-level ``system_instruction`` into ``session_properties``."""
        if not is_given(settings.session_properties):
            return
        sp = settings.session_properties
        if is_given(settings.system_instruction):
            sp.instructions = settings.system_instruction

    # -- apply_update override -----------------------------------------------

    def apply_update(self, delta: Self) -> dict[str, Any]:
        """Merge a delta, keeping ``system_instruction`` in sync with SP.

        When the delta contains ``session_properties``, it **replaces** the
        stored SP wholesale (matching legacy behaviour).  Top-level field
        values always take precedence over conflicting SP values.
        """
        # 1. Let the base class handle all fields including session_properties
        #    (wholesale replacement when given).
        changed = super().apply_update(delta)

        # 2. SP → top-level: if the SP was just replaced and carries
        #    instructions that the delta didn't set at top level, pull it up.
        if "session_properties" in changed and is_given(self.session_properties):
            sp = self.session_properties
            if "system_instruction" not in changed and sp.instructions is not None:
                old_si = self.system_instruction
                self.system_instruction = sp.instructions
                if old_si != self.system_instruction:
                    changed["system_instruction"] = old_si

        # 3. Top-level → SP: ensure SP mirrors the authoritative top-level
        #    values.  Covers all cases: top-level-only delta, SP-only delta,
        #    and mixed deltas where top-level takes precedence.
        self._sync_top_level_to_sp(self)

        return changed

    # -- from_mapping override -----------------------------------------------

    @classmethod
    def from_mapping(
        cls: type["GrokRealtimeLLMService.Settings"], settings: Mapping[str, Any]
    ) -> "GrokRealtimeLLMService.Settings":
        """Build a delta from a plain dict, routing SP keys into ``session_properties``.

        Keys that correspond to ``SessionProperties`` fields are collected into
        a nested ``session_properties`` value.  ``model`` is always routed to
        the top-level field.  Unknown keys go to ``extra``.
        """
        # Determine which keys belong to our own dataclass fields.
        own_field_names = {f.name for f in dataclass_fields(cls)} - {"extra"}

        top: dict[str, Any] = {}
        sp_dict: dict[str, Any] = {}
        extra: dict[str, Any] = {}

        sp_keys = set(events.SessionProperties.model_fields.keys())

        for key, value in settings.items():
            # Resolve aliases first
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


@traced_realtime_llm
class GrokRealtimeLLMService(LLMService[GrokRealtimeLLMAdapter]):
    """Grok Realtime Voice Agent LLM service providing real-time audio and text communication.

    Implements the Grok Voice Agent API with WebSocket communication for low-latency
    bidirectional audio and text interactions. Supports function calling, conversation
    management, and real-time transcription.

    Features:
        - Real-time audio streaming (PCM, PCMU, PCMA formats)
        - Configurable sample rates (8kHz to 48kHz for PCM)
        - Built-in and custom voice IDs
        - Built-in tools (web_search, x_search, file_search)
        - Custom function calling
        - Server-side VAD (Voice Activity Detection)

    Proposes turn boundaries from Grok's server-side VAD events, which the
    recommended external user turn strategies resolve into
    ``UserStartedSpeakingFrame`` / ``UserStoppedSpeakingFrame``.
    ``LLMContextAggregatorPair`` auto-detects
    this realtime service and decouples context writes from those frames. If
    you wire local VAD (``LLMUserAggregatorParams.vad_analyzer``) on top of
    this service, disable Grok's server-side turn detection first via
    ``turn_detection=None`` (manual mode); otherwise both sources
    broadcast duplicate user-turn frames. See
    ``examples/realtime/realtime-grok-locally-driven-turns.py``.

    Context edits: the model answers from the provider's own conversation, so
    this service applies an ``LLMMessagesAppendFrame``, an
    ``LLMMessagesUpdateFrame`` or an ``LLMMessagesTransformFrame`` there as
    well as to the ``LLMContext``. An update or a transform that removes
    anything but the conversation's last messages, or adds a message ahead of
    every other one, changes the ``LLMContext`` only.
    ``docs/architecture/realtime-context-edits/README.md`` has the details for
    every realtime service.
    """

    Settings = GrokRealtimeLLMSettings
    _settings: Settings

    # Use the Grok-specific adapter
    adapter_class = GrokRealtimeLLMAdapter

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "wss://api.x.ai/v1/realtime",
        session_properties: events.SessionProperties | None = None,
        settings: Settings | None = None,
        start_audio_paused: bool = False,
        **kwargs,
    ):
        """Initialize the Grok Realtime Voice Agent LLM service.

        Args:
            api_key: xAI API key for authentication.
            base_url: WebSocket base URL for the realtime API.
                Defaults to "wss://api.x.ai/v1/realtime".
            session_properties: Configuration properties for the realtime session.
                If None, uses default SessionProperties with voice "eve".

                .. deprecated:: 0.0.105
                    Use ``settings=GrokRealtimeLLMService.Settings(session_properties=...)``
                    instead.
                    Will be removed in 2.0.0.

                To set a different voice, configure it in session_properties:

                    session_properties = events.SessionProperties(voice="rex")

                Built-in voice IDs are documented by xAI
                (https://docs.x.ai/docs/guides/voice/agent); a custom voice ID
                from the Custom Voices API may be used too.
            settings: Runtime-updatable settings for this service.
            start_audio_paused: Whether to start with audio input paused. Defaults to False.
            **kwargs: Additional arguments passed to parent LLMService.
        """
        # 1. Initialize default_settings with hardcoded defaults
        default_settings = self.Settings(
            model="grok-voice-latest",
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
            session_properties=events.SessionProperties(),
        )

        # 2. Apply direct init arg overrides (deprecated)
        if session_properties is not None:
            self._warn_init_param_moved_to_settings("session_properties", "session_properties")
            default_settings.session_properties = session_properties
            # Sync instructions from the deprecated SP arg to top-level
            if session_properties.instructions is not None:
                default_settings.system_instruction = session_properties.instructions

        # Sync top-level system_instruction back into session_properties
        self.Settings._sync_top_level_to_sp(default_settings)

        # 3. Apply settings delta (canonical API, always wins)
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            base_url=base_url,
            settings=default_settings,
            **kwargs,
        )

        self.api_key = api_key
        self.base_url = base_url

        self._audio_input_paused = start_audio_paused
        self._websocket = None
        self._receive_task = None

        self._llm_needs_conversation_setup = True

        self._disconnecting = False
        self._api_session_ready = False
        self._run_llm_when_api_session_ready = False
        self._logged_audio_drop_before_session_ready = False

        self._current_assistant_response = None
        self._current_audio_response = None

        self._messages_added_manually = {}
        self._pending_function_calls = {}
        # Calls the API is waiting on, by call_id: only these can be answered
        # with a function_call_output. Cleared on disconnect, since a reconnect
        # replays the conversation as text and the API no longer knows the ids.
        self._open_function_calls: set[str] = set()
        # A response was asked for while one was already running, and is owed
        # once that one is done.
        self._response_create_owed = False
        self._response_active = False
        # Keeps the API's conversation in sync with appended messages and
        # function call results as their frames pass, and says when the
        # assistant aggregator wants a response. It asks this service to act
        # through the `_on_context_sync_*` handlers. When a deletion leaves
        # two items of the same role next to each other, the API merges them
        # into one item without reporting it, so the context sync removes
        # items from the end of the conversation only.
        self._context_sync = RealtimeContextSync(
            service_name=self.name,
            removes_from_end_only=True,
            inserts_after_an_item_only=True,
        )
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

        self._session_id: str | None = None
        self._conversation_id: str | None = None
        self._current_response_id: str | None = None

        self._register_event_handler("on_conversation_item_created")
        self._register_event_handler("on_conversation_item_updated")
        self._register_event_handler("on_conversation_item_deleted")
        self._register_event_handler("on_conversation_item_truncated")
        self._register_event_handler("on_idle_timeout")
        self._register_event_handler("on_dtmf_received")
        self._register_event_handler("on_mcp_event")

    def can_generate_metrics(self) -> bool:
        """Check if the service can generate usage metrics.

        Returns:
            True if metrics generation is supported.
        """
        return True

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
        """Get the output sample rate from session properties.

        Returns:
            Output sample rate in Hz.

        Note:
            This assumes start() has been called, which guarantees
            session_properties.audio.output exists.
        """
        rate = self._get_configured_sample_rate("output")
        if rate is None:
            raise RuntimeError("Output sample rate not configured.")
        return rate

    def _is_turn_detection_enabled(self) -> bool:
        """Check if server-side VAD is enabled."""
        session_properties = assert_given(self._settings.session_properties)
        if session_properties.turn_detection:
            return session_properties.turn_detection.type == "server_vad"
        return False

    @property
    def accepts_intermediate_function_call_results(self) -> bool:
        """Intermediate results reach the model as conversation items.

        The API takes one output per function call, so an intermediate result
        goes in beside the call instead of through it (see :meth:`push_frame`).
        """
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

    def service_metadata_frame(self) -> LLMServiceMetadataFrame:
        """Realtime service; recommends external turn strategies when server-side VAD is active."""
        emits_turn_frames = self._is_turn_detection_enabled()
        self._warn_if_realtime_service_emits_no_turn_frames(emits_turn_frames)
        return LLMServiceMetadataFrame(
            service_name=self.name,
            is_realtime_service=True,
            user_turn_strategies=ExternalUserTurnStrategies() if emits_turn_frames else None,
        )

    async def _handle_interruption(self):
        """Handle user interruption of assistant speech.

        Always send ``response.cancel`` so in-flight assistant audio stops on
        the wire promptly. When server VAD is off, also clear the input buffer
        (manual turn mode owns commit/cancel). With server VAD on, leave the
        input buffer intact so the interrupting user speech is not wiped.
        """
        if not self._is_turn_detection_enabled():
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
        """Handle user stopped speaking event."""
        if not self._is_turn_detection_enabled():
            await self.send_client_event(events.InputAudioBufferCommitEvent())
            await self.send_client_event(events.ResponseCreateEvent())

    async def _handle_bot_stopped_speaking(self):
        """Handle bot stopped speaking event."""
        self._current_audio_response = None

    def _calculate_audio_duration_ms(
        self, total_bytes: int, sample_rate: int | None = None, bytes_per_sample: int = 2
    ) -> int:
        """Calculate audio duration in milliseconds based on PCM audio parameters."""
        if sample_rate is None:
            sample_rate = self._get_output_sample_rate()
        samples = total_bytes / bytes_per_sample
        duration_seconds = samples / sample_rate
        return int(duration_seconds * 1000)

    async def _truncate_current_audio_response(self):
        """Truncate the in-flight assistant audio item on the server and locally.

        Sends ``conversation.item.truncate`` at the shorter of wall-clock elapsed
        time and bytes received so conversation history matches what the user
        heard. Failures are non-fatal — ``response.cancel`` still stops playback.
        """
        if not self._current_audio_response:
            return

        try:
            current = self._current_audio_response
            self._current_audio_response = None

            audio_duration_ms = self._calculate_audio_duration_ms(current.total_size)
            elapsed_ms = int(time.time() * 1000 - current.start_time_ms)
            truncate_ms = max(0, min(elapsed_ms, audio_duration_ms))

            logger.trace(
                f"Truncating audio: duration={audio_duration_ms}ms, "
                f"elapsed={elapsed_ms}ms, truncate={truncate_ms}ms"
            )

            await self.send_client_event(
                events.ConversationItemTruncateEvent(
                    item_id=current.item_id,
                    content_index=current.content_index,
                    audio_end_ms=truncate_ms,
                )
            )
        except Exception as e:
            logger.warning(f"Audio truncation failed (non-fatal): {e}")

    async def delete_conversation_item(self, item_id: str):
        """Delete a conversation item by id.

        Args:
            item_id: ID of the conversation item to delete.
        """
        await self.send_client_event(events.ConversationItemDeleteEvent(item_id=item_id))

    async def force_message(self, text: str):
        """Speak a hard-coded TTS line without involving the model.

        Sends a ``force_message`` conversation item. Do not follow with
        ``response.create`` — the server injects the response lifecycle.

        Args:
            text: Verbatim text to synthesize and play.
        """
        await self.send_client_event(
            events.ConversationItemCreateEvent(
                item=events.ConversationItem(
                    type="force_message",
                    role="assistant",
                    content=[events.ItemContent(type="text", text=text)],
                )
            )
        )

    #
    # Standard AIService frame handling
    #

    def _ensure_audio_config(self, input_sample_rate: int, output_sample_rate: int):
        """Ensure session_properties.audio has input and output configs.

        Fills in any missing audio configuration using the given sample rates.

        Args:
            input_sample_rate: Sample rate for audio input (Hz).
            output_sample_rate: Sample rate for audio output (Hz).
        """
        props = assert_given(self._settings.session_properties)
        if not props.audio:
            props.audio = events.AudioConfiguration()
        if not props.audio.input:
            props.audio.input = events.AudioInput(
                format=events.PCMAudioFormat(
                    rate=cast(events.SUPPORTED_SAMPLE_RATES, input_sample_rate)
                )
            )
        if not props.audio.output:
            props.audio.output = events.AudioOutput(
                format=events.PCMAudioFormat(
                    rate=cast(events.SUPPORTED_SAMPLE_RATES, output_sample_rate)
                )
            )

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the service and connect.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        self._ensure_audio_config(setup.audio_in_sample_rate, setup.audio_out_sample_rate)
        await self._connect()

    async def stop(self, frame: EndFrame):
        """Stop the service and close WebSocket connection.

        Args:
            frame: The end frame triggering service shutdown.
        """
        await super().stop(frame)
        await self._disconnect()

    async def cancel(self, frame: CancelFrame):
        """Cancel the service and close WebSocket connection.

        Args:
            frame: The cancel frame triggering service cancellation.
        """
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
        """Process incoming frames from the pipeline.

        Args:
            frame: The frame to process.
            direction: The direction of frame flow in the pipeline.
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, TranscriptionFrame):
            pass
        elif isinstance(frame, LLMContextFrame):
            await self._handle_context(frame.context, direction)
        elif isinstance(frame, LLMContextRealtimePreSeedFrame):
            self._context_sync.handle_pre_seed_context(frame)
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
        elif isinstance(frame, LLMMessagesAppendFrame):
            await self._handle_messages_append(frame)
        elif isinstance(frame, LLMMessagesUpdateFrame):
            await self._handle_messages_update(frame)
        elif isinstance(frame, LLMMessagesTransformFrame):
            await self._handle_messages_transform(frame)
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
        await self._context_sync.handle_function_call_result(frame)

    async def _on_context_sync_send_function_call_result(
        self, context_sync: RealtimeContextSync, frame: FunctionCallResultFrame
    ):
        """Send one function call result to the API, as the context sync asks.

        An intermediate result can't go through the tool-result channel — the
        API takes one output per call — so it goes in as a message carrying the
        same envelope a text LLM would read from the context. A final result
        answers the call, unless a reconnect has left the API without the id to
        answer, in which case it goes in as a message too.
        """
        result = (
            json.dumps(frame.result, ensure_ascii=False)
            if frame.result is not None
            else "COMPLETED"
        )
        is_final = frame.properties.is_final if frame.properties else True

        if not is_final:
            message = async_tool_messages.build_intermediate_result_message(
                frame.tool_call_id, result
            )
            await self._send_function_call_message(frame.tool_call_id, message)
        elif frame.tool_call_id in self._open_function_calls:
            await self._send_tool_result(frame.tool_call_id, result)
        else:
            message = async_tool_messages.build_final_result_message(frame.tool_call_id, result)
            await self._send_function_call_message(frame.tool_call_id, message)

    async def _send_function_call_message(self, tool_call_id: str, message: LLMStandardMessage):
        """Put a message about a function call into the conversation, as one of the call's items."""
        item = self.get_llm_adapter().message_item(cast(str, message.get("content", "")), "user")
        # The API will report the item back as added. Make sure we don't treat
        # that as the model starting a response.
        self._messages_added_manually[item.id] = True
        await self.send_client_event(events.ConversationItemCreateEvent(item=item))
        self._context_sync.record_function_call_provider_item(item.id, tool_call_id)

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
        # The API will report the item back as added. Make sure we don't treat
        # that as the model starting a response or calling a function.
        self._messages_added_manually[item.id] = True
        await self.send_client_event(
            events.ConversationItemCreateEvent(item=item, previous_item_id=previous_item_id)
        )
        if item.call_id:
            self._context_sync.record_function_call_provider_item(item.id, item.call_id)
        else:
            self._context_sync.record_provider_item(item.id, message)

    async def _handle_messages_update(self, frame: LLMMessagesUpdateFrame):
        """Have the context sync carry an update's changes to the API's conversation and the context.

        The context sync removes the items of the messages an update removes
        when those are the last messages of the conversation, and adds the
        messages it adds, each after the item of the message before it. An
        update that removes a message from anywhere else, or adds one ahead of
        every item the conversation keeps, changes the context only, and the
        context sync logs a warning that says so.
        """
        await self._context_sync.handle_messages_update(frame)

    async def _handle_messages_transform(self, frame: LLMMessagesTransformFrame):
        """Have the context sync carry a transform's changes to the API's conversation and the context.

        As for an update (see :meth:`_handle_messages_update`).
        """
        await self._context_sync.handle_messages_transform(frame)

    async def _on_context_sync_insert_message(
        self,
        context_sync: RealtimeContextSync,
        message: LLMContextMessage,
        previous_item_id: str | None,
    ):
        """Put a message into the conversation after an item, as the context sync asks.

        The API puts an item at the end when the request names no item to
        follow. The context sync names none only while the conversation holds
        no items, when the end is also the start.
        """
        await self._send_message(message, previous_item_id=previous_item_id)

    async def _on_context_sync_delete_provider_item(
        self, context_sync: RealtimeContextSync, item_id: str
    ):
        """Delete an item from the conversation, as the context sync asks."""
        await self.delete_conversation_item(item_id)

    #
    # WebSocket communication
    #

    async def send_client_event(self, event: events.ClientEvent):
        """Send a client event to the Grok Voice Agent API.

        Args:
            event: The client event to send.
        """
        await self._ws_send(event.model_dump(exclude_none=True))

    async def _connect(self):
        """Establish WebSocket connection to Grok."""
        try:
            if self._websocket:
                return

            # Model is selected via query param at connection time; xAI does
            # not support changing it via session.update.
            model = assert_given(self._settings.model)
            # The service is constructed with a model and the URL needs one.
            assert model is not None
            uri = f"{self.base_url}?model={quote(model, safe='')}"

            self._websocket = await websocket_connect(
                uri=uri,
                additional_headers={
                    "Authorization": f"Bearer {self.api_key}",
                },
            )
            self._receive_task = self.create_task(self._receive_task_handler())
        except Exception as e:
            await self.push_error(error_msg=f"Error connecting to Grok: {e}", exception=e)
            self._websocket = None

    async def _disconnect(self):
        """Close WebSocket connection."""
        try:
            self._disconnecting = True
            self._api_session_ready = False
            self._logged_audio_drop_before_session_ready = False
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
        # Capture audio config before the update — a wholesale SP replacement
        # would lose it since the new SP likely has audio=None.
        input_rate = self._get_configured_sample_rate("input")
        output_rate = self._get_configured_sample_rate("output")

        changed = await super()._update_settings(delta)

        # Re-establish audio config if it was lost during SP replacement.
        if "session_properties" in changed and input_rate and output_rate:
            self._ensure_audio_config(input_rate, output_rate)

        handled = {"session_properties", "system_instruction"}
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
            settings.tools = cast(list[events.GrokTool], llm_invocation_params["tools"])
        else:
            # No context yet: the init-provided tools; built-in tools ride along.
            settings.tools = cast(
                list[events.GrokTool], adapter.from_standard_tools(settings.tools)
            )

        await self.send_client_event(events.SessionUpdateEvent(session=settings))

    #
    # Inbound server event handling
    #

    async def _receive_task_handler(self):
        """Handle incoming WebSocket messages."""
        assert self._websocket is not None

        async for message in self._websocket:
            try:
                evt = events.parse_server_event(message)
            except Exception as e:
                logger.warning(f"Failed to parse server event: {e}")
                continue

            if evt.type == "ping":
                # Ignore ping events (keep-alive)
                pass
            elif evt.type == "session.created":
                await self._handle_evt_session_created(evt)
            elif evt.type == "conversation.created":
                await self._handle_evt_conversation_created(evt)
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
            elif evt.type == "conversation.item.deleted":
                await self._handle_evt_conversation_item_deleted(evt)
            elif evt.type == "conversation.item.truncated":
                await self._handle_evt_conversation_item_truncated(evt)
            elif evt.type == "conversation.item.input_audio_transcription.updated":
                await self._handle_evt_input_audio_transcription_updated(evt)
            elif evt.type == "conversation.item.input_audio_transcription.completed":
                await self._handle_evt_input_audio_transcription_completed(evt)
            elif evt.type == "response.done":
                await self._handle_evt_response_done(evt)
            elif evt.type == "input_audio_buffer.speech_started":
                await self._handle_evt_speech_started(evt)
            elif evt.type == "input_audio_buffer.speech_stopped":
                await self._handle_evt_speech_stopped(evt)
            elif evt.type == "input_audio_buffer.committed":
                pass
            elif evt.type == "input_audio_buffer.cleared":
                pass
            elif evt.type == "input_audio_buffer.timeout_triggered":
                await self._handle_evt_timeout_triggered(evt)
            elif evt.type == "input_audio_buffer.dtmf_event_received":
                await self._handle_evt_dtmf_received(evt)
            elif evt.type == "response.output_audio_transcript.delta":
                await self._handle_evt_audio_transcript_delta(evt)
            elif evt.type == "response.output_audio_transcript.done":
                pass
            elif evt.type in ("response.output_text.delta", "response.text.delta"):
                await self._handle_evt_text_delta(evt)
            elif evt.type == "response.function_call_arguments.delta":
                # Function call arguments streaming - we wait for the .done event
                pass
            elif evt.type == "response.function_call_arguments.done":
                await self._handle_evt_function_call_arguments_done(evt)
            elif evt.type.startswith("mcp_list_tools.") or evt.type.startswith("response.mcp_call"):
                await self._handle_evt_mcp(evt)
            elif evt.type == "error":
                # Match Grok's actual codes/messages for cancel-not-active
                # and already-active. Grok's error codes diverge from
                # OpenAI's here, so fall back to substring matching on the
                # message text. Without this, an otherwise-benign cancel
                # race ("Cancellation failed: no active response found")
                # falls through to `_handle_evt_error` + `return`, which
                # exits the receive loop and stalls the conversation.
                msg = (evt.error.message or "").lower()
                if (
                    evt.error.code
                    in (
                        "response_cancel_not_active",
                        "conversation_already_has_active_response",
                    )
                    or "no active response" in msg
                    or "already has an active response" in msg
                    or "truncat" in msg
                ):
                    logger.debug(f"{self} {evt.error.message}")
                elif "item not found" in msg:
                    # The API refused one change to the conversation, and
                    # the session carries on.
                    logger.warning(f"{self} {evt.error.message}")
                else:
                    await self._handle_evt_error(evt)
                    return

    async def _handle_evt_session_created(self, evt):
        """Record the server session snapshot; config is sent on conversation.created."""
        self._session_id = getattr(evt.session, "id", None) or self._session_id

    async def _handle_evt_conversation_created(self, evt):
        """Handle conversation.created — send the initial session update."""
        self._conversation_id = evt.conversation.id
        await self._send_session_update()

    async def _handle_evt_response_created(self, evt):
        """Handle response.created event - response generation started."""
        self._current_response_id = evt.response.id if evt.response else None
        # The response takes in everything delivered before it.
        self._response_active = True
        self._context_sync.response_started()

    async def _handle_evt_session_updated(self, evt):
        """Handle session.updated event."""
        if getattr(evt.session, "id", None):
            self._session_id = evt.session.id
        self._api_session_ready = True
        if self._run_llm_when_api_session_ready:
            self._run_llm_when_api_session_ready = False
            await self._create_response()

    async def _handle_evt_conversation_item_deleted(self, evt):
        """Handle conversation.item.deleted confirmation."""
        await self._call_event_handler("on_conversation_item_deleted", evt.item_id)

    async def _handle_evt_conversation_item_truncated(self, evt):
        """Handle conversation.item.truncated confirmation."""
        await self._call_event_handler(
            "on_conversation_item_truncated",
            evt.item_id,
            evt.content_index,
            evt.audio_end_ms,
        )

    async def _handle_evt_timeout_triggered(self, evt):
        """Handle idle timeout — server starts a proactive check-in response."""
        logger.debug(f"{self} Idle timeout triggered; server will check in")
        await self._call_event_handler("on_idle_timeout", evt.item_id)
        await self.start_ttfb_metrics()
        await self.start_processing_metrics()

    async def _handle_evt_dtmf_received(self, evt):
        """Push SIP DTMF digits into the pipeline as InputDTMFFrame."""
        digit = getattr(evt, "digit", None)
        if not digit:
            return
        try:
            button = KeypadEntry(digit)
        except ValueError:
            logger.warning(f"{self} Ignoring unsupported DTMF digit: {digit!r}")
            return
        await self._call_event_handler("on_dtmf_received", button)
        await self.push_frame(InputDTMFFrame(button=button), FrameDirection.UPSTREAM)

    async def _handle_evt_mcp(self, evt):
        """Handle MCP discovery / call lifecycle events."""
        await self._call_event_handler("on_mcp_event", evt.type, evt)
        if evt.type.endswith(".failed"):
            await self.push_error(error_msg=f"Grok Realtime MCP failure: {evt.type}")

    async def _handle_evt_audio_delta(self, evt):
        """Handle audio delta event - streaming audio from assistant."""
        await self.stop_ttfb_metrics()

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
            # Track this function call for when arguments are completed
            # Only add if not already tracked (prevent duplicates)
            if evt.item.call_id not in self._pending_function_calls:
                self._pending_function_calls[evt.item.call_id] = evt.item
            else:
                # Grok may send multiple conversation.item.added events for the same function call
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

    async def _handle_evt_input_audio_transcription_updated(self, evt):
        """Handle cumulative streaming user transcription (grok-transcribe)."""
        transcript = evt.transcript.strip() if evt.transcript else ""
        if transcript:
            await self.push_frame(
                InterimTranscriptionFrame(transcript, "", time_now_iso8601(), result=evt),
                FrameDirection.UPSTREAM,
            )

    async def _handle_evt_input_audio_transcription_completed(self, evt):
        """Handle input audio transcription completed event."""
        await self._call_event_handler("on_conversation_item_updated", evt.item_id, None)

        # Only push transcription if we have actual text (not empty or just whitespace)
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

        # Usage metrics - check both response.usage and top-level usage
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
        self._current_response_id = None

        # Error handling
        if evt.response.status == "failed":
            error_msg = "Response failed"
            if evt.response.status_details:
                error_msg = str(evt.response.status_details)
            await self.push_error(error_msg=error_msg)
            return

        # Update conversation items
        for item in evt.response.output:
            await self._call_event_handler("on_conversation_item_updated", item.id, item)

    async def _handle_evt_audio_transcript_delta(self, evt):
        """Handle audio transcript delta event."""
        if evt.delta:
            await self._push_output_transcript_text_frames(evt.delta, evt.item_id)

    async def _handle_evt_text_delta(self, evt):
        """Handle text-mode output deltas (``response.*.text.delta``)."""
        if evt.delta:
            frame = LLMTextFrame(evt.delta)
            frame.realtime_provider_item_id = evt.item_id
            await self.push_frame(frame)

    async def _push_output_transcript_text_frames(self, text: str, item_id: str):
        # In a typical "cascade" LLM + TTS setup, LLMTextFrames would not
        # proceed beyond the TTS service. Therefore, since a speech-to-speech
        # service like Grok Realtime combines both LLM and TTS functionality,
        # you might think we wouldn't need to push LLMTextFrames at all.
        # However, RTVI relies on LLMTextFrames being pushed to trigger its
        # "bot-llm-text" event. So here we push an LLMTextFrame, too, but avoid
        # appending it to context to avoid context message duplication.

        # Push LLMTextFrame
        llm_text_frame = LLMTextFrame(text)
        llm_text_frame.append_to_context = False
        llm_text_frame.realtime_provider_item_id = item_id
        await self.push_frame(llm_text_frame)

        # Push TTSTextFrame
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

                function_calls = [
                    FunctionCallFromLLM(
                        context=self._context,
                        tool_call_id=evt.call_id,
                        function_name=evt.name,
                        arguments=args,
                    )
                ]

                await self.run_function_calls(function_calls)
                logger.debug(f"Processed function call: {evt.name}")
            else:
                logger.warning(f"No tracked function call found for call_id: {evt.call_id}")

        except Exception as e:
            logger.error(f"Failed to process function call arguments: {e}")

    async def _handle_evt_speech_started(self, evt):
        """Handle speech started event from VAD."""
        if not self._is_turn_detection_enabled():
            # In local turn detection mode, the client is responsible for broadcasting user turn frames
            return

        self._response_create_owed = False
        await self._truncate_current_audio_response()
        await self.broadcast_frame(ProposedUserStartedSpeakingFrame)

    async def _handle_evt_speech_stopped(self, evt):
        """Handle speech stopped event from VAD."""
        if not self._is_turn_detection_enabled():
            # In local turn detection mode, the client is responsible for broadcasting user turn frames
            return

        await self.start_ttfb_metrics()
        await self.start_processing_metrics()
        await self.broadcast_frame(ProposedUserStoppedSpeakingFrame)

    async def _handle_evt_error(self, evt):
        """Handle error event."""
        await self.push_error(error_msg=f"Grok Realtime Error: {evt.error.message}")

    #
    # Response creation
    #

    async def reset_conversation(self):
        """Reset the conversation by disconnecting and reconnecting."""
        logger.debug("Resetting Grok conversation")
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

            llm_invocation_params = await adapter.get_llm_invocation_params(context)
            for item, message in zip(
                llm_invocation_params["messages"], llm_invocation_params["item_messages"]
            ):
                await self._send_context_item(item, message)
            self._context_sync.conversation_set_up()

            await self._send_session_update()
            self._llm_needs_conversation_setup = False

        logger.debug("Creating Grok response")
        # Active from the moment the create is sent, not from response.created: a
        # second create in between would be refused by the API.
        self._response_active = True

        await self.push_frame(LLMFullResponseStartFrame())
        await self.start_processing_metrics()
        await self.start_ttfb_metrics()

        await self.send_client_event(
            events.ResponseCreateEvent(
                response=events.ResponseProperties(modalities=["text", "audio"])
            )
        )

    async def _send_user_audio(self, frame):
        """Send user audio to Grok.

        Audio is gated on ``_api_session_ready`` (set after ``session.updated``),
        once the session sample rate has been applied. Conversation seeding
        (``_llm_needs_conversation_setup``) is independent so audio-only
        pipelines can stream without calling ``_create_response``.
        """
        if not self._api_session_ready:
            if not self._logged_audio_drop_before_session_ready:
                self._logged_audio_drop_before_session_ready = True
                logger.debug(
                    f"{self} Dropping user audio; realtime session is not ready yet "
                    "(waiting for session.updated)"
                )
            return

        payload = base64.b64encode(frame.audio).decode("utf-8")
        await self.send_client_event(events.InputAudioBufferAppendEvent(audio=payload))

    async def _send_tool_result(self, tool_call_id: str, result: str | None):
        """Send a tool call result to Grok."""
        logger.debug(f"Sending tool result to Grok Realtime for tool_call_id={tool_call_id}")
        self._open_function_calls.discard(tool_call_id)
        item = events.ConversationItem(
            type="function_call_output",
            call_id=tool_call_id,
            output=result,
        )
        await self.send_client_event(events.ConversationItemCreateEvent(item=item))
        self._context_sync.record_function_call_provider_item(item.id, tool_call_id)
