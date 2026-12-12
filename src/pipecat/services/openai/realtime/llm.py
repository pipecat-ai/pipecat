#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""OpenAI Realtime LLM service implementation with WebSocket support."""

import base64
import io
import json
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from dataclasses import fields as dataclass_fields
from typing import Any, Self, cast, get_args

from loguru import logger
from PIL import Image
from typing_extensions import override
from websockets.asyncio.client import connect as websocket_connect

from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.adapters.llm.services.open_ai_realtime_adapter import (
    OpenAIRealtimeLLMAdapter,
)
from pipecat.audio.utils import create_stream_resampler
from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    Frame,
    FunctionCallCancelFrame,
    FunctionCallResultFrame,
    InputAudioRawFrame,
    InputImageRawFrame,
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
    SpeechControlParamsFrame,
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
from pipecat.services.openai._constants import OPENAI_REALTIME_WHISPER_MODEL, OPENAI_SAMPLE_RATE
from pipecat.services.realtime_context_sync import RealtimeContextSync
from pipecat.services.settings import LLMSettings
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.tracing.service_decorators import traced_openai_realtime, traced_realtime_llm
from pipecat.utils.types import NOT_GIVEN, NotGiven, assert_given, is_given

from . import events

# Pre-roll cushion added on top of the auto-sized duration (start_secs), to
# absorb small timing slop between start_secs and the audio actually clipped,
# and to give a bit of extra audio context for the model.
# Not applied to an explicit user_audio_preroll_secs override.
AUTOSIZED_USER_AUDIO_PREROLL_MARGIN_SECS = 0.3
# Pre-roll used before start_secs is known (no SpeechControlParamsFrame yet, or
# no upstream VAD) and no override is given.
DEFAULT_USER_AUDIO_PREROLL_SECS = 0.5


@dataclass
class CurrentAudioResponse:
    """Tracks the current audio response from the assistant.

    Parameters:
        item_id: Unique identifier for the audio response item.
        content_index: Index of the audio content within the item.
        start_time_ms: Timestamp when the audio response started in milliseconds.
        total_size: Total size of audio data received in bytes. Defaults to 0.
        response_id: ID of the server response the item belongs to. Defaults to "".
    """

    item_id: str
    content_index: int
    start_time_ms: int
    total_size: int = 0
    response_id: str = ""


@dataclass
class OpenAIRealtimeLLMSettings(LLMSettings):
    """Settings for OpenAIRealtimeLLMService.

    Parameters:
        session_properties: OpenAI Realtime session properties (modalities,
            audio config, tools, etc.).  ``model`` and ``instructions`` are
            synced bidirectionally with the top-level ``model`` and
            ``system_instruction`` fields.
    """

    session_properties: events.SessionProperties | NotGiven = field(
        default_factory=lambda: NOT_GIVEN
    )

    # -- Bidirectional sync helpers ------------------------------------------

    @staticmethod
    def _sync_top_level_to_sp(settings: "OpenAIRealtimeLLMService.Settings"):
        """Push top-level ``model``/``system_instruction`` into ``session_properties``."""
        if not is_given(settings.session_properties):
            return
        sp = settings.session_properties
        if is_given(settings.model) and settings.model is not None:
            sp.model = settings.model
        if is_given(settings.system_instruction):
            sp.instructions = settings.system_instruction

    # -- apply_update override -----------------------------------------------

    def apply_update(self, delta: Self) -> dict[str, Any]:
        """Merge a delta, keeping ``model``/``system_instruction`` in sync with SP.

        When the delta contains ``session_properties``, it **replaces** the
        stored SP wholesale (matching legacy behaviour).  Top-level field
        values always take precedence over conflicting SP values.
        """
        # 1. Let the base class handle all fields including session_properties
        #    (wholesale replacement when given).
        changed = super().apply_update(delta)

        # 2. SP → top-level: if the SP was just replaced and carries
        #    model/instructions that the delta didn't set at top level,
        #    pull them up.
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

        # 3. Top-level → SP: ensure SP mirrors the authoritative top-level
        #    values.  Covers all cases: top-level-only delta, SP-only delta,
        #    and mixed deltas where top-level takes precedence.
        self._sync_top_level_to_sp(self)

        return changed

    # -- from_mapping override -----------------------------------------------

    @classmethod
    def from_mapping(
        cls: type["OpenAIRealtimeLLMService.Settings"], settings: Mapping[str, Any]
    ) -> "OpenAIRealtimeLLMService.Settings":
        """Build a delta from a plain dict, routing SP keys into ``session_properties``.

        Keys that correspond to ``SessionProperties`` fields (except ``model``)
        are collected into a nested ``session_properties`` value.  ``model`` is
        always routed to the top-level field.  Unknown keys go to ``extra``.
        """
        # Determine which keys belong to our own dataclass fields.
        own_field_names = {f.name for f in dataclass_fields(cls)} - {"extra"}

        top: dict[str, Any] = {}
        sp_dict: dict[str, Any] = {}
        extra: dict[str, Any] = {}

        # Build the SP field set without instantiating (avoid __post_init__
        # cost for every from_mapping call).
        sp_keys = set(events.SessionProperties.model_fields.keys()) - {"model"}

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
class OpenAIRealtimeLLMService(LLMService[OpenAIRealtimeLLMAdapter]):
    """OpenAI Realtime LLM service providing real-time audio and text communication.

    Implements the OpenAI Realtime API with WebSocket communication for low-latency
    bidirectional audio and text interactions. Supports function calling, conversation
    management, and real-time transcription.

    Proposes turn boundaries from OpenAI's server-side VAD events, which the
    recommended external user turn strategies resolve into
    ``UserStartedSpeakingFrame`` / ``UserStoppedSpeakingFrame``, so pipeline
    processors that depend on those frames (RTVI client speech events,
    ``TurnTrackingObserver``, ``AudioBufferProcessor`` turn recording,
    ``UserIdleController``, user mute strategies, voicemail detector) work out
    of the box.
    ``LLMContextAggregatorPair`` auto-detects this realtime service and
    decouples context writes from those frames; see the
    ``examples/realtime/realtime-openai.py`` example.

    If you wire local VAD (``LLMUserAggregatorParams.vad_analyzer``) on
    top of this service, disable OpenAI's server-side turn detection
    first (``turn_detection=False``); otherwise both sources broadcast
    duplicate user-turn frames. See
    ``examples/realtime/realtime-openai-locally-driven-turns.py``.

    Context edits: the model answers from the provider's own conversation, so
    this service applies an ``LLMMessagesAppendFrame``, an
    ``LLMMessagesUpdateFrame`` or an ``LLMMessagesTransformFrame`` there as
    well as to the ``LLMContext``.
    ``docs/architecture/realtime-context-edits/README.md`` has the details for
    every realtime service.
    """

    Settings = OpenAIRealtimeLLMSettings
    _settings: Settings

    # Overriding the default adapter to use the OpenAIRealtimeLLMAdapter one.
    adapter_class = OpenAIRealtimeLLMAdapter

    def __init__(
        self,
        *,
        api_key: str,
        model: str | None = None,
        base_url: str = "wss://api.openai.com/v1/realtime",
        session_properties: events.SessionProperties | None = None,
        settings: Settings | None = None,
        start_audio_paused: bool = False,
        start_video_paused: bool = False,
        video_frame_detail: events.ImageDetail = "auto",
        user_audio_preroll_secs: float | None = None,
        **kwargs,
    ):
        """Initialize the OpenAI Realtime LLM service.

        Args:
            api_key: OpenAI API key for authentication.
            model: OpenAI model name.

                .. deprecated:: 0.0.105
                    Use ``settings=OpenAIRealtimeLLMService.Settings(model=...)`` instead.
                    Will be removed in 2.0.0.

                This is a connection-level parameter set via the WebSocket URL query
                parameter and cannot be changed during the session.
            base_url: WebSocket base URL for the realtime API.
                Defaults to "wss://api.openai.com/v1/realtime".
            session_properties: Configuration properties for the realtime session.
                If None, uses default SessionProperties.

                .. deprecated:: 0.0.105
                    Use ``settings=OpenAIRealtimeLLMService.Settings(session_properties=...)``
                    instead.
                    Will be removed in 2.0.0.

            settings: Runtime-updatable settings for this service.
            start_audio_paused: Whether to start with audio input paused. Defaults to False.
            start_video_paused: Whether to start with video input paused. Defaults to False.
            video_frame_detail: Detail level for video processing. Can be "auto", "low", or "high".
                This sets the image_detail parameter in the OpenAI Realtime API.
                "auto" lets the model decide, "low" is faster and uses fewer tokens,
                "high" provides more detail. Defaults to "auto".
            user_audio_preroll_secs: In manual turn-detection mode
                (``turn_detection=False``, locally-driven turns), how much recent
                audio to replay after an interruption clears the input audio
                buffer, so the speech onset isn't lost. Defaults to None:
                auto-sized to the upstream VAD's ``start_secs`` plus a small
                margin, falling back to ``DEFAULT_USER_AUDIO_PREROLL_SECS`` when
                no VAD is present. Auto-sizing assumes VAD drives turn starts
                (the default ``VADUserTurnStartStrategy``); set this explicitly
                if you use a non-VAD turn-start strategy. No effect when
                server-side turn detection is enabled.
            **kwargs: Additional arguments passed to parent LLMService.
        """
        # 1. Initialize default_settings with hardcoded defaults
        default_settings = self.Settings(
            model="gpt-realtime-2.1",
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
        if model is not None:
            self._warn_init_param_moved_to_settings("model", "model")
            default_settings.model = model

        if session_properties is not None:
            self._warn_init_param_moved_to_settings("session_properties", "session_properties")
            default_settings.session_properties = session_properties
            # Sync model/instructions from the deprecated SP arg to top-level,
            # but only if the deprecated `model` arg didn't already set it.
            if model is None and session_properties.model is not None:
                default_settings.model = session_properties.model
            if session_properties.instructions is not None:
                default_settings.system_instruction = session_properties.instructions

        # Sync top-level model back into session_properties
        self.Settings._sync_top_level_to_sp(default_settings)

        # 3. Apply settings delta (canonical API, always wins)
        if settings is not None:
            default_settings.apply_update(settings)

        self._omit_unsupported_input_audio_transcription_prompt(
            assert_given(default_settings.session_properties)
        )

        # Build WebSocket URL with model query parameter
        # Source: https://platform.openai.com/docs/guides/realtime-websocket
        full_url = f"{base_url}?model={default_settings.model}"
        super().__init__(
            base_url=full_url,
            settings=default_settings,
            **kwargs,
        )

        self.api_key = api_key
        self.base_url = full_url
        self._audio_input_paused = start_audio_paused
        self._video_input_paused = start_video_paused
        self._video_frame_detail: events.ImageDetail = video_frame_detail
        self._last_sent_time = 0
        self._websocket = None
        self._receive_task = None

        self._llm_needs_conversation_setup = True

        self._disconnecting = False
        self._api_session_ready = False
        self._run_llm_when_api_session_ready = False

        self._current_assistant_response = None
        self._current_audio_response = None

        self._resampler = create_stream_resampler()

        self._user_audio_preroll_buffer = bytearray()
        # When set, pins the pre-roll duration; otherwise auto-sized from the
        # upstream VAD's start_secs (see _handle_speech_control_params).
        self._user_audio_preroll_secs_override = user_audio_preroll_secs
        self._user_audio_preroll_secs = (
            user_audio_preroll_secs
            if user_audio_preroll_secs is not None
            else DEFAULT_USER_AUDIO_PREROLL_SECS
        )

        self._messages_added_manually = {}
        self._pending_function_calls = {}  # Track function calls by call_id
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
        # through the `_on_context_sync_*` handlers.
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
        # Whether we've already emitted the "stripping `reasoning`" warning
        # for this service instance. The Realtime API doesn't allow swapping
        # the model mid-session, so once is enough.
        self._reasoning_strip_warned = False

        self._register_event_handler("on_conversation_item_created")
        self._register_event_handler("on_conversation_item_updated")
        self._retrieve_conversation_item_futures = {}

    @staticmethod
    def _omit_unsupported_input_audio_transcription_prompt(
        session_properties: events.SessionProperties,
    ) -> bool:
        """Drop input transcription prompt settings unsupported by the selected model."""
        transcription = (
            session_properties.audio.input.transcription
            if session_properties.audio
            and session_properties.audio.input
            and session_properties.audio.input.transcription
            else None
        )
        if transcription and transcription.model == OPENAI_REALTIME_WHISPER_MODEL:
            if transcription.prompt:
                transcription.prompt = None
                logger.warning(
                    f"{OPENAI_REALTIME_WHISPER_MODEL} does not support the prompt "
                    "parameter; omitting prompt from OpenAI Realtime input audio "
                    "transcription settings."
                )
                return True
        return False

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

    def set_video_input_paused(self, paused: bool):
        """Set whether video input is paused.

        Args:
            paused: True to pause video input, False to resume.
        """
        self._video_input_paused = paused

    def set_video_frame_detail(self, detail: str):
        """Set the detail level for video processing.

        Args:
            detail: Detail level - "auto", "low", or "high".
        """
        valid_details = get_args(events.ImageDetail)
        if detail not in valid_details:
            logger.warning(f"Invalid video detail '{detail}', must be one of {valid_details}")
            return
        self._video_frame_detail = cast(events.ImageDetail, detail)

    def _is_modality_enabled(self, modality: str) -> bool:
        """Check if a specific modality is enabled, "text" or "audio"."""
        modalities = assert_given(self._settings.session_properties).output_modalities or [
            "audio",
            "text",
        ]
        return modality in modalities

    def _get_enabled_modalities(self) -> list[events.Modality]:
        """Get the list of enabled modalities."""
        modalities = assert_given(self._settings.session_properties).output_modalities or [
            "audio",
            "text",
        ]
        # API only supports single modality responses: either ["text"] or ["audio"]
        if "audio" in modalities:
            return ["audio"]
        return ["text"]

    async def retrieve_conversation_item(self, item_id: str):
        """Retrieve a conversation item by ID from the server.

        Args:
            item_id: The ID of the conversation item to retrieve.

        Returns:
            The retrieved conversation item.
        """
        future = self.get_event_loop().create_future()
        retrieval_in_flight = False
        if not self._retrieve_conversation_item_futures.get(item_id):
            self._retrieve_conversation_item_futures[item_id] = []
        else:
            retrieval_in_flight = True
        self._retrieve_conversation_item_futures[item_id].append(future)
        if not retrieval_in_flight:
            await self.send_client_event(
                # Set event_id to "rci_{item_id}" so that we can identify an
                # error later if the retrieval fails. We don't need a UUID
                # suffix to the event_id because we're ensuring only one
                # in-flight retrieval per item_id. (Note: "rci" = "retrieve
                # conversation item")
                events.ConversationItemRetrieveEvent(item_id=item_id, event_id=f"rci_{item_id}")
            )
        return await future

    #
    # standard AIService frame handling
    #

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the service and connect.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        await self._connect()

    async def cleanup(self):
        """Release realtime LLM resources at teardown."""
        await super().cleanup()
        await self._disconnect()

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
    # speech and interruption handling
    #

    def _is_turn_detection_disabled(self) -> bool:
        """Whether server-side turn detection is explicitly disabled.

        ``None`` and ``False`` are different. ``None`` means we're
        using OpenAI's built-in turn detection defaults (so server VAD
        is active); ``False`` is the opt-out that puts the service in
        manual mode.
        """
        session_properties = assert_given(self._settings.session_properties)
        return bool(
            session_properties.audio
            and session_properties.audio.input
            and session_properties.audio.input.turn_detection is False
        )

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
        # When turn_detection is disabled the server doesn't emit VAD events,
        # so there are no UserStarted/StoppedSpeakingFrame to drive external strategies.
        emits_turn_frames = not self._is_turn_detection_disabled()
        self._warn_if_realtime_service_emits_no_turn_frames(emits_turn_frames)
        return LLMServiceMetadataFrame(
            service_name=self.name,
            is_realtime_service=True,
            user_turn_strategies=ExternalUserTurnStrategies() if emits_turn_frames else None,
        )

    async def _handle_interruption(self):
        if self._is_turn_detection_disabled():
            await self.send_client_event(events.InputAudioBufferClearEvent())
            # The clear wipes the speech onset appended before local turn
            # detection fired this interruption; replay it so it isn't lost.
            await self._replay_user_audio_preroll()
            await self.send_client_event(events.ResponseCancelEvent())
        await self._truncate_current_audio_response()
        await self.stop_all_metrics()
        # Whatever the interrupted response was going to say is moot, and so is
        # a response owed behind it: the user's turn makes one of its own.
        self._response_create_owed = False
        if self._current_assistant_response:
            await self.push_frame(LLMFullResponseEndFrame())
            # Only push TTSStoppedFrame if audio modality is enabled
            if self._is_modality_enabled("audio"):
                await self.push_frame(TTSStoppedFrame())

    async def _handle_user_started_speaking(self, frame):
        pass

    async def _handle_user_stopped_speaking(self, frame):
        if self._is_turn_detection_disabled():
            await self.send_client_event(events.InputAudioBufferCommitEvent())
            await self.send_client_event(events.ResponseCreateEvent())

    async def _handle_bot_stopped_speaking(self):
        self._current_audio_response = None

    def _calculate_audio_duration_ms(
        self, total_bytes: int, sample_rate: int = OPENAI_SAMPLE_RATE, bytes_per_sample: int = 2
    ) -> int:
        """Calculate audio duration in milliseconds based on PCM audio parameters."""
        samples = total_bytes / bytes_per_sample
        duration_seconds = samples / sample_rate
        return int(duration_seconds * 1000)

    async def _truncate_current_audio_response(self):
        """Truncates the current audio response at the appropriate duration.

        Calculates the actual duration of the audio content and truncates at the shorter of
        either the wall clock time or the actual audio duration to prevent invalid truncation
        requests.
        """
        if not self._current_audio_response:
            return

        # if the bot is still speaking, truncate the last message
        try:
            current = self._current_audio_response
            self._current_audio_response = None

            # Calculate actual audio duration instead of using wall clock time
            audio_duration_ms = self._calculate_audio_duration_ms(current.total_size)

            # Use the shorter of wall clock time or actual audio duration
            elapsed_ms = int(time.time() * 1000 - current.start_time_ms)
            truncate_ms = min(elapsed_ms, audio_duration_ms)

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
            # Log warning and don't re-raise - allow session to continue
            logger.warning(f"Audio truncation failed (non-fatal): {e}")

    #
    # frame processing
    #
    # StartFrame, StopFrame, CancelFrame implemented in base class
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
        elif isinstance(frame, InputImageRawFrame):
            if not self._video_input_paused:
                await self._send_user_video(frame)
        elif isinstance(frame, InterruptionFrame):
            await self._handle_interruption()
        elif isinstance(frame, UserStartedSpeakingFrame):
            await self._handle_user_started_speaking(frame)
        elif isinstance(frame, UserStoppedSpeakingFrame):
            await self._handle_user_stopped_speaking(frame)
        elif isinstance(frame, BotStoppedSpeakingFrame):
            await self._handle_bot_stopped_speaking()
        elif isinstance(frame, SpeechControlParamsFrame):
            self._handle_speech_control_params(frame)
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

    async def _handle_context(self, context: LLMContext, direction: FrameDirection):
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
    # websocket communication
    #

    async def send_client_event(self, event: events.ClientEvent):
        """Send a client event to the OpenAI Realtime API.

        Args:
            event: The client event to send.
        """
        await self._ws_send(event.model_dump(exclude_none=True))

    async def _auth_headers(self) -> dict[str, str]:
        """Return the headers that authenticate the WebSocket connection."""
        return {"Authorization": f"Bearer {self.api_key}"}

    async def _connect(self):
        try:
            if self._websocket:
                # Here we assume that if we have a websocket, we are connected. We
                # handle disconnections in the send/recv code paths.
                return
            self._websocket = await websocket_connect(
                uri=self.base_url,
                additional_headers=await self._auth_headers(),
            )
            self._receive_task = self.create_task(self._receive_task_handler())
        except Exception as e:
            await self.push_error(error_msg=f"Error connecting: {e}", exception=e)
            self._websocket = None

    async def _disconnect(self):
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
            self._disconnecting = False
        except Exception as e:
            await self.push_error(error_msg=f"Error disconnecting: {e}", exception=e)

    async def _ws_send(self, realtime_message):
        try:
            if not self._disconnecting and self._websocket:
                await self._websocket.send(json.dumps(realtime_message))
        except Exception as e:
            if self._disconnecting or not self._websocket:
                # We're in the process of disconnecting.
                # (If not self._websocket, that could indicate that we
                # somehow *started* the websocket send attempt while we still
                # had a connection)
                return
            # In server-to-server contexts, a WebSocket error should be quite rare. Given how hard
            # it is to recover from a send-side error with proper state management, and that exponential
            # backoff for retries can have cost/stability implications for a service cluster, let's just
            # treat a send-side error as fatal.
            await self.push_error(error_msg=f"Error sending client event: {e}", exception=e)

    async def _update_settings(self, delta):
        """Apply a settings delta, sending a session update when needed."""
        changed = await super()._update_settings(delta)
        prompt_omitted = self._omit_unsupported_input_audio_transcription_prompt(
            assert_given(self._settings.session_properties)
        )
        handled = {"session_properties", "system_instruction"}
        handled_settings_changed = bool(changed.keys() & handled)
        if handled_settings_changed or prompt_omitted:
            await self._send_session_update()
        self._warn_unhandled_updated_settings(changed.keys() - handled)
        return changed

    # Substrings used to recognize reasoning-capable Realtime models. Substring
    # match (rather than exact equality) so date-versioned variants of the same
    # base model also match without code changes. Extend this tuple as OpenAI
    # ships more reasoning-capable Realtime models.
    _REASONING_CAPABLE_MODEL_SUBSTRINGS = ("gpt-realtime-2", "gpt-realtime-2.1")

    def _strip_unsupported_reasoning(
        self, settings: events.SessionProperties
    ) -> events.SessionProperties:
        """Drop ``reasoning`` from an outgoing session.update if the model can't use it.

        The server otherwise rejects the whole update and kills the session.
        Returns a copy when stripping; the user's stored config is preserved.
        """
        if settings.reasoning is None or not settings.model:
            return settings
        if any(s in settings.model for s in self._REASONING_CAPABLE_MODEL_SUBSTRINGS):
            return settings
        if not self._reasoning_strip_warned:
            logger.warning(
                f"{self} stripping `reasoning` from session.update: model={settings.model!r} "
                f"isn't a known reasoning-capable Realtime model."
            )
            self._reasoning_strip_warned = True
        return settings.model_copy(update={"reasoning": None})

    async def _send_session_update(self):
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
            settings.tools = cast(list[Any], llm_invocation_params["tools"])
        else:
            # No context yet: the init-provided tools; built-in tools ride along.
            settings.tools = cast(list[Any], adapter.from_standard_tools(settings.tools))

        outgoing = self._strip_unsupported_reasoning(settings)

        await self.send_client_event(events.SessionUpdateEvent(session=outgoing))

    #
    # inbound server event handling
    # https://platform.openai.com/docs/api-reference/realtime-server-events
    #

    async def _receive_task_handler(self):
        assert self._websocket is not None

        async for message in self._websocket:
            evt = events.parse_server_event(message)
            if evt is None:
                continue
            if evt.type == "session.created":
                await self._handle_evt_session_created(evt)
            elif evt.type == "session.updated":
                await self._handle_evt_session_updated(evt)
            elif evt.type == "response.created":
                await self._handle_evt_response_created(evt)
            elif evt.type == "response.output_audio.delta":
                await self._handle_evt_audio_delta(evt)
            elif evt.type == "conversation.item.added":
                await self._handle_evt_conversation_item_added(evt)
            elif evt.type == "conversation.item.done":
                await self._handle_evt_conversation_item_done(evt)
            elif evt.type == "conversation.item.input_audio_transcription.delta":
                await self._handle_evt_input_audio_transcription_delta(evt)
            elif evt.type == "conversation.item.input_audio_transcription.completed":
                await self.handle_evt_input_audio_transcription_completed(evt)
            elif evt.type == "conversation.item.retrieved":
                await self._handle_conversation_item_retrieved(evt)
            elif evt.type == "response.done":
                await self._handle_evt_response_done(evt)
            elif evt.type == "input_audio_buffer.speech_started":
                await self._handle_evt_speech_started(evt)
            elif evt.type == "input_audio_buffer.speech_stopped":
                await self._handle_evt_speech_stopped(evt)
            elif evt.type == "response.output_text.delta":
                await self._handle_evt_text_delta(evt)
            elif evt.type == "response.output_audio_transcript.delta":
                await self._handle_evt_audio_transcript_delta(evt)
            elif evt.type == "response.function_call_arguments.done":
                await self._handle_evt_function_call_arguments_done(evt)
            elif evt.type == "error":
                if not await self._maybe_handle_evt_retrieve_conversation_item_error(evt):
                    if evt.error.code in (
                        "response_cancel_not_active",
                        "conversation_already_has_active_response",
                    ):
                        logger.debug(f"{self} {evt.error.message}")
                    elif evt.error.code in (
                        "item_delete_invalid_item_id",
                        "item_create_invalid_previous_item_id",
                    ):
                        # The API refused one change to the conversation, and
                        # the session carries on.
                        logger.warning(f"{self} {evt.error.message}")
                    else:
                        await self._handle_evt_error(evt)
                        # errors are fatal, so exit the receive loop
                        return

    @traced_openai_realtime(operation="llm_setup")
    async def _handle_evt_session_created(self, evt):
        # session.created is received right after connecting. Send a message
        # to configure the session properties.
        await self._send_session_update()

    async def _handle_evt_session_updated(self, evt):
        # If this is our first context frame, run the LLM
        self._api_session_ready = True
        # Now that we've configured the session, we can run the LLM if we need to.
        if self._run_llm_when_api_session_ready:
            self._run_llm_when_api_session_ready = False
            await self._create_response()

    async def _handle_evt_audio_delta(self, evt):
        # note: ttfb is faster by 1/2 RTT than ttfb as measured for other services, since we're getting
        # this event from the server
        await self.stop_ttfb_metrics()

        if not self._current_audio_response:
            # First delta of a new assistant turn.
            self._current_audio_response = CurrentAudioResponse(
                item_id=evt.item_id,
                content_index=evt.content_index,
                start_time_ms=int(time.time() * 1000),
                response_id=evt.response_id,
            )
            await self.push_frame(TTSStartedFrame())
        elif self._current_audio_response.item_id != evt.item_id:
            # A response can contain multiple output items (observed with
            # gpt-realtime-2 on long replies). Deltas arrive in playback order
            # across items, so we treat them as one continuous TTS turn:
            # advance the tracked item in place without emitting another
            # TTSStartedFrame. Reset total_size so truncation math reflects the
            # current item only (last-item-wins, matching openai-agents-python).
            logger.debug(
                f"{self} advancing to next audio output item "
                f"(prev item_id={self._current_audio_response.item_id} -> "
                f"new item_id={evt.item_id} response_id={evt.response_id} "
                f"output_index={evt.output_index} content_index={evt.content_index})"
            )
            self._current_audio_response.item_id = evt.item_id
            self._current_audio_response.content_index = evt.content_index
            self._current_audio_response.response_id = evt.response_id
            self._current_audio_response.start_time_ms = int(time.time() * 1000)
            self._current_audio_response.total_size = 0

        audio = base64.b64decode(evt.delta)
        self._current_audio_response.total_size += len(audio)
        frame = TTSAudioRawFrame(
            audio=audio,
            sample_rate=OPENAI_SAMPLE_RATE,
            num_channels=1,
        )
        await self.push_frame(frame)

    async def _handle_evt_conversation_item_added(self, evt):
        """Handle conversation.item.added event - item is added but may still be processing."""
        # A function call the model makes. One the service set the conversation
        # up with is recorded there.
        if evt.item.type == "function_call" and evt.item.id not in self._messages_added_manually:
            self._context_sync.record_function_call_provider_item(evt.item.id, evt.item.call_id)
            # Track this function call for when arguments are completed
            # Only add if not already tracked (prevent duplicates)
            if evt.item.call_id not in self._pending_function_calls:
                self._pending_function_calls[evt.item.call_id] = evt.item
            else:
                logger.warning(f"Function call {evt.item.call_id} already tracked, skipping")

        await self._call_event_handler("on_conversation_item_created", evt.item.id, evt.item)

        # This will get sent from the server every time a new "message" is added
        # to the server's conversation state, whether we create it via the API
        # or the server creates it from LLM output.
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

    async def _handle_evt_conversation_item_done(self, evt):
        """Handle conversation.item.done event - item is fully completed."""
        await self._call_event_handler("on_conversation_item_updated", evt.item.id, evt.item)
        # The item is now fully processed and ready
        # For now, no additional logic needed beyond the event handler call

    async def _handle_evt_input_audio_transcription_delta(self, evt):
        await self.push_frame(
            # no way to get a language code?
            InterimTranscriptionFrame(evt.delta, "", time_now_iso8601(), result=evt),
            direction=FrameDirection.UPSTREAM,
        )

    async def handle_evt_input_audio_transcription_completed(self, evt):
        """Handle completion of input audio transcription.

        Args:
            evt: The transcription completed event.
        """
        await self._call_event_handler("on_conversation_item_updated", evt.item_id, None)

        # no way to get a language code?
        frame = TranscriptionFrame(evt.transcript, "", time_now_iso8601(), result=evt)
        frame.realtime_provider_item_id = evt.item_id
        await self.push_frame(frame, FrameDirection.UPSTREAM)

    async def _handle_conversation_item_retrieved(self, evt: events.ConversationItemRetrieved):
        futures = self._retrieve_conversation_item_futures.pop(evt.item.id, None)
        if futures:
            for future in futures:
                future.set_result(evt.item)

    async def _handle_evt_response_created(self, evt):
        """Note the response, which takes in everything delivered before it."""
        self._response_active = True
        self._context_sync.response_started()

    async def _handle_evt_response_done(self, evt):
        # todo: figure out whether there's anything we need to do for "cancelled" events
        # usage metrics
        usage = evt.response.usage
        if usage is not None:
            input_details = usage.input_token_details
            output_details = usage.output_token_details
            cached_details = input_details.cached_tokens_details if input_details else None
            cached_audio_tokens = cached_details.audio_tokens if cached_details else None
            tokens = LLMTokenUsage(
                prompt_tokens=usage.input_tokens or 0,
                completion_tokens=usage.output_tokens or 0,
                total_tokens=usage.total_tokens or 0,
                cache_read_input_tokens=input_details.cached_tokens if input_details else None,
                input_audio_tokens=input_details.audio_tokens if input_details else None,
                output_audio_tokens=output_details.audio_tokens if output_details else None,
                cache_read_input_audio_tokens=cached_audio_tokens,
            )
            await self.start_llm_usage_metrics(tokens)
        await self.stop_processing_metrics()
        # Push TTSStoppedFrame here (rather than on each per-item
        # response.output_audio.done) so that a response containing multiple
        # output items still emits exactly one bracketing TTSStartedFrame /
        # TTSStoppedFrame pair around the audio. In practice gpt-realtime-2's
        # audio.done events arrive batched within a few milliseconds of
        # response.done, so this is effectively coincident with end-of-audio.
        # The strictly-sequential variant (audio.done A before item B begins)
        # is theoretical — we haven't observed it — but this placement handles
        # it too: per-item gating would otherwise emit Stopped/Started/Stopped.
        if self._current_audio_response is not None:
            await self.push_frame(TTSStoppedFrame())
        await self.push_frame(LLMFullResponseEndFrame())
        self._current_assistant_response = None
        self._response_active = False
        # A response asked for while this one was running is owed now, unless
        # this one took in what it was for.
        if self._response_create_owed:
            self._response_create_owed = False
            if self._context_sync.has_unanswered_content:
                await self._create_response()
        # error handling
        if evt.response.status == "failed":
            error = (evt.response.status_details or {}).get("error") or {}
            await self.push_error(error_msg=error.get("message") or "Response failed")
            return
        # response content
        for item in evt.response.output or []:
            await self._call_event_handler("on_conversation_item_updated", item.id, item)

    async def _handle_evt_text_delta(self, evt):
        # We receive text deltas (as opposed to audio transcript deltas) when
        # the output modality is "text"
        if evt.delta:
            frame = LLMTextFrame(evt.delta)
            frame.realtime_provider_item_id = evt.item_id
            await self.push_frame(frame)

    async def _handle_evt_audio_transcript_delta(self, evt):
        # We receive audio transcript deltas (as opposed to text deltas) when
        # the output modality is "audio" (the default)
        if evt.delta:
            await self._push_output_transcript_text_frames(evt.delta, evt.item_id)

    async def _push_output_transcript_text_frames(self, text: str, item_id: str):
        # In a typical "cascade" LLM + TTS setup, LLMTextFrames would not
        # proceed beyond the TTS service. Therefore, since a speech-to-speech
        # service like OpenAI Realtime combines both LLM and TTS functionality,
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
        """Handle completion of function call arguments.

        Args:
            evt: The response.function_call_arguments.done event.
        """
        # Process the function call immediately when arguments are complete
        # This is needed because function calls might not trigger response.done
        try:
            # Parse the arguments
            args = json.loads(evt.arguments)

            # Get the function call item we tracked earlier
            function_call_item = self._pending_function_calls.get(evt.call_id)
            if function_call_item:
                # Remove from pending calls FIRST to prevent duplicate processing
                del self._pending_function_calls[evt.call_id]

                # The API is waiting on this call now, so its id can be answered
                # with a function_call_output.
                self._open_function_calls.add(evt.call_id)

                # Create the function call and process it
                function_calls = [
                    FunctionCallFromLLM(
                        context=self._context,
                        tool_call_id=evt.call_id,
                        function_name=function_call_item.name,
                        arguments=args,
                    )
                ]

                await self.run_function_calls(function_calls)
                logger.debug(f"Processed function call: {function_call_item.name}")
            else:
                logger.warning(f"No tracked function call found for call_id: {evt.call_id}")
                logger.warning(
                    f"Available pending calls: {list(self._pending_function_calls.keys())}"
                )

        except Exception as e:
            logger.error(f"Failed to process function call arguments: {e}")

    async def _handle_evt_speech_started(self, evt):
        # Note: this event is not received when turn detection is disabled,
        # which is good: in that case, local turn detection is responsible for
        # this work.
        self._response_create_owed = False
        await self._truncate_current_audio_response()
        await self.broadcast_frame(ProposedUserStartedSpeakingFrame)

    async def _handle_evt_speech_stopped(self, evt):
        # Note: this event is not received when turn detection is disabled,
        # which is good: in that case, local turn detection is responsible for
        # this work.
        await self.start_ttfb_metrics()
        await self.start_processing_metrics()
        await self.broadcast_frame(ProposedUserStoppedSpeakingFrame)

    async def _maybe_handle_evt_retrieve_conversation_item_error(self, evt: events.ErrorEvent):
        """Maybe handle an error event related to retrieving a conversation item.

        If the given error event is an error retrieving a conversation item:

        - set an exception on the future that retrieve_conversation_item() is waiting on
        - return true
        Otherwise:
        - return false
        """
        if evt.error.code == "item_retrieve_invalid_item_id":
            assert evt.error.event_id is not None
            item_id = evt.error.event_id.split("_", 1)[1]  # event_id is of the form "rci_{item_id}"
            futures = self._retrieve_conversation_item_futures.pop(item_id, None)
            if futures:
                for future in futures:
                    future.set_exception(Exception(evt.error.message))
            return True
        return False

    async def _handle_evt_error(self, evt):
        # Errors are fatal to this connection. Send an ErrorFrame.
        await self.push_error(error_msg=f"Error: {evt}")

    #
    # state and client events for the current conversation
    # https://platform.openai.com/docs/api-reference/realtime-client-events
    #

    async def reset_conversation(self):
        """Reset the conversation by disconnecting and reconnecting.

        This is the safest way to start a new conversation. Note that this will
        fail if called from the receive task.
        """
        logger.debug("Resetting conversation")
        await self._disconnect()

        # Prepare to setup server-side conversation from local context again
        self._llm_needs_conversation_setup = True
        await self._context_sync.settle_context_function_calls(send_new_results=False)

        await self._connect()

    async def _send_context_items(self, context: LLMContext):
        """Set the conversation up with an item for each of a context's messages.

        The context sync is told which message, or which function call, each
        item stands for.
        """
        params = await self.get_llm_adapter().get_llm_invocation_params(context)
        for item, message in zip(params["messages"], params["item_messages"]):
            await self._send_context_item(item, message)
        self._context_sync.conversation_set_up()

    async def _create_response(self):
        if not self._api_session_ready:
            self._run_llm_when_api_session_ready = True
            return

        if self._response_active:
            # The API refuses a second response while one is running. Hold this
            # one for response.done rather than losing it to that error.
            logger.debug("Response already active — holding the next one until it is done")
            self._response_create_owed = True
            return

        # Configure the LLM for this session if needed
        if self._llm_needs_conversation_setup:
            context = self._context_sync.current_context
            assert context is not None
            self._log_llm_conversation_setup(context)

            await self._send_context_items(context)

            # Send new settings if needed
            await self._send_session_update()

            # We're done configuring the LLM for this session
            self._llm_needs_conversation_setup = False

        logger.debug("Creating response")
        # Active from the moment the create is sent, not from response.created: a
        # second create in between would be refused by the API.
        self._response_active = True

        await self.push_frame(LLMFullResponseStartFrame())
        await self.start_processing_metrics()
        await self.start_ttfb_metrics()
        await self.send_client_event(
            events.ResponseCreateEvent(
                response=events.ResponseProperties(output_modalities=self._get_enabled_modalities())
            )
        )

    def _handle_speech_control_params(self, frame: SpeechControlParamsFrame):
        """Auto-size the pre-roll from the upstream VAD's start_secs.

        ``VADController`` broadcasts the current ``VADParams`` at pipeline start
        (and on any runtime change), so the pre-roll tracks ``start_secs`` — the
        leading speech local turn detection consumes before confirming the turn
        — plus a margin.

        This assumes VAD drives turn starts (the default
        ``VADUserTurnStartStrategy``). With a non-VAD turn-start strategy the
        onset-to-turn-start gap isn't governed by ``start_secs``; in that case
        the developer should pin a pre-roll duration via
        ``user_audio_preroll_secs`` (which short-circuits this).

        This mechanism is harmless when server-side turn detection is enabled
        (the buffer is simply unused).
        """
        if self._user_audio_preroll_secs_override is not None:
            return
        if frame.vad_params is not None:
            self._user_audio_preroll_secs = (
                frame.vad_params.start_secs + AUTOSIZED_USER_AUDIO_PREROLL_MARGIN_SECS
            )

    async def _send_user_audio(self, frame: InputAudioRawFrame):
        # The session's input format is PCM at a fixed 24 kHz.
        audio = frame.audio
        if frame.sample_rate != OPENAI_SAMPLE_RATE:
            audio = await self._resampler.resample(audio, frame.sample_rate, OPENAI_SAMPLE_RATE)
        if not audio:
            return
        payload = base64.b64encode(audio).decode("utf-8")
        await self.send_client_event(events.InputAudioBufferAppendEvent(audio=payload))

        # In manual turn-detection mode, keep a rolling pre-roll buffer of the
        # most recent audio so _handle_interruption can replay the speech onset
        # after clearing the input buffer. (Server-side turn detection never
        # clears it, so no buffer is needed.)
        if self._is_turn_detection_disabled():
            self._user_audio_preroll_buffer.extend(audio)
            preroll_len = int(
                OPENAI_SAMPLE_RATE * frame.num_channels * 2 * self._user_audio_preroll_secs
            )
            self._user_audio_preroll_buffer = self._user_audio_preroll_buffer[-preroll_len:]

    async def _replay_user_audio_preroll(self):
        """Re-append the buffered pre-roll audio to the input buffer.

        Called right after ``InputAudioBufferClearEvent`` so the speech onset
        (appended before local turn detection fired the interruption) survives
        the clear. The buffer is left intact — it's a rolling window, so a later
        interruption can restore the onset again.
        """
        if not self._user_audio_preroll_buffer:
            return
        payload = base64.b64encode(bytes(self._user_audio_preroll_buffer)).decode("utf-8")
        await self.send_client_event(events.InputAudioBufferAppendEvent(audio=payload))

    async def _send_user_video(self, frame: InputImageRawFrame):
        """Send user video frame to OpenAI Realtime API.

        Args:
            frame: The InputImageRawFrame to send.
        """
        if self._video_input_paused or self._disconnecting or not self._websocket:
            return

        now = time.time()
        if now - self._last_sent_time < 1:
            return  # Ignore if less than 1 second has passed

        self._last_sent_time = now  # Update last sent time
        logger.trace(f"Sending video frame to OpenAI Realtime: {frame}")

        # Convert video frame to JPEG format and encode as base64
        buffer = io.BytesIO()
        assert frame.format is not None
        Image.frombytes(frame.format, frame.size, frame.image).save(buffer, format="JPEG")
        data = base64.b64encode(buffer.getvalue()).decode("utf-8")

        # Create data URI for the video frame
        data_uri = f"data:image/jpeg;base64,{data}"

        # Create a conversation item with the video frame
        item = events.ConversationItem(
            type="message",
            role="user",
            content=[
                events.ItemContent(
                    type="input_image",
                    image_url=data_uri,
                    detail=self._video_frame_detail,
                )
            ],
        )

        # Send the conversation item
        try:
            await self.send_client_event(events.ConversationItemCreateEvent(item=item))
        except Exception as e:
            await self.push_error(error_msg=f"Send error: {e}")

    async def _send_tool_result(self, tool_call_id: str, result: str | None):
        logger.debug(f"Sending tool result to OpenAI Realtime for tool_call_id={tool_call_id}")
        self._open_function_calls.discard(tool_call_id)
        item = events.ConversationItem(
            type="function_call_output",
            call_id=tool_call_id,
            output=result,
        )
        await self.send_client_event(events.ConversationItemCreateEvent(item=item))
        self._context_sync.record_function_call_provider_item(item.id, tool_call_id)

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
        item = self.get_llm_adapter().message_item(cast(str, message.get("content", "")), "system")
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
