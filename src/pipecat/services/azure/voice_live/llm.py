#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Azure Voice Live LLM service implementation with WebSocket support.

Based on Azure's Voice Live API documentation:
https://learn.microsoft.com/en-us/azure/ai-services/speech-service/voice-live
"""

import base64
import json
import re
import time
import urllib.parse
from collections.abc import Mapping
from dataclasses import dataclass, field
from dataclasses import fields as dataclass_fields
from typing import Any, Self, cast

from loguru import logger
from typing_extensions import override
from websockets.asyncio.client import connect as websocket_connect
from websockets.exceptions import ConnectionClosed

from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.adapters.llm.services.azure_voice_live_adapter import AzureVoiceLiveLLMAdapter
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
    LLMServiceKind,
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
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.azure.common import AzureTokenProvider
from pipecat.services.llm_service import FunctionCallFromLLM, LLMService
from pipecat.services.realtime_context_sync import RealtimeContextSync
from pipecat.services.settings import LLMSettings
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.tracing.service_decorators import traced_realtime_llm
from pipecat.utils.types import NOT_GIVEN, NotGiven, assert_given, is_given

from . import events

DEFAULT_MODEL = "gpt-4o-mini"
"""Model backing the session when the settings name none."""

DEFAULT_API_VERSION = "2026-07-15"
"""Voice Live API version this service speaks."""

_MODELS_THAT_INSERT_ITEMS_IN_PLACE = frozenset(
    {"gpt-realtime", "gpt-realtime-mini", "gpt-realtime-1.5"}
)
"""Models with which the API puts a new conversation item at the place the request names.

With any other model the API adds the item at the end of the conversation,
whatever place the request names.
"""

# Output sample rate implied by each PCM output format Voice Live offers.
_OUTPUT_FORMAT_SAMPLE_RATES: dict[int, events.OutputAudioFormat] = {
    8000: "pcm16_8000hz",
    16000: "pcm16_16000hz",
    24000: "pcm16",
}

# With manual turn detection, the interruption that opens a caller's turn clears
# the input buffer after the speech onset was already sent, so the most recent
# audio is replayed. It covers the local VAD's `start_secs` plus a margin once
# the VAD's parameters arrive.
_DEFAULT_USER_AUDIO_PREROLL_SECS = 0.5
_USER_AUDIO_PREROLL_MARGIN_SECS = 0.3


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
class AzureVoiceLiveLLMSettings(LLMSettings):
    """Settings for AzureVoiceLiveLLMService.

    Parameters:
        session_properties: Voice Live session properties (voice, turn
            detection, transcription, tools, etc.). ``model`` and
            ``instructions`` are synced bidirectionally with the top-level
            ``model`` and ``system_instruction`` fields; a top-level
            ``temperature`` is copied into it.
    """

    session_properties: events.SessionProperties | NotGiven = field(
        default_factory=lambda: NOT_GIVEN
    )

    # -- Bidirectional sync helpers ------------------------------------------

    @staticmethod
    def _sync_top_level_to_sp(settings: "AzureVoiceLiveLLMService.Settings"):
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
        stored SP wholesale. Top-level field values always take precedence over
        conflicting SP values.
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
        cls: type["AzureVoiceLiveLLMService.Settings"], settings: Mapping[str, Any]
    ) -> "AzureVoiceLiveLLMService.Settings":
        """Build a delta from a plain dict, routing SP keys into ``session_properties``.

        Keys that correspond to ``SessionProperties`` fields are collected into
        a nested ``session_properties`` value. ``model`` is always routed to the
        top-level field. Unknown keys go to ``extra``.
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


# Error codes that are expected during normal turn-taking, logged at debug.
_EXPECTED_ERROR_CODES = {
    "response_cancel_not_active",
    "conversation_already_has_active_response",
    # With `auto_truncate`, Voice Live truncates an interrupted item itself
    # before this service's truncation arrives.
    "item_already_truncated",
}


@traced_realtime_llm
class AzureVoiceLiveLLMService(LLMService[AzureVoiceLiveLLMAdapter]):
    """Azure Voice Live LLM service for real-time audio and text communication.

    Implements Azure's Voice Live API over WebSocket for low-latency
    bidirectional audio. Voice Live combines speech recognition, a generative
    model and Azure text to speech behind a single realtime session, and adds
    noise suppression, echo cancellation and semantic end-of-turn detection.

    Supports function calling, conversation management and real-time
    transcription.

    Proposes turn boundaries from Voice Live's server-side VAD events, which the
    recommended external user turn strategies resolve into
    ``UserStartedSpeakingFrame`` / ``UserStoppedSpeakingFrame``.
    ``LLMContextAggregatorPair`` auto-detects this realtime service and
    decouples context writes from those frames. To drive turns from local VAD
    (``LLMUserAggregatorParams.vad_analyzer``) instead, disable Voice Live's
    server-side turn detection by passing ``turn_detection=None`` in
    ``session_properties`` (manual mode): while it stays on, the strategies this
    service recommends replace the ones the analyzer installs, leaving the
    analyzer with no say in turn-taking.

    Azure's own Realtime deployments are a different product served by
    :class:`~pipecat.services.azure.realtime.llm.AzureRealtimeLLMService`; the
    two speak different event names and are not interchangeable.

    Context edits: the model answers from the provider's own conversation, so
    this service applies an ``LLMMessagesAppendFrame``, an
    ``LLMMessagesUpdateFrame`` or an ``LLMMessagesTransformFrame`` there as
    well as to the ``LLMContext``. With some models, an update or a transform
    that adds a message anywhere but the end changes the ``LLMContext`` only.
    ``docs/architecture/realtime-context-edits/README.md`` has the details for
    every realtime service.

    Example::

        llm = AzureVoiceLiveLLMService(
            api_key=os.getenv("AZURE_VOICE_LIVE_API_KEY"),
            endpoint=os.getenv("AZURE_VOICE_LIVE_ENDPOINT"),
            settings=AzureVoiceLiveLLMService.Settings(model="gpt-4o-mini"),
        )

    For full control over session properties (note: ``session_properties``
    **replaces** all defaults, so provide a complete config)::

        from pipecat.services.azure.voice_live.events import (
            AzureStandardVoice,
            InputAudioNoiseReduction,
            InputAudioTranscription,
            SessionProperties,
            TurnDetection,
        )

        llm = AzureVoiceLiveLLMService(
            api_key=os.getenv("AZURE_VOICE_LIVE_API_KEY"),
            endpoint=os.getenv("AZURE_VOICE_LIVE_ENDPOINT"),
            settings=AzureVoiceLiveLLMService.Settings(
                session_properties=SessionProperties(
                    modalities=["text", "audio"],
                    voice=AzureStandardVoice(name="en-US-Ava:DragonHDLatestNeural"),
                    turn_detection=TurnDetection(
                        type="azure_semantic_vad",
                        silence_duration_ms=500,
                        remove_filler_words=True,
                    ),
                    input_audio_transcription=InputAudioTranscription(model="azure-speech"),
                    input_audio_noise_reduction=InputAudioNoiseReduction(),
                ),
            ),
        )
    """

    Settings = AzureVoiceLiveLLMSettings
    _settings: Settings

    adapter_class = AzureVoiceLiveLLMAdapter

    def __init__(
        self,
        *,
        endpoint: str,
        api_key: str | None = None,
        token_provider: AzureTokenProvider | None = None,
        api_version: str = DEFAULT_API_VERSION,
        settings: Settings | None = None,
        start_audio_paused: bool = False,
        **kwargs,
    ):
        """Initialize the Azure Voice Live LLM service.

        Args:
            endpoint: Voice Live endpoint for the Foundry resource. Accepts the
                resource endpoint as shown in the Azure portal
                (``https://<resource>.services.ai.azure.com``) or a full
                WebSocket URL; the scheme and ``/voice-live/realtime`` path are
                filled in when absent.
            api_key: API key for the resource. Required unless
                ``token_provider`` is given.
            token_provider: Async callable supplying a Microsoft Entra ID bearer
                token, used instead of ``api_key`` when given. Build one with
                :func:`azure.identity.aio.get_bearer_token_provider` and the
                ``https://ai.azure.com/.default`` scope.
            api_version: Voice Live API version to request.
            settings: Runtime-updatable settings. ``model`` defaults to
                "gpt-4o-mini" and is sent as a query parameter on the
                connection, so it is fixed for the session. The default voice
                is "en-US-Ava:DragonHDLatestNeural", except for
                ``azure-realtime``, which picks one of its own native voices.
                When ``session_properties`` is provided, it **replaces** all
                defaults wholesale — provide a complete ``SessionProperties``
                in that case.
            start_audio_paused: Whether to start with audio input paused.
            **kwargs: Additional arguments passed to parent LLMService.

        Raises:
            ValueError: If neither ``api_key`` nor ``token_provider`` is given.
        """
        if api_key is None and token_provider is None:
            raise ValueError("Either `api_key` or `token_provider` is required.")

        default_voice = events.AzureStandardVoice(name="en-US-Ava:DragonHDLatestNeural")

        default_settings = self.Settings(
            model=DEFAULT_MODEL,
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
                modalities=["text", "audio"],
                voice=default_voice,
                turn_detection=events.TurnDetection(type="azure_semantic_vad"),
                input_audio_transcription=events.InputAudioTranscription(model="azure-speech"),
                input_audio_noise_reduction=events.InputAudioNoiseReduction(),
            ),
        )

        self.Settings._sync_top_level_to_sp(default_settings)

        if settings is not None:
            default_settings.apply_update(settings)

        # `azure-realtime` rejects Azure standard voices, and chooses one of its
        # native voices when the session names none.
        props = default_settings.session_properties
        if (
            is_given(props)
            and props.voice is default_voice
            and str(default_settings.model).startswith("azure-realtime")
        ):
            props.voice = None

        base_url = self._build_base_url(endpoint)

        super().__init__(
            base_url=base_url,
            settings=default_settings,
            **kwargs,
        )

        self.api_key = api_key
        self.base_url = base_url
        self._token_provider = token_provider
        self._api_version = api_version
        # The connection URL selects the model, so it is fixed for the session.
        self._model = assert_given(self._settings.model) or DEFAULT_MODEL
        self._warn_if_caller_is_not_transcribed()

        self._audio_input_paused = start_audio_paused
        self._audio_send_logged = False
        self._interim_transcription_text = ""
        self._websocket = None
        self._receive_task = None

        self._input_sample_rate: int | None = None
        self._output_sample_rate: int | None = None

        self._llm_needs_conversation_setup = True

        self._disconnecting = False
        self._api_session_ready = False
        self._run_llm_when_api_session_ready = False
        self._response_in_flight = False
        self._response_request_event_id: str | None = None
        self._run_llm_when_response_done = False
        self._current_response_id: str | None = None
        self._interrupted_response_id: str | None = None
        self._cancel_announced_response = False

        self._current_assistant_response = None
        self._current_audio_response: CurrentAudioResponse | None = None
        self._tts_started = False
        self._user_audio_preroll = bytearray()
        self._user_audio_preroll_secs = _DEFAULT_USER_AUDIO_PREROLL_SECS

        self._pending_function_calls = {}
        # Calls the API is waiting on, by call_id: only these can be answered
        # with a function_call_output. Cleared on disconnect, since the model
        # made none of the calls a new session's conversation is set up with.
        self._open_function_calls: set[str] = set()
        self._messages_added_manually = {}
        # Keeps the API's conversation in sync with appended messages, function
        # call results and the changes of an update or a transform as their
        # frames pass, and says when the assistant aggregator wants a response.
        # It asks this service to act through the `_on_context_sync_*` handlers.
        self._context_sync = RealtimeContextSync(service_name=self.name)
        self._context_sync.add_event_handler("on_seed_session", self._on_context_sync_seed_session)
        self._context_sync.add_event_handler(
            "on_append_messages", self._on_context_sync_append_messages
        )
        self._context_sync.add_event_handler(
            "on_send_function_call_result", self._on_context_sync_send_function_call_result
        )
        self._context_sync.add_event_handler(
            "on_cancel_function_call", self._on_context_sync_cancel_function_call
        )
        self._context_sync.add_event_handler(
            "on_request_response", self._on_context_sync_request_response
        )
        self._context_sync.add_event_handler(
            "on_delete_provider_item", self._on_context_sync_delete_provider_item
        )
        # With a model that adds every new item at the end of the conversation,
        # the service handles no `on_insert_message`, and the context sync
        # hands it the messages an update or a transform adds at the end as
        # appended ones.
        if self._model in _MODELS_THAT_INSERT_ITEMS_IN_PLACE:
            self._context_sync.add_event_handler(
                "on_insert_message", self._on_context_sync_insert_message
            )

        self._register_event_handler("on_conversation_item_created")
        self._register_event_handler("on_conversation_item_updated")

    @staticmethod
    def _build_base_url(endpoint: str) -> str:
        """Normalize a portal endpoint or full URL into a Voice Live WebSocket URL."""
        url = re.sub(
            r"^(?:https?|wss?)://", "wss://", endpoint.strip(), flags=re.IGNORECASE
        ).rstrip("/")
        if not url.startswith("wss://"):
            url = f"wss://{url}"
        if "/voice-live/realtime" not in url:
            url = f"{url}/voice-live/realtime"
        return url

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
            paused: Whether to pause audio input.
        """
        self._audio_input_paused = paused

    def _get_output_sample_rate(self) -> int:
        """Sample rate of the audio Voice Live returns."""
        return self._output_sample_rate or 24000

    def _is_manual_turn_detection(self) -> bool:
        """Whether the caller drives turn boundaries instead of Voice Live.

        Leaving ``turn_detection`` unset keeps Voice Live's own defaults, which
        run server-side VAD; only an explicit None or False opts out. That is
        the same distinction :class:`~.events.SessionUpdateEvent` makes when it
        decides whether to send the disabling null.
        """
        props = self._settings.session_properties
        if not is_given(props):
            return False
        return "turn_detection" in props.model_fields_set and not props.turn_detection

    def service_metadata_frame(self) -> LLMServiceMetadataFrame:
        """Describe this service to the rest of the pipeline."""
        emits_turn_frames = not self._is_manual_turn_detection()
        self._warn_if_realtime_service_emits_no_turn_frames(emits_turn_frames)
        return LLMServiceMetadataFrame(
            service_name=self.name,
            kind=LLMServiceKind.REALTIME,
            user_turn_strategies=ExternalUserTurnStrategies() if emits_turn_frames else None,
        )

    async def _handle_interruption(self):
        """Handle user interruption of assistant speech.

        Voice Live cancels the response itself only for a barge-in its server
        VAD detects, so any other interruption (manual turns, typed input, the
        application) cancels it here. A cancelled response keeps streaming what
        it already generated until ``response.done``; that output is dropped.
        In manual mode the input buffer is cleared as well, and the most recent
        audio replayed so the caller's speech onset survives the clear.
        """
        if self._is_manual_turn_detection():
            await self.send_client_event(events.InputAudioBufferClearEvent())
            if self._user_audio_preroll:
                payload = base64.b64encode(bytes(self._user_audio_preroll)).decode("utf-8")
                await self.send_client_event(events.InputAudioBufferAppendEvent(audio=payload))

        if self._response_in_flight:
            await self.send_client_event(events.ResponseCancelEvent())
            if self._current_response_id:
                self._interrupted_response_id = self._current_response_id
            else:
                # Asked for but not announced yet; its id arrives with
                # response.created.
                self._cancel_announced_response = True

        await self._truncate_current_audio_response()
        await self.stop_all_metrics()

        if self._current_assistant_response:
            # The cancelled response still reports response.done, so clear the
            # tracked item to keep that from closing the turn a second time.
            self._current_assistant_response = None
            await self.push_frame(LLMFullResponseEndFrame())
        # Tracked apart from the truncation state, which server VAD's
        # speech_started clears before the interruption reaches this point.
        if self._tts_started:
            self._tts_started = False
            await self.push_frame(TTSStoppedFrame())
        self._run_llm_when_response_done = False

    async def _handle_user_started_speaking(self, frame):
        """Handle user started speaking event."""
        pass

    async def _handle_user_stopped_speaking(self, frame):
        """Handle user stopped speaking event.

        Server-side VAD commits the buffer and creates the response itself; in
        manual mode the client must send them. The response waits for one the
        caller interrupted to finish, since Voice Live rejects a second response
        while it streams. Metrics are started in ``_handle_evt_speech_stopped``
        in the server-VAD path.
        """
        # Before the first context there is no conversation to respond in.
        if not self._is_manual_turn_detection() or self._context is None:
            return
        await self.send_client_event(events.InputAudioBufferCommitEvent())
        await self._create_response()

    async def _handle_bot_stopped_speaking(self):
        """Handle bot stopped speaking event."""
        self._current_audio_response = None

    def _is_from_interrupted_response(self, response_id: str | None) -> bool:
        """Whether an event belongs to the response an interruption cancelled."""
        return response_id is not None and response_id == self._interrupted_response_id

    async def _truncate_current_audio_response(self):
        """Truncate the assistant audio the caller spoke over.

        Tells Voice Live how much of the response was actually heard, so the
        conversation history matches what the caller received.
        """
        if not self._current_audio_response:
            return

        current = self._current_audio_response
        self._current_audio_response = None

        # Playback runs behind the audio received, so the elapsed time can pass the
        # audio's length, and Voice Live rejects a truncation beyond it.
        elapsed_ms = int(time.time() * 1000) - current.start_time_ms
        audio_ms = int(current.total_size / 2 / self._get_output_sample_rate() * 1000)
        await self.send_client_event(
            events.ConversationItemTruncateEvent(
                item_id=current.item_id,
                content_index=current.content_index,
                audio_end_ms=max(min(elapsed_ms, audio_ms), 0),
            )
        )

    #
    # Standard AIService frame handling
    #

    def _warn_if_caller_is_not_transcribed(self):
        """Warn when the session properties leave out caller transcription.

        The caller's turns reach the context as transcripts, so without
        ``input_audio_transcription`` they are missing from the conversation
        history, including the history ``reset_conversation`` sends to the new
        session. Setting it to ``None`` explicitly opts out of the warning.
        """
        props = self._settings.session_properties
        if is_given(props) and "input_audio_transcription" not in props.model_fields_set:
            logger.warning(
                f"{self}: session_properties has no input_audio_transcription, so the "
                f"caller's turns won't be added to the context. Set it (e.g. "
                f'InputAudioTranscription(model="azure-speech")), or set it to None '
                f"to disable transcription without this warning."
            )

    def _ensure_audio_config(self, input_sample_rate: int, output_sample_rate: int):
        """Sync the session's audio formats with the transport's sample rates.

        Audio frames carry 16-bit PCM in both directions, so both formats are
        PCM whatever the session properties name. Voice Live takes the input
        rate directly but selects the output rate through the output format,
        so an unsupported output rate falls back to the 24 kHz default.

        Args:
            input_sample_rate: Sample rate for audio input (Hz).
            output_sample_rate: Sample rate for audio output (Hz).
        """
        self._input_sample_rate = input_sample_rate
        props = assert_given(self._settings.session_properties)
        if props.input_audio_format in ("g711_ulaw", "g711_alaw"):
            logger.warning(
                f"{self}: input_audio_format {props.input_audio_format!r} is not supported; "
                f"audio is sent as PCM at the transport's input sample rate."
            )
        props.input_audio_format = "pcm16"
        props.input_audio_sampling_rate = input_sample_rate

        if props.output_audio_format in ("g711_ulaw", "g711_alaw"):
            logger.warning(
                f"{self}: output_audio_format {props.output_audio_format!r} is not supported; "
                f"audio is returned as PCM at the transport's output sample rate."
            )

        output_format = _OUTPUT_FORMAT_SAMPLE_RATES.get(output_sample_rate)
        if output_format:
            props.output_audio_format = output_format
            self._output_sample_rate = output_sample_rate
        else:
            logger.warning(
                f"{self}: Voice Live has no output format for {output_sample_rate}Hz; "
                f"using 24000Hz instead."
            )
            props.output_audio_format = "pcm16"
            self._output_sample_rate = 24000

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
        elif isinstance(frame, SpeechControlParamsFrame):
            self._handle_speech_control_params(frame)
        elif isinstance(frame, LLMSetToolsFrame):
            # Continuous session: no fresh context frame per turn, so sync the
            # registered tool handlers to the new tool set here (the base service
            # only does this on LLMContextFrame).
            self._sync_registered_tool_handlers(frame.tools)
            await self._send_session_update()

        await self.push_frame(frame, direction)

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        """Push a frame, sending function call results and cancellations to the API on the way.

        Both are broadcast by the base service; the downstream copy is
        observed here and sent to the API as it is produced. The frame
        travels on to the assistant aggregator, which records it in the
        context and decides when the model should answer.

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

        An intermediate result is dropped, with an error: the API takes one
        output per call.
        """
        is_final = frame.properties.is_final if frame.properties else True
        if not is_final:
            logger.error(
                f"{self}: Voice Live does not support streamed async tool results; "
                f"dropping intermediate result for tool_call_id={frame.tool_call_id}. "
                f"Consider another LLM service if your tool needs to stream "
                f"intermediate results."
            )
            await self.push_error(
                error_msg="Voice Live does not support streamed async tool results.",
            )
            return
        await self._context_sync.handle_function_call_result(frame)

    async def _handle_function_call_cancel(self, frame: FunctionCallCancelFrame):
        """Have the context sync tell the API about a cancelled call it is waiting on."""
        if frame.tool_call_id not in self._open_function_calls:
            return
        await self._context_sync.handle_function_call_cancel(frame)

    async def _on_context_sync_send_function_call_result(
        self,
        context_sync: RealtimeContextSync,
        tool_call_id: str,
        result: str,
        is_final: bool,
        run_llm: bool,
    ):
        """Send a function call's final result to the API, as the context sync asks.

        The result answers the call the API is waiting on. A call still running
        when :meth:`reset_conversation` started this session isn't one: the
        session's conversation was set up with the call and the output the
        context holds for it. Its result goes in as a message carrying the
        envelope a text LLM would read from the context.
        """
        if tool_call_id in self._open_function_calls:
            await self._send_tool_result(tool_call_id, result)
            return
        message = async_tool_messages.build_final_result_message(tool_call_id, result)
        item = self.get_llm_adapter().message_item(cast(str, message.get("content", "")), "system")
        # The API will report the item back as created. Make sure we don't
        # treat that as the model starting a response.
        self._messages_added_manually[item.id] = True
        await self.send_client_event(events.ConversationItemCreateEvent(item=item))
        self._context_sync.record_function_call_provider_item(item.id, tool_call_id)

    async def _on_context_sync_cancel_function_call(
        self, context_sync: RealtimeContextSync, tool_call_id: str, run_llm: bool
    ):
        """Answer a cancelled call with ``"CANCELLED"``, as the context sync asks.

        The answer closes the call, so the API isn't left waiting on it.
        """
        await self._send_tool_result(tool_call_id, "CANCELLED")

    async def _handle_context(
        self, context: LLMContext, direction: FrameDirection = FrameDirection.DOWNSTREAM
    ):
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
        # The API will report the item back as created. Make sure we don't
        # treat that as the model starting a response or calling a function.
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

        The context sync removes the items of the messages the update removes
        and adds the messages it adds. With a model that adds every new item
        at the end of the conversation (see
        ``_MODELS_THAT_INSERT_ITEMS_IN_PLACE``), an update that adds a message
        anywhere else changes the context only, and the context sync logs a
        warning that says so.
        """
        await self._context_sync.handle_messages_update(frame)

    async def _handle_messages_transform(self, frame: LLMMessagesTransformFrame):
        """Have the context sync carry a transform's changes to the API's conversation and the context.

        As for an update (see :meth:`_handle_messages_update`).
        """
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

    #
    # WebSocket communication
    #

    async def send_client_event(self, event: events.ClientEvent):
        """Send a client event to the Voice Live API.

        Args:
            event: The client event to send.
        """
        await self._ws_send(event.model_dump(exclude_none=True))

    async def _connect(self):
        """Establish WebSocket connection to Voice Live."""
        try:
            if self._websocket:
                return

            if self._token_provider:
                headers = {"Authorization": f"Bearer {await self._token_provider()}"}
            else:
                headers = {"api-key": self.api_key or ""}

            params = urllib.parse.urlencode(
                {"api-version": self._api_version, "model": self._model}
            )
            separator = "&" if "?" in self.base_url else "?"
            uri = f"{self.base_url}{separator}{params}"

            logger.info(f"Connecting to {self.base_url}")
            self._websocket = await websocket_connect(uri=uri, additional_headers=headers)
            self._receive_task = self.create_task(self._run_receive_loop())
        except Exception as e:
            self._websocket = None
            # Without a connection every later send is dropped, so the failure
            # is permanent and the unusable policy decides what follows.
            await self.push_error(
                error_msg=f"Error connecting to Voice Live: {e}",
                exception=e,
                force_treat_as_permanent=True,
            )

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
            self._audio_send_logged = False
            self._interim_transcription_text = ""
            self._response_in_flight = False
            self._response_request_event_id = None
            self._run_llm_when_response_done = False
            self._run_llm_when_api_session_ready = False
            self._user_audio_preroll = bytearray()
            self._current_assistant_response = None
            self._current_audio_response = None
            self._tts_started = False
            self._current_response_id = None
            self._interrupted_response_id = None
            self._cancel_announced_response = False
            self._pending_function_calls = {}
            self._open_function_calls = set()
        except Exception as e:
            await self.push_error(error_msg=f"Error disconnecting: {e}", exception=e)
        finally:
            # Sends are dropped while this is set, so it has to be cleared even
            # when closing failed partway through.
            self._disconnecting = False

    async def _ws_send(self, realtime_message):
        """Send a message over the WebSocket connection."""
        try:
            if not self._disconnecting and self._websocket:
                await self._websocket.send(json.dumps(realtime_message))
        except ConnectionClosed:
            # The receive loop reports a lost connection once; every send after
            # it would otherwise report it again.
            return
        except Exception as e:
            if self._disconnecting or not self._websocket:
                return
            await self.push_error(error_msg=f"Error sending client event: {e}", exception=e)

    async def _update_settings(self, delta):
        """Apply a settings delta, sending a session update when needed."""
        input_rate = self._input_sample_rate
        output_rate = self._output_sample_rate

        changed = await super()._update_settings(delta)

        if "session_properties" in changed:
            self._warn_if_caller_is_not_transcribed()
            if input_rate and output_rate:
                self._ensure_audio_config(input_rate, output_rate)

        # `model` is selected by the connection URL and rejected in the session
        # payload, so it stays unhandled and the base class reports the attempt.
        handled = {"session_properties", "system_instruction", "temperature"}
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

        # The model is selected by the connection URL; repeating it in the
        # session payload is rejected.
        settings.model = None

        # A repeated session update that names a voice on a text-only session is
        # rejected with "Text to speech synthesizer is not configured".
        if settings.modalities and "audio" not in settings.modalities:
            settings.voice = None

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
            settings.tools = cast(list[events.VoiceLiveTool], llm_invocation_params["tools"])
        else:
            # No context yet: the init-provided tools; built-in tools ride along.
            settings.tools = cast(
                list[events.VoiceLiveTool], adapter.from_standard_tools(settings.tools)
            )

        await self.send_client_event(events.SessionUpdateEvent(session=settings))

    #
    # Inbound server event handling
    #

    async def _run_receive_loop(self):
        """Receive server events, reporting a connection that closes unexpectedly.

        Without its connection the service can't respond, so the loss is
        reported as permanent and the pipeline worker's
        :class:`~pipecat.pipeline.worker.ProcessorUnusablePolicy` decides what
        follows.
        """
        websocket = self._websocket
        assert websocket is not None

        error: ConnectionClosed | None = None
        try:
            await self._receive_task_handler()
        except ConnectionClosed as e:
            error = e

        if self._disconnecting:
            return

        if self._websocket is websocket:
            self._websocket = None
        self._api_session_ready = False
        await self.push_error(
            error_msg=f"Voice Live connection closed{f': {error}' if error else ''}",
            exception=error,
            force_treat_as_permanent=True,
        )

    async def _receive_task_handler(self):
        """Handle incoming WebSocket messages."""
        assert self._websocket is not None

        async for message in self._websocket:
            try:
                evt = events.parse_server_event(message)
            except Exception as e:
                logger.warning(f"{self} failed to parse server event: {e}")
                continue

            # Events this service doesn't act on aren't modelled and parse to None.
            if evt is None:
                continue

            if evt.type == "session.created":
                await self._handle_evt_session_created(evt)
            elif evt.type == "session.updated":
                await self._handle_evt_session_updated(evt)
            elif evt.type == "response.created":
                await self._handle_evt_response_created(evt)
            elif evt.type == "response.audio.delta":
                await self._handle_evt_audio_delta(evt)
            elif evt.type == "response.output_item.added":
                await self._handle_evt_output_item_added(evt)
            elif evt.type == "conversation.item.created":
                await self._handle_evt_conversation_item_created(evt)
            elif evt.type == "conversation.item.input_audio_transcription.delta":
                await self._handle_evt_input_audio_transcription_delta(evt)
            elif evt.type == "conversation.item.input_audio_transcription.completed":
                await self._handle_evt_input_audio_transcription_completed(evt)
            elif evt.type == "conversation.item.input_audio_transcription.failed":
                await self._handle_evt_input_audio_transcription_failed(evt)
            elif evt.type == "response.done":
                await self._handle_evt_response_done(evt)
            elif evt.type == "input_audio_buffer.speech_started":
                await self._handle_evt_speech_started(evt)
            elif evt.type == "input_audio_buffer.speech_stopped":
                await self._handle_evt_speech_stopped(evt)
            elif evt.type == "response.audio_transcript.delta":
                await self._handle_evt_audio_transcript_delta(evt)
            elif evt.type == "response.text.delta":
                await self._handle_evt_text_delta(evt)
            elif evt.type == "response.function_call_arguments.done":
                await self._handle_evt_function_call_arguments_done(evt)
            elif evt.type == "error":
                await self._handle_evt_error(evt)

    async def _handle_evt_session_created(self, evt):
        """Handle session.created event — first event after connecting."""
        await self._send_session_update()

    async def _handle_evt_session_updated(self, evt):
        """Handle session.updated event."""
        self._api_session_ready = True
        if self._run_llm_when_api_session_ready:
            self._run_llm_when_api_session_ready = False
            await self._create_response()

    async def _handle_evt_response_created(self, evt):
        """Handle response.created event."""
        self._response_in_flight = True
        self._response_request_event_id = None
        self._current_response_id = evt.response.get("id")
        # The response takes in everything delivered before it.
        self._context_sync.response_started()
        if self._cancel_announced_response:
            self._cancel_announced_response = False
            self._interrupted_response_id = self._current_response_id

    async def _handle_evt_audio_delta(self, evt):
        """Handle audio delta event — streaming audio from assistant."""
        if self._is_from_interrupted_response(evt.response_id):
            return

        await self.stop_ttfb_metrics()

        # A new audio item can start before the previous one finishes playing (the
        # response after a tool result, for one). Truncation follows the newest.
        if self._current_audio_response and self._current_audio_response.item_id != evt.item_id:
            logger.debug(f"{self} tracking new audio item {evt.item_id}")
            self._current_audio_response = None

        if not self._current_audio_response:
            self._current_audio_response = CurrentAudioResponse(
                item_id=evt.item_id,
                content_index=evt.content_index,
                start_time_ms=int(time.time() * 1000),
            )
        if not self._tts_started:
            self._tts_started = True
            await self.push_frame(TTSStartedFrame())

        audio = base64.b64decode(evt.delta)
        self._current_audio_response.total_size += len(audio)

        frame = TTSAudioRawFrame(
            audio=audio,
            sample_rate=self._get_output_sample_rate(),
            num_channels=1,
        )
        await self.push_frame(frame)

    async def _handle_evt_output_item_added(self, evt):
        """Handle response.output_item.added, the first announcement of a response item."""
        await self._track_item(evt.item)

    async def _handle_evt_conversation_item_created(self, evt):
        """Handle conversation.item.created, sent once for every item in the conversation.

        A response's items were already announced by response.output_item.added,
        so tracking them again is a no-op; the event handler fires only here.
        """
        if self._messages_added_manually.get(evt.item.id):
            del self._messages_added_manually[evt.item.id]
        else:
            await self._track_item(evt.item)
        await self._call_event_handler("on_conversation_item_created", evt.item.id, evt.item)

    async def _track_item(self, item: events.ConversationItem):
        """Track a new item: a function call, the assistant's response, or what the user said."""
        if item.type == "function_call":
            self._context_sync.record_function_call_provider_item(item.id, cast(str, item.call_id))
            if item.call_id not in self._pending_function_calls:
                self._pending_function_calls[item.call_id] = item
            else:
                logger.debug(f"Function call {item.call_id} already tracked, skipping")

        if item.role == "assistant":
            already_open = (
                self._current_assistant_response is not None
                and self._current_assistant_response.id == item.id
            )
            self._current_assistant_response = item
            if not already_open:
                await self.push_frame(LLMFullResponseStartFrame())
        elif item.role == "user":
            # What the user said. An update that arrives before an aggregator
            # writes the turn to the context deletes this item too.
            self._context_sync.record_user_speech_provider_item(item.id)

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

        # Voice Live also reports an empty transcript for an item it already
        # transcribed once the next audio is committed; only a non-empty one
        # reaches the context.
        transcript = evt.transcript.strip() if evt.transcript else ""
        if transcript:
            frame = TranscriptionFrame(transcript, "", time_now_iso8601(), result=evt)
            frame.realtime_provider_item_id = evt.item_id
            await self.push_frame(frame, FrameDirection.UPSTREAM)

    async def _handle_evt_input_audio_transcription_failed(self, evt):
        """Handle input audio transcription failed event.

        The partial text accumulated for this item would otherwise be carried
        into the next turn, since only a completed transcription clears it.
        """
        self._interim_transcription_text = ""
        message = evt.error.message if evt.error else None
        await self.push_error(
            error_msg=f"Voice Live transcription failed: {message or 'no detail given'}"
        )

    async def _handle_evt_response_done(self, evt):
        """Handle response.done event."""
        usage = evt.usage
        if usage and usage.total_tokens:
            input_details = usage.input_token_details
            output_details = usage.output_token_details
            tokens = LLMTokenUsage(
                prompt_tokens=usage.input_tokens or 0,
                completion_tokens=usage.output_tokens or 0,
                total_tokens=usage.total_tokens or 0,
                cache_read_input_tokens=input_details.cached_tokens if input_details else None,
                input_audio_tokens=input_details.audio_tokens if input_details else None,
                output_audio_tokens=output_details.audio_tokens if output_details else None,
            )
            await self.start_llm_usage_metrics(tokens)

        await self.stop_processing_metrics()
        self._response_in_flight = False
        self._current_response_id = None
        self._cancel_announced_response = False
        if self._interrupted_response_id == evt.response.get("id"):
            self._interrupted_response_id = None

        # Stopped here rather than on each item's response.audio.done, so a
        # response with several audio items is bracketed by one TTS pair. An
        # interruption closes both before the cancelled response reports done,
        # so only close what is still open.
        if self._tts_started:
            self._tts_started = False
            await self.push_frame(TTSStoppedFrame())
        if self._current_assistant_response:
            self._current_assistant_response = None
            await self.push_frame(LLMFullResponseEndFrame())

        if evt.status == "failed":
            details = evt.response.get("status_details")
            await self.push_error(error_msg=str(details) if details else "Response failed")
        else:
            # `.get` returns None when the key is present and null, so the default
            # alone does not keep a null output from reaching the loop.
            for item in evt.response.get("output") or []:
                await self._call_event_handler("on_conversation_item_updated", item.get("id"), item)

        # A response deferred behind this one is owed whichever way this one ended.
        if self._run_llm_when_response_done:
            self._run_llm_when_response_done = False
            await self._create_response()

    async def _handle_evt_text_delta(self, evt):
        """Handle a text delta, which carries the response when "text" is the only modality.

        A session that also responds with audio reports its text through
        ``response.audio_transcript.delta`` instead.
        """
        if self._is_from_interrupted_response(evt.response_id):
            return
        await self.stop_ttfb_metrics()
        if evt.delta:
            frame = LLMTextFrame(evt.delta)
            frame.realtime_provider_item_id = evt.item_id
            await self.push_frame(frame)

    async def _handle_evt_audio_transcript_delta(self, evt):
        """Handle audio transcript delta event."""
        if evt.delta and not self._is_from_interrupted_response(evt.response_id):
            await self._push_output_transcript_text_frames(evt.delta, evt.item_id)

    async def _push_output_transcript_text_frames(self, text: str, item_id: str | None):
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

                function_name = evt.name or function_call_item.name
                if not function_name:
                    logger.warning(f"No function name for call_id: {evt.call_id}")
                    return

                # The API is waiting on this call now, so its id can be answered
                # with a function_call_output.
                self._open_function_calls.add(evt.call_id)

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

    async def _handle_evt_speech_started(self, evt):
        """Handle speech started event from server-side VAD."""
        if self._is_manual_turn_detection():
            # In manual mode, the client is responsible for broadcasting user turn frames
            return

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
        """Report an error event from Voice Live.

        An error event rejects one request and the session stays usable. An
        error that ends the session also closes the connection, which the
        receive loop reports as permanent.
        """
        if (
            evt.error.event_id is not None
            and evt.error.event_id == self._response_request_event_id
            and evt.error.code != "conversation_already_has_active_response"
        ):
            await self._handle_rejected_response_request()

        if evt.error.code in _EXPECTED_ERROR_CODES:
            logger.debug(f"{self} {evt.error.message}")
            return
        if evt.error.code in (
            "item_delete_invalid_item_id",
            "item_create_invalid_previous_item_id",
        ):
            # The API refused to remove an item the conversation doesn't hold,
            # or to insert after one.
            logger.warning(f"{self} {evt.error.message}")
            return
        await self.push_error(error_msg=f"Azure Voice Live Error: {evt.error.message}")

    #
    # Response creation
    #

    async def reset_conversation(self):
        """Reset the conversation by disconnecting and reconnecting.

        This fully resets the server-side conversation state. Audio buffers,
        pending function calls, and conversation history are cleared.
        """
        if self._context is None:
            logger.warning(
                "reset_conversation called before an initial context was received; nothing to reset"
            )
            return

        logger.debug("Resetting Voice Live conversation")
        await self._disconnect()

        self._llm_needs_conversation_setup = True

        await self._connect()
        # The response sets the new session's conversation up from the context
        # on its way.
        await self._create_response()

    async def _create_response(self):
        """Create an assistant response."""
        if not self._api_session_ready:
            self._run_llm_when_api_session_ready = True
            return

        # Voice Live rejects a second response while one is running, so a
        # response asked for mid-flight (a tool result landing before the
        # calling response finished) waits for response.done instead.
        if self._response_in_flight:
            self._run_llm_when_response_done = True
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

        logger.debug("Creating Voice Live response")

        await self.start_processing_metrics()
        await self.start_ttfb_metrics()

        # Running from the request on: an interruption can arrive before Voice
        # Live announces the response, and a second request before then is
        # rejected. A request Voice Live rejects for an unannounced response of
        # its own is cleared by that response's response.done; any other
        # rejection names the request's event_id and is cleared in
        # _handle_evt_error.
        self._response_in_flight = True
        # The response takes the session's modalities. Overriding them per response
        # is rejected for native-audio voices, which accept only ["text"] or ["audio"].
        request = events.ResponseCreateEvent()
        self._response_request_event_id = request.event_id
        await self.send_client_event(request)

    async def _handle_rejected_response_request(self):
        """Release a response request Voice Live rejected before announcing it.

        No response.done follows a rejected request, so the in-flight state it
        set is cleared here, and a response deferred behind it goes out now.
        """
        self._response_request_event_id = None
        self._response_in_flight = False
        self._cancel_announced_response = False
        await self.stop_all_metrics()
        if self._run_llm_when_response_done:
            self._run_llm_when_response_done = False
            await self._create_response()

    async def _send_user_audio(self, frame):
        """Send user audio to Voice Live."""
        if not self._audio_send_logged:
            logger.debug(
                f"Streaming audio to Voice Live: {frame.sample_rate}Hz, "
                f"{frame.num_channels}ch, {len(frame.audio)}B/frame"
            )
            self._audio_send_logged = True

        payload = base64.b64encode(frame.audio).decode("utf-8")
        await self.send_client_event(events.InputAudioBufferAppendEvent(audio=payload))
        if self._is_manual_turn_detection():
            self._user_audio_preroll += frame.audio
            preroll_bytes = int(
                frame.sample_rate * frame.num_channels * 2 * self._user_audio_preroll_secs
            )
            del self._user_audio_preroll[:-preroll_bytes]

    def _handle_speech_control_params(self, frame: SpeechControlParamsFrame):
        """Size the replayed speech onset to the local VAD's start delay."""
        if frame.vad_params is not None:
            self._user_audio_preroll_secs = (
                frame.vad_params.start_secs + _USER_AUDIO_PREROLL_MARGIN_SECS
            )

    async def _send_tool_result(self, tool_call_id: str, result: str | None):
        """Send a tool call result to Voice Live."""
        self._open_function_calls.discard(tool_call_id)
        item = events.ConversationItem(
            type="function_call_output",
            call_id=tool_call_id,
            output=result,
        )
        await self.send_client_event(events.ConversationItemCreateEvent(item=item))
        self._context_sync.record_function_call_provider_item(item.id, tool_call_id)
