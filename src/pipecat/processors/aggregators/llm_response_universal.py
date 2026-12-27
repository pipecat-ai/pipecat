#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""LLM response aggregators for handling conversation context and message aggregation.

This module provides aggregators that process and accumulate LLM responses, user inputs,
and conversation context. These aggregators handle the flow between speech-to-text,
LLM processing, and text-to-speech components in conversational AI pipelines.
"""

import asyncio
import json
from abc import abstractmethod
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from typing import Any, Literal, cast

from loguru import logger

from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.audio.vad.vad_analyzer import VAD_START_SECS, VADAnalyzer
from pipecat.audio.vad.vad_controller import VADController
from pipecat.expressive.formatter import strip_expression_tags
from pipecat.expressive.perception import (
    PerceptionSignal,
    format_perception,
    merge_perception,
)
from pipecat.frames.frames import (
    AggregatedTextFrame,
    AssistantImageRawFrame,
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    ControlFrame,
    EagerTranscriptionFrame,
    EndFrame,
    ExpressionMetadataFrame,
    Frame,
    FunctionCallCancelFrame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallsStartedFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMAssistantPushAggregationFrame,
    LLMCancelFunctionCallsFrame,
    LLMContextAssistantTimestampFrame,
    LLMContextAssistantTurnFrame,
    LLMContextFrame,
    LLMContextRealtimeAttachFrame,
    LLMContextRealtimeMessageWrittenFrame,
    LLMContextSummaryRequestFrame,
    LLMContextUserTurnFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMarkerFrame,
    LLMMarkerResponseFrame,
    LLMMessagesAppendFrame,
    LLMMessagesTransformFrame,
    LLMMessagesUpdateFrame,
    LLMRunFrame,
    LLMServiceKind,
    LLMServiceMetadataFrame,
    LLMSetToolChoiceFrame,
    LLMSetToolsFrame,
    LLMThoughtEndFrame,
    LLMThoughtStartFrame,
    LLMThoughtTextFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    ServiceMetadataFrame,
    StartFrame,
    STTMetadataFrame,
    TextFrame,
    TranscriptionFinalizedFrame,
    TranscriptionFrame,
    TranscriptionSpeaker,
    TranslationFrame,
    TTSStartedFrame,
    TTSTextFrame,
    UserAudioRawFrame,
    UserBackchannelFrame,
    UserFileRawFrame,
    UserImageRawFrame,
    UserMuteStartedFrame,
    UserMuteStoppedFrame,
    UserSpeakingFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    UserTurnIdleFrame,
    UserTurnResponseCancelFrame,
    UserWaitingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators import async_tool_messages
from pipecat.processors.aggregators.llm_context import (
    LLMContext,
    LLMContextMessage,
    LLMContextToolChoice,
    LLMSpecificMessage,
    NotGiven,
    is_given,
)
from pipecat.processors.aggregators.llm_context_summarizer import (
    LLMContextSummarizer,
    SummaryAppliedEvent,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor, FrameProcessorSetup
from pipecat.services.stt_latency import DEFAULT_TTFS_P99
from pipecat.turns.empty_user_turn import EmptyUserTurnConfig
from pipecat.turns.types import UserTurnResumedParams, UserTurnSpeculation
from pipecat.turns.user_idle_controller import UserIdleController
from pipecat.turns.user_mute import BaseUserMuteStrategy
from pipecat.turns.user_start import (
    BaseUserTurnStartStrategy,
    TranscriptionUserTurnStartStrategy,
    UserTurnStartedParams,
)
from pipecat.turns.user_stop import (
    BaseUserTurnStopStrategy,
    SpeechTimeoutUserTurnStopStrategy,
    UserTurnStoppedParams,
)
from pipecat.turns.user_turn_completion import UserTurnCompletionConfig
from pipecat.turns.user_turn_controller import UserTurnController
from pipecat.turns.user_turn_strategies import (
    ExternalUserTurnStrategies,
    FilterIncompleteUserTurnStrategies,
    UserTurnStrategies,
    UserTurnStrategiesParams,
)
from pipecat.utils.context.llm_context_summarization import (
    LLMAutoContextSummarizationConfig,
    LLMContextSummarizationConfig,
)
from pipecat.utils.deprecation import warn_deprecated
from pipecat.utils.string import TextPartForConcatenation, concatenate_aggregated_text
from pipecat.utils.text.base_text_aggregator import TextType
from pipecat.utils.text.speakers import speaker_index, speaker_tag
from pipecat.utils.time import time_now_iso8601


@dataclass(frozen=True)
class UserTurnAudioConfig:
    """Send untranscribed speech to a cascade LLM that accepts audio messages.

    Use a speech-based turn start (such as VAD). A transcript available
    before inference takes precedence. After a WAV is selected, late STT
    frames are ignored until the next speech boundary.

    The WAV stays in the shared conversation and can be sent with later
    requests. Use this only when the application can retain microphone audio.
    A turn must come from one source. Separate participants before mixing:
    an anonymous track carries no information about who spoke.

    Parameters:
        pre_speech_secs: Seconds of audio to keep before the turn starts, to
            include the speech VAD used to confirm its decision.
        max_turn_secs: Maximum duration of one message including pre-speech
            audio and the silence that ends the turn. A longer turn is discarded.
    """

    pre_speech_secs: float = VAD_START_SECS
    max_turn_secs: float = 60.0

    def __post_init__(self):
        if not 0 <= self.pre_speech_secs < self.max_turn_secs < float("inf"):
            raise ValueError("Expected 0 <= pre_speech_secs < max_turn_secs < infinity")


class _UserTurnAudio:
    """Keep a bounded PCM prefix until a user turn opens, then collect that turn."""

    def __init__(self, config: UserTurnAudioConfig):
        self.config = config
        self.generation = 0
        self.reset()

    def start(self):
        """Retain the prefix and supersede an unfinished encoding."""
        self.generation += 1
        self.started = True
        self.sealed = False

    def reset(self):
        """Forget both speech and pre-speech audio."""
        self.generation += 1
        self.started = False
        self.sealed = False
        self.discarded = False
        self.pcm = bytearray()
        self.source: tuple[int, int, str | None, str | None] | None = None

    def append(self, frame: InputAudioRawFrame):
        """Keep PCM from a single participant, track and format."""
        if self.discarded or not frame.audio:
            return

        user_id = frame.user_id if isinstance(frame, UserAudioRawFrame) else None
        source = (frame.sample_rate, frame.num_channels, frame.transport_source, user_id)
        if self.pcm and self.source != source:
            if self.started:
                self.discarded = True
                self.pcm.clear()
                logger.warning("Audio source or format changed during a turn, discarding audio")
                return
            self.pcm.clear()
        self.source = source
        sample_bytes = 2 * frame.num_channels
        if self.started:
            limit = int(frame.sample_rate * self.config.max_turn_secs) * sample_bytes
            if len(self.pcm) + len(frame.audio) > limit:
                self.discarded = True
                self.pcm.clear()
                logger.warning("User turn exceeded max_turn_secs, discarding its audio")
                return
        self.pcm.extend(frame.audio)
        if not self.started:
            keep = int(frame.sample_rate * self.config.pre_speech_secs) * sample_bytes
            if len(self.pcm) > keep:
                del self.pcm[: len(self.pcm) - keep]

    def finish(self) -> InputAudioRawFrame | None:
        """Detach the audio before the context encoder yields to another turn."""
        frame = None
        if self.started and self.source and self.pcm.count(0) < len(self.pcm):
            rate, channels, _, _ = self.source
            frame = InputAudioRawFrame(
                audio=bytes(self.pcm), sample_rate=rate, num_channels=channels
            )
        self.reset()
        return frame


@dataclass
class LLMUserAggregatorParams:
    """Parameters for configuring LLM user aggregation behavior.

    Parameters:
        add_tool_change_messages: When True, on each ``LLMSetToolsFrame`` the
            aggregator computes the diff against the currently advertised tools
            and appends a developer-role message to the context describing
            additions/removals. Helps the LLM stay coherent across
            mid-conversation tool changes, mitigating several flavors of
            tool-call-related hallucination: calling tools that have been
            removed, avoiding tools that have been re-added, and hallucinating
            output (made-up answers or tool-call-shaped non-tool-calls) when
            tools are unavailable. Only standard tools are diffed; custom
            (LLM-specific) tools are ignored. When using
            ``LLMContextAggregatorPair``, prefer setting this via its
            ``add_tool_change_messages`` argument instead. Defaults to False.
        audio_turns: Opt into sending a WAV user message for a spoken turn
            without a transcript. For cascade models with audio input, in
            place of STT. The default stop strategy in this mode uses VAD
            and a speech timeout. Custom strategies must be able to end
            turns without a transcript. Silent or discarded turns do not
            trigger an empty-turn prompt. Defaults to None (text only).
        audio_idle_timeout: Timeout in seconds to force speech stop when
            no audio frames are received while in SPEAKING state (e.g. user mutes
            mic mid-speech). Set to 0 to disable. Defaults to 1.0.
        user_turn_strategies: User turn start and stop strategies.
        user_turn_strategies_params: How the user turn strategies combine with
            the ones a service recommends, and how they decide.
        user_mute_strategies: List of user mute strategies.
        user_turn_stop_timeout: Seconds without user activity before an open user
            turn is ended, unless a stop strategy has a decision scheduled.
        user_idle_timeout: Seconds of quiet, while no background work is in
            progress (see `user_waiting_timeout`), before the aggregator emits
            an `on_user_turn_idle` event: it is the user's turn, and they have
            said nothing. Set to 0 to disable idle detection.
        user_waiting_timeout: Seconds of quiet, while background work is in
            progress (e.g. an asynchronous function call, or a task delegated
            to an `LLMWithBackend` backend), before the aggregator emits an
            `on_user_waiting` event. Set to 0 to disable waiting detection.
        user_idle_on_client_connected: Whether the wait for the user also
            starts when a client connects, so a user who stays quiet from the
            start of a conversation that opens on their turn, such as a call
            with no greeting, is reported idle. A bot that speaks first cancels
            it.
        vad_analyzer: Voice Activity Detection analyzer instance. When None, a
            ``SileroVADAnalyzer`` runs while the active user turn strategies
            need VAD (see ``UserTurnStrategies.requires_vad``), as the
            defaults do. It stops running when a service recommends strategies
            that don't, such as a realtime LLM service or an STT service with
            its own turn detection. Silero supports 8000 and 16000 Hz input;
            at other rates no default analyzer runs.
        empty_user_turn: How to respond to a user turn that ends with no
            transcript. By default, the bot answers such a turn when it
            interrupted the bot, and leaves it unanswered otherwise. ``None``
            leaves every such turn unanswered. Ignored with a realtime LLM
            service, which hears the user's audio directly.
        filter_incomplete_user_turns: When enabled, the LLM outputs a
            turn-completion marker at the start of each response: ● (complete),
            ◐ (incomplete short), or ○ (incomplete long). Incomplete
            responses are suppressed and timeouts trigger re-prompting.

            .. deprecated:: 1.2.0
                Use ``user_turn_strategies=FilterIncompleteUserTurnStrategies()``
                instead. Will be removed in 2.0.0.

        user_turn_completion_config: Configuration for turn
            completion behavior including custom instructions, timeouts, and
            prompts. Only used when filter_incomplete_user_turns is True
            (deprecated path) — for the new strategy-based API, pass the config
            directly to ``FilterIncompleteUserTurnStrategies(config=...)``.

            .. deprecated:: 1.2.0
                Pass the config directly to
                ``FilterIncompleteUserTurnStrategies(config=...)`` instead.
                Will be removed in 2.0.0.
    """

    add_tool_change_messages: bool = False
    audio_idle_timeout: float = 1.0
    user_turn_strategies: UserTurnStrategies | None = None
    user_turn_strategies_params: UserTurnStrategiesParams = field(
        default_factory=UserTurnStrategiesParams
    )
    user_mute_strategies: list[BaseUserMuteStrategy] = field(default_factory=list)
    user_turn_stop_timeout: float = 5.0
    user_idle_timeout: float = 0
    user_waiting_timeout: float = 0
    user_idle_on_client_connected: bool = False
    vad_analyzer: VADAnalyzer | None = None
    empty_user_turn: EmptyUserTurnConfig | None = field(default_factory=EmptyUserTurnConfig)
    filter_incomplete_user_turns: bool = False
    user_turn_completion_config: UserTurnCompletionConfig | None = None
    audio_turns: UserTurnAudioConfig | None = None

    def __post_init__(self):
        if self.filter_incomplete_user_turns:
            warn_deprecated(
                "`LLMUserAggregatorParams.filter_incomplete_user_turns` is deprecated since "
                "1.2.0 and will be removed in 2.0.0. Use "
                "`user_turn_strategies=FilterIncompleteUserTurnStrategies()` instead.",
                stacklevel=2,
            )
        if self.user_turn_completion_config:
            warn_deprecated(
                "`LLMUserAggregatorParams.user_turn_completion_config` is deprecated since "
                "1.2.0 and will be removed in 2.0.0. Use "
                "`user_turn_strategies=FilterIncompleteUserTurnStrategies()` instead.",
                stacklevel=2,
            )

        if self.user_turn_completion_config is not None:
            warn_deprecated(
                "`LLMUserAggregatorParams.user_turn_completion_config` is deprecated since "
                "1.2.0 and will be removed in 2.0.0. Use "
                "`FilterIncompleteUserTurnStrategies(config=...)` instead.",
                stacklevel=2,
            )


@dataclass
class LLMAssistantAggregatorParams:
    """Parameters for configuring LLM assistant aggregation behavior.

    Parameters:
        enable_auto_context_summarization: Enable automatic context summarization when token
            or message-count limits are reached (disabled by default). When enabled,
            older conversation messages are automatically compressed into summaries to
            manage context size.
        auto_context_summarization_config: Configuration for automatic context
            summarization. Controls trigger thresholds, message preservation, and
            summarization prompts. If None, uses default
            ``LLMAutoContextSummarizationConfig`` values.
        add_tool_change_messages: When True, on each ``LLMSetToolsFrame`` the
            aggregator computes the diff against the currently advertised tools
            and appends a developer-role message to the context describing
            additions/removals. Helps the LLM stay coherent across
            mid-conversation tool changes, mitigating several flavors of
            tool-call-related hallucination: calling tools that have been
            removed, avoiding tools that have been re-added, and hallucinating
            output (made-up answers or tool-call-shaped non-tool-calls) when
            tools are unavailable. Only standard tools are diffed; custom
            (LLM-specific) tools are ignored. When using
            ``LLMContextAggregatorPair``, prefer setting this via its
            ``add_tool_change_messages`` argument instead. Defaults to False.
        enable_context_summarization: Legacy field name.

            .. deprecated:: 1.2.0
                Use :attr:`enable_auto_context_summarization` instead. Will be
                removed in 2.0.0.

        context_summarization_config: Legacy field name.

            .. deprecated:: 1.2.0
                Use :attr:`auto_context_summarization_config` instead. Will be
                removed in 2.0.0.
    """

    enable_auto_context_summarization: bool = False
    auto_context_summarization_config: LLMAutoContextSummarizationConfig | None = None
    add_tool_change_messages: bool = False

    # Deprecated field names — kept for backward compatibility. See the
    # ``.. deprecated::`` directives in the class docstring above.
    enable_context_summarization: bool | None = None
    context_summarization_config: LLMContextSummarizationConfig | None = None

    def __post_init__(self):
        if self.enable_context_summarization is not None:
            warn_deprecated(
                "`LLMAssistantAggregatorParams.enable_context_summarization` is deprecated "
                "since 1.2.0 and will be removed in 2.0.0. Use "
                "`enable_auto_context_summarization` instead.",
                stacklevel=2,
            )
            self.enable_auto_context_summarization = self.enable_context_summarization
            self.enable_context_summarization = None

        if self.context_summarization_config is not None:
            warn_deprecated(
                "`LLMAssistantAggregatorParams.context_summarization_config` is deprecated "
                "since 1.2.0 and will be removed in 2.0.0. Use "
                "`auto_context_summarization_config` (`LLMAutoContextSummarizationConfig`) "
                "instead.",
                stacklevel=2,
            )
            if isinstance(self.context_summarization_config, LLMContextSummarizationConfig):
                self.auto_context_summarization_config = (
                    self.context_summarization_config.to_auto_config()
                )
            else:
                # Accept LLMAutoContextSummarizationConfig passed to the deprecated field
                self.auto_context_summarization_config = self.context_summarization_config  # type: ignore[assignment]
            self.context_summarization_config = None


@dataclass
class UserTurnStoppedMessage:
    """A user turn stopped message containing a user transcript update.

    A message in a conversation transcript containing the user content. This is
    the aggregated transcript that is then used in the context.

    Parameters:
        content: The message content/text. ``None`` for a WAV-only turn or in realtime mode
            (``realtime_service_mode=True``) when fired from a
            user-turn-stop frame: in realtime mode the user message
            isn't finalized until the assistant response start acts as
            the effective end-of-turn signal. Subscribers that need
            the finalized text should listen to ``on_user_turn_message_added``
            instead.
        timestamp: When the user turn started.
        user_id: Optional identifier for the user.
        perception: The turn's final readings of how the user spoke, merged,
            with expressive conversation on and a perception producer in the
            pipeline, or None. Part of expressive conversation (alpha).

    """

    content: str | None
    timestamp: str
    user_id: str | None = None
    perception: list[PerceptionSignal] | None = None


@dataclass
class UserTurnMessageAddedMessage:
    """A message accompanying ``on_user_turn_message_added``.

    Fired when a user message is written to the LLM context. In cascade
    mode (``realtime_service_mode=False``) this coincides with
    ``on_user_turn_stopped``. In realtime mode
    (``realtime_service_mode=True``) the write is triggered by
    the assistant response start (or session end), so this event fires
    decoupled from user-turn-end frames. ``content`` is always populated.

    Parameters:
        content: The aggregated user transcript.
        timestamp: When the user turn started.
        user_id: Optional identifier for the user.
    """

    content: str
    timestamp: str
    user_id: str | None = None


@dataclass
class UserBackchannelMessage:
    """A message accompanying ``on_user_backchannel``.

    A short acknowledgment the user said while the bot talks, such as "mhm",
    which stays out of the LLM context.

    Parameters:
        content: What the user said.
        timestamp: When the user said it.
        user_id: Optional identifier for the user.
    """

    content: str
    timestamp: str
    user_id: str | None = None


@dataclass
class AssistantTurnStoppedMessage:
    """An assistant turn stopped message containing an assistant transcript update.

    A message in a conversation transcript containing the assistant
    content: the aggregated transcript, which the context also records. With
    expressive conversation on, it is the words alone, while the context keeps
    the expression tags the LLM wrote.

    Parameters:
        content: The message content/text. May be empty if the LLM
            returned zero tokens (e.g. turn was interrupted before any tokens
            were received or pushed)
        interrupted: Whether the assistant turn was interrupted.
        timestamp: When the assistant turn started.

    """

    content: str
    interrupted: bool
    timestamp: str


@dataclass
class AssistantBackchannelMessage:
    """A message accompanying ``on_assistant_backchannel``.

    A short acknowledgment the assistant said while the user talks, such as
    "Mm-hmm.".

    Parameters:
        content: What the assistant said.
        timestamp: When the assistant started saying it.
    """

    content: str
    timestamp: str


@dataclass
class AssistantThoughtMessage:
    """An assistant thought message containing an assistant thought update.

    A message in a conversation transcript containing the assistant thought
    content.

    Parameters:
        content: The message content/text.
        timestamp: When the thought started.

    """

    content: str
    timestamp: str


class LLMContextAggregator(FrameProcessor):
    """Base LLM aggregator that uses an LLMContext for conversation storage.

    This aggregator maintains conversation state using an LLMContext and
    pushes LLMContextFrame objects as aggregation frames. It provides
    common functionality for context-based conversation management.
    """

    # Developer-role messages appended to the context when tools are added/
    # removed via ``LLMSetToolsFrame`` (only when ``add_tool_change_messages``
    # is enabled on the aggregator's params). ``{function_names}`` is
    # substituted with a sorted, comma-separated, backtick-wrapped list.
    TOOL_ACTIVATION_MESSAGE_TEMPLATE = (
        "The following function(s) have just been added and may now be called: "
        "{function_names}. Any previously available functions remain available."
    )
    TOOL_DEACTIVATION_MESSAGE_TEMPLATE = (
        "The following function(s) have just been removed and should not be called: "
        "{function_names}. Any previously available functions remain available. "
        "The removed function(s) may become available again later, in which case "
        "you will be informed."
    )

    def __init__(
        self,
        *,
        context: LLMContext,
        role: str,
        add_tool_change_messages: bool = False,
        **kwargs,
    ):
        """Initialize the context response aggregator.

        Args:
            context: The LLM context to use for conversation storage.
            role: The role this aggregator represents (e.g. "user", "assistant").
            add_tool_change_messages: See the field of the same name on the
                aggregator-specific params dataclasses. Subclasses propagate
                this from their ``params``.
            **kwargs: Additional arguments passed to parent class.
        """
        super().__init__(**kwargs)
        self._context = context
        self._role = role
        self._add_tool_change_messages = add_tool_change_messages

        self._aggregation: list[TextPartForConcatenation] = []
        # The ids of the realtime LLM service's provider items that the
        # aggregated text is from, in the order the text arrived.
        self._aggregation_provider_item_ids: list[str] = []

    def _maybe_add_tool_change_messages(self, new_tools: ToolsSchema | NotGiven) -> None:
        """Append a developer message describing tool add/remove deltas.

        No-op unless ``add_tool_change_messages`` was enabled on the aggregator,
        and no-op when the diff against the currently advertised tools is empty.
        Custom (LLM-specific) tools are ignored — only standard tools are diffed.

        Both aggregators call this on every ``LLMSetToolsFrame`` they handle.
        Whichever aggregator handles the frame first computes a real diff
        against the shared context and adds the announcement; by the time
        the other aggregator sees it (if at all), the context already
        reflects the new tools, so its diff is empty and no duplicate
        message is added. This is order-independent: it works whether the
        frame flows downstream (user aggregator first) or upstream
        (assistant aggregator first, and consumed without being forwarded).
        """
        if not self._add_tool_change_messages:
            return

        def _names(tools: ToolsSchema | NotGiven) -> set[str]:
            if not is_given(tools):
                return set()
            return {s.name for s in tools.standard_tools}

        old_names = _names(self._context.tools)
        new_names = _names(new_tools)
        added = new_names - old_names
        removed = old_names - new_names
        if not added and not removed:
            return

        parts: list[str] = []
        if added:
            names = ", ".join(f"`{n}`" for n in sorted(added))
            parts.append(self.TOOL_ACTIVATION_MESSAGE_TEMPLATE.format(function_names=names))
        if removed:
            names = ", ".join(f"`{n}`" for n in sorted(removed))
            parts.append(self.TOOL_DEACTIVATION_MESSAGE_TEMPLATE.format(function_names=names))

        self._context.add_message({"role": "developer", "content": " ".join(parts)})

    @property
    def messages(self) -> list[LLMContextMessage]:
        """Get messages from the LLM context.

        Returns:
            List of message dictionaries from the context.
        """
        return self._context.get_messages()

    @property
    def role(self) -> str:
        """Get the role for this aggregator.

        Returns:
            The role string for this aggregator.
        """
        return self._role

    @property
    def context(self):
        """Get the LLM context.

        Returns:
            The LLMContext instance used by this aggregator.
        """
        return self._context

    def _get_context_frame(self) -> LLMContextFrame:
        """Create a context frame with the current context.

        Returns:
            LLMContextFrame containing the current context.
        """
        return LLMContextFrame(context=self._context)

    async def push_context_frame(
        self, direction: FrameDirection = FrameDirection.DOWNSTREAM
    ) -> LLMContextFrame:
        """Push a context frame in the specified direction.

        Args:
            direction: The direction to push the frame (upstream or downstream).

        Returns:
            The frame pushed.
        """
        frame = self._get_context_frame()
        await self.push_frame(frame, direction)
        return frame

    def add_messages(self, messages):
        """Add messages to the context.

        Args:
            messages: Messages to add to the conversation context.
        """
        self._context.add_messages(messages)

    def set_messages(self, messages):
        """Set the context messages.

        Args:
            messages: Messages to replace the current context messages.
        """
        self._context.set_messages(messages)

    def transform_messages(
        self, transform: Callable[[list[LLMContextMessage]], list[LLMContextMessage]]
    ):
        """Transform the context messages using a provided function.

        Args:
            transform: A function that takes the current list of messages and returns
                a modified list of messages to set in the context.
        """
        self._context.transform_messages(transform)

    def set_tools(self, tools: ToolsSchema | NotGiven):
        """Set tools in the context.

        Args:
            tools: List of tool definitions to set in the context.
        """
        self._context.set_tools(tools)

    def set_tool_choice(self, tool_choice: Literal["none", "auto", "required"] | dict):
        """Set tool choice in the context.

        Args:
            tool_choice: Tool choice configuration for the context.
        """
        self._context.set_tool_choice(cast(LLMContextToolChoice, tool_choice))

    async def reset(self):
        """Reset the aggregation state."""
        self._aggregation = []
        self._aggregation_provider_item_ids = []

    def _aggregate_provider_item(self, frame: TextFrame):
        """Note the provider item a realtime LLM service says an aggregated frame's text is from."""
        item_id = frame.llm_provider_item_id
        if item_id and item_id not in self._aggregation_provider_item_ids:
            self._aggregation_provider_item_ids.append(item_id)

    async def _push_realtime_message_written(
        self,
        message: LLMContextMessage,
        provider_item_ids: list[str],
        direction: FrameDirection,
    ):
        """Tell the realtime LLM service which provider items a message was written from.

        Args:
            message: The message just added to the context.
            provider_item_ids: The ids of the provider items its text is from.
                With none, as in a cascade pipeline, this pushes nothing.
            direction: The direction the service is in.
        """
        if provider_item_ids:
            await self.push_frame(
                LLMContextRealtimeMessageWrittenFrame(
                    message=message, provider_item_ids=provider_item_ids
                ),
                direction,
            )

    def _pending_tool_call_ids(self) -> set[str]:
        """The function calls whose tool message in the context still awaits their result."""
        return {
            cast(dict[str, Any], message)["tool_call_id"]
            for message in self._context.messages
            if not isinstance(message, LLMSpecificMessage)
            and async_tool_messages.is_pending_tool_message(message)
        }

    async def _cancel_function_calls_removed(
        self, pending_before: set[str], direction: FrameDirection
    ):
        """Cancel the calls in progress whose tool message a context edit removed.

        Replacing the context leaves such a call's result nowhere to go: the
        LLM would get the result of a call it never made, about a conversation
        the app chose to drop. A call whose messages the edit keeps runs on.

        Args:
            pending_before: :meth:`_pending_tool_call_ids` before the edit.
            direction: The direction the LLM service is in.
        """
        removed = pending_before - self._pending_tool_call_ids()
        if not removed:
            return
        logger.debug(f"{self}: Context edit removed function calls in progress {sorted(removed)}")
        await self.push_frame(
            LLMCancelFunctionCallsFrame(tool_call_ids=sorted(removed), reason="context replaced"),
            direction,
        )

    @abstractmethod
    async def push_aggregation(self) -> str:
        """Push the current aggregation downstream.

        Returns:
            The pushed aggregation.
        """
        pass

    def aggregation_string(self) -> str:
        """Get the current aggregation as a string.

        Returns:
            The concatenated aggregation string.
        """
        return concatenate_aggregated_text(self._aggregation)


class LLMUserAggregator(LLMContextAggregator):
    """User LLM aggregator that aggregates user input during active user turns.

    This aggregator uses a turn controller and operates within turn boundaries
    defined by the controller's configured user turn strategies. User turn start
    strategies indicate when a user turn begins, while user turn stop strategies
    signal when the user turn has ended.

    The aggregator collects and aggregates speech-to-text transcriptions that
    occur while a user turn is active and pushes the final aggregation when the
    user turn is finished.

    Event handlers available:

    - on_user_turn_started: Called when the user turn starts
    - on_user_turn_stopped: Called when the user turn ends
    - on_user_turn_stop_timeout: Called when the stop timeout ends a user turn its
      stop strategies didn't end.
    - on_user_turn_idle: Called when the user has been idle, with no background
      work in progress, for the configured timeout. A ``UserTurnIdleFrame`` is
      broadcast with it.
    - on_user_waiting: Called when the user has waited quietly on background
      work for the configured timeout. A ``UserWaitingFrame`` is broadcast with it.
    - on_user_turn_message_added: Called when a user message is written to context.
      In realtime mode (``realtime_service_mode=True``) the write is
      triggered by the assistant response start rather than the
      user-turn-end frame, so this fires decoupled from
      ``on_user_turn_stopped`` — subscribe here for the finalized user text.
    - on_user_mute_started: Called when the user becomes muted
    - on_user_mute_stopped: Called when the user becomes unmuted
    - on_user_backchannel: Called when the user acknowledges the bot without
      interrupting it, from a ``UserBackchannelFrame``

    Example::

        @aggregator.event_handler("on_user_turn_started")
        async def on_user_turn_started(aggregator, strategy: BaseUserTurnStartStrategy):
            ...

        @aggregator.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(aggregator, strategy: BaseUserTurnStopStrategy, message: UserTurnStoppedMessage):
            ...

        @aggregator.event_handler("on_user_turn_stop_timeout")
        async def on_user_turn_stop_timeout(aggregator):
            ...

        @aggregator.event_handler("on_user_turn_idle")
        async def on_user_turn_idle(aggregator):
            ...

        # In realtime mode (realtime_service_mode=True) the user message
        # is written when the assistant response starts, not at
        # user-turn-end — subscribe here for the finalized text.
        @aggregator.event_handler("on_user_turn_message_added")
        async def on_user_turn_message_added(aggregator, message: UserTurnMessageAddedMessage):
            ...

        @aggregator.event_handler("on_user_mute_started")
        async def on_user_mute_started(aggregator):
            ...

        @aggregator.event_handler("on_user_mute_stopped")
        async def on_user_mute_stopped(aggregator):
            ...

        @aggregator.event_handler("on_user_backchannel")
        async def on_user_backchannel(aggregator, message: UserBackchannelMessage):
            ...

    """

    def __init__(
        self,
        context: LLMContext,
        *,
        params: LLMUserAggregatorParams | None = None,
        _realtime_service_mode: bool | None = None,
        **kwargs,
    ):
        """Initialize the user context aggregator.

        Args:
            context: The LLM context for conversation storage.
            params: Configuration parameters for aggregation behavior.
            _realtime_service_mode: Pair-internal. Realtime-mode flag
                propagated from ``LLMContextAggregatorPair`` (``None`` =
                auto-configure from service metadata). Not intended for
                direct use — construct the aggregators via the pair.
            **kwargs: Additional arguments.
        """
        params = params or LLMUserAggregatorParams()
        super().__init__(
            context=context,
            role="user",
            add_tool_change_messages=params.add_tool_change_messages,
            **kwargs,
        )
        self._params = params

        self._register_event_handler("on_user_turn_started")
        self._register_event_handler("on_user_turn_stopped")
        self._register_event_handler("on_user_turn_stop_timeout")
        self._register_event_handler("on_user_turn_idle")
        self._register_event_handler("on_user_waiting")
        self._register_event_handler("on_user_turn_inference_triggered")
        self._register_event_handler("on_user_turn_message_added")
        self._register_event_handler("on_user_mute_started")
        self._register_event_handler("on_user_mute_stopped")
        self._register_event_handler("on_user_backchannel")

        # The kind of the LLM service. Three things it implies each decide a
        # behavior of their own here:
        #
        # - answers_user_turns_on_its_own: the service hears the user's audio
        #   itself and starts its answer from it, so the end of a user turn
        #   doesn't run the LLM, and an empty transcript doesn't mean the
        #   model missed the speech.
        # - user_transcript_can_arrive_after_turn_end: the user's transcript
        #   can arrive after the turn has ended. The user message is then
        #   written when the assistant response starts, and turn strategies
        #   don't wait for a transcript.
        # - keeps_own_conversation_history: the service's provider keeps its
        #   own copy of the conversation, so a context edit (an
        #   LLMMessagesAppendFrame, LLMMessagesUpdateFrame or
        #   LLMMessagesTransformFrame) goes on to the service.
        #
        # An explicit realtime_service_mode sets the kind: True a realtime
        # service, False a cascade LLM (legacy context writes). Left at None
        # (the default), the kind starts as a cascade LLM and follows the LLM
        # service's metadata (see _handle_llm_service_metadata).
        self._realtime_service_mode = _realtime_service_mode
        self._llm_kind = (
            LLMServiceKind.REALTIME if _realtime_service_mode else LLMServiceKind.CASCADE
        )

        self._turn_audio = _UserTurnAudio(params.audio_turns) if params.audio_turns else None
        user_turn_strategies = self._params.user_turn_strategies
        if user_turn_strategies is None:
            user_turn_strategies = (
                UserTurnStrategies(
                    stop=[SpeechTimeoutUserTurnStopStrategy(wait_for_transcript=False)]
                )
                if self._turn_audio
                else UserTurnStrategies()
            )

        # Deprecated path: translate filter_incomplete_user_turns into
        # the equivalent FilterIncompleteUserTurnStrategies wiring. The
        # DeprecationWarning is emitted in LLMUserAggregatorParams.__post_init__.
        if self._params.filter_incomplete_user_turns:
            user_turn_strategies = FilterIncompleteUserTurnStrategies(
                start=user_turn_strategies.start,
                stop=user_turn_strategies.stop,
                config=self._params.user_turn_completion_config,
            )
            self._params.user_turn_strategies = user_turn_strategies

        # No service has recommended strategies yet, so an extending list joins
        # the defaults.
        if self._params.user_turn_strategies is not None:
            user_turn_strategies = self._params.user_turn_strategies.merge_with(
                None, self._params.user_turn_strategies_params
            )

        # Realtime-mode strategy mutation: drop the transcription-based start
        # strategy and flip wait_for_transcript on stop strategies that expose
        # it, so turn-stop fires as soon as VAD / the turn analyzer / external
        # frames report end-of-speech.
        #
        # This only runs here when realtime mode was explicitly enabled. When
        # it's auto-configured (the default), the mutation is deferred to
        # _handle_llm_service_metadata, which also applies it on top of any
        # service-recommended external strategies.
        if self._llm_kind.user_transcript_can_arrive_after_turn_end:
            self._apply_realtime_mode_strategy_mutations(
                user_turn_strategies,
                are_user_provided_custom_strategies=self._params.user_turn_strategies is not None,
            )
        if self._llm_kind.answers_user_turns_on_its_own:
            self._disable_empty_user_turn_recovery()

        self._user_is_muted = False
        self._user_turn_start_timestamp = ""
        # One-shot guard: whether the first metadata frame of an LLM service
        # that hears the user's audio has been handled this session — see
        # _handle_llm_service_metadata.
        self._realtime_metadata_handled = False
        # Realtime-mode deferred-flush state. Realtime mode treats the
        # assistant response start as the "user turn ended" signal for
        # context-writing purposes, then waits up to this many seconds
        # for any in-flight ``TranscriptionFrame`` to land before
        # flushing — mirroring the cascade-mode pattern of waiting up
        # to ``ttfs_p99_latency`` after ``UserStoppedSpeakingFrame``.
        # Captured from the most recent ``STTMetadataFrame`` (which a
        # realtime LLM service may broadcast for its internal STT
        # pass), falling back to ``DEFAULT_TTFS_P99``.
        self._ttfs_p99_latency: float | None = None
        self._realtime_handoff_flush_task: asyncio.Task | None = None
        # Full transcript across the user turn. Each
        # `_on_user_turn_inference_triggered` push captures only the
        # new segment since the previous push (push_aggregation resets
        # `_aggregation` after writing to context); we accumulate those
        # segments here so the eventual `on_user_turn_stopped` event
        # surfaces the full turn transcript even when several
        # inferences fire before finalization.
        self._full_user_turn_aggregation: str | None = None

        # With expressive conversation on, the final readings of how the user
        # spoke, merged: for the user message, written at its head, and for the
        # turn, reported when it stops. A turn can write several messages.
        self._expressive = False
        self._perception: list[PerceptionSignal] | None = None
        self._turn_perception: list[PerceptionSignal] | None = None

        # Whether the current user turn interrupted the bot.
        self._user_turn_interrupted_bot = False
        self._consecutive_empty_user_turn_recoveries = 0

        # Whether the user speaking again voided the answer to words already in
        # the context. Without new words, the turn's next inference recovers it
        # like an empty user turn that interrupted the bot.
        self._user_turn_answer_voided = False

        self._user_turn_controller = UserTurnController(
            user_turn_strategies=user_turn_strategies,
            user_turn_strategies_params=self._params.user_turn_strategies_params,
            user_turn_stop_timeout=self._params.user_turn_stop_timeout,
        )
        self._user_turn_controller.add_event_handler("on_push_frame", self._on_push_frame)
        self._user_turn_controller.add_event_handler("on_broadcast_frame", self._on_broadcast_frame)
        self._user_turn_controller.add_event_handler(
            "on_user_turn_speculation_cancelled", self._on_user_turn_speculation_cancelled
        )
        self._user_turn_controller.add_event_handler(
            "on_user_turn_resumed", self._on_user_turn_resumed
        )
        self._user_turn_controller.add_event_handler(
            "on_user_turn_started", self._on_user_turn_started
        )
        self._user_turn_controller.add_event_handler(
            "on_user_turn_inference_triggered", self._on_user_turn_inference_triggered
        )
        self._user_turn_controller.add_event_handler(
            "on_user_turn_stopped", self._on_user_turn_stopped
        )
        self._user_turn_controller.add_event_handler(
            "on_user_turn_stop_timeout", self._on_user_turn_stop_timeout
        )
        self._user_turn_controller.add_event_handler(
            "on_reset_aggregation", self._on_reset_aggregation
        )

        self._user_idle_controller = UserIdleController(
            user_idle_timeout=self._params.user_idle_timeout,
            user_waiting_timeout=self._params.user_waiting_timeout,
            user_idle_on_client_connected=self._params.user_idle_on_client_connected,
        )
        self._user_idle_controller.add_event_handler("on_user_turn_idle", self._on_user_turn_idle)
        self._user_idle_controller.add_event_handler("on_user_waiting", self._on_user_waiting)

        # VAD controller. Without an analyzer of the user's, a default one is
        # created at setup, and runs while the active strategies need VAD; see
        # _setup_default_vad() and _update_default_vad().
        self._vad_controller: VADController | None = None
        self._vad_is_default = (
            self._params.vad_analyzer is None and user_turn_strategies.requires_vad
        )
        self._vad_active = True
        if self._params.vad_analyzer:
            self._vad_controller = self._create_vad_controller(self._params.vad_analyzer)

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the aggregator.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        self._expressive = setup.enable_expressive_conversation
        if self._vad_is_default:
            await self._setup_default_vad(setup.audio_in_sample_rate)
        if self._vad_controller:
            await self._vad_controller.setup(setup)

        await self._user_turn_controller.setup(setup)

        await self._user_idle_controller.setup(setup)

        for s in self._params.user_mute_strategies:
            await s.setup(setup)

    async def cleanup(self):
        """Release this aggregator's resources at teardown."""
        await super().cleanup()

        await self._cancel_realtime_handoff_flush_task()
        if self._turn_audio:
            self._turn_audio.reset()

        if self._vad_controller:
            await self._vad_controller.cleanup()

        await self._user_turn_controller.cleanup()
        await self._user_idle_controller.cleanup()

        for s in self._params.user_mute_strategies:
            await s.cleanup()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process frames for user speech aggregation and context management.

        Args:
            frame: The frame to process.
            direction: The direction of frame flow in the pipeline.
        """
        await super().process_frame(frame, direction)

        if await self._maybe_mute_frame(frame):
            return

        if (
            self._turn_audio
            and self._turn_audio.sealed
            and isinstance(
                frame,
                (
                    TranscriptionFrame,
                    InterimTranscriptionFrame,
                    EagerTranscriptionFrame,
                    TranscriptionFinalizedFrame,
                ),
            )
        ):
            # The WAV already owns this turn. Feeding late STT to either the
            # text buffer or the start strategies can create a phantom turn.
            return

        if self._turn_audio and isinstance(frame, (EndFrame, CancelFrame, LLMMessagesUpdateFrame)):
            self._turn_audio.reset()

        if (
            self._turn_audio
            and self._llm_kind is LLMServiceKind.CASCADE
            and not self._user_is_muted
            and direction == FrameDirection.DOWNSTREAM
            and isinstance(frame, InputAudioRawFrame)
        ):
            self._turn_audio.append(frame)

        if isinstance(frame, StartFrame):
            await self.push_frame(frame, direction)
            await self._start(frame)
        elif isinstance(frame, EndFrame):
            # Push EndFrame before stop(), because stop() waits on the task to
            # finish and the task finishes when EndFrame is processed.
            await self.push_frame(frame, direction)
            await self._stop(frame)
        elif isinstance(frame, CancelFrame):
            await self._cancel(frame)
            await self.push_frame(frame, direction)
        elif isinstance(frame, TranscriptionFrame):
            self._handle_perception(frame.perception)
            await self._handle_transcription(frame)
        elif isinstance(
            frame,
            (
                InterimTranscriptionFrame,
                TranscriptionFinalizedFrame,
                TranslationFrame,
                EagerTranscriptionFrame,
            ),
        ):
            # Interim transcriptions, finalization confirmations, translations
            # and eager end-of-turn transcripts are consumed here and not pushed
            # downstream, same as final TranscriptionFrame. The turn strategies
            # still see them: the controller is fed every frame below.
            pass
        elif isinstance(frame, UserBackchannelFrame):
            message = UserBackchannelMessage(
                content=frame.text, timestamp=frame.timestamp, user_id=frame.user_id
            )
            await self._call_event_handler("on_user_backchannel", message)
            await self.push_frame(frame, direction)
        elif isinstance(frame, LLMRunFrame):
            await self._handle_llm_run(frame)
        elif isinstance(frame, LLMMessagesAppendFrame):
            await self._handle_llm_messages_append(frame)
        elif isinstance(frame, LLMMessagesUpdateFrame):
            await self._handle_llm_messages_update(frame)
        elif isinstance(frame, LLMMessagesTransformFrame):
            await self._handle_llm_messages_transform(frame)
        elif isinstance(frame, LLMSetToolsFrame):
            # Normalize and validate (a plain list of direct functions / FunctionSchema
            # objects becomes a ToolsSchema) so the tool-change diff and
            # set_tools see a consistent type.
            normalized_tools = LLMContext._normalize_and_validate_tools(frame.tools)
            self._maybe_add_tool_change_messages(normalized_tools)
            self.set_tools(normalized_tools)
            # Push the LLMSetToolsFrame as well, since speech-to-speech LLM
            # services (like OpenAI Realtime) may need to know about tool
            # changes; unlike text-based LLM services they won't just "pick up
            # the change" on the next LLM run, as the LLM is continuously
            # running.
            await self.push_frame(frame, direction)
        elif isinstance(frame, LLMSetToolChoiceFrame):
            self.set_tool_choice(frame.tool_choice)
        elif isinstance(frame, ServiceMetadataFrame):
            await self._handle_service_metadata(frame)
            await self.push_frame(frame, direction)
        elif isinstance(frame, ProposedUserStartedSpeakingFrame):
            # A proposal is resolved once. Forwarding one our own strategies
            # resolve would let a resolver further down the pipeline decide the
            # same turn a second time.
            if not self._user_turn_controller.resolves_proposed_turn_start_frames:
                await self.push_frame(frame, direction)
        elif isinstance(frame, ProposedUserStoppedSpeakingFrame):
            if not self._user_turn_controller.resolves_proposed_turn_stop_frames:
                await self.push_frame(frame, direction)
        else:
            await self.push_frame(frame, direction)

        if self._vad_controller and self._vad_active:
            await self._vad_controller.process_frame(frame)

        await self._user_turn_controller.process_frame(frame)

        await self._user_idle_controller.process_frame(frame)

    async def reset(self):
        """Reset the aggregation state, with the turn's reading of how the user spoke."""
        await super().reset()
        self._perception = None

    async def push_aggregation(self) -> str:
        """Push the current aggregation."""
        return await self._push_aggregation()

    async def _push_aggregation(self, *, run_llm: bool = True) -> str:
        """Write the aggregated user turn to the context.

        With nothing new to write after the user speaking again voided the
        answer to the words already written, it recovers that answer like an
        empty user turn that interrupted the bot.

        Args:
            run_llm: Whether to emit the :class:`LLMContextFrame` that runs
                inference. False when the response is already generated — an
                eager end of turn that held — and only the context write is
                still owed.

        Returns:
            The text written, or "" when there was nothing to write.
        """
        if len(self._aggregation) == 0:
            if run_llm and self._user_turn_answer_voided:
                self._user_turn_answer_voided = False
                await self._maybe_recover_empty_user_turn(interrupted_bot=True, turn_inference=True)
            return ""

        aggregation = self.aggregation_string()
        perception = self._perception
        content = f"{format_perception(perception)} {aggregation}" if perception else aggregation
        provider_item_ids = self._aggregation_provider_item_ids
        await self.reset()
        message = cast(LLMContextMessage, {"role": self.role, "content": content})
        self._context.add_message(message)
        await self._push_realtime_message_written(
            message, provider_item_ids, FrameDirection.DOWNSTREAM
        )
        await self.broadcast_frame(
            LLMContextUserTurnFrame,
            text=aggregation,
            timestamp=self._user_turn_start_timestamp,
            perception=perception,
        )
        if run_llm:
            await self._run_llm()

        message = UserTurnMessageAddedMessage(
            content=aggregation, timestamp=self._user_turn_start_timestamp
        )
        await self._call_event_handler("on_user_turn_message_added", message)

        return aggregation

    async def _run_llm(self):
        self._user_turn_answer_voided = False
        frame = await self.push_context_frame()
        # A stop strategy that waits for the inference, such as
        # LLMTurnCompletionUserTurnStopStrategy, waits for this one.
        await self._user_turn_controller.process_frame(frame)

    async def _start(self, frame: StartFrame):
        await self._start_controllers()

    async def _stop(self, frame: EndFrame):
        if self._llm_kind.user_transcript_can_arrive_after_turn_end:
            # Realtime mode: cancel any pending deferred handoff flush
            # and commit trailing user content directly. The
            # on_user_turn_stopped event already fired (if turn frames
            # were emitted), so don't re-fire it from session end.
            await self._cancel_realtime_handoff_flush_task()
            await self.push_aggregation()
        else:
            await self._maybe_emit_user_turn_stopped(on_session_end=True)
        await self._stop_controllers()

    async def _cancel(self, frame: CancelFrame):
        # See _stop — same realtime-mode vs cascade dispatch.
        if self._llm_kind.user_transcript_can_arrive_after_turn_end:
            await self._cancel_realtime_handoff_flush_task()
            await self.push_aggregation()
        else:
            await self._maybe_emit_user_turn_stopped(on_session_end=True)
        await self._stop_controllers()

    def _apply_realtime_mode_strategy_mutations(
        self, user_turn_strategies: UserTurnStrategies, are_user_provided_custom_strategies: bool
    ) -> None:
        """Mutate turn strategies for realtime mode.

        Drops ``TranscriptionUserTurnStartStrategy`` from the start strategies
        (transcripts shouldn't start a turn when the realtime service drives
        the conversation) and flips ``wait_for_transcript=False`` on stop
        strategies that expose the flag, so end-of-turn fires as soon as VAD /
        the turn analyzer reports end-of-speech.
        """
        start_strategies = user_turn_strategies.start or []
        dropped: list[str] = []
        kept_start: list[BaseUserTurnStartStrategy] = []
        for s in start_strategies:
            if isinstance(s, TranscriptionUserTurnStartStrategy):
                dropped.append(s.__class__.__name__)
            else:
                kept_start.append(s)
        user_turn_strategies.start = kept_start

        flipped: list[str] = []
        for s in user_turn_strategies.stop or []:
            if getattr(s, "wait_for_transcript", False):
                try:
                    # The flag is a property on some stop strategies, not on the base.
                    s.wait_for_transcript = False  # pyright: ignore[reportAttributeAccessIssue]
                    flipped.append(s.__class__.__name__)
                except AttributeError:
                    # Strategy exposes the property but no setter — skip.
                    pass

        if not dropped and not flipped:
            return

        msg = (
            f"{self}: realtime mode — mutated turn strategies: "
            f"dropped {dropped or 'no'} start strategy(ies); set "
            f"wait_for_transcript=False on {flipped or 'no'} stop strategy(ies)."
        )
        if are_user_provided_custom_strategies:
            logger.warning(msg)
        else:
            logger.debug(msg)

    def _disable_empty_user_turn_recovery(self):
        """Turn off empty user turn recovery for realtime mode.

        A realtime LLM service hears the user's audio directly, so an empty
        transcript doesn't mean the model missed the speech.
        """
        if self._params.empty_user_turn is None:
            return
        self._params.empty_user_turn = None
        logger.debug(
            f"{self}: realtime mode — empty user turn recovery disabled; the realtime "
            "LLM service hears the user's audio directly."
        )

    async def _handle_service_metadata(self, frame: ServiceMetadataFrame):
        """Dispatch a service metadata frame.

        Any service may recommend user turn strategies via the base
        ``user_turn_strategies`` field, so apply that first — regardless of
        service type or realtime mode — then run type-specific handling.
        """
        await self._handle_service_user_turn_strategies(
            frame.service_name, frame.user_turn_strategies
        )
        if isinstance(frame, STTMetadataFrame):
            await self._handle_stt_metadata(frame)
        elif isinstance(frame, LLMServiceMetadataFrame):
            await self._handle_llm_service_metadata(frame)

    async def _handle_stt_metadata(self, frame: STTMetadataFrame):
        """Handle an ``STTMetadataFrame`` broadcast by an STT service at start.

        Captures the STT TTFS P99 so the realtime-mode deferred handoff flush can
        size itself to the real transcript-arrival latency. Any recommended user
        turn strategies were already applied by ``_handle_service_metadata``.
        """
        self._ttfs_p99_latency = frame.ttfs_p99_latency

    async def _handle_service_user_turn_strategies(
        self, service_name: str, user_turn_strategies: UserTurnStrategies | None
    ):
        """Apply user turn strategies a service recommends via its metadata frame.

        The user's own ``user_turn_strategies`` replace them, except for a list
        ``user_turn_strategies_params`` extends, which the user's strategies are
        added to. ``update_strategies`` is idempotent, so this is safe to re-run
        on a later broadcast (e.g. a ServiceSwitcher switch).
        """
        if user_turn_strategies is None:
            return

        provided = self._params.user_turn_strategies
        params = self._params.user_turn_strategies_params
        if provided is not None and params.replaces_service_strategies:
            logger.debug(
                f"{self}: ignoring user turn strategies recommended by "
                f"`{service_name}`; using the user-provided strategies."
            )
            self._warn_on_discarded_interruption_setting(service_name, user_turn_strategies)
            return

        logger.debug(f"{self}: applying user turn strategies recommended by `{service_name}`.")
        strategies = (
            provided.merge_with(user_turn_strategies, params) if provided else user_turn_strategies
        )
        await self._user_turn_controller.update_strategies(strategies)
        self._update_default_vad()

    def _create_vad_controller(self, vad_analyzer: VADAnalyzer) -> VADController:
        controller = VADController(vad_analyzer, audio_idle_timeout=self._params.audio_idle_timeout)
        controller.add_event_handler("on_speech_started", self._on_vad_speech_started)
        controller.add_event_handler("on_speech_stopped", self._on_vad_speech_stopped)
        controller.add_event_handler("on_speech_activity", self._on_vad_speech_activity)
        controller.add_event_handler("on_push_frame", self._on_push_frame)
        controller.add_event_handler("on_broadcast_frame", self._on_broadcast_frame)
        return controller

    async def _setup_default_vad(self, sample_rate: int):
        """Create the default Silero VAD analyzer, if it supports the input sample rate."""
        if self._vad_controller:
            return
        if sample_rate not in (8000, 16000):
            logger.warning(
                f"{self}: no default VAD analyzer, as Silero needs 8000 or 16000 Hz input "
                f"(audio_in_sample_rate: {sample_rate}). Pass a vad_analyzer if the user "
                "turn strategies need one."
            )
            return
        from pipecat.audio.vad.silero import SileroVADAnalyzer

        # Loading the model takes a moment; keep it off the event loop.
        vad_analyzer = await asyncio.to_thread(SileroVADAnalyzer)
        self._vad_controller = self._create_vad_controller(vad_analyzer)
        logger.debug(f"{self}: no VAD analyzer given; using SileroVADAnalyzer.")

    def _update_default_vad(self):
        """Run the default VAD analyzer only while the active strategies need it."""
        if not self._vad_is_default:
            return
        active = self._user_turn_controller.user_turn_strategies.requires_vad
        if active != self._vad_active:
            self._vad_active = active
            if active:
                logger.debug(
                    f"{self}: default VAD analyzer running; the active strategies need it."
                )
            else:
                logger.debug(
                    f"{self}: default VAD analyzer stopped; the active strategies don't need it."
                )

    def _warn_on_discarded_interruption_setting(
        self, service_name: str, recommended: UserTurnStrategies
    ):
        """Warn when (maybe unintentionally) overruling a service silently turns interruptions back on.

        A service recommends turn strategies by putting them on its
        ``ServiceMetadataFrame.user_turn_strategies``, and one configured with
        ``should_interrupt=False`` carries that setting there. User-provided
        strategies that replace both lists discard the recommendation whole — so the pipeline would
        start interrupting with no indication why.

        Passing ``ExternalUserTurnStrategies`` explicitly was a safe way to opt
        out of the recommendation until 1.8.0, because the external start
        strategy never interrupted no matter how it was constructed. It
        broadcasts the interruption now, so explicit strategies can contradict
        the service, and this warning names the two ways to reconcile them.

        Only that container is checked. A ``UserTurnStrategies`` assembled by
        hand around a bare ``ExternalUserTurnStartStrategy`` contradicts the
        service the same way and goes unwarned — not expected to come up often
        enough to justify inspecting the individual strategies.
        """
        if not isinstance(recommended, ExternalUserTurnStrategies):
            return
        if recommended.enable_interruptions:
            return

        provided = self._params.user_turn_strategies
        if (
            not isinstance(provided, ExternalUserTurnStrategies)
            or not provided.enable_interruptions
        ):
            return

        logger.warning(
            f"{self}: `{service_name}` asked for interruptions to stay off, but the "
            "user-provided `ExternalUserTurnStrategies` leaves them on, so the bot will "
            "be interrupted when the user starts speaking. Drop `user_turn_strategies` to "
            "use the service's recommendation, or pass "
            "`ExternalUserTurnStrategies(enable_interruptions=False)`."
        )

    async def _handle_llm_service_metadata(self, frame: LLMServiceMetadataFrame):
        """Handle an ``LLMServiceMetadataFrame`` broadcast by an LLM service.

        A cascade LLM needs no configuration. For a realtime or an audio-input
        service, record the service's kind when the user left
        ``realtime_service_mode`` unset (``None``); an
        explicit ``True``/``False`` is honored as-is (``False`` opts out
        silently). When the user's transcript can arrive after the turn's
        end, strip transcript dependence from the active strategies —
        including any external strategies ``_handle_service_metadata`` just
        adopted.

        The strategy mutation re-runs on every broadcast (so a re-adopted
        recommendation is re-mutated, e.g. after a ServiceSwitcher switch); only
        the log is one-shot. ``update_strategies`` is idempotent, so
        re-applying is safe.

        A service that keeps its own conversation history is sent the context
        in an ``LLMContextRealtimeAttachFrame``, on every broadcast, so that
        a service a ServiceSwitcher switches to gets it too.
        """
        if frame.kind is LLMServiceKind.CASCADE:
            return

        if self._realtime_service_mode is None:
            self._llm_kind = frame.kind
            if self._turn_audio:
                self._turn_audio.reset()

        if self._llm_kind.keeps_own_conversation_history:
            await self.push_frame(LLMContextRealtimeAttachFrame(context=self._context))

        # Log once per session.
        if not self._realtime_metadata_handled:
            self._realtime_metadata_handled = True
            if self._realtime_service_mode is None:
                kind = "realtime" if frame.kind is LLMServiceKind.REALTIME else "audio-input"
                logger.debug(
                    f"{self}: detected {kind} service `{frame.service_name}`; "
                    "auto-configured for it."
                )

        # An explicit realtime_service_mode=False leaves the kind a cascade
        # LLM's: the user opted out, which is honored silently.
        if self._llm_kind.answers_user_turns_on_its_own:
            self._disable_empty_user_turn_recovery()

        if self._llm_kind.user_transcript_can_arrive_after_turn_end:
            strategies = self._user_turn_controller.user_turn_strategies
            self._apply_realtime_mode_strategy_mutations(
                strategies,
                are_user_provided_custom_strategies=self._params.user_turn_strategies is not None,
            )
            await self._user_turn_controller.update_strategies(strategies)
            self._update_default_vad()

    async def _realtime_handoff_flush(self) -> None:
        """Commit the user message in realtime mode, allowing for late transcripts.

        Called by the paired assistant half when the assistant response
        starts — realtime mode treats that as the user turn's end
        signal for context-writing purposes (in place of
        ``UserStoppedSpeakingFrame``). Realtime services may deliver
        the finalized user ``TranscriptionFrame`` in pieces, and some
        deliver it only after the assistant starts responding, so we
        always defer the flush by ``ttfs_p99_latency`` to let any
        in-flight transcript land. The ``_realtime_handoff_flush_immediate``
        failsafe on ``LLMFullResponseEndFrame`` catches any stragglers.
        """
        # Cancel any prior deferred flush task — a new turn supersedes it.
        await self._cancel_realtime_handoff_flush_task()

        self._realtime_handoff_flush_task = self.create_task(
            self._realtime_deferred_handoff_flush(),
            name=f"{self}::realtime_handoff_flush",
        )

    async def _realtime_deferred_handoff_flush(self) -> None:
        """Wait one ``ttfs_p99_latency`` window, then flush whatever has arrived."""
        wait = self._ttfs_p99_latency if self._ttfs_p99_latency is not None else DEFAULT_TTFS_P99
        await asyncio.sleep(wait)
        if self._aggregation:
            await self.push_aggregation()
            self._user_turn_start_timestamp = ""

    async def _realtime_handoff_flush_immediate(self) -> None:
        """Failsafe flush invoked when the assistant response ends.

        By the time the assistant response has fully completed, even
        slow transcripts should have landed. Cancel any pending
        deferred flush and write the user message now so it precedes
        the assistant message in context.
        """
        await self._cancel_realtime_handoff_flush_task()
        if self._aggregation:
            await self.push_aggregation()
            self._user_turn_start_timestamp = ""

    async def _cancel_realtime_handoff_flush_task(self) -> None:
        if self._realtime_handoff_flush_task is None:
            return
        if not self._realtime_handoff_flush_task.done():
            await self.cancel_task(self._realtime_handoff_flush_task)
        self._realtime_handoff_flush_task = None

    async def _realtime_handle_context_edit(
        self, frame: LLMMessagesAppendFrame | LLMMessagesUpdateFrame | LLMMessagesTransformFrame
    ):
        """Pass a context edit on, so the realtime service can take it in straight away.

        In a cascade pipeline, the user aggregator handles an
        ``LLMMessagesAppendFrame``, an ``LLMMessagesUpdateFrame`` or an
        ``LLMMessagesTransformFrame``: it changes the context and triggers an
        LLM run. In a realtime pipeline, it passes the frame on. The realtime
        service takes the change into its session straight away, and the
        assistant aggregator records it in the context and decides when the
        model should answer it, waiting for the bot and the user to stop
        talking. (The paths differ because a cascade LLM only reads the
        context when it runs, while a realtime service takes a change in
        without answering, so it's already in its session for whatever it
        answers next.)

        An audio-input service reads the context each time it runs, as a
        cascade LLM does, so its context edits take the cascade path.

        :class:`~pipecat.services.realtime_context_sync.RealtimeContextSync`
        explains why the service takes the change from the frame, not from
        the context.
        """
        # The frame has to reach the assistant aggregator, or the context
        # never gets the change. On its way it can wait behind the bot's
        # speech, where an interruption would drop it.
        frame.interruptible = False
        await self.push_frame(frame)

    async def _start_controllers(self):
        if self._vad_controller:
            await self._vad_controller.start()
        await self._user_turn_controller.start()

    async def _stop_controllers(self):
        # At session end the controllers' timers can only report what ending
        # looks like: no audio arriving, no turn finishing, the user idle. They
        # stop here, while what they hold (the VAD analyzer, the turn
        # strategies) may be shared and is released in cleanup() instead.
        await self._cancel_realtime_handoff_flush_task()
        if self._vad_controller:
            await self._vad_controller.stop()
        await self._user_turn_controller.stop()
        await self._user_idle_controller.stop()

    async def _maybe_mute_frame(self, frame: Frame):
        # Lifecycle frames should never be muted and should not trigger mute
        # state changes. Evaluating mute strategies on StartFrame would
        # broadcast UserMuteStartedFrame before StartFrame reaches downstream
        # processors.
        if isinstance(frame, (StartFrame, EndFrame, CancelFrame)):
            return False

        should_mute_frame = self._user_is_muted and isinstance(
            frame,
            (
                InterruptionFrame,
                VADUserStartedSpeakingFrame,
                VADUserStoppedSpeakingFrame,
                ProposedUserStartedSpeakingFrame,
                ProposedUserStoppedSpeakingFrame,
                UserStartedSpeakingFrame,
                UserStoppedSpeakingFrame,
                InputAudioRawFrame,
                InterimTranscriptionFrame,
                TranscriptionFrame,
                TranscriptionFinalizedFrame,
                EagerTranscriptionFrame,
                UserBackchannelFrame,
            ),
        )

        if should_mute_frame:
            logger.trace(f"{frame.name} suppressed - user currently muted")

        should_mute_next_time = False
        for s in self._params.user_mute_strategies:
            should_mute_next_time |= await s.process_frame(frame)

        if should_mute_next_time != self._user_is_muted:
            logger.debug(f"{self}: user is now {'muted' if should_mute_next_time else 'unmuted'}")
            self._user_is_muted = should_mute_next_time

            # Emit mute state change events
            if self._user_is_muted:
                if self._turn_audio:
                    self._turn_audio.reset()
                await self._call_event_handler("on_user_mute_started")
                await self.broadcast_frame(UserMuteStartedFrame)
            else:
                await self._call_event_handler("on_user_mute_stopped")
                await self.broadcast_frame(UserMuteStoppedFrame)

        return should_mute_frame

    async def _handle_llm_run(self, frame: LLMRunFrame):
        await self.push_context_frame()

    async def _handle_llm_messages_append(self, frame: LLMMessagesAppendFrame):
        if self._llm_kind.keeps_own_conversation_history:
            await self._realtime_handle_context_edit(frame)
            return
        self.add_messages(frame.messages)
        if frame.run_llm:
            await self.push_context_frame()

    async def _handle_llm_messages_update(self, frame: LLMMessagesUpdateFrame):
        if self._llm_kind.keeps_own_conversation_history:
            await self._realtime_handle_context_edit(frame)
            return
        pending_before = self._pending_tool_call_ids()
        self.set_messages(frame.messages)
        await self._cancel_function_calls_removed(pending_before, FrameDirection.DOWNSTREAM)
        if frame.run_llm:
            await self.push_context_frame()

    async def _handle_llm_messages_transform(self, frame: LLMMessagesTransformFrame):
        if self._llm_kind.keeps_own_conversation_history:
            await self._realtime_handle_context_edit(frame)
            return
        pending_before = self._pending_tool_call_ids()
        self.transform_messages(frame.transform)
        await self._cancel_function_calls_removed(pending_before, FrameDirection.DOWNSTREAM)
        if frame.run_llm:
            await self.push_context_frame()

    def _handle_perception(self, signals: list[PerceptionSignal] | None):
        if not self._expressive or not signals:
            return
        self._perception = merge_perception(self._perception, signals)
        self._turn_perception = merge_perception(self._turn_perception, signals)

    async def _handle_transcription(self, frame: TranscriptionFrame):
        text = frame.text

        # Make sure we really have some text.
        if not text.strip():
            return

        # In realtime mode with a service that doesn't emit user-turn
        # frames (Gemini Live, AWS Nova Sonic, Ultravox),
        # ``_on_user_turn_started`` never fires, so seed
        # ``_user_turn_start_timestamp`` here from the first transcript
        # so the eventual ``on_user_turn_message_added`` event carries one.
        # Harmless in cascade mode — turn frames set it before this
        # runs (the timestamp check is a no-op).
        if not self._user_turn_start_timestamp:
            self._user_turn_start_timestamp = time_now_iso8601()

        # Transcriptions never include inter-part spaces (so far).
        self._aggregation.append(
            TextPartForConcatenation(
                text, includes_inter_part_spaces=frame.includes_inter_frame_spaces
            )
        )
        self._aggregate_provider_item(frame)

    async def _queued_broadcast_frame(self, frame_cls: type[Frame], **kwargs):
        """Broadcasts a frame upstream and queues it for internal processing.

        Queues the frame so it flows through `process_frame` and is handled
        internally (e.g. by the `UserTurnController`). The upstream frame is
        pushed directly. The two frames are marked as broadcast siblings, as
        `broadcast_frame` marks them, so observers report the moment once.

        Args:
            frame_cls: The class of the frame to be broadcasted.
            **kwargs: Keyword arguments to be passed to the frame's constructor.

        """
        downstream_frame = frame_cls(**kwargs)
        upstream_frame = frame_cls(**kwargs)
        downstream_frame.broadcast_sibling_id = upstream_frame.id
        upstream_frame.broadcast_sibling_id = downstream_frame.id
        await self.queue_frame(downstream_frame)
        await self.push_frame(upstream_frame, FrameDirection.UPSTREAM)

    async def _on_push_frame(
        self, controller, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM
    ):
        await self.queue_frame(frame, direction)

    async def _on_broadcast_frame(self, controller, frame_cls: type[Frame], **kwargs):
        await self._queued_broadcast_frame(frame_cls, **kwargs)

    async def _on_user_turn_resumed(self, controller, params: UserTurnResumedParams):
        if not params.inference_triggered:
            return
        if self._turn_audio and self._turn_audio.sealed:
            self._turn_audio.start()

        # The user is still talking, so the answer started for the turn so far
        # is void. An interruption stops it wherever it got to. A turn that
        # doesn't interrupt the bot only withdraws a speculation.
        if params.enable_interruptions:
            await self.broadcast_interruption()
            # An answer ran only if the turn's words were written for it.
            self._user_turn_answer_voided = bool(self._full_user_turn_aggregation)
        else:
            await self.broadcast_frame(UserTurnResponseCancelFrame)

    async def _on_user_turn_speculation_cancelled(self, controller):
        # Broadcast rather than queued, so it reaches a downstream gate ahead of
        # the turn end that follows it. Queued, it would arrive after, and the
        # gate would release the response this withdraws.
        await self.broadcast_frame(UserTurnResponseCancelFrame)

    async def _on_vad_speech_started(self, controller):
        await self._queued_broadcast_frame(
            VADUserStartedSpeakingFrame,
            start_secs=controller._vad_analyzer.params.start_secs,
        )

    async def _on_vad_speech_stopped(self, controller):
        await self._queued_broadcast_frame(
            VADUserStoppedSpeakingFrame,
            stop_secs=controller._vad_analyzer.params.stop_secs,
        )

    async def _on_vad_speech_activity(self, controller):
        await self._queued_broadcast_frame(UserSpeakingFrame)

    async def _on_user_turn_started(
        self,
        controller: UserTurnController,
        strategy: BaseUserTurnStartStrategy,
        params: UserTurnStartedParams,
    ):
        logger.debug(f"{self}: User started speaking (strategy: {strategy})")

        if self._turn_audio and self._llm_kind is LLMServiceKind.CASCADE:
            self._turn_audio.start()
        self._user_turn_start_timestamp = time_now_iso8601()
        self._full_user_turn_aggregation = None
        self._user_turn_answer_voided = False

        # Unless the bot is waiting for the user, it's thinking, speaking or
        # running a function call, and the interruption below cancels that.
        self._user_turn_interrupted_bot = (
            params.enable_interruptions and not self._user_idle_controller.waiting_for_user
        )

        if params.enable_user_speaking_frames:
            await self.broadcast_frame(UserStartedSpeakingFrame)

        await self._user_idle_controller.process_frame(UserStartedSpeakingFrame())

        if params.enable_interruptions:
            await self.broadcast_interruption()

        await self._call_event_handler("on_user_turn_started", strategy)

    async def _on_user_turn_inference_triggered(
        self,
        controller: UserTurnController,
        strategy: BaseUserTurnStopStrategy,
        speculation: UserTurnSpeculation | None = None,
    ):
        if self._llm_kind.answers_user_turns_on_its_own:
            # The service answers the turn on its own, so there is no
            # inference to trigger here. Fire the event without pushing
            # aggregation.
            logger.debug(
                f"{self}: User turn inference triggered (strategy: {strategy}) "
                "[realtime mode: event-only, no context push]"
            )
            await self._call_event_handler("on_user_turn_inference_triggered", strategy)
            return

        if speculation:
            logger.debug(
                f"{self}: User turn inference triggered speculatively (strategy: {strategy})"
            )
            await self._run_speculative_inference(speculation)
            await self._call_event_handler("on_user_turn_inference_triggered", strategy)
            return

        logger.debug(f"{self}: User turn inference triggered (strategy: {strategy})")

        # Push aggregation now: this writes the user message segment to
        # the context and emits LLMContextFrame, which kicks LLM
        # inference. Concatenate the segment into
        # `_full_user_turn_aggregation` so multiple inferences in the
        # same turn don't lose earlier segments from the eventual
        # `on_user_turn_stopped` event.
        segment = await self.push_aggregation()
        if segment:
            if self._full_user_turn_aggregation:
                self._full_user_turn_aggregation = (
                    f"{self._full_user_turn_aggregation} {segment}".strip()
                )
            else:
                self._full_user_turn_aggregation = segment
        elif self._turn_audio and not self._full_user_turn_aggregation:
            # Completion-based stop strategies wait for this inference to
            # decide whether the turn can end.
            await self._submit_turn_audio()

        await self._call_event_handler("on_user_turn_inference_triggered", strategy)

    async def _submit_turn_audio(self) -> bool:
        """Submit a WAV once, before a completion gate or at finalization."""
        capture = self._turn_audio
        if not capture or capture.sealed:
            return True
        audio = capture.finish()
        if audio is None:
            return True
        # Seal before the encoder yields. Only a new speech boundary or a
        # reset can admit another transcript or recording.
        capture.sealed = True
        generation = capture.generation
        message = await LLMContext.create_audio_message(audio_frames=[audio])
        if generation != capture.generation:
            return False
        self._context.add_message(message)
        await self._run_llm()
        return True

    async def _run_speculative_inference(self, speculation: UserTurnSpeculation):
        """Run an inference for a turn that hasn't ended yet.

        The turn is still open, so the context must not record it. The inference
        runs against a provisional copy carrying the speculated turn and its reading:
        nothing here mutates the real context, and ``_aggregation`` keeps
        accumulating for whenever the turn does end. The response is held
        downstream until the turn is confirmed, and discarded if it isn't.

        The turn is broadcast as a speculation first. Queued ahead of the
        inference, it passes the LLM before the response is held, while the
        turn written once it ends waits for the inference to finish.

        The speculated turn is whatever of the turn the context doesn't hold
        yet: transcripts committed earlier in the turn but not written, then the
        predicted text. Transcripts an earlier inference in the turn wrote are
        already in the context.

        Args:
            speculation: The speculation to run, from the stop strategy that
                started it.
        """
        text = concatenate_aggregated_text(
            [
                *self._aggregation,
                TextPartForConcatenation(speculation.text, includes_inter_part_spaces=False),
            ]
        )
        perception = speculation.perception if self._expressive else None
        content = f"{format_perception(perception)} {text}" if perception else text
        await self.broadcast_frame(
            LLMContextUserTurnFrame,
            text=text,
            timestamp=self._user_turn_start_timestamp,
            perception=perception,
            speculation=True,
        )
        provisional = LLMContext(
            messages=[
                *self._context.messages,
                cast(LLMContextMessage, {"role": self.role, "content": content}),
            ],
            tools=self._context.tools,
            tool_choice=self._context.tool_choice,
        )
        frame = LLMContextFrame(context=provisional, speculation=True)
        await self.push_frame(frame)
        # A stop strategy that waits for the inference decides on this one too.
        await self._user_turn_controller.process_frame(frame)

    async def _on_user_turn_stopped(
        self,
        controller: UserTurnController,
        strategy: BaseUserTurnStopStrategy,
        params: UserTurnStoppedParams,
    ):
        logger.debug(f"{self}: User stopped speaking (strategy: {strategy})")

        if params.enable_user_speaking_frames:
            await self.broadcast_frame(UserStoppedSpeakingFrame)

        await self._user_idle_controller.process_frame(UserStoppedSpeakingFrame())

        if self._llm_kind.user_transcript_can_arrive_after_turn_end:
            # Realtime mode: the user message isn't finalized at
            # turn-stop time — the assistant response start is the
            # effective end-of-turn signal, and the user message is
            # written then. Content is None here; subscribers wanting
            # the finalized text use on_user_turn_message_added instead.
            message = UserTurnStoppedMessage(
                content=None, timestamp=self._user_turn_start_timestamp
            )
            await self._call_event_handler("on_user_turn_stopped", strategy, message)
            return

        # A turn end that confirms a speculation has its response already: the
        # context write is all that's left, and running inference again would
        # answer the same turn twice.
        await self._maybe_emit_user_turn_stopped(strategy, run_llm=not params.confirms_speculation)

    async def _on_reset_aggregation(
        self, controller: UserTurnController, strategy: BaseUserTurnStartStrategy
    ):
        logger.debug(f"{self}: Resetting aggregation (strategy: {strategy})")
        await self.reset()
        if self._turn_audio:
            self._turn_audio.reset()
        self._turn_perception = None

    async def _on_user_turn_stop_timeout(self, controller):
        await self._call_event_handler("on_user_turn_stop_timeout")

    async def _on_user_turn_idle(self, controller: UserIdleController):
        await self.broadcast_frame(UserTurnIdleFrame, quiet_secs=controller.quiet_secs)
        await self._call_event_handler("on_user_turn_idle")

    async def _on_user_waiting(self, controller: UserIdleController):
        await self.broadcast_frame(UserWaitingFrame, quiet_secs=controller.quiet_secs)
        await self._call_event_handler("on_user_waiting")

    async def _maybe_emit_user_turn_stopped(
        self,
        strategy: BaseUserTurnStopStrategy | None = None,
        on_session_end: bool = False,
        run_llm: bool = True,
    ):
        """Maybe emit user turn stopped event.

        Earlier inference triggers in the same turn have already pushed
        their segments to the context and accumulated them into
        ``self._full_user_turn_aggregation``. Any aggregation that
        arrived after the last inference trigger is flushed here so
        end-of-turn content is never lost from the public event.

        Args:
            strategy: The strategy that triggered the turn stop.
            on_session_end: If True, only emit if there's unemitted content
                (avoids duplicate events when session ends).
            run_llm: Whether the context write should run inference.
        """
        # Like an empty turn, a voided answer isn't recovered when the session ends.
        if on_session_end:
            self._user_turn_answer_voided = False
        segment = await self._push_aggregation(run_llm=run_llm)
        full_aggregation = self._full_user_turn_aggregation
        self._full_user_turn_aggregation = None

        if segment and full_aggregation:
            content = f"{full_aggregation} {segment}".strip()
        else:
            content = full_aggregation or segment

        perception = self._turn_perception
        self._turn_perception = None

        if self._turn_audio and not self._turn_audio.sealed:
            if content or not run_llm or on_session_end:
                self._turn_audio.reset()
            elif not await self._submit_turn_audio():
                return
        sent_audio = self._turn_audio is not None and self._turn_audio.sealed

        if not on_session_end or content:
            message = UserTurnStoppedMessage(
                content=None if sent_audio else content,
                timestamp=self._user_turn_start_timestamp,
                perception=perception,
            )
            await self._call_event_handler("on_user_turn_stopped", strategy, message)
            self._user_turn_start_timestamp = ""

        interrupted_bot = self._user_turn_interrupted_bot
        self._user_turn_interrupted_bot = False

        if content or sent_audio:
            self._consecutive_empty_user_turn_recoveries = 0
        elif not on_session_end:
            # An empty turn doesn't run the LLM, so the bot stays silent unless
            # a recovery runs it. Without one, restart the idle timer, which
            # this turn's start cancelled.
            if not await self._maybe_recover_empty_user_turn(interrupted_bot):
                await self._user_idle_controller.wait_for_user()

    async def _maybe_recover_empty_user_turn(
        self, interrupted_bot: bool, *, turn_inference: bool = False
    ) -> bool:
        """Run the LLM for a user turn with no transcript.

        It also covers the part of a turn after its answer was voided, when
        the user said nothing new.

        Args:
            interrupted_bot: Whether the turn interrupted a response in progress.
            turn_inference: Whether the run is the turn's own inference, which
                a stop strategy such as ``LLMTurnCompletionUserTurnStopStrategy``
                waits for.

        Returns:
            Whether the LLM was asked to respond.
        """
        config = self._params.empty_user_turn
        if self._turn_audio or not config:
            return False

        prompt = config.interrupted_prompt if interrupted_bot else config.idle_prompt
        if not prompt:
            return False

        if self._consecutive_empty_user_turn_recoveries >= config.max_consecutive_recoveries:
            logger.debug(f"{self}: Empty user turn left unanswered (too many in a row)")
            return False

        # A pending function call result runs the LLM itself, and a muted user
        # shouldn't be prompted to speak.
        if self._user_is_muted or self._user_idle_controller.function_calls_in_progress:
            return False

        logger.debug(
            f"{self}: Empty user turn ({'interrupted' if interrupted_bot else 'idle'}), running LLM"
        )
        self._consecutive_empty_user_turn_recoveries += 1
        self._context.add_message(cast(LLMContextMessage, {"role": "developer", "content": prompt}))
        if turn_inference:
            await self._run_llm()
        else:
            await self.push_context_frame()
        return True


@dataclass
class _AssistantTurnInterruptedFrame(ControlFrame):
    """Closes an interrupted assistant turn after the text queued ahead of it.

    The assistant aggregator queues this to itself on an interruption, so the
    words already played to the user are added to the turn before it closes.
    """


class LLMAssistantAggregator(LLMContextAggregator):
    """Assistant LLM aggregator that processes bot responses and function calls.

    This aggregator handles the complex logic of processing assistant responses including:

    - Text frame aggregation between response start/end markers
    - Function call lifecycle management
    - Context updates with timestamps
    - Tool execution and result handling
    - Interruption handling during responses

    The aggregator manages function calls in progress and coordinates between
    text generation and tool execution phases of LLM responses.

    Event handlers available:

    - on_assistant_turn_started: Called when the assistant turn starts
    - on_assistant_turn_stopped: Called when the assistant turn ends
    - on_assistant_thought: Called when an assistant thought is available
    - on_assistant_backchannel: Called when the assistant starts saying text of
      type ``backchannel``, such as a ``BotBackchannelFrame``
    - on_summary_applied: Called when a context summarization is applied

    Example::

        @aggregator.event_handler("on_assistant_turn_started")
        async def on_assistant_turn_started(aggregator):
            ...

        @aggregator.event_handler("on_assistant_turn_stopped")
        async def on_assistant_turn_stopped(aggregator, message: AssistantTurnStoppedMessage):
            ...

        @aggregator.event_handler("on_assistant_thought")
        async def on_assistant_thought(aggregator, message: AssistantThoughtMessage):
            ...

        @aggregator.event_handler("on_assistant_backchannel")
        async def on_assistant_backchannel(aggregator, message: AssistantBackchannelMessage):
            ...

        @aggregator.event_handler("on_summary_applied")
        async def on_summary_applied(aggregator, summarizer, event: SummaryAppliedEvent):
            ...

    """

    def __init__(
        self,
        context: LLMContext,
        *,
        params: LLMAssistantAggregatorParams | None = None,
        _realtime_service_mode: bool | None = None,
        _paired_user_aggregator: "LLMUserAggregator | None" = None,
        **kwargs,
    ):
        """Initialize the assistant context aggregator.

        Args:
            context: The OpenAI LLM context for conversation storage.
            params: Configuration parameters for aggregation behavior.
            _realtime_service_mode: Pair-internal. Realtime-mode flag
                propagated from ``LLMContextAggregatorPair`` (``None`` =
                auto-configure from service metadata). Not intended for
                direct use — construct the aggregators via the pair.
            _paired_user_aggregator: Pair-internal. Back-reference to
                the paired ``LLMUserAggregator``. The assistant flushes
                it on ``LLMFullResponseStartFrame`` so the user message
                lands in context before the assistant turn starts.
            **kwargs: Additional arguments.
        """
        params = params or LLMAssistantAggregatorParams()
        super().__init__(
            context=context,
            role="assistant",
            add_tool_change_messages=params.add_tool_change_messages,
            **kwargs,
        )
        self._params = params

        # The kind of the LLM service, mirroring the user half (see
        # LLMUserAggregator.__init__): set by an explicit
        # realtime_service_mode, and otherwise by the LLM service's metadata.
        self._realtime_service_mode = _realtime_service_mode
        self._llm_kind = (
            LLMServiceKind.REALTIME if _realtime_service_mode else LLMServiceKind.CASCADE
        )
        self._paired_user_aggregator = _paired_user_aggregator

        self._function_calls_in_progress: dict[str, FunctionCallInProgressFrame | None] = {}
        # Group of each call announced by FunctionCallsStartedFrame, for the
        # calls whose in-progress frame (which carries the group) hasn't arrived.
        self._announced_group_ids: dict[str, str | None] = {}
        # Cancels that overtook their call's in-progress frame (a cancel is a
        # system frame), each settled once that frame lands.
        self._cancels_awaiting_in_progress: dict[str, FunctionCallCancelFrame] = {}
        self._function_calls_image_results: dict[str, UserImageRawFrame] = {}
        # Markers seen on LLMMarkerFrames: the only text stripped from
        # transcripts, whatever marker set the service is configured with.
        self._seen_turn_markers: set[str] = set()
        self._context_updated_tasks: set[asyncio.Task] = set()

        self._user_speaking: bool = False
        self._bot_speaking: bool = False

        # A context push is being held until the bot stops speaking. A function call result or a
        # context edit (an append, update or transform of the messages) that asks to run the LLM
        # while the bot is speaking sets this, and `BotStoppedSpeakingFrame` makes the push.
        # Several arriving in the same stretch of speech share the one push. A response that
        # starts meanwhile settles it, as it does an owed push.
        self._push_context_on_bot_stopped_speaking: bool = False

        # A function call result or a context edit asked to run the LLM and the push hasn't
        # happened yet: it was held for results or edits still queued, or for a user who is
        # speaking. Whichever result or edit is handled once the way is clear makes the push,
        # whatever its own `run_llm` says. A run that starts meanwhile, such as the one the
        # user's turn brings, settles it: that run sees the context as it stands. A user turn
        # with nothing in it brings no run, so the push stays owed until the next arrival.
        self._context_push_owed: bool = False

        self._assistant_turn_start_timestamp = ""
        # Set when an interruption cuts the open turn short, until the turn closes.
        self._assistant_turn_interrupted = False

        self._thought_append_to_context = False
        self._thought_llm: str = ""
        self._thought_aggregation: list[TextPartForConcatenation] = []
        # The speaker of the text aggregated last, for a TTS service that voices
        # several speakers.
        self._aggregation_speaker: TranscriptionSpeaker | None = None
        self._thought_start_time: str = ""

        # Context summarization — always create the summarizer so that manually
        # pushed LLMSummarizeContextFrame frames are always handled.
        # Auto-triggering based on thresholds is only enabled when
        # enable_auto_context_summarization is True.
        self._summarizer: LLMContextSummarizer | None = LLMContextSummarizer(
            context=self._context,
            config=self._params.auto_context_summarization_config,
            auto_trigger=self._params.enable_auto_context_summarization,
        )
        self._summarizer.add_event_handler(
            "on_request_summarization", self._on_request_summarization
        )
        self._summarizer.add_event_handler("on_summary_applied", self._on_summary_applied)

        self._expressive = False
        # Whether a tagger after the LLM writes the replies' expression tags.
        self._tagged_after_llm = False

        self._register_event_handler("on_assistant_turn_started")
        self._register_event_handler("on_assistant_turn_stopped")
        self._register_event_handler("on_assistant_thought")
        self._register_event_handler("on_assistant_backchannel")
        self._register_event_handler("on_summary_applied")

    @property
    def has_function_calls_in_progress(self) -> bool:
        """Check if there are any function calls currently in progress.

        Returns:
            True if function calls are in progress, False otherwise.
        """
        return bool(self._function_calls_in_progress)

    @property
    def has_synchronous_function_calls_in_progress(self) -> bool:
        """Whether a synchronous call is in flight, one whose result the model waits for.

        A synchronous call leaves the context without its result until it
        returns, so the model cannot run in the meantime; an asynchronous one
        (``cancel_on_interruption=False``) has a placeholder result in the
        context and the model runs on. A call announced but not yet started
        counts as synchronous.
        """
        return any(
            frame is None or frame.cancel_on_interruption
            for frame in self._function_calls_in_progress.values()
        )

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the aggregator.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        self._expressive = setup.enable_expressive_conversation
        if self._summarizer:
            await self._summarizer.setup(setup)

    async def cleanup(self):
        """Release this aggregator's resources at teardown."""
        await super().cleanup()
        await self._cleanup()

    async def reset(self):
        """Reset the aggregation state."""
        await super().reset()
        self._aggregation_speaker = None
        await self._reset_thought_aggregation()  # Just to be safe

    async def _reset_thought_aggregation(self):
        """Reset the thought aggregation state."""
        self._thought_append_to_context = False
        self._thought_llm = ""
        self._thought_aggregation = []

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process frames for assistant response aggregation and function call management.

        Args:
            frame: The frame to process.
            direction: The direction of frame flow in the pipeline.
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, StartFrame):
            # Push StartFrame before start(), because we want StartFrame to be
            # processed by every processor before any other frame is processed.
            await self.push_frame(frame, direction)
            await self._start(frame)
        elif isinstance(frame, InterruptionFrame):
            await self._handle_interruptions(frame)
            await self.push_frame(frame, direction)
        elif isinstance(frame, (EndFrame, CancelFrame)):
            await self._handle_end_or_cancel(frame)
            await self.push_frame(frame, direction)
        elif isinstance(frame, LLMAssistantPushAggregationFrame):
            await self._handle_push_aggregation()
        elif isinstance(frame, _AssistantTurnInterruptedFrame):
            await self._handle_assistant_turn_interrupted(frame)
        elif isinstance(frame, TTSStartedFrame):
            await self._handle_tts_started(frame)
            await self.push_frame(frame, direction)
        elif isinstance(frame, LLMFullResponseStartFrame):
            self._context_push_owed = False
            self._push_context_on_bot_stopped_speaking = False
            await self._handle_llm_start(frame)
        elif isinstance(frame, LLMFullResponseEndFrame):
            await self._handle_llm_end(frame)
        elif isinstance(frame, TextFrame):
            await self._handle_text(frame)
        elif isinstance(frame, LLMMarkerFrame):
            await self._handle_marker_frame(frame)
        elif isinstance(frame, LLMMarkerResponseFrame):
            await self._handle_marker_response_frame(frame)
            await self.push_frame(frame, direction)
        elif isinstance(frame, LLMThoughtStartFrame):
            await self._handle_thought_start(frame)
        elif isinstance(frame, LLMThoughtTextFrame):
            await self._handle_thought_text(frame)
        elif isinstance(frame, LLMThoughtEndFrame):
            await self._handle_thought_end(frame)
        elif isinstance(frame, LLMRunFrame):
            await self._handle_llm_run(frame)
        elif isinstance(frame, LLMMessagesAppendFrame):
            await self._handle_llm_messages_append(frame)
        elif isinstance(frame, LLMMessagesUpdateFrame):
            await self._handle_llm_messages_update(frame)
        elif isinstance(frame, LLMMessagesTransformFrame):
            await self._handle_llm_messages_transform(frame)
        elif isinstance(frame, LLMSetToolsFrame):
            # Normalize and validate (a plain list of direct functions / FunctionSchema
            # objects becomes a ToolsSchema) so the tool-change diff and
            # set_tools see a consistent type.
            normalized_tools = LLMContext._normalize_and_validate_tools(frame.tools)
            self._maybe_add_tool_change_messages(normalized_tools)
            self.set_tools(normalized_tools)
        elif isinstance(frame, LLMSetToolChoiceFrame):
            self.set_tool_choice(frame.tool_choice)
        elif isinstance(frame, ExpressionMetadataFrame):
            self._tagged_after_llm = True
            await self.push_frame(frame, direction)
        elif isinstance(frame, FunctionCallsStartedFrame):
            await self._handle_function_calls_started(frame)
        elif isinstance(frame, FunctionCallInProgressFrame):
            await self._handle_function_call_in_progress(frame)
        elif isinstance(frame, FunctionCallResultFrame):
            await self._handle_function_call_result(frame)
        elif isinstance(frame, FunctionCallCancelFrame):
            await self._handle_function_call_cancel(frame)
        elif isinstance(frame, UserImageRawFrame):
            await self._handle_user_image_frame(frame)
        elif isinstance(frame, UserFileRawFrame):
            await self._handle_user_file_frame(frame)
        elif isinstance(frame, AssistantImageRawFrame):
            await self._handle_assistant_image_frame(frame)
        elif isinstance(frame, UserStartedSpeakingFrame):
            self._user_speaking = True
            await self.push_frame(frame, direction)
        elif isinstance(frame, UserStoppedSpeakingFrame):
            self._user_speaking = False
            await self.push_frame(frame, direction)
        elif isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
            await self.push_frame(frame, direction)
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_speaking = False
            await self.push_frame(frame, direction)
            if self._push_context_on_bot_stopped_speaking and not self._user_speaking:
                logger.debug(f"{self}: Bot stopped speaking — pushing deferred context frame!")
                await self.push_context_frame(FrameDirection.UPSTREAM)
        elif isinstance(frame, LLMServiceMetadataFrame):
            # Auto-configure the assistant half too — the broadcast reaches
            # both halves. The assistant needs the kind for its trailing flush
            # and for its warning about a context edit that carries no patch;
            # the user half owns the strategy mutations. As in the user half,
            # a cascade LLM needs no configuration.
            if self._realtime_service_mode is None and frame.kind is not LLMServiceKind.CASCADE:
                self._llm_kind = frame.kind
                if self._llm_kind.user_transcript_can_arrive_after_turn_end:
                    # The trailing flush needs the back-reference to the user
                    # half (always wired by the pair — this surfaces
                    # unsupported direct construction instead of silently
                    # dropping user messages).
                    self._require_paired_user_aggregator()
            await self.push_frame(frame, direction)
        elif isinstance(frame, ProposedUserStartedSpeakingFrame):
            # A broadcast sends a copy each way, so a proposal from a service
            # sitting between the two halves — a realtime LLM — reaches the user
            # half as the upstream copy while this copy travels on. A proposal
            # should be resolved once, so stop it here if the user half resolves
            # it. No standard pipeline has a resolver downstream of this half, so
            # this guards the invariant rather than fixing an observed escape.
            user = self._paired_user_aggregator
            if not (user and user._user_turn_controller.resolves_proposed_turn_start_frames):
                await self.push_frame(frame, direction)
        elif isinstance(frame, ProposedUserStoppedSpeakingFrame):
            user = self._paired_user_aggregator
            if not (user and user._user_turn_controller.resolves_proposed_turn_stop_frames):
                await self.push_frame(frame, direction)
        else:
            await self.push_frame(frame, direction)

        # Pass frames to summarizer for monitoring
        if self._summarizer:
            await self._summarizer.process_frame(frame)

    async def _start(self, frame: StartFrame):
        if self._llm_kind.user_transcript_can_arrive_after_turn_end:
            self._require_paired_user_aggregator()

    def _require_paired_user_aggregator(self):
        """Raise if the transcript can arrive after the turn's end with no user aggregator paired.

        The assistant half then needs a back-reference to the user half so it
        can flush the user message on ``LLMFullResponseStartFrame``. The pair
        wires this unconditionally (so the halves are always configured
        together); this guards unsupported direct construction, surfacing the
        missing flush loudly instead of silently dropping user messages. Checked
        at ``StartFrame`` for an explicit mode and again when the LLM service's
        metadata arrives.
        """
        if self._paired_user_aggregator is None:
            raise RuntimeError(
                f"{self}: this assistant aggregator writes the user message when "
                "the assistant response starts, and has no paired user aggregator "
                "to write it. Build both aggregators with "
                "LLMContextAggregatorPair(context) rather than constructing them "
                "individually, so both halves are configured together."
            )

    async def push_aggregation(self) -> str:
        """Push the current assistant aggregation with timestamp."""
        aggregation = await self._add_aggregation_to_context()
        if not aggregation:
            return ""

        # Push context frame
        await self.push_context_frame()

        # Push timestamp frame with current time
        timestamp_frame = LLMContextAssistantTimestampFrame(timestamp=time_now_iso8601())
        await self.push_frame(timestamp_frame)

        return aggregation

    async def _add_aggregation_to_context(self) -> str:
        """Commit the held assistant aggregation as a context message, mid-turn.

        For flushes in the middle of an open assistant turn (a user file or
        image arriving mid-reply), where the downstream context and timestamp
        frames — and push_context_frame()'s side effects — belong to the
        turn's real end, not to this commit. It pushes none of them. A
        realtime LLM service is still told which of its provider's items the
        message was written from (``LLMContextRealtimeMessageWrittenFrame``).

        Returns:
            The committed aggregation, or an empty string if none was held.
        """
        if not self._aggregation:
            return ""

        aggregation = self.aggregation_string()
        provider_item_ids = self._aggregation_provider_item_ids
        await self.reset()

        # The LLM writes its own replies' tags, or a tagger writes them and
        # the LLM, never taught them, reads its replies as plain words.
        if self._expressive and self._tagged_after_llm:
            aggregation = strip_expression_tags(aggregation)
            if not aggregation:
                return ""
        message: LLMContextMessage = {"role": "assistant", "content": aggregation}
        self._context.add_message(message)
        await self._push_realtime_message_written(
            message, provider_item_ids, FrameDirection.UPSTREAM
        )

        return aggregation

    async def push_context_frame(
        self, direction: FrameDirection = FrameDirection.DOWNSTREAM
    ) -> LLMContextFrame:
        """Push a context frame in the specified direction.

        Args:
            direction: The direction to push the frame (upstream or downstream).

        Returns:
            The frame pushed.
        """
        frame = await super().push_context_frame(direction)
        # Only an upstream push runs the LLM. A downstream one, such as the record of a
        # finished assistant turn, leaves a held or owed run in place.
        if direction == FrameDirection.UPSTREAM:
            self._push_context_on_bot_stopped_speaking = False
            self._context_push_owed = False
        return frame

    async def _handle_llm_run(self, frame: LLMRunFrame):
        await self.push_context_frame(FrameDirection.UPSTREAM)

    async def _handle_llm_messages_append(self, frame: LLMMessagesAppendFrame):
        if frame.realtime_patch is not None:
            self._context.apply_realtime_patch(frame.realtime_patch)
        else:
            self._warn_if_no_patch_from_realtime_service(frame)
            self.add_messages(frame.messages)
        await self._push_context_when_its_turn(frame.run_llm)

    async def _handle_llm_messages_update(self, frame: LLMMessagesUpdateFrame):
        pending_before = self._pending_tool_call_ids()
        if frame.realtime_patch is not None:
            self._context.apply_realtime_patch(frame.realtime_patch)
        else:
            self._warn_if_no_patch_from_realtime_service(frame)
            self.set_messages(frame.messages)
        await self._cancel_function_calls_removed(pending_before, FrameDirection.UPSTREAM)
        await self._push_context_when_its_turn(frame.run_llm)

    async def _handle_llm_messages_transform(self, frame: LLMMessagesTransformFrame):
        pending_before = self._pending_tool_call_ids()
        if frame.realtime_patch is not None:
            self._context.apply_realtime_patch(frame.realtime_patch)
        else:
            self._warn_if_no_patch_from_realtime_service(frame)
            try:
                self.transform_messages(frame.transform)
            except Exception:
                # The app's function raised, so this transform changes nothing
                # and asks for nothing. An LLM run that an earlier frame asked
                # for may have waited for this transform to be recorded first,
                # as an append with run_llm=True queued just ahead of it does.
                # That run still has to go out.
                await self._push_context_when_its_turn(run_llm=False)
                raise
        await self._cancel_function_calls_removed(pending_before, FrameDirection.UPSTREAM)
        await self._push_context_when_its_turn(frame.run_llm)

    def _warn_if_no_patch_from_realtime_service(
        self, frame: LLMMessagesAppendFrame | LLMMessagesUpdateFrame | LLMMessagesTransformFrame
    ):
        """Warn about a context edit that carries no patch from the realtime LLM service.

        A realtime LLM service that handles context edits with
        ``RealtimeContextSync`` puts a patch on every edit it handles, having
        made the change in its provider's conversation. An edit that arrives
        here with no patch either got here another way, such as from a
        processor placed after the service, or passed through a service that
        doesn't use ``RealtimeContextSync``. Either way this aggregator has no
        record of a change at the provider.
        """
        if self._llm_kind.keeps_own_conversation_history:
            logger.warning(
                f"{self}: {frame.name} changes the context only, as far as the assistant "
                "aggregator can tell: it carries no patch from the realtime LLM service. Either "
                "it didn't pass through the service, so the provider's conversation is unchanged "
                "and the model still has the earlier messages, or the service doesn't handle "
                "context edits with RealtimeContextSync."
            )

    async def _push_context_when_its_turn(self, run_llm: bool | None):
        """Push a context frame for a context edit once the bot and the user are done talking.

        An edit with run_llm=True is treated as a FunctionCallResultFrame with
        run_llm=True is: held while the bot speaks, owed while the user
        speaks, and bundled with the edits and results queued behind it. Run
        at once, a message appended mid-sentence runs the model on a context
        that lacks the answer in progress, and the model answers it again.
        """
        if run_llm:
            self._context_push_owed = True
        if self._context_push_owed and not self._user_speaking:
            await self._maybe_push_context()
        elif self._context_push_owed:
            logger.debug(f"{self}: User is speaking — context frame push owed until the turn ends.")

    async def _handle_interruptions(self, frame: InterruptionFrame):
        # The output transport sends a BotStoppedSpeakingFrame right after the
        # interruption, and it is handled before the turn closes. Drop the
        # context push waiting for it: it belongs to the cancelled response.
        # An owed push goes with it: the user's new turn brings a run of its own.
        self._push_context_on_bot_stopped_speaking = False
        self._context_push_owed = False

        if not self._assistant_turn_start_timestamp:
            await self.reset()
            return

        # InterruptionFrame is a system frame, so it jumps ahead of the text
        # frames already waiting in our queue. The user already heard those
        # words. Instead of closing the turn now, queue a frame behind them, so
        # they are added to this turn before it closes.
        self._assistant_turn_interrupted = True
        await self.queue_frame(_AssistantTurnInterruptedFrame())

    async def _handle_assistant_turn_interrupted(self, frame: _AssistantTurnInterruptedFrame):
        # The turn's own end frame may have been waiting in the queue too, and
        # already closed it.
        if not self._assistant_turn_interrupted:
            return
        await self._trigger_assistant_turn_stopped(interrupted=True)
        await self.reset()

    async def _handle_end_or_cancel(self, frame: Frame):
        await self._trigger_assistant_turn_stopped(interrupted=isinstance(frame, CancelFrame))
        await self._cleanup()

    async def _cleanup(self):
        # Cancel any in-flight on_context_updated callback tasks and tear down
        # the summarizer. Idempotent so it is safe to run from both the
        # EndFrame/CancelFrame handler and cleanup().
        for task in list(self._context_updated_tasks):
            await self.cancel_task(task)
        self._context_updated_tasks.clear()
        if self._summarizer:
            await self._summarizer.cleanup()

    async def _handle_function_calls_started(self, frame: FunctionCallsStartedFrame):
        function_names = [f"{f.function_name}:{f.tool_call_id}" for f in frame.function_calls]
        logger.debug(f"{self} FunctionCallsStartedFrame: {function_names}")
        for function_call in frame.function_calls:
            self._function_calls_in_progress[function_call.tool_call_id] = None
            self._announced_group_ids[function_call.tool_call_id] = frame.group_id

    def _has_pending_siblings(self, group_id: str, tool_call_id: str) -> bool:
        """Whether another call of the group is still running or not yet in progress.

        A call whose tool message a context edit removed doesn't count: it
        settles without running inference, so nothing should wait for it.
        """
        pending = self._pending_tool_call_ids()
        return any(
            other_id != tool_call_id
            and (f is None or other_id in pending)
            and (f.group_id if f else self._announced_group_ids.get(other_id)) == group_id
            for other_id, f in self._function_calls_in_progress.items()
        )

    async def _handle_function_call_in_progress(self, frame: FunctionCallInProgressFrame):
        logger.debug(
            f"{self} FunctionCallInProgressFrame: [{frame.function_name}:{frame.tool_call_id}]"
        )

        # Update context with the in-progress function call
        self._context.add_message(
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": frame.tool_call_id,
                        "function": {
                            "name": frame.function_name,
                            "arguments": json.dumps(frame.arguments, ensure_ascii=False),
                        },
                        "type": "function",
                    }
                ],
            }
        )

        is_async = not frame.cancel_on_interruption
        if is_async:
            self._context.add_message(async_tool_messages.build_started_message(frame.tool_call_id))
        else:
            self._context.add_message(
                {
                    "role": "tool",
                    "content": "IN_PROGRESS",
                    "tool_call_id": frame.tool_call_id,
                }
            )

        self._function_calls_in_progress[frame.tool_call_id] = frame
        self._announced_group_ids.pop(frame.tool_call_id, None)

        cancel = self._cancels_awaiting_in_progress.pop(frame.tool_call_id, None)
        if cancel:
            await self._handle_function_call_cancel(cancel)

    async def _handle_function_call_result(self, frame: FunctionCallResultFrame):
        logger.debug(
            f"{self} FunctionCallResultFrame: [{frame.function_name}:{frame.tool_call_id}]"
        )
        if frame.tool_call_id not in self._function_calls_in_progress:
            logger.warning(
                f"FunctionCallResultFrame tool_call_id [{frame.tool_call_id}] is not running"
            )
            return

        in_progress_frame = self._function_calls_in_progress[frame.tool_call_id]
        if in_progress_frame is None:
            # Started, but its in-progress frame hasn't arrived: there's nothing
            # yet to attach the result to.
            logger.warning(
                f"FunctionCallResultFrame tool_call_id [{frame.tool_call_id}] is not in progress"
            )
            return

        if frame.function_name != in_progress_frame.function_name:
            logger.warning(
                f"FunctionCallResultFrame [{frame.function_name}:{frame.tool_call_id}] doesn't"
                f" match the call in progress [{in_progress_frame.function_name}], ignoring it"
            )
            return

        group_id = in_progress_frame.group_id
        properties = frame.properties
        is_final = frame.properties.is_final if frame.properties else True

        if self._forget_if_removed_from_context(frame.tool_call_id):
            # A context push owed to an earlier frame may have waited for this result.
            await self._push_context_when_its_turn(run_llm=False)
            return

        if is_final:
            await self._handle_function_call_finished(frame, in_progress_frame)
        else:
            await self._handle_function_call_intermediate_result(frame, in_progress_frame)

        run_llm = False

        # Append any images that were generated by function calls.
        if frame.tool_call_id in self._function_calls_image_results:
            image_frame = self._function_calls_image_results[frame.tool_call_id]

            del self._function_calls_image_results[frame.tool_call_id]

            # If an image frame has been added to the context, let's run inference.
            run_llm = await self._maybe_append_image_to_context(image_frame)

        # Run inference if the function call result requires it. A falsy result
        # such as {} or 0 is still a result; only None completes the call
        # without running the LLM (e.g. a tool that already spoke its answer).
        if frame.result is not None:
            if properties and properties.run_llm is not None:
                # If the tool call result has a run_llm property, use it.
                run_llm = properties.run_llm
            elif frame.run_llm is not None:
                # If the frame is indicating we should run the LLM, do it.
                run_llm = frame.run_llm
            elif group_id:
                # Run the LLM when this is the last call of the group to settle.
                # Siblings announced but not yet in progress count too. The
                # current call is excluded, since it can still be in the list
                # when this is an intermediate "update".
                run_llm = not self._has_pending_siblings(group_id, frame.tool_call_id)
            else:
                run_llm = True

        if run_llm:
            self._context_push_owed = True

        if self._context_push_owed and not self._user_speaking:
            await self._maybe_push_context()

        # Call the `on_context_updated` callback once the function call result
        # is added to the context. Also, run this in a separate task to make
        # sure we don't block the pipeline.
        if properties and properties.on_context_updated:
            worker_name = f"{frame.function_name}:{frame.tool_call_id}:on_context_updated"
            task = self.create_task(cast(Coroutine, properties.on_context_updated()), worker_name)
            self._context_updated_tasks.add(task)
            task.add_done_callback(self._context_updated_task_finished)

    def _has_queued_context_push(self) -> bool:
        """Report whether a queued frame's handler makes a context push that is owed."""
        return any(
            self.has_queued_frame(frame_type)
            for frame_type in (
                FunctionCallResultFrame,
                LLMMessagesAppendFrame,
                LLMMessagesUpdateFrame,
                LLMMessagesTransformFrame,
            )
        )

    async def _maybe_push_context(self) -> None:
        """Push the context frame a function call result or a context edit asked for, or hold it.

        The ``LLMContextFrame`` goes upstream and asks the LLM to run: a
        cascade LLM runs inference on the context, which now holds the result
        or the edit, and a realtime LLM service asks its provider for a
        response. It is held while more results or edits are queued, so that
        they share one run, and while the bot is speaking.
        """
        if self._has_queued_context_push():
            # Another result or context edit is already queued. Defer the context push
            # to bundle them all into a single LLM call instead of triggering one
            # inference pass per frame. The push is owed until it happens, so the last
            # frame in the queue makes it whether or not that frame asks to run —
            # a burst can end with an intermediate result, or an
            # LLMMessagesAppendFrame with run_llm=False, that doesn't.
            logger.debug(f"{self}: More results or edits queued — deferring context frame push.")
        elif self._bot_speaking:
            # Hold the push until the bot stops speaking. Results and edits that arrive
            # while it speaks share the one push made then, so the LLM runs once for all
            # of them. On a realtime LLM service an edit made mid-reply can get here
            # mid-speech: the service passes it on at once, and the rest of the reply's
            # audio follows it.
            logger.debug(f"{self}: Bot is speaking — deferring context frame push.")
            self._push_context_on_bot_stopped_speaking = True
        else:
            logger.debug(f"{self}: Pushing context frame!")
            await self.push_context_frame(FrameDirection.UPSTREAM)

    async def _handle_function_call_intermediate_result(
        self, frame: FunctionCallResultFrame, in_progress_frame: FunctionCallInProgressFrame
    ):
        """Handle an intermediate result for an async function call.

        Injects an intermediate developer message into the context without
        removing the call from the in-progress map.
        """
        if frame.result is None:
            logger.warning(f"{self} result_callback called with is_final=False but no result!")
            return

        result = json.dumps(frame.result, ensure_ascii=False)
        self._context.add_message(
            async_tool_messages.build_intermediate_result_message(frame.tool_call_id, result)
        )

    async def _handle_function_call_finished(
        self, frame: FunctionCallResultFrame, in_progress_frame: FunctionCallInProgressFrame
    ):
        """Handle the final result of a function call.

        Removes the call from the in-progress map, updates the context, and
        triggers LLM inference when appropriate.
        """
        deferred = self._is_deferred(in_progress_frame)
        del self._function_calls_in_progress[frame.tool_call_id]

        result = (
            json.dumps(frame.result, ensure_ascii=False)
            if frame.result is not None
            else "COMPLETED"
        )

        if deferred:
            # The conversation moved on while the call ran, so the LLM is told
            # about the result in a developer message rather than in the tool
            # message it has already seen.
            self._context.add_message(
                async_tool_messages.build_final_result_message(frame.tool_call_id, result)
            )
        else:
            self._update_function_call_result(frame.function_name, frame.tool_call_id, result)

    async def _handle_function_call_cancel(self, frame: FunctionCallCancelFrame):
        logger.debug(
            f"{self} FunctionCallCancelFrame: [{frame.function_name}:{frame.tool_call_id}]"
        )
        if frame.tool_call_id not in self._function_calls_in_progress:
            return
        function_call = self._function_calls_in_progress[frame.tool_call_id]
        if function_call is None:
            # The cancel overtook the call's in-progress frame, which the output
            # transport holds behind the speech before the call. That frame is
            # uninterruptible and always lands; the cancel is settled then, so
            # the call's group keeps waiting for it meanwhile.
            self._cancels_awaiting_in_progress[frame.tool_call_id] = frame
            return

        if self._forget_if_removed_from_context(frame.tool_call_id):
            return

        # Update context with the function call cancellation. An async call is
        # settled with a developer message, the same channel its results use,
        # whether or not the conversation moved on, since the notice says the
        # call did not complete and asks for the user to be told.
        if function_call.cancel_on_interruption:
            self._update_function_call_result(frame.function_name, frame.tool_call_id, "CANCELLED")
        else:
            self._context.add_message(
                async_tool_messages.build_cancelled_message(frame.tool_call_id)
            )

        group_id = function_call.group_id
        del self._function_calls_in_progress[frame.tool_call_id]

        if not frame.run_llm or self._user_speaking:
            return

        # Hold off while siblings from the same LLM response are still running:
        # whichever of them settles last runs inference, with this cancellation
        # already in the context.
        if group_id and self._has_pending_siblings(group_id, frame.tool_call_id):
            return

        # The run is owed from here on. With a context edit or a result queued
        # behind this cancellation, the push waits for that frame, and one that
        # asks for no run itself, such as an LLMMessagesUpdateFrame with
        # run_llm=False, then makes the push this cancellation is owed.
        self._context_push_owed = True
        await self._maybe_push_context()

    async def _handle_user_image_frame(self, frame: UserImageRawFrame):
        image_appended = False

        # Check if this image is a result of a function call.
        if (
            frame.request
            and frame.request.tool_call_id
            and frame.request.tool_call_id in self._function_calls_in_progress
        ):
            self._function_calls_image_results[frame.request.tool_call_id] = frame

            # Call the result_callback if provided. This signals that the image
            # has been retrieved and the function call can now complete.
            if frame.request.result_callback:
                await frame.request.result_callback(None)
        else:
            # Commit any in-progress assistant aggregation before appending,
            # so the image message lands after it in the context. Context-only:
            # the turn stays open and its frames fire at the turn's real end.
            await self._add_aggregation_to_context()
            image_appended = await self._maybe_append_image_to_context(frame)

        if image_appended and frame.run_llm is not False:
            await self.push_context_frame(FrameDirection.UPSTREAM)

    async def _handle_user_file_frame(self, frame: UserFileRawFrame):
        # TODO: Should this have a similar function-call check like _handle_user_image_frame?
        if not frame.append_to_context:
            return

        # Commit any in-progress assistant aggregation before appending, so
        # the file message lands after it in the context. The order matters
        # beyond chronology: LLMContext.remove_invalid_file_message() only
        # considers messages after the last assistant message, so a file
        # message written before a later-committed assistant message could
        # never be cleaned up if the provider rejects it. Context-only: the
        # assistant turn stays open, any remaining reply text commits at the
        # turn's end, and the turn's frames fire there.
        await self._add_aggregation_to_context()

        logger.debug(f"{self} Appending UserFileRawFrame to LLM context (format: {frame.format})")
        await self._context.add_file_frame_message(
            type=frame.type,
            format=frame.format,
            text=frame.text,
            file=frame.file,
            name=frame.filename,
            # TODO: pass custom_options through to adapters via the universal message
        )

        if frame.run_llm is not False:
            await self.push_context_frame(FrameDirection.UPSTREAM)

    async def _handle_assistant_image_frame(self, frame: AssistantImageRawFrame):
        logger.debug(f"{self} Appending AssistantImageRawFrame to LLM context (size: {frame.size})")

        if frame.original_data and frame.original_mime_type:
            await self._context.add_image_frame_message(
                format=frame.original_mime_type,
                size=frame.size,  # Technically doesn't matter, since already encoded
                image=frame.original_data,
                role="assistant",
            )
        else:
            assert frame.format is not None
            await self._context.add_image_frame_message(
                format=frame.format,
                size=frame.size,
                image=frame.image,
                role="assistant",
            )

    async def _handle_llm_start(self, _: LLMFullResponseStartFrame):
        # Realtime mode treats LLMFullResponseStartFrame as the user
        # turn's end signal for context-writing purposes — see
        # _realtime_handle_llm_start.
        if self._llm_kind.user_transcript_can_arrive_after_turn_end:
            await self._realtime_handle_llm_start()
            return
        await self._trigger_assistant_turn_started()

    async def _realtime_handle_llm_start(self):
        """Realtime mode: commit the paired user message, then start the assistant turn.

        Realtime mode treats ``LLMFullResponseStartFrame`` as the user
        turn's end signal for context-writing purposes (in place of
        ``UserStoppedSpeakingFrame``). The paired user aggregator may
        defer the actual write for one ``ttfs_p99_latency`` window to
        allow a late-arriving transcript to land.
        """
        if self._paired_user_aggregator is not None:
            await self._paired_user_aggregator._realtime_handoff_flush()
        await self._trigger_assistant_turn_started()

    async def _handle_llm_end(self, _: LLMFullResponseEndFrame):
        # Realtime mode failsafe: by the time the assistant response
        # fully completes, even slow transcripts should have landed.
        # Cancel any still-pending deferred handoff flush and commit
        # the user message now so it precedes the assistant message in
        # context.
        if (
            self._llm_kind.user_transcript_can_arrive_after_turn_end
            and self._paired_user_aggregator is not None
        ):
            await self._paired_user_aggregator._realtime_handoff_flush_immediate()
        await self._trigger_assistant_turn_stopped()

    async def _handle_tts_started(self, frame: TTSStartedFrame):
        # If this TTS output will be written to context and we don't already have an
        # open assistant turn, open one. This handles the case of TTSSpeakFrame-driven
        # utterances that have no surrounding LLM response frames to signal assistant
        # turn boundaries, while rightly deferring to any earlier LLM-driven turn start.
        if frame.append_to_context and not self._assistant_turn_start_timestamp:
            await self._trigger_assistant_turn_started()

    async def _handle_push_aggregation(self):
        # LLMAssistantPushAggregationFrame is emitted at the end of
        # a TTSSpeakFrame-driven utterance to commit the spoken text.
        await self._trigger_assistant_turn_stopped()

    async def _handle_text(self, frame: TextFrame):
        # Skip TextFrame types not intended to build the assistant context
        if isinstance(
            frame,
            (
                TranscriptionFrame,
                TranslationFrame,
                InterimTranscriptionFrame,
                EagerTranscriptionFrame,
            ),
        ):
            return

        # A backchannel is reported once, by the segment the TTS will speak,
        # which the output transport releases as its audio starts.
        if (
            isinstance(frame, AggregatedTextFrame)
            and not isinstance(frame, TTSTextFrame)
            and frame.text_type == TextType.BACKCHANNEL
            and frame.will_be_spoken
        ):
            message = AssistantBackchannelMessage(content=frame.text, timestamp=time_now_iso8601())
            await self._call_event_handler("on_assistant_backchannel", message)

        if not frame.append_to_context:
            return

        # The text as the LLM wrote it, which a unit that is only tags has
        # without any words to show.
        text = (
            frame.raw_text
            if isinstance(frame, AggregatedTextFrame) and frame.raw_text
            else frame.text
        )
        # Make sure we really have text (spaces count, too!)
        if len(text) == 0:
            return

        # A TTS service that voices several speakers takes each speaker's tag
        # out of the text it speaks; it is written back where the speaker
        # changes, so the LLM reads who said what.
        if (
            isinstance(frame, AggregatedTextFrame)
            and frame.speaker
            and frame.speaker != self._aggregation_speaker
        ):
            text = speaker_tag(speaker_index(frame.speaker)) + text
            self._aggregation_speaker = frame.speaker

        self._aggregation.append(
            TextPartForConcatenation(
                text, includes_inter_part_spaces=frame.includes_inter_frame_spaces
            )
        )
        self._aggregate_provider_item(frame)

    async def _handle_marker_frame(self, frame: LLMMarkerFrame):
        self._seen_turn_markers.add(frame.marker)

        if frame.append_to_context_immediately:
            # Stand-alone marker: write it to the context now as its
            # own assistant message. Used when the marker is the entire
            # assistant turn — e.g. the ◐ / ○ incomplete-turn signals,
            # where the spoken response is suppressed and the marker
            # is the only artifact.
            self._context.add_message({"role": "assistant", "content": frame.marker})
            await self.push_context_frame()
            timestamp_frame = LLMContextAssistantTimestampFrame(timestamp=time_now_iso8601())
            await self.push_frame(timestamp_frame)
            return

        # Marker is part of an in-progress assistant response. Append
        # it to the running aggregation so `push_aggregation` writes
        # marker + text as a single context message — e.g. the ●
        # complete-turn signal that prefixes the spoken response,
        # producing "● <response>" in context. Markers are stripped
        # from the transcript via
        # `_maybe_strip_turn_completion_markers` so consumers see
        # clean text.
        self._aggregation.append(
            TextPartForConcatenation(frame.marker, includes_inter_part_spaces=False)
        )

    async def _handle_marker_response_frame(self, frame: LLMMarkerResponseFrame):
        # A reply dropped as silent records nothing. What the aggregation holds
        # by now is a turn-completion marker pushed before the silent mark
        # after it was read.
        if frame.kind == "silent":
            self._aggregation = []
            self._aggregation_provider_item_ids = []
            self._aggregation_speaker = None

    async def _handle_thought_start(self, frame: LLMThoughtStartFrame):
        await self._reset_thought_aggregation()
        self._thought_append_to_context = frame.append_to_context
        # frame.llm is required when frame.append_to_context is True, which is
        # the only case where we read this value, so we can safely default to
        # an empty string here for typing purposes.
        self._thought_llm = frame.llm or ""
        self._thought_start_time = time_now_iso8601()

    async def _handle_thought_text(self, frame: LLMThoughtTextFrame):
        # Make sure we really have text (spaces count, too!)
        if len(frame.text) == 0:
            return

        self._thought_aggregation.append(
            TextPartForConcatenation(
                frame.text, includes_inter_part_spaces=frame.includes_inter_frame_spaces
            )
        )

    async def _handle_thought_end(self, frame: LLMThoughtEndFrame):
        thought = concatenate_aggregated_text(self._thought_aggregation)

        if self._thought_append_to_context:
            llm = self._thought_llm
            self._context.add_message(
                LLMSpecificMessage(
                    llm=llm,
                    message={
                        "type": "thought",
                        "text": thought,
                        "signature": frame.signature,
                    },
                )
            )

        message = AssistantThoughtMessage(content=thought, timestamp=self._thought_start_time)

        await self._reset_thought_aggregation()

        await self._call_event_handler("on_assistant_thought", message)

    async def _maybe_append_image_to_context(self, frame: UserImageRawFrame) -> bool:
        if not frame.append_to_context:
            return False

        logger.debug(f"{self} Appending UserImageRawFrame to LLM context (size: {frame.size})")

        assert frame.format is not None
        await self._context.add_image_frame_message(
            format=frame.format,
            size=frame.size,
            image=frame.image,
            text=frame.text,
        )

        return True

    def _is_deferred(self, in_progress_frame: FunctionCallInProgressFrame) -> bool:
        """Whether a call's final result must be delivered as a deferred message.

        An async call (``cancel_on_interruption=False``) whose result arrives
        before the conversation moved on is indistinguishable from a synchronous
        one, and settles in place: its "started" placeholder becomes the tool
        result, and the LLM sees an ordinary call. The context alone decides.
        The result is deferred when a user or developer message follows the
        placeholder: something the user said, new task instructions, or an
        intermediate update from this call. Assistant messages are ignored,
        so filler spoken with a ``TTSSpeakFrame`` while the call runs does
        not defer it, whether the tool handler or an event handler spoke it.
        The same holds for text the model wrote after seeing the placeholder
        with no user turn in between, as when an ungrouped sibling's result
        runs inference; the result still settles in place. Other calls'
        placeholders, results, and deferred messages are ignored too.

        Args:
            in_progress_frame: The call's in-progress frame.

        Returns:
            True when the result goes into a developer message.
        """
        if in_progress_frame.cancel_on_interruption:
            return False
        tool_call_id = in_progress_frame.tool_call_id
        after_placeholder = False
        for message in self._context.messages:
            if isinstance(message, LLMSpecificMessage):
                continue
            if not after_placeholder:
                after_placeholder = (
                    message.get("role") == "tool" and message.get("tool_call_id") == tool_call_id
                )
                continue
            role = message.get("role")
            if role in ("tool", "assistant"):
                # A sibling's placeholder or result, or assistant output.
                continue
            payload = async_tool_messages.parse_message(message)
            if payload is not None and payload.tool_call_id != tool_call_id:
                # A sibling's deferred update or result.
                continue
            return True
        return not after_placeholder

    def _forget_if_removed_from_context(self, tool_call_id: str) -> bool:
        """Stop tracking a call whose tool message a context edit removed.

        The edit also cancelled the call, so the LLM is told nothing more about it.

        Returns:
            True when the call was removed and is no longer tracked.
        """
        if tool_call_id in self._pending_tool_call_ids():
            return False
        logger.debug(f"{self}: Function call [{tool_call_id}] is no longer in the context")
        del self._function_calls_in_progress[tool_call_id]
        return True

    def _update_function_call_result(self, function_name: str, tool_call_id: str, result: Any):
        for message in self._context.get_messages():
            if (
                not isinstance(message, LLMSpecificMessage)
                and message["role"] == "tool"
                and message["tool_call_id"]
                and message["tool_call_id"] == tool_call_id
            ):
                message["content"] = result

    def _context_updated_task_finished(self, task: asyncio.Task):
        self._context_updated_tasks.discard(task)

    async def _trigger_assistant_turn_started(self):
        self._assistant_turn_start_timestamp = time_now_iso8601()

        await self._call_event_handler("on_assistant_turn_started")

    async def _trigger_assistant_turn_stopped(self, *, interrupted: bool = False):
        if not self._assistant_turn_start_timestamp:
            return

        # Whichever frame closes it, a turn cut short by an interruption is
        # reported as interrupted.
        interrupted = interrupted or self._assistant_turn_interrupted
        self._assistant_turn_interrupted = False

        aggregation = await self.push_aggregation()
        if aggregation:
            # Strip turn completion markers from the transcript
            aggregation = self._maybe_strip_turn_completion_markers(aggregation)
        # The context keeps the expression tags the LLM wrote; the transcript
        # is the words.
        if aggregation and self._expressive:
            aggregation = strip_expression_tags(aggregation)

        message = AssistantTurnStoppedMessage(
            content=aggregation,
            interrupted=interrupted,
            timestamp=self._assistant_turn_start_timestamp,
        )
        await self._call_event_handler("on_assistant_turn_stopped", message)
        if aggregation:
            await self.broadcast_frame(
                LLMContextAssistantTurnFrame,
                text=aggregation,
                timestamp=self._assistant_turn_start_timestamp,
            )

        self._assistant_turn_start_timestamp = ""

    def _maybe_strip_turn_completion_markers(self, text: str) -> str:
        """Strip turn completion markers from assistant transcript.

        Turn completion markers are used internally for turn completion
        detection and shouldn't appear in the final transcript. Every marker
        seen so far on a marker frame is removed, wherever it appears in the
        text.
        """
        marker_found = False
        for marker in self._seen_turn_markers:
            if marker in text:
                text = text.replace(marker, "")
                marker_found = True

        # Only strip whitespace if we removed a marker
        return text.strip() if marker_found else text

    async def _on_request_summarization(
        self, summarizer: LLMContextSummarizer, frame: LLMContextSummaryRequestFrame
    ):
        """Handle summarization request from the summarizer.

        Push the request frame UPSTREAM to the LLM service for processing.

        Args:
            summarizer: The summarizer that generated the request.
            frame: The summarization request frame to broadcast.
        """
        await self.push_frame(frame, FrameDirection.UPSTREAM)

    async def _on_summary_applied(
        self, summarizer: LLMContextSummarizer, event: SummaryAppliedEvent
    ):
        """Handle summary applied event from the summarizer.

        Forwards the event to any registered `on_summary_applied` handlers.

        Args:
            summarizer: The summarizer that applied the summary.
            event: The summary applied event.
        """
        await self._call_event_handler("on_summary_applied", summarizer, event)


class LLMContextAggregatorPair:
    """Pair of LLM context aggregators for updating context with user and assistant messages."""

    def __init__(
        self,
        context: LLMContext,
        *,
        user_params: LLMUserAggregatorParams | None = None,
        assistant_params: LLMAssistantAggregatorParams | None = None,
        add_tool_change_messages: bool | None = None,
        realtime_service_mode: bool | None = None,
    ):
        """Initialize the LLM context aggregator pair.

        Args:
            context: The context to be managed by the aggregators.
            user_params: Parameters for the user context aggregator.
            assistant_params: Parameters for the assistant context aggregator.
            add_tool_change_messages: When provided, sets the field of the
                same name on both ``user_params`` and ``assistant_params``,
                overriding any value already set on either. This is the
                preferred way to enable tool-change announcements: it ensures
                both aggregators participate, which makes the feature robust
                regardless of which aggregator handles a given
                ``LLMSetToolsFrame``. The shared context guarantees the
                announcement is added exactly once (the second aggregator's
                diff is empty by the time it sees the frame). Leave as
                ``None`` to respect per-params settings.
            realtime_service_mode: Configures the pair for use with a realtime
                (speech-to-speech) LLM service. Enabling it has two separate
                effects:

                - The pair allows for the user's transcript arriving late, as
                  it does from a service that hears the user's audio itself.
                  Context writes become trailing — driven by the content
                  stream itself (transcripts, ``LLMFullResponseStartFrame``)
                  rather than turn frames — and turn-end strategies stop
                  waiting for transcripts.
                - The pair sends context edits directly to the service, whose
                  provider keeps its own copy of the conversation. An
                  ``LLMMessagesAppendFrame``, ``LLMMessagesUpdateFrame`` or
                  ``LLMMessagesTransformFrame`` goes on to the service, which
                  takes its change into its session, before going to the
                  assistant aggregator, which records it in the context and
                  decides when the model answers it. The pair also sends
                  the service the context when the service announces itself
                  (``LLMContextRealtimeAttachFrame``), so that the service
                  can work out an edit that reaches it before its first
                  ``LLMContextFrame``.

                ``None`` (the default) auto-configures from the LLM service's
                metadata: a realtime service turns both effects on, an
                audio-input service turns on the first alone, and a cascade
                LLM neither. ``True`` / ``False`` force both on or off
                (``False`` keeps legacy pre-realtime context-write behavior).
                Both halves share this setting.
        """
        user_params = user_params or LLMUserAggregatorParams()
        assistant_params = assistant_params or LLMAssistantAggregatorParams()
        if add_tool_change_messages is not None:
            user_params.add_tool_change_messages = add_tool_change_messages
            assistant_params.add_tool_change_messages = add_tool_change_messages

        self._user = LLMUserAggregator(
            context,
            params=user_params,
            _realtime_service_mode=realtime_service_mode,
        )
        # Wire the assistant→user back-reference unconditionally: realtime mode
        # may be auto-configured later (realtime_service_mode=None), so the
        # reference must already exist when it flips on. Realtime mode treats the
        # assistant response start as the user turn's end signal — the assistant
        # half triggers a (possibly deferred) flush of the user half so the user
        # message lands in context before the assistant turn starts. The user
        # side has nothing to flush back, and the behavior stays gated on the
        # resolved realtime flag, so this reference is inert in cascade mode.
        self._assistant = LLMAssistantAggregator(
            context,
            params=assistant_params,
            _realtime_service_mode=realtime_service_mode,
            _paired_user_aggregator=self._user,
        )

    def user(self) -> LLMUserAggregator:
        """Get the user context aggregator.

        Returns:
            The user context aggregator instance.
        """
        return self._user

    def assistant(self) -> LLMAssistantAggregator:
        """Get the assistant context aggregator.

        Returns:
            The assistant context aggregator instance.
        """
        return self._assistant

    def __iter__(self):
        """Allow tuple unpacking of the aggregator pair.

        This enables both usage patterns::
            pair = LLMContextAggregatorPair(context)  # Returns the instance
            user, assistant = LLMContextAggregatorPair(context)  # Unpacks into tuple

        Yields:
            The user aggregator, then the assistant aggregator.
        """
        return iter((self._user, self._assistant))
