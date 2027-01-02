#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""RTVI observer for converting pipeline frames to outgoing RTVI messages."""

import copy
import inspect
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    Optional,
    cast,
)

from loguru import logger
from pydantic import BaseModel

import pipecat.processors.frameworks.rtvi.models as RTVI
from pipecat.audio.volume import AudioVolumeTracker
from pipecat.expressive.perception import PerceptionSignal
from pipecat.frames.frames import (
    AggregatedTextFrame,
    AggregatedTextProgressFrame,
    AudioRawFrame,
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    ExternalFunctionCallCancelFrame,
    ExternalFunctionCallInProgressFrame,
    ExternalFunctionCallResultFrame,
    ExternalFunctionCallsStartedFrame,
    Frame,
    FunctionCallCancelFrame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallsStartedFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMarkerResponseFrame,
    LLMTextFrame,
    MetricsFrame,
    PerceptionMetadataFrame,
    TextType,
    TranscriptionFrame,
    TranscriptionSpeaker,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    UserBackchannelFrame,
    UserMuteStartedFrame,
    UserMuteStoppedFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import (
    LLMUsageMetricsData,
    ProcessingMetricsData,
    STTUsageMetricsData,
    TTFAMetricsData,
    TTFATMetricsData,
    TTFBMetricsData,
    TTSUsageMetricsData,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.processors.frameworks.rtvi.frames import (
    RTVIConfigureObserverFrame,
    RTVIFlowNodeEnteredFrame,
    RTVISendTextFrame,
    RTVIServerMessageFrame,
    RTVIServerResponseFrame,
    RTVIUICommandFrame,
    RTVIUIJobGroupFrame,
)
from pipecat.processors.frameworks.rtvi.models import BotOutputTransformResult
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.utils.deprecation import warn_deprecated
from pipecat.utils.string import match_endofsentence
from pipecat.utils.text.simple_text_aggregator import SimpleTextAggregator
from pipecat.utils.time import time_now_iso8601

if TYPE_CHECKING:
    from pipecat.processors.frameworks.rtvi.processor import RTVIProcessor


class RTVIFunctionCallReportLevel(StrEnum):
    """Level of detail to include in function call RTVI events.

    Controls what information is exposed in function call events for security.

    Values:
        DISABLED: No events emitted for this function call.
        NONE: Events only with tool_call_id, no function name or metadata (most secure).
        NAME: Events with function name, no arguments or results.
        ARGUMENTS: Events with function name and arguments, no results.
        FULL: Events with function name, arguments, and results.
    """

    DISABLED = "disabled"
    NONE = "none"
    NAME = "name"
    ARGUMENTS = "arguments"
    FULL = "full"


@dataclass
class RTVIObserverParams:
    """Parameters for configuring RTVI Observer behavior.

    Parameters:
        bot_output_enabled: Indicates if bot output messages should be sent.
        bot_llm_enabled: Indicates if the bot's LLM messages should be sent. Of these,
            the ``bot-llm-text`` message is deprecated in favor of ``llm-raw-text``
            (``llm_raw_text_enabled``) and will be removed in 2.0.0. This flag stays, for
            ``bot-llm-started`` and ``bot-llm-stopped``.
        bot_llm_marker_enabled: Indicates if the bot's LLM marker reports
            (``LLMMarkerResponseFrame``, e.g. from ``filter_incomplete_user_turns``)
            should be sent. A report carries the marker the LLM emitted and the raw
            text of the whole response, which is meant for evaluation, not for
            clients, so this is off by default. Defaults to False.
        bot_tts_enabled: Indicates if the bot's TTS messages should be sent. Of these,
            the ``bot-tts-text`` message is deprecated in favor of ``tts-raw-text``
            (``tts_raw_text_enabled``) and will be removed in 2.0.0. This flag stays, for
            ``bot-tts-started`` and ``bot-tts-stopped``.
        bot_speaking_enabled: Indicates if the bot's started/stopped speaking and
            interrupted messages should be sent.
        bot_audio_level_enabled: Indicates if bot's audio level messages should be sent.
        user_llm_enabled: Indicates if the user's LLM input messages should be sent.
        user_speaking_enabled: Indicates if the user's started/stopped speaking messages should be sent.
        vad_user_speaking_enabled: Indicates if raw VAD user started/stopped speaking messages
            should be sent. These reflect the VAD signal directly, independent of turn
            finalization (unlike ``user_speaking_enabled``, which a turn strategy may gate or
            defer). Off by default. Defaults to False.
        user_transcription_enabled: Indicates if user's transcription messages should be sent.

            .. deprecated:: 1.13.0
                No replacement. It only turns off ``user-transcription``, which is
                deprecated in favor of ``user-input`` and ``stt-raw-text``. Will be
                removed in 2.0.0.

        user_input_enabled: Indicates if the user's input messages should be sent. They
            report what the user said or typed: transcriptions, including interim ones,
            backchannels, and the text the client sent.
        user_audio_level_enabled: Indicates if user's audio level messages should be sent.
        metrics_enabled: Indicates if metrics messages should be sent.
        system_logs_enabled: Indicates if system logs should be sent.
        stt_raw_text_enabled: Indicates if the STT's raw text messages should be sent. They
            report each transcription, interim ones included, as the STT produced it. Only
            sent to clients of protocol 2.2.0 or later. Defaults to False.
        llm_raw_text_enabled: Indicates if the LLM's raw text messages should be sent. They
            report each chunk of text the LLM streams. Only sent to clients of protocol
            2.2.0 or later. Defaults to False.
        tts_raw_text_enabled: Indicates if the TTS's raw text messages should be sent. They
            report the text the TTS speaks, as it is spoken, and leave out the same text
            types as bot output messages. Only sent to clients of protocol 2.2.0 or later.
            Defaults to False.
        ignored_sources: List of frame processors whose frames should be silently ignored
            by this observer. Useful for suppressing RTVI messages from secondary pipeline
            branches (e.g. a silent evaluation LLM) that should not be visible to clients.
            Sources can also be added and removed dynamically via ``add_ignored_source()``
            and ``remove_ignored_source()``.
        skip_text_types: List of text types to skip sending as tts/output messages.
            Text of type ``backchannel`` is only sent to clients of protocol 2.2.0 or
            later, and expression sounds and pauses (``expression_sound``,
            ``expression_pause``) to clients of 2.3.0 or later; add a type here to
            keep it from every client.
            Note: if using this to avoid sending secure information, be sure to also disable
            bot_llm_enabled, and leave llm_raw_text_enabled off, to avoid leaking through
            LLM messages.
        bot_output_transforms: A list of callables to transform text before sending it to the
            client. Each callable should use the 4-parameter signature::

                async def my_transform(
                    text: str,
                    text_type: TextType | str,
                    accumulated_text: str | None = None,
                    remaining_text: str | None = None,
                ) -> BotOutputTransformResult: ...

            When ``accumulated_text`` and ``remaining_text`` are ``None`` the transform is being
            called for the full segment text (from ``bot-output``). When they are provided the
            transform is being called for a progress event and must return a
            ``BotOutputTransformResult`` with ``accumulated_text`` and ``remaining_text`` set.

            The 2-parameter signature ``(text, text_type) -> str`` is deprecated. Transforms using
            it will still work but will emit a ``DeprecationWarning`` at registration time.

            To register, provide a list of tuples of (text_type | '*', transform_function).
        audio_level_period_secs: How often audio levels should be sent if enabled.
        function_call_report_level: Controls what information is exposed in function call
            events for security. A dict mapping function names to levels, where ``"*"``
            sets the default level for unlisted functions::

                function_call_report_level={
                    "*": RTVIFunctionCallReportLevel.NONE,  # Default: events with no metadata
                    "get_weather": RTVIFunctionCallReportLevel.FULL,  # Expose everything
                }

            Levels:
                - DISABLED: No events emitted for this function.
                - NONE: Events with tool_call_id only (most secure when events needed).
                - NAME: Adds function name to events.
                - ARGUMENTS: Adds function name and arguments, no results.
                - FULL: Adds function name, arguments, and results.

            Defaults to ``{"*": RTVIFunctionCallReportLevel.NONE}``.
        skip_aggregator_types: List of text types to skip sending as tts/output messages.

            .. deprecated:: 1.13.0
                Use ``skip_text_types`` instead.
                Will be removed in 2.0.0.
    """

    bot_output_enabled: bool = True
    bot_llm_enabled: bool = True
    bot_llm_marker_enabled: bool = False
    bot_tts_enabled: bool = True
    bot_speaking_enabled: bool = True
    bot_audio_level_enabled: bool = False
    user_llm_enabled: bool = True
    user_speaking_enabled: bool = True
    vad_user_speaking_enabled: bool = False
    user_mute_enabled: bool = True
    user_transcription_enabled: bool = True
    user_input_enabled: bool = True
    user_audio_level_enabled: bool = False
    metrics_enabled: bool = True
    system_logs_enabled: bool = False
    stt_raw_text_enabled: bool = False
    llm_raw_text_enabled: bool = False
    tts_raw_text_enabled: bool = False
    ignored_sources: list[FrameProcessor] = field(default_factory=list)
    skip_text_types: list[TextType | str] | None = None
    bot_output_transforms: (
        list[
            tuple[
                TextType | str,
                Callable[..., Awaitable[BotOutputTransformResult | str]],
            ]
        ]
        | None
    ) = None
    audio_level_period_secs: float = 0.15
    function_call_report_level: dict[str, RTVIFunctionCallReportLevel] = field(
        default_factory=lambda: {"*": RTVIFunctionCallReportLevel.NONE}
    )
    skip_aggregator_types: list[TextType | str] | None = field(default=None, kw_only=True)

    def __post_init__(self):
        """Warn about deprecated fields, carrying any with a replacement over to it."""
        # False is the only value that differs from the default.
        if not self.user_transcription_enabled:
            warn_deprecated(
                "`RTVIObserverParams.user_transcription_enabled` is deprecated since 1.13.0 and "
                "will be removed in 2.0.0. No replacement.",
                # The caller of the generated __init__ that calls __post_init__.
                stacklevel=3,
            )
        if self.skip_aggregator_types is not None:
            warn_deprecated(
                "`RTVIObserverParams.skip_aggregator_types` is deprecated since 1.13.0 and will "
                "be removed in 2.0.0. Use `RTVIObserverParams.skip_text_types` instead.",
                stacklevel=2,
            )
            if self.skip_text_types is None:
                self.skip_text_types = self.skip_aggregator_types


class RTVIObserver(BaseObserver):
    """Pipeline frame observer for RTVI server message handling.

    This observer monitors pipeline frames and converts them into appropriate RTVI messages
    for client communication. It handles various frame types including speech events,
    transcriptions, LLM responses, and TTS events.

    Note:
        This observer only handles outgoing messages. Incoming RTVI client messages
        are handled by the RTVIProcessor.
    """

    def __init__(
        self,
        rtvi: Optional["RTVIProcessor"] = None,
        *,
        params: RTVIObserverParams | None = None,
        **kwargs,
    ):
        """Initialize the RTVI observer.

        Args:
            rtvi: The RTVI processor to push frames to.
            params: Settings to enable/disable specific messages.
            **kwargs: Additional arguments passed to parent class.
        """
        super().__init__(**kwargs)
        self._rtvi = rtvi
        # A copy: an RTVIConfigureObserverFrame changes this observer's
        # settings, not those of every session the caller's params serve.
        # Not a dataclasses.replace(), which would warn about deprecated
        # fields a second time.
        self._params = copy.copy(params) if params else RTVIObserverParams()

        self._ignored_sources: set[FrameProcessor] = set(self._params.ignored_sources)

        self._bot_transcription = ""
        self._last_user_audio_level = 0
        self._last_bot_audio_level = 0
        self._user_volume_tracker = AudioVolumeTracker()
        self._bot_volume_tracker = AudioVolumeTracker()

        # Track bot speaking state for queuing aggregated text frames
        self._bot_is_speaking = False
        self._queued_aggregated_text_frames: list[AggregatedTextFrame] = []
        # Skipped segments whose spoken text may still come (see _is_skipped)
        self._skipped_segment_ids: set[int] = set()
        # Whether an interruption cut off the skipped segments still remembered
        self._skipped_segments_interrupted = False
        # Gathers a speech-to-speech service's transcript deltas into sentences
        # (see _send_transcript_delta)
        self._transcript_aggregator = SimpleTextAggregator()
        # Whether the transcript being gathered is announced before it is spoken
        # (see _is_transcript_announcement)
        self._transcript_announced = False
        # The announcement that started the sentence being gathered, and the last
        # one whose id a sentence took (see _send_transcript_sentence)
        self._transcript_sentence_id: int | None = None
        self._transcript_last_sentence_id: int | None = None
        # Announced transcript deltas whose spoken text hasn't come yet
        self._transcript_announcement_ids: set[int] = set()
        # Processors that read how the user spoke, from their
        # PerceptionMetadataFrame, and the transcriptions pushed to one that
        # haven't been read yet (see _handle_transcription_push)
        self._perceivers: set[FrameProcessor] = set()
        self._unread_transcription_ids: set[int] = set()

        self._system_logger_id: int | None = None
        if self._params.system_logs_enabled:
            self._system_logger_id = logger.add(self._logger_sink)

        self._aggregation_transforms: list[
            tuple[
                TextType | str,
                Callable[..., Awaitable[BotOutputTransformResult | str]],
                bool,
            ]
        ] = []
        for text_type, fn in self._params.bot_output_transforms or []:
            self.add_bot_output_transformer(fn, text_type)

    @staticmethod
    def _check_progress_aware(fn: Callable) -> bool:
        """Return True if ``fn`` declares 4 parameters (the progress-aware signature)."""
        try:
            return len(inspect.signature(fn).parameters) >= 4
        except (ValueError, TypeError):
            return False

    @property
    def _is_legacy_client(self) -> bool:
        """Return True when the connected client uses a deprecated 1.x protocol."""
        if not self._rtvi:
            return False
        return self._rtvi.client_version[0] == RTVI.LEGACY_SUPPORTED_MAJOR

    def _client_is_at_least(self, version: list[int]) -> bool:
        """Return True when the connected client's protocol is ``version`` or later."""
        if not self._rtvi or not self._rtvi.client_ready:
            # No client has negotiated a version yet, so assume the current
            # protocol: a bot may speak before client-ready, as when it greets
            # on connect.
            return True
        return self._rtvi.client_version >= version

    @property
    def _client_supports_backchannels(self) -> bool:
        """Return True when the connected client supports the backchannel text type (2.2.0+)."""
        return self._client_is_at_least([2, 2, 0])

    @property
    def _client_supports_expression(self) -> bool:
        """Return True when the connected client supports expression sounds and pauses (2.3.0+)."""
        return self._client_is_at_least([2, 3, 0])

    @property
    def _client_supports_bot_speakers(self) -> bool:
        """Return True when the connected client supports the speaker of bot output (2.5.0+)."""
        return self._client_is_at_least([2, 5, 0])

    @property
    def _client_supports_raw_text(self) -> bool:
        """Return True when the connected client supports the raw text messages (2.2.0+)."""
        return self._client_is_at_least([2, 2, 0])

    def add_bot_output_transformer(
        self,
        transform_function: Callable[..., Awaitable[BotOutputTransformResult | str]],
        text_type: TextType | str = "*",
        *,
        aggregation_type: TextType | str | None = None,
    ):
        """Register a text transformer for a specific text type.

        The preferred transform signature is::

            async def my_transform(
                text: str,
                text_type: TextType | str,
                accumulated_text: str | None = None,
                remaining_text: str | None = None,
            ) -> BotOutputTransformResult: ...

        When ``accumulated_text`` and ``remaining_text`` are ``None`` the transform is being
        called for the full segment text (``bot-output`` message). When they are provided it is
        being called for a progress event; return a ``BotOutputTransformResult`` with
        ``accumulated_text`` and ``remaining_text`` populated so the client can display
        word-level progress on the transformed text.

        The legacy 2-parameter signature ``(text, text_type) -> str`` is still accepted but
        deprecated. Progress events will fall back to applying the transform independently to
        each partial string, which may produce inconsistent results for context-dependent
        transforms.

        Args:
            transform_function: The transform callable.
            text_type: Text type to match, or ``"*"`` for all types.
            aggregation_type: Text type to match, or ``"*"`` for all types.

                .. deprecated:: 1.13.0
                    Use ``text_type`` instead.
                    Will be removed in 2.0.0.
        """
        if aggregation_type is not None:
            warn_deprecated(
                "`aggregation_type` is deprecated since 1.13.0 and will be removed in 2.0.0. "
                "Use `text_type` instead.",
                stacklevel=2,
            )
            text_type = aggregation_type
        is_progress_aware = self._check_progress_aware(transform_function)
        if not is_progress_aware:
            warn_deprecated(
                f"`{transform_function.__name__}(text, text_type) -> str` is deprecated since "
                "1.4.0 and will be removed in 2.0.0. Use `(text, text_type, accumulated_text, "
                "remaining_text) -> BotOutputTransformResult` instead. It supports word-level "
                "progress transforms.",
                stacklevel=2,
            )
        self._aggregation_transforms.append((text_type, transform_function, is_progress_aware))

    def remove_bot_output_transformer(
        self,
        transform_function: Callable[..., Awaitable[BotOutputTransformResult | str]],
        text_type: TextType | str = "*",
        *,
        aggregation_type: TextType | str | None = None,
    ):
        """Remove a text transformer for a specific text type.

        Args:
            transform_function: The function to remove.
            text_type: The type of text to remove the transformer for.
            aggregation_type: The type of text to remove the transformer for.

                .. deprecated:: 1.13.0
                    Use ``text_type`` instead.
                    Will be removed in 2.0.0.
        """
        if aggregation_type is not None:
            warn_deprecated(
                "`aggregation_type` is deprecated since 1.13.0 and will be removed in 2.0.0. "
                "Use `text_type` instead.",
                stacklevel=2,
            )
            text_type = aggregation_type
        self._aggregation_transforms = [
            (transform_type, func, aware)
            for transform_type, func, aware in self._aggregation_transforms
            if not (transform_type == text_type and func == transform_function)
        ]

    def add_ignored_source(self, source: FrameProcessor):
        """Ignore all frames pushed by the given processor.

        Any frame whose source matches ``source`` will be silently skipped,
        preventing RTVI messages from being emitted for activity in that
        processor. Useful for suppressing events from secondary pipeline
        branches (e.g. a silent evaluation LLM) that should not be visible
        to clients.

        Args:
            source: The frame processor to ignore.
        """
        self._ignored_sources.add(source)

    def remove_ignored_source(self, source: FrameProcessor):
        """Stop ignoring frames pushed by the given processor.

        Reverses a previous call to ``add_ignored_source()``. If ``source``
        was not previously ignored this is a no-op.

        Args:
            source: The frame processor to stop ignoring.
        """
        self._ignored_sources.discard(source)

    def _get_function_call_report_level(self, function_name: str) -> RTVIFunctionCallReportLevel:
        """Get the report level for a specific function call.

        Args:
            function_name: The name of the function to get the report level for.

        Returns:
            The report level for the function. Looks up the function name first,
            then falls back to "*" key, then NONE.
        """
        levels = self._params.function_call_report_level
        if function_name in levels:
            return levels[function_name]
        return levels.get("*", RTVIFunctionCallReportLevel.NONE)

    def _apply_config(self, frame: RTVIConfigureObserverFrame):
        """Apply a dynamic observer-config update (only the fields that are set).

        Args:
            frame: The config frame; ``None`` fields leave the current value
                unchanged.
        """
        if frame.function_call_report_level is not None:
            self._params.function_call_report_level = frame.function_call_report_level
            logger.debug(
                f"{self}: function_call_report_level set to {frame.function_call_report_level}"
            )
        if frame.vad_user_speaking_enabled is not None:
            self._params.vad_user_speaking_enabled = frame.vad_user_speaking_enabled
            logger.debug(
                f"{self}: vad_user_speaking_enabled set to {frame.vad_user_speaking_enabled}"
            )
        if frame.bot_llm_marker_enabled is not None:
            self._params.bot_llm_marker_enabled = frame.bot_llm_marker_enabled
            logger.debug(f"{self}: bot_llm_marker_enabled set to {frame.bot_llm_marker_enabled}")

    async def _logger_sink(self, message):
        """Logger sink so we can send system logs to RTVI clients."""
        message = RTVI.SystemLogMessage(data=RTVI.TextMessageData(text=message))
        await self.send_rtvi_message(message)

    async def cleanup(self):
        """Cleanup RTVI observer resources."""
        await super().cleanup()
        if self._system_logger_id is not None:
            logger.remove(self._system_logger_id)
            self._system_logger_id = None

    async def send_rtvi_message(self, model: BaseModel, exclude_none: bool = True):
        """Send an RTVI message.

        By default, we push a transport frame. But this function can be
        overridden by subclass to send RTVI messages in different ways.

        Args:
            model: The message to send.
            exclude_none: Whether to exclude None values from the model dump.

        """
        if self._rtvi:
            await self._rtvi.push_transport_message(model, exclude_none)

    async def _report_function_call_frame(self, frame: Frame):
        """Report a function-call frame, the pipeline's own or an external one."""
        if isinstance(frame, FunctionCallsStartedFrame):
            for function_call in frame.function_calls:
                await self._report_function_call(
                    "started", function_call.function_name, function_call.tool_call_id
                )
        elif isinstance(frame, FunctionCallInProgressFrame):
            await self._report_function_call(
                "in_progress",
                frame.function_name,
                frame.tool_call_id,
                arguments=frame.arguments,
                client_function=frame.client_function,
            )
        elif isinstance(frame, FunctionCallCancelFrame):
            await self._report_function_call(
                "stopped", frame.function_name, frame.tool_call_id, cancelled=True
            )
        elif isinstance(frame, FunctionCallResultFrame):
            # An intermediate result leaves the call running.
            if frame.properties is None or frame.properties.is_final:
                await self._report_function_call(
                    "stopped", frame.function_name, frame.tool_call_id, result=frame.result
                )
        elif isinstance(frame, ExternalFunctionCallsStartedFrame):
            for call in frame.function_calls:
                await self._report_function_call("started", call.function_name, call.tool_call_id)
        elif isinstance(frame, ExternalFunctionCallInProgressFrame):
            await self._report_function_call(
                "in_progress", frame.function_name, frame.tool_call_id, arguments=frame.arguments
            )
        elif isinstance(frame, ExternalFunctionCallResultFrame):
            if frame.is_final:
                await self._report_function_call(
                    "stopped", frame.function_name, frame.tool_call_id, result=frame.result
                )
        elif isinstance(frame, ExternalFunctionCallCancelFrame):
            await self._report_function_call(
                "stopped", frame.function_name, frame.tool_call_id, cancelled=True
            )

    async def _report_function_call(
        self,
        phase: Literal["started", "in_progress", "stopped"],
        function_name: str,
        tool_call_id: str,
        *,
        arguments: Mapping[str, Any] | None = None,
        result: Any = None,
        cancelled: bool = False,
        client_function: bool = False,
    ):
        """Send the function-call message for a phase, as the report level allows.

        The pipeline's own calls and calls reported from elsewhere (the
        ``ExternalFunctionCall*Frame`` family) go through here alike, so both
        obey the per-function report level. The one exception is the
        in-progress message for a call the client executes: it is how the
        client receives the call, so it carries at least the name and
        arguments.
        """
        report_level = self._get_function_call_report_level(function_name)
        if (
            phase == "in_progress"
            and client_function
            and report_level
            not in (RTVIFunctionCallReportLevel.ARGUMENTS, RTVIFunctionCallReportLevel.FULL)
        ):
            report_level = RTVIFunctionCallReportLevel.ARGUMENTS
        if report_level == RTVIFunctionCallReportLevel.DISABLED:
            return
        named = report_level in (
            RTVIFunctionCallReportLevel.NAME,
            RTVIFunctionCallReportLevel.ARGUMENTS,
            RTVIFunctionCallReportLevel.FULL,
        )
        with_arguments = report_level in (
            RTVIFunctionCallReportLevel.ARGUMENTS,
            RTVIFunctionCallReportLevel.FULL,
        )
        full = report_level == RTVIFunctionCallReportLevel.FULL
        message: BaseModel
        if phase == "started":
            message = RTVI.LLMFunctionCallStartMessage(
                data=RTVI.LLMFunctionCallStartMessageData(
                    function_name=function_name if named else None,
                )
            )
        elif phase == "in_progress":
            message = RTVI.LLMFunctionCallInProgressMessage(
                data=RTVI.LLMFunctionCallInProgressMessageData(
                    tool_call_id=tool_call_id,
                    function_name=function_name if named else None,
                    arguments=arguments if with_arguments else None,
                )
            )
        else:
            message = RTVI.LLMFunctionCallStoppedMessage(
                data=RTVI.LLMFunctionCallStoppedMessageData(
                    tool_call_id=tool_call_id,
                    cancelled=cancelled,
                    function_name=function_name if named else None,
                    result=result if full and not cancelled else None,
                )
            )
        await self.send_rtvi_message(message)

    async def on_push_frame(self, data: FramePushed):
        """Process a frame being pushed through the pipeline.

        Args:
            data: Frame push event data containing source, frame, direction, and timestamp.
        """
        src = data.source
        frame = data.frame
        direction = data.direction

        # Frames from explicitly ignored sources are always skipped.
        if self._ignored_sources and src in self._ignored_sources:
            return

        # For broadcast frames (pushed in both directions), only process
        # the downstream copy to avoid sending duplicate RTVI messages.
        if frame.broadcast_sibling_id is not None and direction != FrameDirection.DOWNSTREAM:
            return

        # Audio frames are the bulk of what a pipeline pushes, and they are
        # only handled when audio levels are reported.
        if isinstance(frame, AudioRawFrame) and not (
            self._params.user_audio_level_enabled or self._params.bot_audio_level_enabled
        ):
            return

        if isinstance(frame, PerceptionMetadataFrame) and data.first_push:
            self._perceivers.add(src)
        elif isinstance(frame, (TranscriptionFrame, InterimTranscriptionFrame)):
            await self._handle_transcription_push(frame, data)
            return

        # A frame is handled the first time it is pushed, except aggregated
        # text, which is handled once it has gone through the output
        # transport and has the right timing, and transcriptions (above).
        if not data.first_push and not isinstance(
            frame, (AggregatedTextFrame, AggregatedTextProgressFrame)
        ):
            return

        if (
            isinstance(frame, (UserStartedSpeakingFrame, UserStoppedSpeakingFrame))
            and self._params.user_speaking_enabled
        ):
            await self._handle_interruptions(frame)
        elif (
            isinstance(frame, (VADUserStartedSpeakingFrame, VADUserStoppedSpeakingFrame))
            and self._params.vad_user_speaking_enabled
        ):
            await self._handle_vad_speaking(frame)
        elif (
            isinstance(frame, (UserMuteStartedFrame, UserMuteStoppedFrame))
            and self._params.user_mute_enabled
        ):
            await self._handle_user_mute(frame)
        elif isinstance(frame, (BotStartedSpeakingFrame, BotStoppedSpeakingFrame)):
            await self._handle_bot_speaking(frame)
        elif isinstance(frame, InterruptionFrame):
            await self._handle_bot_interrupted()
        elif isinstance(frame, UserBackchannelFrame) and self._params.user_input_enabled:
            await self._send_user_input(
                frame.text,
                "backchannel",
                timestamp=frame.timestamp,
                final=True,
                user_id=frame.user_id,
            )
        elif isinstance(frame, RTVISendTextFrame) and self._params.user_input_enabled:
            await self._send_user_input(
                frame.text,
                "chat",
                timestamp=time_now_iso8601(),
                final=True,
                user_id=frame.user_id,
                msg_id=frame.msg_id,
            )
        elif isinstance(frame, LLMContextFrame) and self._params.user_llm_enabled:
            await self._handle_context(frame)
        elif isinstance(frame, LLMFullResponseStartFrame) and self._params.bot_llm_enabled:
            await self.send_rtvi_message(RTVI.BotLLMStartedMessage())
        elif isinstance(frame, LLMFullResponseEndFrame) and self._params.bot_llm_enabled:
            await self.send_rtvi_message(RTVI.BotLLMStoppedMessage())
        elif isinstance(frame, LLMTextFrame) and (
            self._params.bot_llm_enabled or self._params.llm_raw_text_enabled
        ):
            await self._handle_llm_text_frame(frame)
        elif isinstance(frame, LLMMarkerResponseFrame) and self._params.bot_llm_marker_enabled:
            await self.send_rtvi_message(
                RTVI.BotLLMMarkerMessage(
                    data=RTVI.BotLLMMarkerMessageData(
                        text=frame.marker or "",
                        kind=frame.kind,
                        raw=frame.raw,
                        markers=list(frame.markers),
                    )
                )
            )
        elif isinstance(frame, TTSStartedFrame) and self._params.bot_tts_enabled:
            await self.send_rtvi_message(RTVI.BotTTSStartedMessage())
        elif isinstance(frame, TTSStoppedFrame) and self._params.bot_tts_enabled:
            await self.send_rtvi_message(RTVI.BotTTSStoppedMessage())
        elif isinstance(frame, AggregatedTextProgressFrame):
            if isinstance(src, BaseOutputTransport):
                await self._handle_aggregated_progress(frame)
        elif isinstance(frame, AggregatedTextFrame) and (
            self._params.bot_output_enabled
            or self._params.bot_tts_enabled
            or self._params.tts_raw_text_enabled
        ):
            if isinstance(src, BaseOutputTransport):
                await self._handle_aggregated_llm_text(frame)
        elif isinstance(frame, MetricsFrame) and self._params.metrics_enabled:
            await self._handle_metrics(frame)
        elif isinstance(
            frame,
            (
                FunctionCallsStartedFrame,
                FunctionCallInProgressFrame,
                FunctionCallCancelFrame,
                FunctionCallResultFrame,
                ExternalFunctionCallsStartedFrame,
                ExternalFunctionCallInProgressFrame,
                ExternalFunctionCallCancelFrame,
                ExternalFunctionCallResultFrame,
            ),
        ):
            await self._report_function_call_frame(frame)
        elif isinstance(frame, RTVIServerMessageFrame):
            message = RTVI.ServerMessage(data=frame.data)
            await self.send_rtvi_message(message)
        elif isinstance(frame, RTVIFlowNodeEnteredFrame):
            if self._client_is_at_least([2, 4, 0]):
                await self.send_rtvi_message(RTVI.FlowNodeEnteredMessage(data=frame.data))
        elif isinstance(frame, RTVIUICommandFrame):
            message = RTVI.UICommandMessage(
                data=RTVI.UICommandData(command=frame.command, payload=frame.payload)
            )
            await self.send_rtvi_message(message)
        elif isinstance(frame, RTVIUIJobGroupFrame):
            if frame.data is not None:
                message = RTVI.UIJobGroupMessage(data=frame.data)
                await self.send_rtvi_message(message)
        elif isinstance(frame, RTVIConfigureObserverFrame):
            self._apply_config(frame)
        elif isinstance(frame, RTVIServerResponseFrame):
            if frame.error is not None:
                await self._send_error_response(frame)
            else:
                await self._send_server_response(frame)
        elif isinstance(frame, InputAudioRawFrame) and self._params.user_audio_level_enabled:
            # Every frame feeds the rolling window, but the window is only
            # measured when a level is due to be reported.
            self._user_volume_tracker.update(frame.audio, frame.sample_rate)
            curr_time = time.time()
            diff_time = curr_time - self._last_user_audio_level
            if diff_time > self._params.audio_level_period_secs:
                level = self._user_volume_tracker.volume
                message = RTVI.UserAudioLevelMessage(data=RTVI.AudioLevelMessageData(value=level))
                await self.send_rtvi_message(message)
                self._last_user_audio_level = curr_time
        elif isinstance(frame, TTSAudioRawFrame) and self._params.bot_audio_level_enabled:
            self._bot_volume_tracker.update(frame.audio, frame.sample_rate)
            curr_time = time.time()
            diff_time = curr_time - self._last_bot_audio_level
            if diff_time > self._params.audio_level_period_secs:
                level = self._bot_volume_tracker.volume
                message = RTVI.BotAudioLevelMessage(data=RTVI.AudioLevelMessageData(value=level))
                await self.send_rtvi_message(message)
                self._last_bot_audio_level = curr_time

    async def _handle_interruptions(self, frame: Frame):
        """Handle user speaking interruption frames."""
        message = None
        if isinstance(frame, UserStartedSpeakingFrame):
            message = RTVI.UserStartedSpeakingMessage()
        elif isinstance(frame, UserStoppedSpeakingFrame):
            message = RTVI.UserStoppedSpeakingMessage()

        if message:
            await self.send_rtvi_message(message)

    async def _handle_vad_speaking(self, frame: Frame):
        """Emit raw VAD user started/stopped speaking messages."""
        message = None
        if isinstance(frame, VADUserStartedSpeakingFrame):
            message = RTVI.VADUserStartedSpeakingMessage()
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            message = RTVI.VADUserStoppedSpeakingMessage()

        if message:
            await self.send_rtvi_message(message)

    async def _handle_user_mute(self, frame: Frame):
        """Handle user mute/unmute frames."""
        message = None
        if isinstance(frame, UserMuteStartedFrame):
            message = RTVI.UserMuteStartedMessage()
        elif isinstance(frame, UserMuteStoppedFrame):
            message = RTVI.UserMuteStoppedMessage()

        if message:
            await self.send_rtvi_message(message)

    async def _handle_bot_speaking(self, frame: Frame):
        """Track whether the bot is speaking, and tell clients if they want to know."""
        if isinstance(frame, BotStartedSpeakingFrame):
            if self._params.bot_speaking_enabled:
                await self.send_rtvi_message(RTVI.BotStartedSpeakingMessage())
            self._forget_interrupted_segments()
            # Flush any queued aggregated text frames
            for queued_frame in self._queued_aggregated_text_frames:
                await self._send_aggregated_llm_text(queued_frame)
            self._queued_aggregated_text_frames.clear()
            self._bot_is_speaking = True
        elif isinstance(frame, BotStoppedSpeakingFrame):
            # The last sentence goes out before the message that ends the turn.
            await self._flush_transcript()
            if self._params.bot_speaking_enabled:
                await self.send_rtvi_message(RTVI.BotStoppedSpeakingMessage())
            self._forget_interrupted_segments()
            self._bot_is_speaking = False

    async def _handle_bot_interrupted(self):
        """Tell clients the bot's output was cut off, and drop what it won't say."""
        # The bot's in-flight output was cut off (VAD barge-in or a programmatic
        # run_immediately interrupt). Let clients drop what it was mid-saying.
        # The sentence cut off goes out first, so that clients drop it with the rest.
        await self._flush_transcript()
        if self._params.bot_speaking_enabled:
            await self.send_rtvi_message(RTVI.BotInterruptedMessage())
        # The output transport drops the spoken text of an interrupted delta.
        self._transcript_announcement_ids.clear()
        self._skipped_segments_interrupted = True
        # Queued text whose speech was cut off would otherwise go out with the
        # next speech, and hold back text that won't be spoken.
        self._queued_aggregated_text_frames = [
            f for f in self._queued_aggregated_text_frames if not f.interruptible
        ]

    async def _handle_aggregated_llm_text(self, frame: AggregatedTextFrame):
        """Handle aggregated LLM text output frames."""
        # Text waits for the bot to start speaking, including text spoken without
        # a TTS service (a speech-to-speech service's transcript). Text the TTS
        # left out (skip_tts) has nothing to wait for, except text queued before it.
        if self._bot_is_speaking or (frame.skip_tts and not self._queued_aggregated_text_frames):
            await self._send_aggregated_llm_text(frame)
        else:
            self._queued_aggregated_text_frames.append(frame)

    async def _handle_aggregated_progress(self, frame: AggregatedTextProgressFrame):
        """Handle progress frames."""
        if self._is_skipped_type(frame.text_type):
            if frame.remaining_text == "":
                # The skipped segment's last word has been spoken.
                self._skipped_segment_ids.discard(frame.segment_id)
            return

        # 1.4.x clients use the old separate bot-output-progress event which was never
        # released, so progress events are simply not sent to legacy clients.
        if self._is_legacy_client:
            return

        logger.trace(
            f"{self} TTS progress: context_id={frame.context_id} "
            f"source_segment_id={frame.segment_id} "
            f"accumulated={repr(frame.accumulated_text)} "
            f"remaining={repr(frame.remaining_text)}"
        )

        accumulated = frame.accumulated_text
        remaining = frame.remaining_text
        text = frame.text
        text_type = frame.text_type

        for transform_type, transform, is_progress_aware in self._aggregation_transforms:
            if transform_type == text_type or transform_type == "*":
                if is_progress_aware:
                    result = await transform(text, text_type, accumulated, remaining)
                    if isinstance(result, BotOutputTransformResult):
                        if result.accumulated_text is not None:
                            accumulated = result.accumulated_text
                        if result.remaining_text is not None:
                            remaining = result.remaining_text
                        text = result.text
                else:
                    # The deprecated 2-parameter signature returns the text itself.
                    accumulated = cast(str, await transform(accumulated, text_type))
                    remaining = cast(str, await transform(remaining, text_type))
                    text = cast(str, await transform(text, text_type))

        if self._params.bot_output_enabled:
            # Whether speech is done comes from the frame: a transform may empty the text.
            spoken_status: RTVI.SpokenStatus = (
                "completed" if frame.remaining_text == "" else "in-progress"
            )
            message = RTVI.BotOutputMessage(
                data=RTVI.BotOutputMessageData(
                    text=text,
                    will_be_spoken=True,
                    output_type=text_type,
                    segment_id=frame.segment_id,
                    spoken_status=spoken_status,
                    spoken_progress=RTVI.SpokenProgressData(
                        accumulated_text=accumulated,
                        remaining_text=remaining,
                    ),
                    delivery=frame.delivery,
                    speaker=self._bot_speaker(frame),
                )
            )
            await self.send_rtvi_message(message)

    def _bot_speaker(
        self, frame: AggregatedTextFrame | AggregatedTextProgressFrame
    ) -> TranscriptionSpeaker | None:
        """The speaker who says the frame's text, for a client that supports it."""
        return frame.speaker if self._client_supports_bot_speakers else None

    def _forget_interrupted_segments(self):
        """Forget the skipped segments an interruption cut off."""
        # By the time the bot next starts or stops speaking, the output transport
        # has dropped the interrupted words, so none of them can still come.
        if self._skipped_segments_interrupted:
            self._skipped_segment_ids.clear()
            self._skipped_segments_interrupted = False

    def _is_skipped_type(self, text_type: TextType | str) -> bool:
        """Whether text of this type is kept out of bot output and TTS text messages."""
        # A client that doesn't support backchannels would show one as part of the
        # bot's response.
        if text_type == TextType.BACKCHANNEL and not self._client_supports_backchannels:
            return True
        # Expression sounds and pauses are part of protocol 2.3.0; an earlier client
        # would take one for part of the bot's response.
        if (
            text_type in (TextType.EXPRESSION_SOUND, TextType.EXPRESSION_PAUSE)
            and not self._client_supports_expression
        ):
            return True
        skip_types = self._params.skip_text_types
        return bool(skip_types and text_type in skip_types)

    def _is_skipped(self, frame: AggregatedTextFrame) -> bool:
        """Whether the frame's text type, or its segment's, keeps it from bot output."""
        segment_id = frame.segment_id if isinstance(frame, TTSTextFrame) else None
        if self._is_skipped_type(frame.text_type):
            if segment_id is not None:
                # The segment spoken in one piece: no words of it follow.
                self._skipped_segment_ids.discard(segment_id)
            elif frame.will_be_spoken:
                # A segment the TTS will speak: skip the words it is spoken in too.
                self._skipped_segment_ids.add(frame.id)
            return True
        # A word is skipped with the segment it was spoken in.
        return segment_id in self._skipped_segment_ids

    def _is_transcript_delta(self, frame: AggregatedTextFrame) -> bool:
        """Whether the frame is a piece of a speech-to-speech service's transcript.

        A speech-to-speech service has no TTS to build sentences, so it pushes each
        transcript delta as a spoken-text frame of its own, with the spaces between
        deltas inside the text. The frame either has no segment, or belongs to a
        transcript announcement (see _is_transcript_announcement).
        """
        if not isinstance(frame, TTSTextFrame) or self._is_legacy_client:
            return False
        if frame.segment_id is not None:
            return frame.segment_id in self._transcript_announcement_ids
        return (
            frame.text_type == TextType.SENTENCE
            and frame.includes_inter_frame_spaces
            and not frame.will_be_spoken
        )

    def _is_transcript_announcement(self, frame: AggregatedTextFrame) -> bool:
        """Whether the frame announces a transcript delta that is spoken next.

        A speech-to-speech service may announce each delta before its spoken text,
        which then carries the announcement as its segment, so that clients can
        show the text as soon as it is spoken. A TTS service announces whole
        segments, without the spaces between them in the text.
        """
        return (
            type(frame) is AggregatedTextFrame
            and frame.text_type == TextType.SENTENCE
            and frame.includes_inter_frame_spaces
            and frame.will_be_spoken
            and not self._is_legacy_client
        )

    async def _send_transcript_delta(self, frame: TTSTextFrame):
        """Send a transcript delta as it is, and its bot output once its sentence is whole.

        Clients put a separator between the segments of bot output, as between
        sentences, so a delta such as "'s" can't be a segment of its own.
        """
        announced = frame.segment_id is not None
        if announced:
            self._transcript_announcement_ids.discard(frame.segment_id)
        if self._is_skipped(frame):
            return
        await self._send_aggregated_llm_text(frame, bot_output=False)
        self._transcript_announced = announced
        if not self._transcript_aggregator.text.text:
            self._transcript_sentence_id = frame.segment_id
        async for sentence in self._transcript_aggregator.aggregate(frame.text):
            await self._send_transcript_sentence(sentence.text)
            # What is left of the delta starts the next sentence.
            self._transcript_sentence_id = frame.segment_id

    async def _flush_transcript(self):
        """Send the transcript text that no end of sentence has closed."""
        remainder = await self._transcript_aggregator.flush()
        if remainder:
            await self._send_transcript_sentence(remainder.text)
        self._transcript_sentence_id = None

    async def _send_transcript_sentence(self, text: str):
        """Send a transcript sentence as bot output.

        An announced transcript is sent as a segment that is announced and then
        spoken, the shape a TTS service's sentence has. The segment keeps the id of
        the announcement that started the sentence, unless an earlier sentence
        already took it.
        """
        if not text.strip():
            return
        if not self._transcript_announced:
            sentence = TTSTextFrame(text, text_type=TextType.SENTENCE)
            sentence.includes_inter_frame_spaces = True
            await self._send_aggregated_llm_text(sentence, tts_messages=False)
            return
        announcement = AggregatedTextFrame(text, TextType.SENTENCE)
        announcement.will_be_spoken = True
        sentence_id = self._transcript_sentence_id
        if sentence_id is not None and sentence_id != self._transcript_last_sentence_id:
            announcement.id = sentence_id
            self._transcript_last_sentence_id = sentence_id
        spoken = TTSTextFrame(text, TextType.SENTENCE, segment_id=announcement.id)
        spoken.will_be_spoken = True
        spoken.includes_inter_frame_spaces = True
        await self._send_aggregated_llm_text(announcement, tts_messages=False)
        await self._send_aggregated_llm_text(spoken, tts_messages=False)

    async def _send_aggregated_llm_text(
        self,
        frame: AggregatedTextFrame,
        *,
        bot_output: bool = True,
        tts_messages: bool = True,
    ):
        """Send aggregated LLM text messages.

        Args:
            frame: The text to send.
            bot_output: Whether to send the bot output message.
            tts_messages: Whether to send the messages that carry the spoken text as it is.
        """
        if bot_output and tts_messages:
            if self._is_transcript_announcement(frame):
                # Its sentence is sent once the spoken text has made it whole.
                self._transcript_announcement_ids.add(frame.id)
                return
            if self._is_transcript_delta(frame):
                await self._send_transcript_delta(cast(TTSTextFrame, frame))
                return
        if self._is_skipped(frame):
            return
        # A unit that is only tags reaches the context, with no words to show.
        if not frame.text.strip():
            return

        text_type = frame.text_type

        # For 2.0.0+ clients, word and token types are not emitted as bot-output events;
        # word-level progress is covered by the spoken_status/spoken_progress fields.
        # bot-tts-text is a separate channel and is NOT suppressed here.
        suppress_bot_output = not self._is_legacy_client and text_type in (
            TextType.WORD,
            TextType.TOKEN,
        )

        text = frame.text
        for transform_type, transform, is_progress_aware in self._aggregation_transforms:
            if transform_type == text_type or transform_type == "*":
                if is_progress_aware:
                    result = await transform(text, text_type, None, None)
                else:
                    result = await transform(text, text_type)
                text = result.text if isinstance(result, BotOutputTransformResult) else result

        isTTS = isinstance(frame, TTSTextFrame)
        will_be_spoken = frame.will_be_spoken
        # Text the TTS spoke for a segment is reported as that segment.
        segment_id = frame.id
        if isinstance(frame, TTSTextFrame) and frame.segment_id is not None:
            segment_id = frame.segment_id
        if bot_output and self._params.bot_output_enabled and not suppress_bot_output:
            if will_be_spoken:
                if isTTS:
                    # push_text_frames path: TTSTextFrame arrives after synthesis completes
                    spoken_status: RTVI.SpokenStatus = "completed"
                    progress: RTVI.SpokenProgressData | None = RTVI.SpokenProgressData(
                        accumulated_text=text, remaining_text=""
                    )
                else:
                    # word-timestamp path: AggregatedTextFrame arrives before synthesis starts
                    spoken_status = "new"
                    progress = RTVI.SpokenProgressData(accumulated_text="", remaining_text=text)
            else:
                # Text that isn't spoken gets this one message, which starts its
                # segment as spoken text's first message does.
                spoken_status = "new"
                progress = None

            data = RTVI.BotOutputMessageData(
                text=text,
                spoken=isTTS,
                will_be_spoken=will_be_spoken,
                output_type=text_type,
                segment_id=segment_id,
                spoken_status=spoken_status,
                spoken_progress=progress,
                delivery=frame.delivery if isinstance(frame, TTSTextFrame) else None,
                speaker=self._bot_speaker(frame),
            )
            message = RTVI.BotOutputMessage(data=data)
            await self.send_rtvi_message(message)

        # A sound or pause isn't a word the bot spoke: bot-output alone carries
        # it, with its text type.
        spoken_words = isTTS and text_type not in (
            TextType.EXPRESSION_SOUND,
            TextType.EXPRESSION_PAUSE,
        )

        spoken_words = spoken_words and tts_messages
        if spoken_words and self._params.tts_raw_text_enabled and self._client_supports_raw_text:
            await self.send_rtvi_message(
                RTVI.TTSRawTextMessage(data=RTVI.TextMessageData(text=text))
            )

        if spoken_words and self._params.bot_tts_enabled:
            tts_message = RTVI.BotTTSTextMessage(data=RTVI.TextMessageData(text=text))
            await self.send_rtvi_message(tts_message)

    async def _handle_llm_text_frame(self, frame: LLMTextFrame):
        """Handle LLM text output frames."""
        if self._params.llm_raw_text_enabled and self._client_supports_raw_text:
            await self.send_rtvi_message(
                RTVI.LLMRawTextMessage(data=RTVI.TextMessageData(text=frame.text))
            )

        if not self._params.bot_llm_enabled:
            return

        message = RTVI.BotLLMTextMessage(data=RTVI.TextMessageData(text=frame.text))
        await self.send_rtvi_message(message)

        # TODO (mrkb): Remove all this logic when we fully deprecate bot-transcription messages.
        self._bot_transcription += frame.text

        if match_endofsentence(self._bot_transcription) and len(self._bot_transcription) > 0:
            await self.send_rtvi_message(
                RTVI.BotTranscriptionMessage(
                    data=RTVI.TextMessageData(text=self._bot_transcription)
                )
            )
            self._bot_transcription = ""

    async def _handle_transcription_push(
        self, frame: TranscriptionFrame | InterimTranscriptionFrame, data: FramePushed
    ):
        """Handle a transcription once every perceiver it's pushed to has read it.

        A processor after the STT, such as ``PipecatToneReader``, sets the
        reading on the transcription it passes along. Handled on the STT's
        push, the user-input message would go out before the reader had read
        it, without its perception. So a transcription pushed to a perceiver
        waits until it's pushed on to a processor that isn't one.
        """
        if data.destination in self._perceivers:
            if data.first_push:
                self._unread_transcription_ids.add(frame.id)
            return
        if frame.id in self._unread_transcription_ids:
            self._unread_transcription_ids.discard(frame.id)
        elif not data.first_push:
            return
        await self._handle_user_transcriptions(frame)

    async def _handle_user_transcriptions(
        self, frame: TranscriptionFrame | InterimTranscriptionFrame
    ):
        """Handle user transcription frames."""
        final = isinstance(frame, TranscriptionFrame)
        if self._params.user_input_enabled:
            await self._send_user_input(
                frame.text,
                "transcription",
                timestamp=frame.timestamp,
                final=final,
                user_id=frame.user_id,
                perception=frame.perception,
                speaker=frame.speaker,
            )
        if self._params.stt_raw_text_enabled and self._client_supports_raw_text:
            await self.send_rtvi_message(
                RTVI.STTRawTextMessage(
                    data=RTVI.STTRawTextMessageData(
                        text=frame.text,
                        user_id=frame.user_id,
                        timestamp=frame.timestamp,
                        final=final,
                        speaker=frame.speaker,
                    )
                )
            )
        if self._params.user_transcription_enabled:
            message = RTVI.UserTranscriptionMessage(
                data=RTVI.UserTranscriptionMessageData(
                    text=frame.text, user_id=frame.user_id, timestamp=frame.timestamp, final=final
                )
            )
            await self.send_rtvi_message(message)

    async def _send_user_input(
        self,
        text: str,
        input_type: RTVI.UserInputType,
        *,
        timestamp: str,
        final: bool,
        user_id: str | None = None,
        msg_id: str | None = None,
        perception: list[PerceptionSignal] | None = None,
        speaker: TranscriptionSpeaker | None = None,
    ):
        """Send a user input message."""
        signals = None
        if perception:
            signals = []
            for signal in perception:
                labels = [
                    RTVI.UserPerceptionLabel(label=label, confidence=confidence)
                    for label, confidence in signal.labels
                ]
                signals.append(
                    RTVI.UserPerceptionSignal(name=signal.name, labels=labels, value=signal.value)
                )
        message = RTVI.UserInputMessage(
            data=RTVI.UserInputMessageData(
                text=text,
                input_type=input_type,
                timestamp=timestamp,
                final=final,
                user_id=user_id,
                msg_id=msg_id,
                perception=signals,
                speaker=speaker,
            )
        )
        await self.send_rtvi_message(message)

    async def _handle_context(self, frame: LLMContextFrame):
        """Process LLM context frames to extract user messages for the RTVI client."""
        try:
            messages = frame.context.get_messages()
            if not messages:
                return

            message = messages[-1]

            # Handle Google LLM format (protobuf objects with attributes)
            # Note: not possible if frame is a universal LLMContextFrame
            if getattr(message, "role", None) == "user" and hasattr(message, "parts"):
                parts = getattr(message, "parts", [])
                text = "".join(part.text for part in parts if hasattr(part, "text"))
                if text:
                    rtvi_message = RTVI.UserLLMTextMessage(data=RTVI.TextMessageData(text=text))
                    await self.send_rtvi_message(rtvi_message)

            # Handle OpenAI format (original implementation)
            elif isinstance(message, dict):
                if message.get("role") == "user":
                    content = message.get("content")
                    if content is None:
                        return
                    if isinstance(content, str):
                        text = content
                    else:
                        # Anything else is a sequence of content parts.
                        text = " ".join(item["text"] for item in content if "text" in item)
                    rtvi_message = RTVI.UserLLMTextMessage(data=RTVI.TextMessageData(text=text))
                    await self.send_rtvi_message(rtvi_message)

        except Exception as e:
            logger.warning(f"Caught an error while trying to handle context: {e}")

    async def _handle_metrics(self, frame: MetricsFrame):
        """Handle metrics frames and convert to RTVI metrics messages."""
        metrics = {}
        for d in frame.data:
            if isinstance(d, TTFBMetricsData):
                if "ttfb" not in metrics:
                    metrics["ttfb"] = []
                metrics["ttfb"].append(d.model_dump(exclude_none=True))
            elif isinstance(d, TTFAMetricsData):
                if "ttfa" not in metrics:
                    metrics["ttfa"] = []
                metrics["ttfa"].append(d.model_dump(exclude_none=True))
            elif isinstance(d, TTFATMetricsData):
                if "ttfat" not in metrics:
                    metrics["ttfat"] = []
                metrics["ttfat"].append(d.model_dump(exclude_none=True))
            elif isinstance(d, ProcessingMetricsData):
                if "processing" not in metrics:
                    metrics["processing"] = []
                metrics["processing"].append(d.model_dump(exclude_none=True))
            elif isinstance(d, LLMUsageMetricsData):
                if "tokens" not in metrics:
                    metrics["tokens"] = []
                metrics["tokens"].append(d.value.model_dump(exclude_none=True))
            elif isinstance(d, STTUsageMetricsData):
                if "stt_usage" not in metrics:
                    metrics["stt_usage"] = []
                metrics["stt_usage"].append(d.model_dump(exclude_none=True))
            elif isinstance(d, TTSUsageMetricsData):
                if "characters" not in metrics:
                    metrics["characters"] = []
                metrics["characters"].append(d.model_dump(exclude_none=True))

        message = RTVI.MetricsMessage(data=metrics)
        await self.send_rtvi_message(message)

    async def _send_server_response(self, frame: RTVIServerResponseFrame):
        """Send a response to the client for a specific request."""
        message = RTVI.ServerResponse(
            id=str(frame.client_msg.msg_id),
            data=RTVI.RawServerResponseData(t=frame.client_msg.type, d=frame.data),
        )
        await self.send_rtvi_message(message)

    async def _send_error_response(self, frame: RTVIServerResponseFrame):
        """Send a response to the client for a specific request."""
        assert frame.error is not None

        message = RTVI.ErrorResponse(
            id=str(frame.client_msg.msg_id), data=RTVI.ErrorResponseData(error=frame.error)
        )
        await self.send_rtvi_message(message)
