#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Core frame definitions for the Pipecat AI framework.

This module contains all frame types used throughout the Pipecat pipeline system,
including data frames, system frames, and control frames for audio, video, text,
and LLM processing.

Attributes:
    AggregationType: Deprecated alias for
        :class:`~pipecat.utils.text.base_text_aggregator.TextType`.

        .. deprecated:: 1.13.0
            Use :class:`~pipecat.utils.text.base_text_aggregator.TextType` instead.
            Will be removed in 2.0.0.
"""

from __future__ import annotations

import asyncio
import time
import warnings
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import InitVar, dataclass, field
from enum import Enum, StrEnum
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    Literal,
)

from typing_extensions import TypeVar

from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.audio.dtmf.types import KeypadEntry
from pipecat.audio.turn.base_turn_analyzer import BaseTurnParams
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.expressive.expression import ExpressionCapabilities
from pipecat.expressive.perception import PerceptionCapabilities, PerceptionSignal
from pipecat.metrics.metrics import MetricsData
from pipecat.services.settings import LLMSettings, ServiceSettings, STTSettings, TTSSettings
from pipecat.transcriptions.language import Language
from pipecat.utils.deprecation import deprecated, renamed_init_field, warn_deprecated
from pipecat.utils.errors import ErrorCategory
from pipecat.utils.security.redaction import redact_secrets
from pipecat.utils.text.base_text_aggregator import TextType
from pipecat.utils.time import nanoseconds_to_str
from pipecat.utils.utils import obj_count, obj_id

if TYPE_CHECKING:
    from pipecat.adapters.llm.schemas.direct_function import DirectFunction
    from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
    from pipecat.processors.aggregators.llm_context import LLMContext, LLMContextMessage, NotGiven
    from pipecat.processors.aggregators.llm_context_realtime_patch import LLMContextRealtimePatch
    from pipecat.processors.frame_processor import FrameProcessor
    from pipecat.turns.user_turn_strategies import UserTurnStrategies
    from pipecat.utils.context.llm_context_summarization import LLMContextSummaryConfig
    from pipecat.utils.tracing.tracing_context import TracingContext


def format_pts(pts: int | None):
    """Format presentation timestamp (PTS) in nanoseconds to a human-readable string.

    Converts a PTS value in nanoseconds to a string representation.

    Args:
        pts: Presentation timestamp in nanoseconds, or None if not set.
    """
    return nanoseconds_to_str(pts) if pts else None


@dataclass
class Frame:
    """Base frame class for all frames in the Pipecat pipeline.

    All frames inherit from this base class and automatically receive
    unique identifiers, names, and metadata support.

    Parameters:
        id: Unique identifier for the frame instance.
        name: Human-readable name combining class name and instance count.
        pts: Presentation timestamp in nanoseconds.
        broadcast_sibling_id: ID of the paired frame when this frame was
            broadcast in both directions. Set automatically by
            ``broadcast_frame()`` and ``broadcast_frame_instance()``.
        metadata: Dictionary for arbitrary frame metadata.
        transport_source: Name of the transport source that created this frame.
        transport_destination: Name of the transport destination for this frame.
        interruptible: Whether an interruption may drop this frame from a
            processor's queue or cancel its processing. True unless the frame's
            class declares ``interruptible: bool = field(default=False,
            init=False)``, as :class:`EndFrame` does. Set it on a frame before
            pushing it to decide for that frame alone.
    """

    id: int = field(init=False)
    name: str = field(init=False)
    pts: int | None = field(init=False)
    broadcast_sibling_id: int | None = field(init=False)
    metadata: dict[str, Any] = field(init=False)
    transport_source: str | None = field(init=False)
    transport_destination: str | None = field(init=False)
    interruptible: bool = field(default=True, init=False)

    def __post_init__(self):
        self.id: int = obj_id()
        self.name: str = f"{self.__class__.__name__}#{obj_count(self)}"
        self.pts: int | None = None
        self.broadcast_sibling_id: int | None = None
        self.metadata: dict[str, Any] = {}
        self.transport_source: str | None = None
        self.transport_destination: str | None = None
        if isinstance(self, UninterruptibleFrame):
            self.interruptible = False

    def __str__(self):
        return self.name


@dataclass
class SystemFrame(Frame):
    """System frame class for immediate processing.

    A frame that takes higher priority than other frames. System frames are
    handled in order and are not affected by user interruptions.
    """

    pass


@dataclass
class DataFrame(Frame):
    """Data frame class for processing data in order.

    A frame that is processed in order and usually contains data such as LLM
    context, text, audio or images. Data frames are cancelled by user
    interruptions.
    """

    pass


@dataclass
class ControlFrame(Frame):
    """Control frame class for processing control information in order.

    A frame that, similar to data frames, is processed in order and usually
    contains control information such as update settings or to end the pipeline
    after everything is flushed. Control frames are cancelled by user
    interruptions.

    """

    pass


#
# Mixins
#


@dataclass
class InputFrame:
    """A marker for frames that came in through an input transport."""

    pass


@dataclass
class OutputFrame:
    """A marker for frames an output transport writes out."""

    pass


@deprecated(
    "`UninterruptibleFrame` is deprecated since 1.11.0 and will be removed in 2.0.0. "
    "Use the `interruptible` field with `default=False` instead."
)
@dataclass
class UninterruptibleFrame:
    """A marker for frames that are uninterruptible by default.

    .. deprecated:: 1.11.0
        Use the ``interruptible`` field with ``default=False`` instead::

            interruptible: bool = field(default=False, init=False)

        Will be removed in 2.0.0.

    Frames with this mixin start with :attr:`Frame.interruptible` False.
    """

    pass


@dataclass
class AudioRawFrame:
    """A frame containing a chunk of raw audio.

    Parameters:
        audio: Raw audio bytes in PCM format.
        sample_rate: Audio sample rate in Hz.
        num_channels: Number of audio channels.
        num_frames: Number of audio frames (calculated automatically).
    """

    audio: bytes
    sample_rate: int
    num_channels: int
    num_frames: int = field(default=0, init=False)

    def __post_init__(self):
        self.num_frames = int(len(self.audio) / (self.num_channels * 2))


@dataclass
class ImageRawFrame:
    """A frame containing a raw image.

    Parameters:
        image: Raw image bytes.
        size: Image dimensions as (width, height) tuple.
        format: Image format (e.g., 'RGB', 'RGBA').
    """

    image: bytes
    size: tuple[int, int]
    format: str | None


FileSourceType = Literal["bytes", "url"]


@dataclass
class FileRawFrame:
    """A frame containing a raw file.

    Parameters:
        file: A base64 data URL, or a URL string, depending on ``type``.
        type: Type of the file ('bytes' or 'url').
        filename: Optional name of the file.
        format: File format (expected in Mime Format).
    """

    file: str
    type: FileSourceType
    filename: str | None
    format: str


#
# Data frames.
#


@dataclass
class OutputAudioRawFrame(DataFrame, AudioRawFrame, OutputFrame):
    """Audio data frame for output to transport.

    A chunk of raw audio that will be played by the output transport. If the
    transport supports multiple audio destinations (e.g. multiple audio tracks)
    the destination name can be specified in transport_destination.
    """

    def __post_init__(self):
        super().__post_init__()
        self.num_frames = int(len(self.audio) / (self.num_channels * 2))

    def __str__(self):
        pts = format_pts(self.pts)
        return f"{self.name}(pts: {pts}, destination: {self.transport_destination}, size: {len(self.audio)}, frames: {self.num_frames}, sample_rate: {self.sample_rate}, channels: {self.num_channels})"


@dataclass
class OutputImageRawFrame(DataFrame, ImageRawFrame, OutputFrame):
    """Image data frame for output to transport.

    An image that will be shown by the transport. If the transport supports
    multiple video destinations (e.g. multiple video tracks) the destination
    name can be specified in transport_destination.

    Parameters:
        sync_with_audio: If True, the image is queued with audio frames so
            it is only displayed after all preceding audio has been sent.
            Defaults to False (image is displayed immediately when the output
            transport receives it).
    """

    sync_with_audio: bool = field(default=False, init=False)

    def __str__(self):
        pts = format_pts(self.pts)
        return f"{self.name}(pts: {pts}, destination: {self.transport_destination}, size: {self.size}, format: {self.format})"


@dataclass
class TTSAudioRawFrame(OutputAudioRawFrame):
    """Audio data frame generated by Text-to-Speech services.

    A chunk of output audio generated by a TTS service, ready for playback.

    Parameters:
        context_id: Unique identifier for the TTS context that generated this audio.
    """

    context_id: str | None = None


@dataclass
class SpeechOutputAudioRawFrame(OutputAudioRawFrame):
    """An audio frame part of a speech audio stream.

    This frame is part of a continuous stream of audio frames containing speech.
    The audio stream might also contain silence frames, so a process to distinguish
    between speech and silence might be needed.
    """

    pass


@dataclass
class URLImageRawFrame(OutputImageRawFrame):
    """Image frame with an associated URL.

    An output image with an associated URL. These images are usually
    generated by third-party services that provide a URL to download the image.

    Parameters:
        url: URL where the image can be downloaded from.
    """

    url: str | None = None

    def __str__(self):
        pts = format_pts(self.pts)
        return f"{self.name}(pts: {pts}, url: {self.url}, size: {self.size}, format: {self.format})"


@dataclass
class SpriteFrame(DataFrame, OutputFrame):
    """Animated sprite frame containing multiple images.

    An animated sprite that will be shown by the transport if the transport's
    camera is enabled. Will play at the framerate specified in the transport's
    `camera_out_framerate` constructor parameter.

    Parameters:
        images: List of image frames that make up the sprite animation.
    """

    images: list[OutputImageRawFrame]

    def __str__(self):
        pts = format_pts(self.pts)
        return f"{self.name}(pts: {pts}, size: {len(self.images)})"


@dataclass
class TextFrame(DataFrame):
    """Text data frame for passing text through the pipeline.

    A chunk of text. Emitted by LLM services, consumed by context
    aggregators, TTS services and more. Can be used to send text
    through processors.

    Parameters:
        text: The text content.
        skip_tts: Whether this text should be skipped by the TTS service.
        includes_inter_frame_spaces: Whether any necessary inter-frame (leading/trailing) spaces are already
            included in the text.
        append_to_context: Whether this text should be appended to the LLM context.
            Defaults to True.
        llm_provider_item_id: The id of the item, in the LLM provider's
            conversation, that this text is from. Set by an LLM service whose
            provider keeps the conversation as items with ids, on the user
            transcripts and the reply text it pushes. None otherwise. A
            processor that builds new text frames from this text, as a TTS
            service does, carries it across.
            :class:`~pipecat.services.realtime_context_sync.RealtimeContextSync`
            explains what it is for.
    """

    text: str
    skip_tts: bool | None = field(init=False)
    # Whether any necessary inter-frame (leading/trailing) spaces are already
    # included in the text.
    # NOTE: Ideally this would be available at init time with a default value,
    # but that would impact how subclasses can be initialized (it would require
    # mandatory fields of theirs to have defaults to preserve
    # non-default-before-default argument order)
    includes_inter_frame_spaces: bool = field(init=False)
    # Whether this text frame should be appended to the LLM context.
    append_to_context: bool = field(init=False)
    llm_provider_item_id: str | None = field(init=False)

    def __post_init__(self):
        super().__post_init__()
        self.skip_tts = None
        self.includes_inter_frame_spaces = False
        self.append_to_context = True
        self.llm_provider_item_id = None

    def __str__(self):
        pts = format_pts(self.pts)
        return f"{self.name}(pts: {pts}, text: [{self.text}])"


@dataclass
class LLMTextFrame(TextFrame):
    """Text frame generated by LLM services."""

    def __post_init__(self):
        super().__post_init__()
        # LLM services send text frames with all necessary spaces included
        self.includes_inter_frame_spaces = True


@dataclass
class LLMMarkerFrame(DataFrame):
    """Sideband marker emitted by an LLM service.

    A marker is short, structured assistant output that should be
    persisted in the conversation context but should not flow through
    the standard text path (TTS, transcript). The assistant aggregator
    writes the marker to the context so the LLM can self-condition on
    prior markers on subsequent turns.

    The primary use today is turn completion, where
    ``LLMTurnCompletionLLMExtension`` emits the turn-completion markers
    ● / ◐ / ○ on every response. The frame is
    intentionally generic so other components — STT services with
    built-in turn signals, end-of-turn classifiers, custom annotations,
    etc. — can use the same mechanism to inject sideband signals into
    the assistant context.

    Parameters:
        marker: The marker payload (typically a short string such as a
            single character).
        append_to_context_immediately: If True, the marker is written
            to the context as its own standalone assistant message as
            soon as it's received. If False, the marker is appended to
            the running assistant aggregation and flushed to the
            context together with the following text as a single
            message (e.g. for the ● case the context message ends up
            as "● <response>").
    """

    marker: str
    append_to_context_immediately: bool = True


@dataclass
class LLMMarkerResponseFrame(DataFrame):
    """What a marker-reading LLM service made of one whole response.

    Pushed when the response ends, after the :class:`LLMMarkerFrame` and the
    spoken text: the marker it found, what it meant, and the raw text the LLM
    produced before anything was held back. A reply dropped as a silent mark
    is reported as soon as the mark is read, broadcast both ways: the user
    aggregator starts its idle or waiting timer over on it, and the assistant
    aggregator records nothing for the reply. A diagnostic otherwise, for
    consumers that check how well the LLM follows the marker protocol; it
    plays no part in the conversation.

    Parameters:
        raw: The response text as the LLM produced it, markers included; for
            a silent reply, its opening up to the mark.
        marker: The marker found, or ``None`` when the response carried none.
        kind: What the marker meant, in the emitter's own vocabulary, for
            consumers that should not depend on the marker text (which is
            configurable). The turn-completion extension uses ``"complete"``,
            ``"short"`` and ``"long"``; the wait-reassurance extension uses
            ``"silent"`` for a reply it dropped as its silent mark.
        markers: Every marker the emitter recognizes, so a consumer can find
            them in ``raw`` without knowing the emitter's configuration.
    """

    raw: str
    marker: str | None = None
    kind: str | None = None
    markers: list[str] = field(default_factory=list)


@renamed_init_field(
    "aggregated_by",
    "text_type",
    "`AggregatedTextFrame.aggregated_by` is deprecated since 1.13.0 and will be removed "
    "in 2.0.0. Use `text_type` instead.",
)
@dataclass
class AggregatedTextFrame(TextFrame):
    """Text frame representing an aggregation of TextFrames.

    This frame contains multiple TextFrames aggregated together for processing
    or output along with a field to indicate what kind of text they make.

    Parameters:
        text_type: The kind of text, such as a sentence, a word or a custom
            type like ``"code"``.
        context_id: Unique identifier for the TTS context that generated this text.
        raw_text: The full matched text including start/end pattern delimiters, set when
            this frame was produced from a PatternMatch (e.g. a ``<code>...</code>`` block).
            None for ordinary sentence aggregations.
        will_be_spoken: Whether the TTS service will speak this frame. Set to ``True``
            by the TTS service just before synthesis. Defaults to ``False``.
        speaker: The speaker who says the text, for a TTS service that voices
            several speakers: their name and their place in the service's
            speakers. None for a single voice.
    """

    text_type: TextType | str
    context_id: str | None = None
    raw_text: str | None = None
    will_be_spoken: bool = field(default=False, init=False)
    speaker: TranscriptionSpeaker | None = field(default=None, kw_only=True)

    @property
    @deprecated(
        "`AggregatedTextFrame.aggregated_by` is deprecated since 1.13.0 and will be removed "
        "in 2.0.0. Use `text_type` instead."
    )
    def aggregated_by(self) -> TextType | str:
        """Deprecated alias for :attr:`text_type`.

        .. deprecated:: 1.13.0
            Use :attr:`text_type` instead.
            Will be removed in 2.0.0.
        """
        return self.text_type

    @aggregated_by.setter
    def aggregated_by(self, value: TextType | str):
        warn_deprecated(
            "`AggregatedTextFrame.aggregated_by` is deprecated since 1.13.0 and will be removed "
            "in 2.0.0. Use `text_type` instead.",
            stacklevel=2,
        )
        self.text_type = value


@dataclass
class VisionTextFrame(LLMTextFrame):
    """Text frame generated by vision services."""

    pass


@dataclass
class TTSTextFrame(AggregatedTextFrame):
    """Text frame generated by Text-to-Speech services.

    Parameters:
        segment_id: ID of the AggregatedTextFrame this text is part of, when the
            TTS service built it from one. A word reported by the TTS carries the
            ID of the sentence or other segment it was spoken in.
        delivery: The delivery this text is spoken in, such as ``["warm"]``, and
            ``"emphasis"`` for stressed words; empty for the voice's baseline.
            None when the text carries no delivery. Each name is as written in
            its tag, so a universal name such as ``warm`` stays universal
            whatever the service calls it. Part of expressive conversation
            (alpha).
    """

    segment_id: int | None = None
    delivery: list[str] | None = field(default=None, kw_only=True)


@renamed_init_field(
    "aggregated_by",
    "text_type",
    "`AggregatedTextProgressFrame.aggregated_by` is deprecated since 1.13.0 and will be "
    "removed in 2.0.0. Use `text_type` instead.",
)
@dataclass
class AggregatedTextProgressFrame(DataFrame):
    """Progress frame emitted alongside each TTSTextFrame during word-timestamp playback.

    Carries the spoken-so-far / remaining-text breakdown for the active
    AggregatedTextFrame slot, enabling downstream consumers (e.g. the RTVI
    observer) to do word-level highlighting without coupling to internal
    sequencer state.

    Parameters:
        segment_id: ID of the AggregatedTextFrame being spoken.
        context_id: TTS context this frame belongs to.
        text: Full original text of the source AggregatedTextFrame.
        text_type: Text type of the source AggregatedTextFrame.
        accumulated_text: Text already spoken in this slot (including the current word).
        remaining_text: Text not yet spoken in this slot.
        delivery: The delivery of the word just spoken, which changes within the
            text where its delivery does. Part of expressive conversation (alpha).
        speaker: The speaker who says the text, for a TTS service that voices
            several speakers.
    """

    segment_id: int
    context_id: str | None
    text: str
    text_type: TextType | str
    accumulated_text: str
    remaining_text: str
    delivery: list[str] | None = field(default=None, kw_only=True)
    speaker: TranscriptionSpeaker | None = field(default=None, kw_only=True)

    @property
    @deprecated(
        "`AggregatedTextProgressFrame.aggregated_by` is deprecated since 1.13.0 and will be "
        "removed in 2.0.0. Use `text_type` instead."
    )
    def aggregated_by(self) -> TextType | str:
        """Deprecated alias for :attr:`text_type`.

        .. deprecated:: 1.13.0
            Use :attr:`text_type` instead.
            Will be removed in 2.0.0.
        """
        return self.text_type

    @aggregated_by.setter
    def aggregated_by(self, value: TextType | str):
        warn_deprecated(
            "`AggregatedTextProgressFrame.aggregated_by` is deprecated since 1.13.0 and will be "
            "removed in 2.0.0. Use `text_type` instead.",
            stacklevel=2,
        )
        self.text_type = value


@dataclass(frozen=True)
class TranscriptionSpeaker:
    """A speaker: a user an STT service's diarization told apart, or a voice of the bot.

    For a transcription, labels are opaque and provider-specific. Numbers count
    speakers in the order they first appeared in the STT service's session, so
    they read the same whatever labels the provider uses. Both only hold within
    that session: a provider that restarts its labels (e.g. after a reconnect)
    may give a known label, and so its number, to a different person, and
    services that diarize each speech segment separately don't keep labels
    across segments.

    For the bot's speech, from a TTS service that voices several speakers, the
    label is the speaker's name and the number their place among the service's
    speakers.

    Parameters:
        label: The provider's label for a transcribed speaker (e.g. ``"A"``,
            ``"S1"``, ``"2"``), or the name of one of the bot's speakers.
        number: The speaker's place, starting at ``1``: in the order transcribed
            speakers first appeared, or among the bot's speakers.
    """

    label: str
    number: int

    def __str__(self):
        return f"{self.number} ({self.label})"


@dataclass
class TranscriptionFrame(TextFrame):
    """Text frame containing speech transcription data.

    A text frame with transcription-specific data. The `result` field
    contains the result from the STT service if available.

    Parameters:
        user_id: Identifier of the participant whose audio was transcribed, as
            reported by the input transport (e.g. a Daily or LiveKit participant
            id). Empty when the transport does not identify participants.
        timestamp: When the transcription occurred.
        language: Detected or specified language of the speech.
        result: Raw result from the STT service.
        finalized: Whether this is the final transcription for an utterance.
            Set by STT services that support commit/finalize signals.
        speaker: The speaker the STT service's diarization assigned to this
            text, or ``None`` when diarization is off or the service gave no
            label. Speakers only distinguish people within one transcription
            stream and are not participant identities: several speakers can
            share one ``user_id`` when they share an audio stream.
        perception: How the user said these words, as a perception producer
            read them, or None. Set by an STT service that perceives, or by a
            processor after it. Part of expressive conversation (alpha).
    """

    user_id: str
    timestamp: str
    language: Language | None = None
    result: Any | None = None
    finalized: bool = False
    speaker: TranscriptionSpeaker | None = None
    perception: list[PerceptionSignal] | None = field(default=None, kw_only=True)

    def __str__(self):
        return f"{self.name}(user: {self.user_id}, speaker: {self.speaker}, text: [{self.text}], language: {self.language}, timestamp: {self.timestamp})"


@dataclass
class InterimTranscriptionFrame(TextFrame):
    """Text frame containing partial/interim transcription data.

    A text frame with interim transcription-specific data that represents
    partial results before final transcription. The `result` field
    contains the result from the STT service if available.

    Parameters:
        user_id: Identifier of the participant whose audio was transcribed, as
            reported by the input transport (e.g. a Daily or LiveKit participant
            id). Empty when the transport does not identify participants.
        timestamp: When the interim transcription occurred.
        language: Detected or specified language of the speech.
        result: Raw result from the STT service.
        speaker: The speaker the STT service's diarization assigned to this
            text, or ``None`` when diarization is off or the service gave no
            label. Speakers only distinguish people within one transcription
            stream and are not participant identities: several speakers can
            share one ``user_id`` when they share an audio stream.
        perception: A provisional reading of how the user said these words, or
            None. Part of expressive conversation (alpha).
    """

    user_id: str
    timestamp: str
    language: Language | None = None
    result: Any | None = None
    speaker: TranscriptionSpeaker | None = None
    perception: list[PerceptionSignal] | None = field(default=None, kw_only=True)

    def __str__(self):
        return f"{self.name}(user: {self.user_id}, speaker: {self.speaker}, text: [{self.text}], language: {self.language}, timestamp: {self.timestamp})"


@dataclass
class EagerTranscriptionFrame(TextFrame):
    """Transcript of a turn a service predicts has ended, before it commits.

    Some STT services emit a provisional end of turn ahead of the real one, so a
    response can be generated during the gap. The prediction may be withdrawn
    (:class:`UserTurnResponseCancelFrame`) and the committed transcript may differ
    from this one, so nothing produced from it may reach the user or the context
    until it is confirmed. See
    :class:`~pipecat.turns.user_stop.EagerUserTurnStopStrategy`.

    Parameters:
        user_id: Identifier of the participant whose audio was transcribed, as
            reported by the input transport (e.g. a Daily or LiveKit participant
            id). Empty when the transport does not identify participants.
        timestamp: When the eager end of turn occurred.
        language: Detected or specified language of the speech.
        result: Raw result from the STT service.
        speaker: The speaker the STT service's diarization assigned to this
            text, or ``None`` when diarization is off or the service gave no
            label. Speakers only distinguish people within one transcription
            stream and are not participant identities: several speakers can
            share one ``user_id`` when they share an audio stream.
        perception: How the user said the turn, as a perception producer read
            it at the predicted end of turn, or None. A speculative inference
            answers the turn with it. Part of expressive conversation (alpha).
    """

    user_id: str
    timestamp: str
    language: Language | None = None
    result: Any | None = None
    speaker: TranscriptionSpeaker | None = None
    perception: list[PerceptionSignal] | None = field(default=None, kw_only=True)

    def __str__(self):
        return f"{self.name}(user: {self.user_id}, speaker: {self.speaker}, text: [{self.text}], language: {self.language}, timestamp: {self.timestamp})"


@dataclass
class TranscriptionFinalizedFrame(DataFrame):
    """Confirmation that the transcription of an utterance is complete.

    An STT service asked to finalize may have delivered the last of the text
    already, before it could tell that nothing more was coming. Its
    confirmation then has no text to carry, and this frame is how it reaches
    the pipeline. It means what ``finalized=True`` means on a
    :class:`TranscriptionFrame`, for the transcripts pushed before it.

    An utterance is finalized by one or the other, never both: by its last
    :class:`TranscriptionFrame` when the confirmation arrives with text, and by
    this frame when it arrives without.

    Parameters:
        user_id: Identifier of the participant whose audio was transcribed, as
            on the transcripts this confirms.
        timestamp: When the confirmation arrived.
    """

    user_id: str = ""
    timestamp: str = ""

    def __str__(self):
        return f"{self.name}(user: {self.user_id}, timestamp: {self.timestamp})"


@dataclass
class TranslationFrame(TextFrame):
    """Text frame containing translated transcription data.

    A text frame with translated transcription data that will be placed
    in the transport's receive queue when a participant speaks.

    Parameters:
        user_id: Identifier for the user who spoke.
        timestamp: When the translation occurred.
        language: Target language of the translation.
    """

    user_id: str
    timestamp: str
    language: Language | None = None

    def __str__(self):
        return f"{self.name}(user: {self.user_id}, text: [{self.text}], language: {self.language}, timestamp: {self.timestamp})"


@dataclass
class UserBackchannelFrame(DataFrame):
    """A short acknowledgment the user said while the bot talks, such as "mhm".

    Pushed in place of a transcription, so the bot keeps talking and the
    acknowledgment stays out of the LLM context.

    Parameters:
        text: What the user said.
        user_id: Identifier for the user who spoke.
        timestamp: When the user said it.
    """

    text: str
    user_id: str
    timestamp: str

    def __str__(self):
        return (
            f"{self.name}(user: {self.user_id}, text: [{self.text}], timestamp: {self.timestamp})"
        )


@dataclass
class LLMContextAssistantTimestampFrame(DataFrame):
    """Timestamp information for assistant messages in LLM context.

    Parameters:
        timestamp: Timestamp when the assistant message was created.
    """

    timestamp: str


@dataclass
class LLMContextAssistantTurnFrame(DataFrame):
    """The aggregated text of a completed assistant turn.

    Broadcast by the LLM assistant aggregator when a turn ends, carrying the
    text stored in the LLM context. With expressive conversation on, it is the
    words alone, while the context keeps the expression tags the LLM wrote.
    Processors upstream and downstream (e.g. STT services) can handle this
    frame to react to each completed bot reply without needing a separate
    observer.

    Parameters:
        text: The assistant's aggregated spoken text for this turn.
        timestamp: ISO-8601 timestamp of when the assistant turn started.
    """

    text: str
    timestamp: str


@dataclass
class LLMContextUserTurnFrame(DataFrame):
    """The aggregated text of a user turn, as written to the LLM context.

    Broadcast by the LLM user aggregator each time it writes what the user said
    to the context, so it holds what the bot heard: a transcription the
    aggregator leaves out, such as one while the user is muted, is not in it.

    A turn answered from an eager end of turn is also broadcast as a
    speculation, ahead of the inference that answers it, so processors after
    the LLM learn the turn before its held response is released. A
    :class:`UserTurnResponseCancelFrame` withdraws it, and the turn written to
    the context once it ends can differ from it.

    Parameters:
        text: The user's aggregated transcript for this turn.
        timestamp: ISO-8601 timestamp of when the user turn started.
        perception: The reading of how the user spoke that is written at the
            head of the user message, with expressive conversation on and a
            perception producer in the pipeline, or None. Part of expressive
            conversation (alpha).
        speculation: Whether this is the turn a speculative inference answers,
            written only to a provisional context and not yet part of the
            conversation.
    """

    text: str
    timestamp: str
    perception: list[PerceptionSignal] | None = None
    speculation: bool = False


@dataclass
class LLMContextFrame(Frame):
    """Frame containing a universal LLM context.

    Used as a signal to LLM services to ingest the provided context and
    generate a response based on it.

    Parameters:
        context: The LLM context containing messages, tools, and configuration.
        speculation: Whether this inference is speculative, run from a
            provisional context that is not part of the conversation. Its
            response must not reach the user or the context until the turn is
            confirmed, and the service must not execute tool calls for it.
    """

    context: LLMContext
    speculation: bool = False


@dataclass
class LLMContextRealtimeAttachFrame(SystemFrame):
    """Attaches the context to a realtime LLM service, leaving its session as it is.

    A realtime LLM service starts its session when its first
    ``LLMContextFrame`` arrives: it sets up its provider's conversation from
    the context and asks for a response. A context edit, such as an
    ``LLMMessagesUpdateFrame``, can reach the service before then, and the
    service needs the context to work out what the edit changes. This frame
    gives the service the context ahead of time and starts nothing.

    The LLM user aggregator pushes this frame each time a realtime LLM
    service announces itself with an ``LLMServiceMetadataFrame``.

    Parameters:
        context: The LLM context.
    """

    context: LLMContext


@dataclass
class LLMContextRealtimeMessageWrittenFrame(SystemFrame):
    """A message written to the context from what a realtime LLM service heard or said.

    A realtime LLM service's provider keeps the conversation as a list of
    items, each with an id. The LLM aggregators write what the user and the
    bot said to the context later, from the transcripts and the text the
    service pushes. This frame tells the service which of its provider's items
    a message was written from, so the service can find them when an
    ``LLMMessagesUpdateFrame`` or an ``LLMMessagesTransformFrame`` removes the
    message or inserts after it.

    An LLM aggregator pushes this frame towards the service each time it
    writes a message from text that carries a
    ``TextFrame.llm_provider_item_id``.

    Parameters:
        message: The message, the same object the context holds.
        provider_item_ids: The ids of the provider's items the message was
            written from, in the order their text arrived.
    """

    message: LLMContextMessage
    provider_item_ids: list[str]


@dataclass
class LLMThoughtStartFrame(ControlFrame):
    """Frame indicating the start of an LLM thought.

    Parameters:
        append_to_context: Whether the thought should be appended to the LLM context.
            If it is appended, the `llm` field is required, since it will be
            appended as an `LLMSpecificMessage`.
        llm: Optional identifier of the LLM provider for LLM-specific handling.
            Only required if `append_to_context` is True, as the thought is
            appended to context as an `LLMSpecificMessage`.
    """

    append_to_context: bool = False
    llm: str | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.append_to_context and self.llm is None:
            raise ValueError("When append_to_context is True, llm must be set")

    def __str__(self):
        pts = format_pts(self.pts)
        return (
            f"{self.name}(pts: {pts}, append_to_context: {self.append_to_context}, llm: {self.llm})"
        )


@dataclass
class LLMThoughtTextFrame(DataFrame):
    """Frame containing the text (or text chunk) of an LLM thought.

    Note that despite this containing text, it is a DataFrame and not a
    TextFrame, to avoid most typical text processing, such as TTS.

    Parameters:
        text: The text (or text chunk) of the thought.
    """

    text: str
    includes_inter_frame_spaces: bool = field(init=False)

    def __post_init__(self):
        super().__post_init__()
        # Assume that thought text chunks include all necessary spaces
        self.includes_inter_frame_spaces = True

    def __str__(self):
        pts = format_pts(self.pts)
        return f"{self.name}(pts: {pts}, thought text: {self.text})"


@dataclass
class LLMThoughtEndFrame(ControlFrame):
    """Frame indicating the end of an LLM thought.

    Parameters:
        signature: Optional signature associated with the thought.
            This is used by Anthropic, which includes a signature at the end of
            each thought.
    """

    signature: Any = None

    def __str__(self):
        pts = format_pts(self.pts)
        return f"{self.name}(pts: {pts}, signature: {self.signature})"


@dataclass
class LLMRunFrame(DataFrame):
    """Frame to trigger LLM processing with current context.

    A frame that instructs the LLM service to process the current context and
    generate a response.
    """

    pass


@dataclass
class LLMMessagesAppendFrame(DataFrame):
    """Frame containing LLM messages to append to current context.

    A frame containing a list of LLM messages that need to be added to the
    current context.

    Parameters:
        messages: List of context messages to append.
        run_llm: Whether the context update should be sent to the LLM.
        realtime_patch: The frame's change as a realtime LLM service handled
            it, which the assistant aggregator applies to the context. The
            service sets it as the frame passes through. None for a frame no
            realtime service handled.
    """

    messages: list[LLMContextMessage]
    run_llm: bool | None = None
    realtime_patch: LLMContextRealtimePatch | None = field(default=None, init=False)


@dataclass
class LLMMessagesUpdateFrame(DataFrame):
    """Frame containing LLM messages to replace current context.

    A frame containing a list of new LLM messages to replace the current
    context LLM messages.

    A function call still in progress whose tool message the new messages
    don't include is cancelled. To keep a call running, keep its
    ``tool_calls`` message and its tool message.

    Parameters:
        messages: List of context messages to replace current context.
        run_llm: Whether the context update should be sent to the LLM.
        realtime_patch: The frame's change as a realtime LLM service handled
            it, which the assistant aggregator applies to the context. The
            service sets it as the frame passes through. None for a frame no
            realtime service handled.
    """

    messages: list[LLMContextMessage]
    run_llm: bool | None = None
    realtime_patch: LLMContextRealtimePatch | None = field(default=None, init=False)


@dataclass
class LLMMessagesTransformFrame(DataFrame):
    """Frame containing a transform function to modify the current context's LLM messages.

    A frame containing a transform function that takes the context's current list
    of LLM messages and returns a modified list.

    A function call still in progress whose tool message the transform removes
    is cancelled, as with :class:`LLMMessagesUpdateFrame`.

    Parameters:
        transform: A function that takes a list of messages and returns a
            modified list.
        run_llm: Whether the context update should be sent to the LLM.
        realtime_patch: The frame's change as a realtime LLM service handled
            it, which the assistant aggregator applies to the context. The
            service sets it as the frame passes through. None for a frame no
            realtime service handled.
    """

    transform: Callable[[list[LLMContextMessage]], list[LLMContextMessage]]
    run_llm: bool | None = None
    realtime_patch: LLMContextRealtimePatch | None = field(default=None, init=False)


@dataclass
class LLMSetToolsFrame(DataFrame):
    """Frame containing tools for LLM function calling.

    Used to change the set of tools advertised to the LLM mid-conversation.

    Parameters:
        tools: The tools to advertise. May be a ``ToolsSchema``, a plain list of
            direct functions and/or ``FunctionSchema`` objects (normalized to a
            ``ToolsSchema``, with direct-function handlers auto-registered), or
            ``NOT_GIVEN`` to clear tools. Provider-native tools travel in a
            ``ToolsSchema``'s ``custom_tools``, keyed by adapter type.
    """

    tools: list[FunctionSchema | DirectFunction] | ToolsSchema | NotGiven


@dataclass
class LLMSetToolChoiceFrame(DataFrame):
    """Frame containing tool choice configuration for LLM function calling.

    Parameters:
        tool_choice: Tool choice setting - 'none', 'auto', 'required', or specific tool dict.
    """

    tool_choice: Literal["none", "auto", "required"] | dict


@dataclass
class LLMEnablePromptCachingFrame(DataFrame):
    """Frame to enable/disable prompt caching in LLMs.

    Parameters:
        enable: Whether to enable prompt caching.
    """

    enable: bool


@dataclass
class LLMConfigureOutputFrame(DataFrame):
    """Frame to configure LLM output.

    This frame is used to configure how the LLM produces output. For example, it
    can tell the LLM to generate tokens that should be added to the context but
    not spoken by the TTS service (if one is present in the pipeline).

    Parameters:
        skip_tts: Whether LLM tokens should skip the TTS service (if any).
    """

    skip_tts: bool


@dataclass
class FunctionCallResultProperties:
    """Properties for configuring function call result behavior.

    Parameters:
        run_llm: Whether to run the LLM after receiving this result.
        on_context_updated: Callback to execute when context is updated.
        is_final: Whether this is the final result for the function call. When
            ``False`` the result is treated as an intermediate update. Defaults to ``True``.
            Only meaningful for async function calls (``cancel_on_interruption=False``).
            A speech-to-speech service takes one output per call, so it puts an
            intermediate result to its model some other way — a conversation
            item, a text event, a response that keeps the call open — and
            ``run_llm`` says whether the model should answer it or just take it
            in. A service that can't do that at all says so with
            ``accepts_intermediate_function_call_results`` and drops
            intermediate results with a warning.
    """

    run_llm: bool | None = None
    on_context_updated: Callable[[], Awaitable[None]] | None = None
    is_final: bool = True


@dataclass
class FunctionCallResultFrame(DataFrame):
    """Frame containing the result of an LLM function call.

    This is an uninterruptible frame because once a result is generated we
    always want to update the context.

    Parameters:
        function_name: Name of the function that was executed.
        tool_call_id: Unique identifier for the function call.
        arguments: Arguments that were passed to the function.
        result: The result returned by the function.
        run_llm: Whether to run the LLM after this result.
        properties: Additional properties for result handling.
        error: What went wrong, when the call ended because its handler raised.
            The ``result`` is then a stand-in message written for the LLM to
            read, rather than anything the handler returned.

    """

    interruptible: bool = field(default=False, init=False)

    function_name: str
    tool_call_id: str
    arguments: Any
    result: Any
    run_llm: bool | None = None
    properties: FunctionCallResultProperties | None = None
    error: str | None = None


@dataclass
class TTSSpeakFrame(DataFrame):
    """Frame containing text that should be spoken by TTS.

    A frame that contains text that should be spoken by the TTS service
    in the pipeline (if any).

    Set ``interruptible=False`` on the frame to preserve its synthesis and
    generated audio and text through interruptions.

    Parameters:
        text: The text to be spoken.
        append_to_context: Whether the spoken text should be appended to the LLM
            context. Defaults to True. (Note that, as of version 1.4.0, ``None`` —
            the previous default — is no longer a supported value.)
        text_type: The text type of the text frames the TTS service pushes for
            the spoken text, a sentence by default. A custom type lets them be
            told apart, for example to keep them from the client with
            ``RTVIObserverParams.skip_text_types``.
    """

    text: str
    append_to_context: bool = True
    text_type: TextType | str = TextType.SENTENCE

    def __post_init__(self):
        super().__post_init__()
        # Backward compatibility: callers used to be able to pass None.
        # Coerce it to the new default of True and warn, so existing code keeps
        # working while surfacing the change.
        if self.append_to_context is None:
            warn_deprecated(
                "`TTSSpeakFrame(append_to_context=None)` is deprecated since 1.4.0 and will "
                "be removed in 2.0.0. Use `append_to_context=True`, the default, instead. "
                "`None` is treated as `True`.",
                # The caller of the generated __init__ that calls __post_init__.
                stacklevel=3,
            )
            self.append_to_context = True


@dataclass
class BotBackchannelFrame(TTSSpeakFrame):
    """A short acknowledgment for the bot to say while the user talks, such as "Mm-hmm.".

    The TTS service speaks it like any :class:`TTSSpeakFrame`, and its text
    frames have type ``TextType.BACKCHANNEL``. Interruptions don't cut it off
    unless ``interruptible`` is set to True on the frame.

    Parameters:
        append_to_context: Whether the spoken text should be appended to the LLM
            context. Defaults to False.
    """

    append_to_context: bool = False
    text_type: TextType | str = field(default=TextType.BACKCHANNEL, init=False)
    interruptible: bool = field(default=False, init=False)


@dataclass
class OutputTransportMessageFrame(DataFrame, OutputFrame):
    """Frame containing transport-specific message data.

    Parameters:
        message: The transport message payload.
    """

    message: Any

    def __str__(self):
        return f"{self.name}(message: {self.message})"


@dataclass
class DTMFFrame:
    """Marker base class for DTMF (Dual-Tone Multi-Frequency) keypad frames.

    Used only as a shared tag so that both input and output DTMF frames can
    be identified via ``isinstance(frame, DTMFFrame)``. The concrete frames
    define their own fields.
    """

    pass


@dataclass
class OutputDTMFFrame(DTMFFrame, DataFrame, OutputFrame):
    """DTMF keypress output frame for transport queuing.

    Parameters:
        button: Convenience shortcut for sending a single DTMF keypad
            entry. Equivalent to ``buttons=[button]``. If both ``buttons``
            and ``button`` are provided, ``buttons`` takes precedence.
        buttons: Sequence of one or more DTMF keypad buttons to send. Use
            :meth:`from_string` to build this from a string like ``"123#"``.
    """

    button: KeypadEntry | None = None
    buttons: list[KeypadEntry] | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.buttons is None and self.button is not None:
            self.buttons = [self.button]
        if not self.buttons:
            raise ValueError(f"{self.__class__.__name__} requires `buttons` or `button` to be set")

    def __str__(self):
        return f"{self.name}(buttons: {self.to_string()})"

    @classmethod
    def from_string(cls, buttons: str, **kwargs) -> OutputDTMFFrame:
        """Build an ``OutputDTMFFrame`` from a string of DTMF characters.

        Args:
            buttons: A string like ``"123#"``. Each character must be a
                valid :class:`~pipecat.audio.dtmf.types.KeypadEntry` value.
            **kwargs: Additional keyword arguments forwarded to the frame
                constructor.

        Returns:
            A frame of type ``cls`` with ``buttons`` populated as a list of
            :class:`~pipecat.audio.dtmf.types.KeypadEntry`.
        """
        return cls(buttons=[KeypadEntry(c) for c in buttons], **kwargs)

    def to_string(self) -> str:
        """Return the frame's ``buttons`` as a dial string.

        Returns:
            A string such as ``"123#"`` formed by concatenating the values
            of each :class:`~pipecat.audio.dtmf.types.KeypadEntry` in
            ``buttons``, or an empty string if ``buttons`` is not set.
        """
        return "".join(b.value for b in self.buttons) if self.buttons else ""


#
# System frames
#


# Fields of :class:`StartFrame` whose reads are deprecated.
_START_FRAME_DEPRECATED_FIELDS = (
    "audio_in_sample_rate",
    "audio_out_sample_rate",
    "enable_metrics",
    "enable_tracing",
    "enable_usage_metrics",
    "report_only_initial_ttfb",
    "tracing_context",
)


@dataclass
class StartFrame(SystemFrame):
    """Initial frame to start pipeline processing.

    This is the first frame that should be pushed down a pipeline to
    initialize all processors with their configuration parameters.

    Parameters:
        audio_in_sample_rate: Input audio sample rate in Hz.

            .. deprecated:: 1.8.0
                Read ``audio_in_sample_rate`` in ``FrameProcessorSetup.setup()`` instead.
                Will be removed in 2.0.0.

        audio_out_sample_rate: Output audio sample rate in Hz.

            .. deprecated:: 1.8.0
                Read ``audio_out_sample_rate`` in ``FrameProcessorSetup.setup()`` instead.
                Will be removed in 2.0.0.

        enable_metrics: Whether to enable performance metrics collection.

            .. deprecated:: 1.8.0
                Read ``enable_metrics`` in ``FrameProcessorSetup.setup()`` instead.
                Will be removed in 2.0.0.

        enable_tracing: Whether to enable OpenTelemetry tracing.

            .. deprecated:: 1.8.0
                Read ``enable_tracing`` in ``FrameProcessorSetup.setup()`` instead.
                Will be removed in 2.0.0.

        enable_usage_metrics: Whether to enable usage metrics collection.

            .. deprecated:: 1.8.0
                Read ``enable_usage_metrics`` in ``FrameProcessorSetup.setup()`` instead.
                Will be removed in 2.0.0.

        report_only_initial_ttfb: Whether to report only initial time-to-first-byte.

            .. deprecated:: 1.8.0
                Read ``report_only_initial_ttfb`` in ``FrameProcessorSetup.setup()`` instead.
                Will be removed in 2.0.0.

        tracing_context: Pipeline-scoped tracing context for span hierarchy.

            .. deprecated:: 1.8.0
                Read ``tracing_context`` in ``FrameProcessorSetup.setup()`` instead.
                Will be removed in 2.0.0.
    """

    audio_in_sample_rate: int = 16000
    audio_out_sample_rate: int = 24000
    enable_metrics: bool = False
    enable_tracing: bool = False
    enable_usage_metrics: bool = False
    report_only_initial_ttfb: bool = False
    tracing_context: TracingContext | None = None

    def __getattribute__(self, name: str) -> Any:
        # Reads warn, writes don't: assignment goes through ``__setattr__``. The None
        # guard is for ``tracing_context``, the only field whose default is None and
        # so can't be told apart from unset.
        if name in _START_FRAME_DEPRECATED_FIELDS:
            value = object.__getattribute__(self, name)
            if value is not None:
                warn_deprecated(
                    f"`StartFrame.{name}` is deprecated since 1.8.0 and will be removed in "
                    f"2.0.0. Use `FrameProcessorSetup.{name}` instead.",
                    stacklevel=2,
                )
            return value
        return object.__getattribute__(self, name)


@dataclass
class CancelFrame(SystemFrame):
    """Frame indicating pipeline should stop immediately.

    Indicates that a pipeline needs to stop right away without
    processing remaining queued frames.

    Parameters:
        reason: Optional reason for pushing a cancel frame.
    """

    reason: Any | None = None

    def __str__(self):
        return f"{self.name}(reason: {self.reason})"


@dataclass
class ErrorFrame(SystemFrame):
    """Frame notifying of errors in the pipeline.

    This is used to notify upstream that an error has occurred downstream in
    the pipeline.

    Parameters:
        error: Description of the error that occurred. Credentials it quotes
            (an API key, a signed URL's signature, an auth header) are masked,
            since the description is logged and reported wherever the error
            goes.
        fatal: Whether the error is fatal and requires bot shutdown.

            .. deprecated:: 1.8.0
                Use :meth:`FrameProcessor.push_error` with
                ``force_treat_as_permanent=True`` instead, when the error leaves
                its originating processor unable to do its job: it marks that
                processor unusable and the pipeline worker applies its
                :class:`ProcessorUnusablePolicy`. For an error that isn't about
                a processor's state, push an :class:`EndWorkerFrame` after the
                error to end the pipeline. Will be removed in 2.0.0.

        processor: The frame processor that generated the error.
        exception: The exception that occurred.
        category: What kind of failure this was, drawn from `ErrorCategory`:
            rejected credentials, an unreachable provider, a malformed request
            and so on. ``None`` means nobody has said yet, which invites the
            category to be worked out from the exception; set it to
            `ErrorCategory.UNKNOWN` to report an error whose cause can't be
            attributed. Always set by the time the frame travels.
    """

    error: str
    fatal: bool = False
    processor: FrameProcessor | None = None
    exception: Exception | None = None
    category: ErrorCategory | None = None

    def __post_init__(self):
        super().__post_init__()
        if isinstance(self.error, str):
            self.error = redact_secrets(self.error)
        # Only a set flag carries behavior worth warning about, and
        # `FatalErrorFrame` already warns about itself.
        if self.fatal and not isinstance(self, FatalErrorFrame):
            warn_deprecated(
                "`ErrorFrame.fatal` is deprecated since 1.8.0 and will be removed in "
                "2.0.0. Use `push_error(..., force_treat_as_permanent=True)` or an "
                "`EndWorkerFrame` instead. If the error leaves its originating processor "
                "unable to do its job, `force_treat_as_permanent=True` marks the processor "
                "unusable, and the PipelineWorker acts on it "
                "according to its `processor_unusable_policy` "
                "(`ProcessorUnusablePolicy.CANCEL` does what `fatal=True` did). "
                "Otherwise, push this ErrorFrame without `fatal` and follow it with an "
                "`EndWorkerFrame` to end the pipeline.",
                stacklevel=3,
            )

    def __str__(self):
        category = (
            f", category: {self.category.value}"
            if self.category and self.category is not ErrorCategory.UNKNOWN
            else ""
        )
        return f"{self.name}(error: {self.error}, fatal: {self.fatal}{category})"


@deprecated(
    "`FatalErrorFrame` is deprecated since 1.8.0 and will be removed in 2.0.0. "
    "Use `ErrorFrame` instead. See the `ErrorFrame.fatal` docstring for how to "
    "report an error that used to be fatal."
)
@dataclass
class FatalErrorFrame(ErrorFrame):
    """Frame notifying of unrecoverable errors requiring bot shutdown.

    .. deprecated:: 1.8.0
        Use :class:`ErrorFrame` instead. Report the error with
        :meth:`FrameProcessor.push_error` and ``force_treat_as_permanent=True``
        when it leaves its originating processor unable to do its job — the
        pipeline worker then applies its :class:`ProcessorUnusablePolicy`, of
        which ``CANCEL`` shuts the bot down. For an error that isn't about a
        processor's state, push an :class:`EndWorkerFrame` after the error
        instead. Will be removed in 2.0.0.

    Parameters:
        fatal: Always True for fatal errors.
    """

    fatal: bool = field(default=True, init=False)


@dataclass
class FrameProcessorPauseUrgentFrame(SystemFrame):
    """Frame to pause frame processing immediately.

    This frame is used to pause frame processing for the given processor as
    fast as possible. Pausing frame processing will keep frames in the internal
    queue which will then be processed when frame processing is resumed with
    `FrameProcessorResumeFrame`.

    Parameters:
        processor: The frame processor to pause.
    """

    processor: FrameProcessor


@dataclass
class FrameProcessorResumeUrgentFrame(SystemFrame):
    """Frame to resume frame processing immediately.

    This frame is used to resume frame processing for the given processor
    if it was previously paused as fast as possible. After resuming frame
    processing all queued frames will be processed in the order received.

    Note:
        This frame is now equivalent to FrameProcessorResumeFrame, which was
        changed to a SystemFrame to fix a bug where resume frames would get
        stuck in the blocked processing queue.

    Parameters:
        processor: The frame processor to resume.
    """

    processor: FrameProcessor


@dataclass
class InterruptionFrame(SystemFrame):
    """Frame pushed to interrupt the pipeline.

    This frame is used to interrupt the pipeline. For example, when a user
    starts speaking to cancel any in-progress bot output. It can also be pushed
    by any processor.
    """

    pass


@dataclass
class UserStartedSpeakingFrame(SystemFrame):
    """Frame indicating that the user turn has started.

    Emitted when the user turn starts, which usually means that some
    transcriptions are already available.
    """

    pass


@dataclass
class UserStoppedSpeakingFrame(SystemFrame):
    """Frame indicating that the user turn has ended.

    Emitted when the user turn ends. This usually coincides with the start of
    the bot turn. A
    :class:`~pipecat.turns.speculation_gate.SpeculationGate` releases whatever
    speculative response it is holding on this frame, since the turn that
    response answers has now ended.
    """

    pass


@dataclass
class UserTurnResponseCancelFrame(SystemFrame):
    """Frame cancelling the speculative response for the current user turn.

    Emitted when an eager end of turn is withdrawn (the user resumed speaking,
    or the committed transcript doesn't match the eager one). The LLM service
    stops generating, and its
    :class:`~pipecat.turns.speculation_gate.SpeculationGate` discards
    what it was holding — which is everything the response produced, so nothing
    further down the pipeline has anything to undo. A response the gate has
    already released is left alone; stopping it is what
    :class:`InterruptionFrame` does.

    A system frame so it overtakes the speculative output it cancels.
    """

    pass


@deprecated(
    "`EagerEndOfTurnCancelFrame` is deprecated since 1.15.0 and will be removed in 2.0.0. "
    "Use `UserTurnResponseCancelFrame` instead."
)
@dataclass
class EagerEndOfTurnCancelFrame(UserTurnResponseCancelFrame):
    """Deprecated alias for :class:`UserTurnResponseCancelFrame`.

    .. deprecated:: 1.15.0
        Use :class:`UserTurnResponseCancelFrame` instead. Will be removed in 2.0.0.
    """

    pass


@dataclass
class UserMuteStartedFrame(SystemFrame):
    """Frame indicating that the user has been muted.

    Emitted when a mute strategy activates, suppressing user frames (audio,
    transcription, interruption) from propagating through the pipeline.
    """

    pass


@dataclass
class UserMuteStoppedFrame(SystemFrame):
    """Frame indicating that the user has been unmuted.

    Emitted when a mute strategy deactivates, allowing user frames to
    propagate through the pipeline again.
    """

    pass


@dataclass
class PerceptionFrame(SystemFrame):
    """A reading of how the user spoke, broadcast as soon as a producer has one.

    A perception producer broadcasts every reading it makes, whether or not a
    transcription is there to carry it yet, so processors and clients can act
    on it right away. The LLM is given the reading a transcription carries in
    its ``perception``. Part of expressive conversation (alpha).

    Parameters:
        perception: The reading.
    """

    perception: list[PerceptionSignal]


@dataclass
class UserSpeakingFrame(SystemFrame):
    """Frame indicating the user is speaking.

    Emitted by VAD to indicate the user is speaking.
    """

    pass


@dataclass
class UserTurnInferenceCompletedFrame(SystemFrame):
    """Frame indicating that the user turn is semantically complete.

    Emitted by any component that can judge conversational turn
    completeness — for example an LLM with turn-completion markers, an
    STT service with built-in turn detection, or a dedicated
    end-of-turn classifier. Stop strategies that gate the
    user-turn-stop event on an external completeness signal (e.g.
    ``LLMTurnCompletionUserTurnStopStrategy``) consume this frame to
    finalize the turn. Producers should emit this frame only when they
    judge the turn complete; an absence of this frame means the turn is
    not yet considered complete.
    """

    pass


@dataclass
class UserTurnCompletionFrame(SystemFrame):
    """The LLM's judgment of whether the user's turn is complete.

    Pushed upstream by an LLM service that uses turn-completion markers, once
    per inference and as soon as the judgment is known: when the response's
    marker is read, when the response calls a tool before writing a marker
    (``"complete"``), or when the response ends without one (``None``). The
    marker itself reaches the context as an :class:`LLMMarkerFrame`.

    Parameters:
        kind: ``"complete"``, ``"short"`` (the user will continue shortly) or
            ``"long"`` (the user needs more time), or ``None`` when the
            response carried no marker.
        marker: The marker read, or ``None`` for a tool call or no marker.
        context_frame_id: The id of the :class:`LLMContextFrame` that started
            the inference, or ``None`` when it isn't known.
    """

    kind: str | None
    marker: str | None = None
    context_frame_id: int | None = None


@dataclass
class VADUserStartedSpeakingFrame(SystemFrame):
    """Frame emitted when VAD definitively detects user started speaking.

    Parameters:
        start_secs: The VAD start_secs duration that was used to confirm the user
            started speaking. This represents the speech duration that had to
            elapse before the VAD determined speech began.
        timestamp: Wall-clock time when the VAD made its determination.
    """

    start_secs: float = 0.0
    timestamp: float = field(default_factory=time.time)


@dataclass
class VADUserStoppedSpeakingFrame(SystemFrame):
    """Frame emitted when VAD definitively detects user stopped speaking.

    Parameters:
        stop_secs: The VAD stop_secs duration that was used to confirm the user
            stopped speaking. This represents the silence duration that had to
            elapse before the VAD determined speech ended.
        timestamp: Wall-clock time when the VAD made its determination.
    """

    stop_secs: float = 0.0
    timestamp: float = field(default_factory=time.time)


@dataclass
class ProposedUserStartedSpeakingFrame(SystemFrame):
    """Frame proposing that the user turn has started.

    Emitted by a component with its own turn detection — typically an STT or
    realtime LLM service whose provider reports speech boundaries. It is a
    proposal, not a decision: an
    :class:`~pipecat.turns.user_start.ExternalUserTurnStartStrategy` resolves it
    into a :class:`UserStartedSpeakingFrame` and broadcasts the interruption.

    This is a system frame because resolving it broadcasts an interruption,
    which must preempt queued frames rather than wait behind them. Its
    end-of-turn counterpart has the opposite requirement and is a control
    frame; see :class:`ProposedUserStoppedSpeakingFrame`.
    """

    pass


@dataclass
class ProposedUserStoppedSpeakingFrame(ControlFrame):
    """Frame proposing that the user turn has ended.

    The end-of-turn counterpart to :class:`ProposedUserStartedSpeakingFrame`,
    resolved into a :class:`UserStoppedSpeakingFrame` by an
    :class:`~pipecat.turns.user_stop.ExternalUserTurnStopStrategy`.

    This is a control frame so it stays ordered against the final
    :class:`TranscriptionFrame`. A service with its own turn detection pushes
    that transcript and then proposes the stop, and the turn strategy needs
    that text in hand to close the turn on.
    """

    pass


@dataclass
class BotStartedSpeakingFrame(SystemFrame):
    """Frame indicating the bot started speaking.

    Emitted upstream and downstream by the BaseTransportOutput to indicate the
    bot started speaking.
    """

    pass


@dataclass
class BotStoppedSpeakingFrame(SystemFrame):
    """Frame indicating the bot stopped speaking.

    Emitted upstream and downstream by the BaseTransportOutput to indicate the
    bot stopped speaking.
    """

    pass


@dataclass
class BotSpeakingFrame(SystemFrame):
    """Frame indicating the bot is currently speaking.

    Emitted upstream and downstream by the BaseOutputTransport while the bot is
    still speaking. This can be used, for example, to detect when a user is
    idle. That is, while the bot is speaking we don't want to trigger any user
    idle timeout since the user might be listening.
    """

    pass


@dataclass
class MetricsFrame(SystemFrame):
    """Frame containing performance metrics data.

    Emitted by processors that can compute metrics like latencies.

    Parameters:
        data: List of metrics data collected by the processor.
    """

    data: list[MetricsData]


@dataclass
class FunctionCallFromLLM:
    """Represents a function call returned by the LLM.

    Represents a function call returned by the LLM to be registered for execution.

    Parameters:
        function_name: The name of the function to call.
        tool_call_id: A unique identifier for the function call.
        arguments: The arguments to pass to the function.
        context: The LLM context when the function call was made.
    """

    function_name: str
    tool_call_id: str
    arguments: Mapping[str, Any]
    context: Any


@dataclass
class FunctionCallsStartedFrame(SystemFrame):
    """Frame signaling that function call execution is starting.

    A frame signaling that one or more function call execution is going to
    start.

    Parameters:
        function_calls: Sequence of function calls that will be executed.
        group_id: Identifier shared by the calls of one LLM response when
            they run as a group, so the aggregator can tell which calls it
            must wait for before running inference, even before their
            in-progress frames arrive.
    """

    function_calls: Sequence[FunctionCallFromLLM]
    group_id: str | None = None


@dataclass
class ExternalFunctionCall:
    """A function call made outside this pipeline, as announced to it.

    What :class:`ExternalFunctionCallsStartedFrame` carries, one per call.

    Parameters:
        function_name: Name of the function called.
        tool_call_id: Unique identifier of the call.
    """

    function_name: str
    tool_call_id: str


@dataclass
class ExternalFunctionCallsStartedFrame(SystemFrame):
    """Function calls were made outside this pipeline: ``FunctionCallsStartedFrame``'s counterpart.

    Nothing in the pipeline acts on one; observers report it as they report
    the pipeline's own. The calls ran elsewhere, e.g. in a backend worker's
    pipeline on behalf of a tool here, and belong to that pipeline's
    conversation, not this one. Like its counterpart it carries every call
    announced together, which may be one. Each call's later phases come as
    ``ExternalFunctionCallInProgressFrame``, ``ExternalFunctionCallResultFrame``
    and ``ExternalFunctionCallCancelFrame``.

    Parameters:
        function_calls: The calls made.
    """

    function_calls: Sequence[ExternalFunctionCall]


@dataclass
class ExternalFunctionCallInProgressFrame(SystemFrame):
    """An external function call is running: ``FunctionCallInProgressFrame``'s counterpart.

    Nothing in the pipeline acts on one; observers report it as they report
    the pipeline's own. The call ran elsewhere, e.g. in a backend worker's
    pipeline on behalf of a tool here, and belongs to that pipeline's
    conversation, not this one.

    Parameters:
        function_name: Name of the function called.
        tool_call_id: Unique identifier of the call.
        arguments: Arguments passed to the function.
    """

    function_name: str
    tool_call_id: str
    arguments: Any


@dataclass
class ExternalFunctionCallResultFrame(SystemFrame):
    """An external function call produced a result: ``FunctionCallResultFrame``'s counterpart.

    Nothing in the pipeline acts on one; observers report it as they report
    the pipeline's own.

    Parameters:
        function_name: Name of the function called.
        tool_call_id: Unique identifier of the call.
        arguments: Arguments passed to the function.
        result: The result.
        is_final: Whether this result completes the call, or is one of a stream
            of intermediate results before the final one.
    """

    function_name: str
    tool_call_id: str
    arguments: Any
    result: Any
    is_final: bool = True


@dataclass
class ExternalFunctionCallCancelFrame(SystemFrame):
    """An external function call was cancelled: ``FunctionCallCancelFrame``'s counterpart.

    Nothing in the pipeline acts on one; observers report it as they report
    the pipeline's own.

    Parameters:
        function_name: Name of the function called.
        tool_call_id: Unique identifier of the call.
    """

    function_name: str
    tool_call_id: str


@dataclass
class BackgroundWorkStartedFrame(SystemFrame):
    """Background work has started: work the bot runs without blocking the conversation.

    Broadcast by the component that starts the work, e.g. ``LLMService`` for
    an asynchronous function call (``cancel_on_interruption=False``) and
    ``BackendConnector`` for a task delegated to an ``LLMWithBackend``
    backend, with a :class:`BackgroundWorkFinishedFrame` carrying the same
    ``work_id`` once the work is over. Anything else that dispatches such
    work, like a job sent to another worker, should broadcast the same pair.

    Parameters:
        work_id: Identifies the work; the finished frame carries the same one.
    """

    work_id: str


@dataclass
class BackgroundWorkFinishedFrame(SystemFrame):
    """Background work is over, whether by result, error or cancellation.

    Parameters:
        work_id: The work that finished, as its started frame named it.
    """

    work_id: str


@dataclass
class FunctionCallCancelFrame(SystemFrame):
    """Frame signaling that a function call has been cancelled.

    Parameters:
        function_name: Name of the function that was cancelled.
        tool_call_id: Unique identifier for the cancelled function call.
        run_llm: Whether to run the LLM after this cancellation. Only a call
            cancelled by its own timeout sets this: an interruption must not
            trigger inference, and a cancellation the LLM asked for already
            runs inference through the result of the tool that requested it.
    """

    function_name: str
    tool_call_id: str
    run_llm: bool = False


@dataclass
class LLMCancelFunctionCallsFrame(SystemFrame):
    """Asks the LLM service to cancel some of the function calls it is running.

    The service cancels each listed call it is running, whether or not the call
    survives interruptions, the way
    :meth:`~pipecat.services.llm_service.LLMService.cancel_function_call` does:
    the handler is thrown ``asyncio.CancelledError``, a
    :class:`FunctionCallCancelFrame` settles the call, and
    ``on_function_calls_cancelled`` fires. No inference runs for the
    cancellations. Ids of calls the service isn't running are ignored.

    The context aggregators push it when an :class:`LLMMessagesUpdateFrame` or
    :class:`LLMMessagesTransformFrame` removes the tool message of a call still
    in progress.

    Parameters:
        tool_call_ids: The calls to cancel.
        reason: What asked for the cancellation, for the logs.
    """

    tool_call_ids: list[str]
    reason: str = "cancelled"


@dataclass
class ClientFunctionCallResultFrame(SystemFrame):
    """The client's result for a function call it executes.

    Answers a call whose :class:`FunctionCallInProgressFrame` has
    ``client_function`` set. Pushed toward the LLM service by whatever received
    the client's answer. The service settles the call with ``result`` only if
    ``tool_call_id`` is a client function call it is still waiting on; any other
    result is ignored, so a client can't answer a call the server runs.

    Parameters:
        tool_call_id: Identifier of the call this result answers.
        result: The function's result.
    """

    tool_call_id: str
    result: Any


@dataclass
class STTMuteFrame(SystemFrame):
    """Frame to mute/unmute the Speech-to-Text service.

    Parameters:
        mute: Whether to mute (True) or unmute (False) the STT service.
    """

    mute: bool


@dataclass
class InputTransportMessageFrame(SystemFrame, InputFrame):
    """Frame for transport messages received from external sources.

    Parameters:
        message: The urgent transport message payload.
    """

    message: Any

    def __str__(self):
        return f"{self.name}(message: {self.message})"


@dataclass
class OutputTransportMessageUrgentFrame(SystemFrame, OutputFrame):
    """Frame for urgent transport messages that need to be sent immediately.

    Parameters:
        message: The urgent transport message payload.
    """

    message: Any

    def __str__(self):
        return f"{self.name}(message: {self.message})"


@dataclass
class UserImageRequestFrame(SystemFrame):
    """Frame requesting an image from a specific user.

    A frame to request an image from the given user. The request might come with
    a text that can be later used to describe the requested image.

    Parameters:
        user_id: Identifier of the user to request image from.
        text: An optional text associated to the image request.
        append_to_context: Whether the requested image should be appended to the LLM context.
        video_source: Specific video source to capture from.
        function_name: Name of function that generated this request (if any).
        tool_call_id: Tool call ID if generated by function call (if any).
        result_callback: Optional callback to invoke when the image is retrieved.
    """

    user_id: str
    text: str | None = None
    append_to_context: bool | None = None
    video_source: str | None = None
    function_name: str | None = None
    tool_call_id: str | None = None
    result_callback: Any | None = None

    def __str__(self):
        return f"{self.name}(user: {self.user_id}, text: {self.text}, append_to_context: {self.append_to_context}, {self.video_source})"


@dataclass
class InputAudioRawFrame(SystemFrame, AudioRawFrame, InputFrame):
    """Raw audio input frame from transport.

    A chunk of audio usually coming from an input transport. If the transport
    supports multiple audio sources (e.g. multiple audio tracks) the source name
    will be specified in transport_source.
    """

    def __post_init__(self):
        super().__post_init__()
        self.num_frames = int(len(self.audio) / (self.num_channels * 2))

    def __str__(self):
        pts = format_pts(self.pts)
        return f"{self.name}(pts: {pts}, source: {self.transport_source}, size: {len(self.audio)}, frames: {self.num_frames}, sample_rate: {self.sample_rate}, channels: {self.num_channels})"


@dataclass
class InputImageRawFrame(SystemFrame, ImageRawFrame, InputFrame):
    """Raw image input frame from transport.

    An image usually coming from an input transport. If the transport
    supports multiple video sources (e.g. multiple video tracks) the source name
    will be specified in transport_source.
    """

    def __str__(self):
        pts = format_pts(self.pts)
        return f"{self.name}(pts: {pts}, source: {self.transport_source}, size: {self.size}, format: {self.format})"


@dataclass
class InputFileRawFrame(SystemFrame, FileRawFrame, InputFrame):
    """Raw file input frame.

    A file usually coming from RTVI.
    """

    def __str__(self):
        pts = format_pts(self.pts)
        return f"{self.name}(pts: {pts}, type: {self.type})"


@dataclass
class InputTextRawFrame(SystemFrame, TextFrame, InputFrame):
    """Raw text input frame from transport.

    Text input usually coming from user typing or programmatic text injection
    that should be sent to LLM services as input, similar to how InputAudioRawFrame
    and InputImageRawFrame represent user audio and video input.
    """

    def __str__(self):
        pts = format_pts(self.pts)
        return f"{self.name}(pts: {pts}, source: {self.transport_source}, text: [{self.text}])"


@dataclass
class STTAudioGatingFrame(SystemFrame):
    """Says which input audio an ``STTAudioGate`` gates, from here on.

    Applies to the audio frames that follow it, until the next one. The STT
    service skips gated audio its ``audio_gating`` allows it to skip, and still
    passes every audio frame on. It keeps the last ``preroll_secs`` of the
    silence it skips, which may hold the start of speech, and transcribes it
    when silence is no longer gated.

    Parameters:
        gated: What the following audio is: ``STTAudioGating.FULL`` for
            silence, ``STTAudioGating.MUTE`` for audio while the user is muted,
            or None for audio to transcribe.
        preroll_secs: How much of the latest skipped silence to keep.
    """

    gated: STTAudioGating | None = None
    preroll_secs: float = 0.0


@dataclass
class UserAudioRawFrame(InputAudioRawFrame):
    """Raw audio input frame associated with a specific user.

    A chunk of audio, usually coming from an input transport, associated to a user.

    Parameters:
        user_id: Identifier of the user who provided this audio.
    """

    user_id: str = ""

    def __str__(self):
        pts = format_pts(self.pts)
        return f"{self.name}(pts: {pts}, user: {self.user_id}, source: {self.transport_source}, size: {len(self.audio)}, frames: {self.num_frames}, sample_rate: {self.sample_rate}, channels: {self.num_channels})"


@dataclass
class UserImageRawFrame(InputImageRawFrame):
    """Raw image input frame associated with a specific user.

    An image associated to a user, potentially in response to an image request.

    Parameters:
        user_id: Identifier of the user who provided this image.
        text: An optional text associated to this image.
        append_to_context: Whether the requested image should be appended to the LLM context.
        request: The original image request frame if this is a response.
        run_llm: Whether appending this image should trigger an LLM completion.
            None (the default) preserves the old unconditional-trigger behavior;
            only an explicit False suppresses it.
    """

    user_id: str = ""
    text: str | None = None
    append_to_context: bool | None = None
    request: UserImageRequestFrame | None = None
    run_llm: bool | None = None

    def __str__(self):
        pts = format_pts(self.pts)
        return f"{self.name}(pts: {pts}, user: {self.user_id}, source: {self.transport_source}, size: {self.size}, format: {self.format}, text: {self.text}, append_to_context: {self.append_to_context})"


@dataclass
class UserFileRawFrame(InputFileRawFrame):
    """Raw file input frame associated with a specific user.

    A file associated to a user.

    Parameters:
        user_id: Identifier of the user who provided this file.
        text: Text associated to this file.
        append_to_context: Whether the requested file should be appended to the LLM context.
        custom_options: Dictionary of custom llm-specific options to be used when processing
            this file, like 'detail' in openAI or 'citations' in Bedrock.
        run_llm: Whether appending this file should trigger an LLM completion.
            None (the default) preserves the old unconditional-trigger behavior;
            only an explicit False suppresses it.
    """

    user_id: str = ""
    text: str = ""
    append_to_context: bool | None = None
    custom_options: dict | None = None
    run_llm: bool | None = None

    def __str__(self):
        pts = format_pts(self.pts)
        return f"{self.name}(pts: {pts}, user: {self.user_id}, format: {self.format}, type: {self.type}, text: {self.text}, append_to_context: {self.append_to_context})"


@dataclass
class AssistantImageRawFrame(OutputImageRawFrame):
    """Frame containing an image generated by the assistant.

    Contains both the raw frame for display (superclass functionality) as well
    as the original image, which can get used directly in LLM contexts.

    Parameters:
        original_data: The original image data, which can get used directly in
            an LLM context message without further encoding.
        original_mime_type: The MIME type of the original image data.
    """

    original_data: bytes | None = None
    original_mime_type: str | None = None


@dataclass
class InputDTMFFrame(DTMFFrame, SystemFrame, InputFrame):
    """DTMF keypress input frame from transport.

    Parameters:
        button: The DTMF keypad entry that was pressed.
    """

    button: KeypadEntry

    def __str__(self):
        return f"{self.name}(tone: {self.button.value})"


@dataclass
class OutputDTMFUrgentFrame(DTMFFrame, SystemFrame, OutputFrame):
    """DTMF keypress output frame for immediate sending.

    Parameters:
        button: Convenience shortcut for sending a single DTMF keypad
            entry. Equivalent to ``buttons=[button]``. If both ``buttons``
            and ``button`` are provided, ``buttons`` takes precedence.
        buttons: Sequence of one or more DTMF keypad buttons to send. Use
            :meth:`from_string` to build this from a string like ``"123#"``.
    """

    button: KeypadEntry | None = None
    buttons: list[KeypadEntry] | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.buttons is None and self.button is not None:
            self.buttons = [self.button]
        if not self.buttons:
            raise ValueError(f"{self.__class__.__name__} requires `buttons` or `button` to be set")

    def __str__(self):
        return f"{self.name}(buttons: {self.to_string()})"

    @classmethod
    def from_string(cls, buttons: str, **kwargs) -> OutputDTMFUrgentFrame:
        """Build an ``OutputDTMFUrgentFrame`` from a string of DTMF characters.

        Args:
            buttons: A string like ``"123#"``. Each character must be a
                valid :class:`~pipecat.audio.dtmf.types.KeypadEntry` value.
            **kwargs: Additional keyword arguments forwarded to the frame
                constructor.

        Returns:
            A frame of type ``cls`` with ``buttons`` populated as a list of
            :class:`~pipecat.audio.dtmf.types.KeypadEntry`.
        """
        return cls(buttons=[KeypadEntry(c) for c in buttons], **kwargs)

    def to_string(self) -> str:
        """Return the frame's ``buttons`` as a dial string.

        Returns:
            A string such as ``"123#"`` formed by concatenating the values
            of each :class:`~pipecat.audio.dtmf.types.KeypadEntry` in
            ``buttons``, or an empty string if ``buttons`` is not set.
        """
        return "".join(b.value for b in self.buttons) if self.buttons else ""


@dataclass
class SpeechControlParamsFrame(SystemFrame):
    """Frame for notifying processors of speech control parameter changes.

    This includes parameters for both VAD (Voice Activity Detection) and
    turn-taking analysis. It allows downstream processors to adjust their
    behavior based on updated interaction control settings.

    Parameters:
        vad_params: Current VAD parameters.
        turn_params: Current turn-taking analysis parameters.
        vad_active: Whether the VAD is analyzing audio, when the sender says
            so: False once it stops, True once it starts again. None leaves it
            unstated, which a frame with ``vad_params`` means as running.
    """

    vad_params: VADParams | None = None
    turn_params: BaseTurnParams | None = None
    vad_active: bool | None = None


@dataclass
class ServiceMetadataFrame(SystemFrame):
    """Base metadata frame for services.

    Broadcast by services at pipeline start to share service-specific
    configuration and performance characteristics with downstream processors.

    Parameters:
        service_name: The name of the service broadcasting this metadata.
        user_turn_strategies: User turn strategies the service recommends, e.g.
            ``ExternalUserTurnStrategies`` for a service that does its own
            server-side end-of-turn detection. The user aggregator applies them
            unless the user passed their own ``user_turn_strategies``, which always
            wins. ``None`` leaves the defaults in place.
    """

    service_name: str
    user_turn_strategies: UserTurnStrategies | None = field(default=None, kw_only=True)


class STTAudioGating(StrEnum):
    """How far an ``STTAudioGate`` may withhold audio from an STT service.

    Parameters:
        NONE: The service needs every audio frame, e.g. to keep its connection
            or its clock alive. The gate passes all audio.
        MUTE: The service tolerates long stretches without audio, but decides
            turn boundaries from the audio itself. The gate withholds audio
            only while the user is muted.
        FULL: The service tolerates long stretches without audio and lets local
            VAD decide speech boundaries. The gate also withholds silence.
    """

    NONE = "none"
    MUTE = "mute"
    FULL = "full"

    def allows(self, gating: STTAudioGating) -> bool:
        """Whether a service with this gating may skip audio that requires ``gating``.

        Args:
            gating: The gating an audio frame requires, from its mark.

        Returns:
            True if this gating is at least ``gating``.
        """
        order = (STTAudioGating.NONE, STTAudioGating.MUTE, STTAudioGating.FULL)
        return order.index(self) >= order.index(gating)


@dataclass
class STTMetadataFrame(ServiceMetadataFrame):
    """Metadata from STT service.

    Broadcast by STT services to inform downstream processors (like turn
    strategies) about STT latency characteristics.

    Parameters:
        ttfs_p99_latency: Time to final segment P99 latency in seconds.
            This is the expected time from when speech ends to when the
            final transcript is received, at the 99th percentile.
        audio_gating: How far an upstream ``STTAudioGate`` may withhold audio
            from this service without breaking it.
    """

    ttfs_p99_latency: float
    audio_gating: STTAudioGating = STTAudioGating.NONE


class LLMServiceKind(Enum):
    """The kind of an LLM service, which says how it takes part in a conversation.

    The properties say what a kind implies, and code acts on those.

    ``CASCADE`` is a text LLM. It answers when the user aggregator pushes the
    ``LLMContext`` at the end of the user's turn, and reads the whole
    conversation from it. (Example: ``OpenAILLMService``)

    ``AUDIO_INPUT`` hears the user's audio itself, in place of an STT service,
    and is otherwise a cascade LLM. Each time it runs, it reads the
    conversation so far from the ``LLMContext`` and adds the user's current
    turn as audio it buffered. It transcribes that turn in the same request
    that answers it, so the transcript reaches the ``LLMContext`` after the
    turn has ended. The ``LLMContext`` then holds every turn but the one being
    answered, which the service holds itself. It answers in text. (Example:
    ``NvidiaOmniLLMService`` in audio input mode)

    ``REALTIME`` is a speech-to-speech service. Its provider hears the user's
    audio, answers in audio, and keeps its own copy of the conversation, which
    starts from the ``LLMContext``. (Example: ``OpenAIRealtimeLLMService``)
    """

    CASCADE = "cascade"
    AUDIO_INPUT = "audio_input"
    REALTIME = "realtime"

    @property
    def answers_user_turns_on_its_own(self) -> bool:
        """Whether a service of this kind answers the user's spoken turns on its own.

        Such a service hears the user's audio itself and starts its answer
        from it. Other services answer a turn when the user aggregator pushes
        the ``LLMContext`` at the turn's end.
        """
        return self in (LLMServiceKind.AUDIO_INPUT, LLMServiceKind.REALTIME)

    @property
    def user_transcript_can_arrive_after_turn_end(self) -> bool:
        """Whether the user's transcript can arrive after the user's turn has ended.

        The transcript then comes from the LLM service. This is a fact of its
        own, apart from :attr:`answers_user_turns_on_its_own`: a service can
        answer from the audio and have the transcript complete when the turn
        ends.
        """
        return self in (LLMServiceKind.AUDIO_INPUT, LLMServiceKind.REALTIME)

    @property
    def keeps_own_conversation_history(self) -> bool:
        """Whether the provider of a service of this kind keeps its own copy of the conversation.

        Such a service starts its session from the ``LLMContext`` and the
        provider keeps the conversation from there. Other services read the
        ``LLMContext`` each time they run.
        """
        return self is LLMServiceKind.REALTIME

    @property
    def answers_in_audio(self) -> bool:
        """Whether a service of this kind answers in audio, where other services answer in text."""
        return self is LLMServiceKind.REALTIME


@dataclass
class LLMServiceMetadataFrame(ServiceMetadataFrame):
    """Metadata broadcast by an LLM service at pipeline start.

    An LLM service says which kind it is with ``kind``. What a kind implies
    is in :class:`LLMServiceKind`'s properties.

    Parameters:
        is_realtime_service: Whether the broadcasting service is a realtime
            (speech-to-speech) LLM service.

            .. deprecated:: 1.20.0
                Use ``kind`` instead: a realtime service has
                ``LLMServiceKind.REALTIME``. To act on one thing a kind
                implies, read the kind's property for it, such as
                :attr:`LLMServiceKind.keeps_own_conversation_history`. Will be
                removed in 2.0.0.

        kind: The kind of the broadcasting service.
    """

    # An init-only argument, so that code that copies a frame field by field,
    # as FrameProcessor.broadcast_frame_instance() does, neither reads it nor
    # passes it on. __getattribute__ answers a read of it from ``kind``.
    is_realtime_service: InitVar[bool] = False
    kind: LLMServiceKind = field(default=LLMServiceKind.CASCADE, kw_only=True)

    def __post_init__(self, is_realtime_service: bool):
        super().__post_init__()
        if not is_realtime_service:
            return
        if self.kind is LLMServiceKind.AUDIO_INPUT:
            raise ValueError(
                "is_realtime_service=True contradicts kind=LLMServiceKind.AUDIO_INPUT: "
                "an LLM service has one kind"
            )
        warn_deprecated(
            "`LLMServiceMetadataFrame(is_realtime_service=True)` is deprecated since 1.20.0 "
            "and will be removed in 2.0.0. Use `kind=LLMServiceKind.REALTIME` instead.",
            # The caller of the generated __init__ that calls __post_init__.
            stacklevel=3,
        )
        self.kind = LLMServiceKind.REALTIME

    def __getattribute__(self, name: str) -> Any:
        if name == "is_realtime_service":
            warn_deprecated(
                "`LLMServiceMetadataFrame.is_realtime_service` is deprecated since 1.20.0 "
                "and will be removed in 2.0.0. Use `LLMServiceMetadataFrame.kind` instead. "
                "To act on one thing a kind implies, read the kind's property for it, such "
                "as `kind.keeps_own_conversation_history`.",
                stacklevel=2,
            )
            return object.__getattribute__(self, "kind") is LLMServiceKind.REALTIME
        return object.__getattribute__(self, name)


@dataclass
class TTSMetadataFrame(ServiceMetadataFrame):
    """Metadata broadcast by a TTS service at pipeline start.

    Parameters:
        expression: The expression tags the service can perform, or None when
            it performs none. Part of expressive conversation (alpha).
        speakers: The names of the speakers the service voices, for a service
            that voices several, or None for a single voice.
    """

    expression: ExpressionCapabilities | None = None
    speakers: list[str] | None = None


@dataclass
class PerceptionMetadataFrame(ServiceMetadataFrame):
    """Metadata broadcast at start by a processor that perceives how the user spoke.

    The processor may be an STT service or a processor of its own, so the
    signals it reports have a frame of their own. Part of expressive
    conversation (alpha).

    Parameters:
        perception: The signals the processor reports.
    """

    perception: PerceptionCapabilities


@dataclass
class ExpressionMetadataFrame(ServiceMetadataFrame):
    """Metadata broadcast by a processor that tags the LLM's replies, once it can.

    A tagger sits between the LLM and the TTS service and writes the
    expression tags itself. Upstream, the LLM is then taught no tags, so it
    writes plain words; downstream, the assistant aggregator writes each reply
    to the context as its words alone, keeping the tags out of what the LLM
    reads. Part of expressive conversation (alpha).
    """


@dataclass
class ServiceSwitcherRequestMetadataFrame(ControlFrame):
    """Request a service to re-emit its metadata frames.

    Used by ServiceSwitcher when switching active services to ensure
    downstream processors receive updated metadata from the newly active service.
    Services that receive this frame should re-push their metadata frame
    (e.g., STTMetadataFrame for STT services).

    Parameters:
        service: The target service that should re-emit its metadata.
    """

    service: FrameProcessor


#
# Worker frames
#


@dataclass
class WorkerFrame(ControlFrame):
    """Base frame for worker frames.

    This is a base class for frames that are handled by the pipeline worker.
    This might result in a corresponding frame sent downstream (e.g.
    `InterruptionWorkerFrame` / `InterruptionFrame` or `EndWorkerFrame` /
    `EndFrame`). Push these frames downstream (the default direction) so frames
    queued ahead of them are processed first; pushing them upstream is also
    supported.

    """

    pass


@dataclass
class WorkerSystemFrame(SystemFrame):
    """Base frame for worker system frames.

    This is a base class for system frames that are handled by the pipeline
    worker. This might result in a corresponding frame sent downstream (e.g.
    `InterruptionWorkerFrame` / `InterruptionFrame` or `CancelWorkerFrame` /
    `CancelFrame`). They can be pushed in either direction (downstream is the
    default); being system frames, they are processed immediately either way.

    """

    pass


@dataclass
class EndWorkerFrame(WorkerFrame):
    """Frame to request graceful pipeline worker closure.

    This is used to notify the pipeline worker that the pipeline should be
    closed nicely (flushing all the queued frames) by pushing an EndFrame
    downstream. Push this frame downstream (the default direction) so frames
    queued ahead of it are flushed before the pipeline ends.

    Parameters:
        reason: Optional reason for pushing an end frame.
    """

    interruptible: bool = field(default=False, init=False)

    reason: Any | None = None

    def __str__(self):
        return f"{self.name}(reason: {self.reason})"


@dataclass
class StopWorkerFrame(WorkerFrame):
    """Frame to request pipeline worker stop while keeping processors running.

    This is used to notify the pipeline worker that it should be stopped as
    soon as possible (flushing all the queued frames) but that the pipeline
    processors should be kept in a running state. Push this frame downstream
    (the default direction) so frames queued ahead of it are flushed first.
    """

    interruptible: bool = field(default=False, init=False)


@dataclass
class CancelWorkerFrame(WorkerSystemFrame):
    """Frame to request immediate pipeline worker cancellation.

    This is used to notify the pipeline worker that the pipeline should be
    stopped immediately by pushing a CancelFrame downstream. It can be pushed
    in either direction; being a system frame, it is processed immediately.

    Parameters:
        reason: Optional reason for pushing a cancel frame.
    """

    reason: Any | None = None

    def __str__(self):
        return f"{self.name}(reason: {self.reason})"


@dataclass
class InterruptionWorkerFrame(WorkerSystemFrame):
    """Frame indicating the pipeline should be interrupted.

    The pipeline worker converts this into an `InterruptionFrame` and sends it
    downstream. It can be pushed in either direction; being a system frame, it
    is processed immediately.
    """

    pass


#
# Deprecated task frame aliases (the pipeline "task" was renamed to "worker").
#


@deprecated(
    "`TaskFrame` is deprecated since 1.4.0 and will be removed in 2.0.0. Use `WorkerFrame` instead."
)
@dataclass
class TaskFrame(WorkerFrame):
    """Deprecated alias for :class:`WorkerFrame`.

    .. deprecated:: 1.4.0
        Use :class:`WorkerFrame` instead. Will be removed in 2.0.0.
    """

    pass


@deprecated(
    "`TaskSystemFrame` is deprecated since 1.4.0 and will be removed in 2.0.0. "
    "Use `WorkerSystemFrame` instead."
)
@dataclass
class TaskSystemFrame(WorkerSystemFrame):
    """Deprecated alias for :class:`WorkerSystemFrame`.

    .. deprecated:: 1.4.0
        Use :class:`WorkerSystemFrame` instead. Will be removed in 2.0.0.
    """

    pass


# The leaf aliases below intentionally subclass the deprecated TaskFrame /
# TaskSystemFrame bases; silence the subclassing DeprecationWarning that
# @deprecated would otherwise emit while this module is imported.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)

    @deprecated(
        "`EndTaskFrame` is deprecated since 1.4.0 and will be removed in 2.0.0. "
        "Use `EndWorkerFrame` instead."
    )
    @dataclass
    class EndTaskFrame(EndWorkerFrame, TaskFrame):
        """Deprecated alias for :class:`EndWorkerFrame`.

        .. deprecated:: 1.4.0
            Use :class:`EndWorkerFrame` instead. Will be removed in 2.0.0.
        """

        pass

    @deprecated(
        "`StopTaskFrame` is deprecated since 1.4.0 and will be removed in 2.0.0. "
        "Use `StopWorkerFrame` instead."
    )
    @dataclass
    class StopTaskFrame(StopWorkerFrame, TaskFrame):
        """Deprecated alias for :class:`StopWorkerFrame`.

        .. deprecated:: 1.4.0
            Use :class:`StopWorkerFrame` instead. Will be removed in 2.0.0.
        """

        pass

    @deprecated(
        "`CancelTaskFrame` is deprecated since 1.4.0 and will be removed in 2.0.0. "
        "Use `CancelWorkerFrame` instead."
    )
    @dataclass
    class CancelTaskFrame(CancelWorkerFrame, TaskSystemFrame):
        """Deprecated alias for :class:`CancelWorkerFrame`.

        .. deprecated:: 1.4.0
            Use :class:`CancelWorkerFrame` instead. Will be removed in 2.0.0.
        """

        pass

    @deprecated(
        "`InterruptionTaskFrame` is deprecated since 1.4.0 and will be removed in 2.0.0. "
        "Use `InterruptionWorkerFrame` instead."
    )
    @dataclass
    class InterruptionTaskFrame(InterruptionWorkerFrame, TaskSystemFrame):
        """Deprecated alias for :class:`InterruptionWorkerFrame`.

        .. deprecated:: 1.4.0
            Use :class:`InterruptionWorkerFrame` instead. Will be removed in 2.0.0.
        """

        pass


#
# Control frames
#


@dataclass
class EndFrame(ControlFrame):
    """Frame indicating pipeline has ended and should shut down.

    Indicates that a pipeline has ended and frame processors and pipelines
    should be shut down. If the transport receives this frame, it will stop
    sending frames to its output channel(s) and close all its threads. Note,
    that this is a control frame, which means it will be received in the order it
    was sent.

    This frame is uninterruptible so it is not lost when an InterruptionFrame
    is processed. Terminal frames must survive interruption to guarantee proper
    pipeline shutdown.

    Parameters:
        reason: Optional reason for pushing an end frame.
    """

    interruptible: bool = field(default=False, init=False)

    reason: Any | None = None

    def __str__(self):
        return f"{self.name}(reason: {self.reason})"


@dataclass
class StopFrame(ControlFrame):
    """Frame indicating pipeline should stop but keep processors running.

    Indicates that a pipeline should be stopped but that the pipeline
    processors should be kept in a running state. This is normally queued from
    the pipeline task.

    This frame is uninterruptible so it is not lost when an InterruptionFrame
    is processed. Terminal frames must survive interruption to guarantee proper
    pipeline control.
    """

    interruptible: bool = field(default=False, init=False)


@dataclass
class PipelineFlushFrame(ControlFrame):
    """Probe frame used to flush all in-flight frames from the pipeline.

    A flush makes three legs, each pushed as a new probe: down to the pipeline
    worker's sink, back up to the source, and down to the sink again, where the
    worker sets ``event``. All three probes carry the same ``flush_id``. Once
    ``event`` fires, every frame queued ahead of the flush has been processed,
    along with anything a processor started by pushing upstream. Useful to wait
    for the pipeline to drain (e.g. after an interruption) before injecting a
    new frame.

    This frame is uninterruptible so the probe survives an InterruptionFrame
    and the flush still completes its trip.

    Parameters:
        event: Set by the worker when the last probe reaches the sink. The
            initiator awaits it to know the pipeline has drained. Carried on the
            frame so concurrent flushes stay isolated (each awaits its own).
        returning: Whether the probe is on the last leg, back downstream after
            the flush has been up to the source. Work a processor starts by
            pushing upstream — an LLM run triggered by a function call result,
            say — only reaches the sink after that turnaround, so the flush
            makes the trip twice and settles when the returning probe arrives.
        origin: Name of the worker that started the flush. A probe that crosses
            into another pipeline is answered there, out of sight of whoever is
            waiting, so the answering worker reports progress back to this name.
        flush_id: Identifies the flush, shared by the probes of all its legs.
    """

    interruptible: bool = field(default=False, init=False)

    event: asyncio.Event | None = field(default=None, compare=False)
    returning: bool = field(default=False, compare=False)
    origin: str | None = field(default=None, compare=False)
    flush_id: int = field(default_factory=obj_id, compare=False)

    def __str__(self):
        return (
            f"{self.name}(flush_id: {self.flush_id}, origin: {self.origin}, "
            f"returning: {self.returning})"
        )


@dataclass
class BotConnectedFrame(SystemFrame):
    """Frame indicating the bot has connected to the transport service.

    Pushed downstream by SFU transports (Daily, LiveKit, HeyGen, Tavus)
    when the bot successfully joins the room. Non-SFU transports do not
    emit this frame.
    """

    pass


@dataclass
class ClientConnectedFrame(SystemFrame):
    """Frame indicating that a client has connected to the transport.

    Every transport with a remote or local user pushes it downstream from
    its input when that user connects, alongside the transport's
    ``on_client_connected`` event. A transport with several participants
    pushes it for each one. Local transports push it when their input
    starts, since the user is present from the beginning.
    """

    pass


@dataclass
class ClientDisconnectedFrame(SystemFrame):
    """Frame indicating that a client has disconnected from the transport.

    Transports that carry RTVI messages broadcast it from their input when a
    client leaves, alongside the transport's ``on_client_disconnected``
    event, so it reaches ``RTVIProcessor`` wherever it sits in the pipeline.
    ``RTVIProcessor`` clears the client's negotiated protocol version on it,
    so the next client starts from its own ``client-ready``.

    Parameters:
        client_id: The participant that left, on transports with several
            participants. None when the transport has a single client.
    """

    client_id: str | None = None


@dataclass
class OutputTransportReadyFrame(ControlFrame):
    """Frame indicating that the output transport is ready.

    Indicates that the output transport is ready and able to receive frames.
    """

    pass


@dataclass
class InputTransportStartAudioStreamingFrame(ControlFrame):
    """Frame asking the input transport to start audio input streaming.

    Pushed downstream (e.g. by ``RTVIProcessor`` once the client is ready) so a
    ``BaseInputTransport`` begins streaming audio from its source. Replaces
    calling ``BaseInputTransport.start_audio_in_streaming()`` directly, keeping
    cross-processor communication frame-based.
    """

    pass


@dataclass
class HeartbeatFrame(ControlFrame):
    """Frame used by pipeline task to monitor pipeline health.

    This frame is used by the pipeline task as a mechanism to know if the
    pipeline is running properly.

    Parameters:
        timestamp: Timestamp when the heartbeat was generated.
    """

    timestamp: int


@dataclass
class FrameProcessorPauseFrame(ControlFrame):
    """Frame to pause frame processing for a specific processor.

    This frame is used to pause frame processing for the given
    processor. Pausing frame processing will keep frames in the internal queue
    which will then be processed when frame processing is resumed with
    `FrameProcessorResumeFrame`.

    Parameters:
        processor: The frame processor to pause.
    """

    processor: FrameProcessor


@dataclass
class FrameProcessorResumeFrame(SystemFrame):
    """Frame to resume frame processing for a specific processor.

    This frame is used to resume frame processing for the given processor if
    it was previously paused. After resuming frame processing all queued frames
    will be processed in the order received.

    This is a SystemFrame to ensure it bypasses the blocked processing queue
    when the processor is paused. Otherwise, the resume frame would get queued
    and never processed.

    Note:
        This frame is now equivalent to FrameProcessorResumeUrgentFrame.

    Parameters:
        processor: The frame processor to resume.
    """

    processor: FrameProcessor


@dataclass
class LLMFullResponseStartFrame(ControlFrame):
    """Frame indicating the beginning of an LLM response.

    Used to indicate the beginning of an LLM response. Followed by one or
    more TextFrames and a final LLMFullResponseEndFrame.

    Parameters:
        skip_tts: Whether the response should be skipped by the TTS service.
    """

    skip_tts: bool | None = field(init=False)

    def __post_init__(self):
        super().__post_init__()
        self.skip_tts = None


@dataclass
class LLMFullResponseEndFrame(ControlFrame):
    """Frame indicating the end of an LLM response.

    Parameters:
        skip_tts: Whether the response should be skipped by the TTS service.
    """

    skip_tts: bool | None = field(init=False)

    def __post_init__(self):
        super().__post_init__()
        self.skip_tts = None


@dataclass
class LLMAssistantPushAggregationFrame(ControlFrame):
    """Frame that forces the LLM assistant aggregator to push its current aggregation to context.

    When received by ``LLMAssistantAggregator``, any text that has been accumulated
    in the aggregation buffer is immediately committed to the conversation context as
    an assistant message, without waiting for an ``LLMFullResponseEndFrame``.
    """


@dataclass
class LLMSummarizeContextFrame(ControlFrame):
    """Frame requesting on-demand context summarization.

    Push this frame into the pipeline to trigger a manual context summarization.

    Parameters:
        config: Optional per-request override for summary generation settings
            (prompt, token budget, messages to keep). If ``None``, the
            summarizer's default :class:`~pipecat.utils.context.llm_context_summarization.LLMContextSummaryConfig`
            is used.
    """

    config: LLMContextSummaryConfig | None = None


@dataclass
class LLMContextSummaryRequestFrame(ControlFrame):
    """Frame requesting context summarization from an LLM service.

    Sent by aggregators to LLM services when conversation context needs to be
    compressed. The LLM service generates a summary of older messages while
    preserving recent conversation history.

    Parameters:
        request_id: Unique identifier to match this request with its response.
            Used to handle async responses and avoid race conditions.
        context: The full LLM context containing all messages to analyze and summarize.
        min_messages_to_keep: Number of recent messages to preserve uncompressed.
            These messages will not be included in the summary.
        target_context_tokens: Maximum token size for the generated summary. This value
            is passed directly to the LLM as the max_tokens parameter when generating
            the summary text.
        summarization_prompt: System prompt instructing the LLM how to generate
            the summary.
        summarization_timeout: Maximum time in seconds for the LLM to generate a
            summary. When None, a default timeout of 120s is applied.
    """

    request_id: str
    context: LLMContext
    min_messages_to_keep: int
    target_context_tokens: int
    summarization_prompt: str
    summarization_timeout: float | None = None


@dataclass
class LLMContextSummaryResultFrame(ControlFrame):
    """Frame containing the result of context summarization.

    Sent by LLM services back to aggregators after generating a summary.
    Contains the formatted summary message and metadata about what was summarized.

    Parameters:
        request_id: Identifier matching the original request. Used to correlate
            async responses.
        summary: The formatted summary message ready to be inserted into context.
        last_summarized_index: Index (0-based) of the last message that was
            included in the summary. Messages after this index are preserved.
        error: Error message if summarization failed, None on success.
    """

    interruptible: bool = field(default=False, init=False)

    request_id: str
    summary: str
    last_summarized_index: int
    error: str | None = None


@dataclass
class FunctionCallInProgressFrame(ControlFrame):
    """Frame signaling that a function call is currently executing.

    This is an uninterruptible frame because we always want to update the
    context.

    Parameters:
        function_name: Name of the function being executed.
        tool_call_id: Unique identifier for this function call.
        arguments: Arguments passed to the function.
        cancel_on_interruption: Whether to cancel this call if interrupted.
            When ``False`` the call is treated as asynchronous: the
            conversation is not held while it runs, and a result that arrives
            after the conversation has moved on is injected via a developer
            message. A result that arrives before then settles in place like
            a synchronous call's.
        group_id: Identifier shared by all function calls originating from the
            same LLM response batch. Used to determine when the last call in a
            group completes so the LLM can be triggered exactly once.
        client_function: Whether the client executes the call: the function
            was registered with
            :meth:`~pipecat.services.llm_service.LLMService.register_client_function`.
            Whatever speaks the client's protocol sends the client the call's
            name, id and arguments, and returns its answer as a
            :class:`ClientFunctionCallResultFrame`.
    """

    interruptible: bool = field(default=False, init=False)

    function_name: str
    tool_call_id: str
    arguments: Any
    cancel_on_interruption: bool = False
    group_id: str | None = None
    client_function: bool = False


@dataclass
class VisionFullResponseStartFrame(LLMFullResponseStartFrame):
    """Frame indicating the beginning of a vision model response.

    Used to indicate the beginning of a vision model response. Followed by one
    or more VisionTextFrames and a final VisionFullResponseEndFrame.

    """

    pass


@dataclass
class VisionFullResponseEndFrame(LLMFullResponseEndFrame):
    """Frame indicating the end of a Vision model response."""

    pass


@dataclass
class TTSStartedFrame(ControlFrame):
    """Frame indicating the beginning of a TTS response.

    Used to indicate the beginning of a TTS response. Following
    TTSAudioRawFrames are part of the TTS response until a
    TTSStoppedFrame. These frames can be used for aggregating audio frames in a
    transport to optimize the size of frames sent to the session, without
    needing to control this in the TTS service.

    Parameters:
        context_id: Unique identifier for this TTS context.
        append_to_context: Whether the spoken text for this response will be
            appended to the LLM context. Mirrors the value carried by the
            response's TTSTextFrames.
    """

    context_id: str | None = None
    append_to_context: bool = True


@dataclass
class TTSStoppedFrame(ControlFrame):
    """Frame indicating the end of a TTS response.

    Parameters:
        context_id: Unique identifier for this TTS context.
    """

    context_id: str | None = None


# Covariant so a bare ``ServiceUpdateSettingsFrame`` annotation still accepts the
# subclasses. Gotcha: ``delta`` is mutable, so writing through the base type is
# unsound and goes unreported — treat a base-typed frame as read-only::
#
#     def audit(frame: ServiceUpdateSettingsFrame) -> None:
#         frame.delta = TTSSettings(voice="x")  # accepted, even for an LLM frame
TSettings = TypeVar("TSettings", bound=ServiceSettings, default=ServiceSettings, covariant=True)


@dataclass
class ServiceUpdateSettingsFrame(ControlFrame, Generic[TSettings]):
    """Base frame for updating service settings.

    Supports both a ``settings`` dict (for backward compatibility) and a
    ``delta`` object.  When both are provided, ``delta`` takes precedence.

    Parameters:
        settings: Dictionary of setting name to value mappings.

            .. deprecated:: 0.0.104
                Use ``delta`` with a typed settings object instead.
                Will be removed in 2.0.0.

        delta: :class:`~pipecat.services.settings.ServiceSettings` delta-mode
            object describing the fields to change.
        service: Optional target service instance. When provided, only that
            service will apply the settings; other services will forward the
            frame unchanged.
        reach_inactive_services: Whether these settings should reach every
            service a
            :class:`~pipecat.pipeline.service_switcher.ServiceSwitcher` manages,
            rather than only the active one. Set this for provider-neutral
            settings that must survive a service switch.
    """

    interruptible: bool = field(default=False, init=False)

    settings: Mapping[str, Any] = field(default_factory=dict)
    delta: TSettings | None = None
    service: FrameProcessor | None = None
    reach_inactive_services: bool = False


@dataclass
class LLMUpdateSettingsFrame(ServiceUpdateSettingsFrame[LLMSettings]):
    """Frame for updating LLM service settings."""

    pass


@dataclass
class TTSUpdateSettingsFrame(ServiceUpdateSettingsFrame[TTSSettings]):
    """Frame for updating TTS service settings."""

    pass


@dataclass
class STTUpdateSettingsFrame(ServiceUpdateSettingsFrame[STTSettings]):
    """Frame for updating STT service settings."""

    pass


@dataclass
class UserTurnIdleFrame(SystemFrame):
    """The user has been idle for the idle timeout: it is their turn, and they have said nothing.

    Broadcast by the user aggregator (or a ``UserTurnProcessor``) when its
    :class:`~pipecat.turns.user_idle_controller.UserIdleController` reports
    the user idle, together with its ``on_user_turn_idle`` event, so a
    processor can act on the silence too. The user is idle while no background
    work is in progress; with background work in progress they are waiting,
    which a :class:`UserWaitingFrame` reports.

    Parameters:
        quiet_secs: How long nothing has been said, in seconds.
    """

    quiet_secs: float


@dataclass
class UserWaitingFrame(SystemFrame):
    """The user has waited quietly on background work for the waiting timeout.

    Broadcast by the user aggregator (or a ``UserTurnProcessor``) when its
    :class:`~pipecat.turns.user_idle_controller.UserIdleController` reports
    the user waiting, together with its ``on_user_waiting`` event. Background
    work is what a :class:`BackgroundWorkStartedFrame` announced and no
    :class:`BackgroundWorkFinishedFrame` has ended.

    Parameters:
        quiet_secs: How long nothing has been said, in seconds.
    """

    quiet_secs: float


@dataclass
class UserIdleTimeoutUpdateFrame(SystemFrame):
    """Frame for updating the user idle timeout at runtime.

    Setting timeout to 0 disables idle detection. Setting a positive value
    enables it. Updates apply immediately: a running idle timer restarts with
    the new duration, and if the bot is waiting for the user to speak, with
    no background work in progress, the timer is armed right away.

    Parameters:
        timeout: The new idle timeout in seconds. 0 disables idle detection.
    """

    timeout: float


@dataclass
class UserWaitingTimeoutUpdateFrame(SystemFrame):
    """Frame for updating the user waiting timeout at runtime.

    Setting timeout to 0 disables waiting detection. Setting a positive value
    enables it. Updates apply immediately: a running waiting timer restarts
    with the new duration, and if the user is waiting on background work the
    timer is armed right away.

    Parameters:
        timeout: The new waiting timeout in seconds. 0 disables waiting
            detection.
    """

    timeout: float


@dataclass
class VADParamsUpdateFrame(ControlFrame):
    """Frame for updating VAD parameters.

    A control frame containing a request to update VAD params. Intended
    to be pushed upstream from RTVI processor.

    Parameters:
        params: New VAD parameters to apply.
    """

    params: VADParams


@dataclass
class FilterControlFrame(ControlFrame):
    """Base control frame for audio filter operations.

    A filter setting holds until the next one changes it, so an interruption
    doesn't drop the frame.
    """

    interruptible: bool = field(default=False, init=False)


@dataclass
class FilterUpdateSettingsFrame(FilterControlFrame):
    """Frame for updating audio filter settings.

    Parameters:
        settings: Dictionary of filter setting name to value mappings.
    """

    settings: Mapping[str, Any]


@dataclass
class FilterEnableFrame(FilterControlFrame):
    """Frame for enabling/disabling audio filters at runtime.

    Parameters:
        enable: Whether to enable (True) or disable (False) the filter.
    """

    enable: bool


@dataclass
class AudioBufferStartRecordingFrame(ControlFrame):
    """Frame instructing audio buffer processors to start recording."""

    interruptible: bool = field(default=False, init=False)


@dataclass
class AudioBufferStopRecordingFrame(ControlFrame):
    """Frame instructing audio buffer processors to stop recording and flush."""

    interruptible: bool = field(default=False, init=False)


@dataclass
class MixerControlFrame(ControlFrame):
    """Base control frame for audio mixer operations.

    The frame takes effect in order with the audio before it, and an
    interruption doesn't drop it.
    """

    interruptible: bool = field(default=False, init=False)


@dataclass
class MixerUpdateSettingsFrame(MixerControlFrame):
    """Frame for updating audio mixer settings.

    Parameters:
        settings: Dictionary of mixer setting name to value mappings.
    """

    settings: Mapping[str, Any]


@dataclass
class MixerEnableFrame(MixerControlFrame):
    """Frame for enabling/disabling audio mixer at runtime.

    Parameters:
        enable: Whether to enable (True) or disable (False) the mixer.
    """

    enable: bool


@dataclass
class VolumeFrame(ControlFrame):
    """Frame that sets the volume of the output transport's audio.

    The volume holds until the next ``VolumeFrame``, and starts at the
    transport's ``audio_out_volume``. Audio plays at the volume times the gain
    set by :class:`VolumeGainFrame`. The frame takes effect in order with the
    audio before it, and an interruption doesn't drop it.

    Parameters:
        volume: The volume, as a multiplier on the audio's samples: 1.0 leaves
            it unchanged, 0.5 halves it.
    """

    volume: float
    interruptible: bool = field(default=False, init=False)


@dataclass
class VolumeGainFrame(ControlFrame):
    """Frame that sets a gain on the output transport's volume.

    A gain adjusts the volume for some audio and is reset afterwards, for
    example ``VolumeGainFrame(0.5)`` before a ``TTSSpeakFrame`` and
    ``VolumeGainFrame(1.0)`` after it, which plays that utterance at half the
    volume without changing the volume set by :class:`VolumeFrame`. The frame
    takes effect in order with the audio before it, and an interruption
    doesn't drop it.

    Parameters:
        gain: The gain, as a multiplier on the volume: 1.0 leaves it
            unchanged, 0.5 halves it.
    """

    gain: float
    interruptible: bool = field(default=False, init=False)


@dataclass
class ServiceSwitcherFrame(ControlFrame):
    """A base class for frames that affect ServiceSwitcher behavior."""

    pass


@dataclass
class ManuallySwitchServiceFrame(ServiceSwitcherFrame):
    """A frame to request a manual switch in the active service in a ServiceSwitcher.

    Handled by ServiceSwitcherStrategyManual to switch the active service.
    """

    service: FrameProcessor


if TYPE_CHECKING:
    AggregationType = TextType
else:

    def __getattr__(name: str):
        """Resolve the deprecated ``AggregationType`` alias."""
        if name == "AggregationType":
            warn_deprecated(
                "`AggregationType` is deprecated since 1.13.0 and will be removed in 2.0.0. "
                "Use `TextType` instead.",
                stacklevel=2,
            )
            return TextType
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
