#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Base classes for Speech-to-Text services with continuous and segmented processing."""

import asyncio
import time
from abc import abstractmethod
from collections import deque
from collections.abc import AsyncGenerator
from enum import StrEnum
from typing import Any, NamedTuple, TypeVar

from loguru import logger
from websockets.protocol import State

from pipecat.audio.speech_segment_buffer import SpeechSegmentBuffer
from pipecat.audio.utils import create_file_resampler, create_stream_resampler, pcm_to_wav
from pipecat.frames.frames import (
    CancelFrame,
    EagerTranscriptionFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMContextAssistantTurnFrame,
    ServiceSwitcherRequestMetadataFrame,
    StartFrame,
    STTAudioGating,
    STTAudioGatingFrame,
    STTMetadataFrame,
    STTMuteFrame,
    STTUpdateSettingsFrame,
    TranscriptionFinalizedFrame,
    TranscriptionFrame,
    TranscriptionSpeaker,
    UserAudioRawFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import STTUsage
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.ai_service import AIService
from pipecat.services.settings import STTSettings
from pipecat.services.stt_latency import DEFAULT_TTFS_P99
from pipecat.services.websocket_service import WebsocketService
from pipecat.transcriptions.language import Language
from pipecat.utils.deprecation import deprecated, warn_deprecated
from pipecat.utils.text.transforms.text_transform import TextTransform, apply_text_transform
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.types import is_given

# Duration in seconds of silent audio sent for WebSocket keepalive (100ms).
_KEEPALIVE_SILENCE_DURATION = 0.1


class TranscriptionType(StrEnum):
    """The text type an STT service's text transforms see a transcript as.

    Separate from :class:`~pipecat.utils.text.base_text_aggregator.TextType`, the
    types of the bot's own text, which the RTVI protocol carries.
    """

    FINAL = "transcription"
    INTERIM = "interim_transcription"


# A provider's own speaker label type (e.g. ``int`` tags or ``str`` labels).
_SpeakerT = TypeVar("_SpeakerT")


class _BufferedAudio(NamedTuple):
    """An audio frame held during a reconnect, replayed once it completes."""

    frame: InputAudioRawFrame
    direction: FrameDirection
    # Whether audio stopped reaching the service just before this frame.
    after_gap: bool


class _SkippedAudio:
    """The latest audio frames skipped, covering at least a given duration."""

    def __init__(self):
        self._frames: deque[InputAudioRawFrame] = deque()
        self._duration = 0.0
        self._limit = 0.0

    def resize(self, secs: float):
        """Keep at least ``secs`` of audio from now on."""
        self._limit = secs
        self._trim()

    def append(self, frame: InputAudioRawFrame):
        """Add the newest frame, dropping the oldest ones no longer needed."""
        if not frame.audio or frame.sample_rate <= 0:
            return
        self._frames.append(frame)
        self._duration += frame.num_frames / frame.sample_rate
        self._trim()

    def drain(self) -> list[InputAudioRawFrame]:
        """Return the frames, oldest first, and empty the buffer."""
        frames = list(self._frames)
        self.clear()
        return frames

    def clear(self):
        """Discard all frames."""
        self._frames.clear()
        self._duration = 0.0

    def _trim(self):
        # Drop the oldest frames while the rest still cover the limit, so the
        # buffer never falls short of it.
        while self._frames:
            head = self._frames[0]
            head_duration = head.num_frames / head.sample_rate
            # Tolerance for the float sum of chunk durations.
            if self._duration - head_duration < self._limit - 1e-9:
                break
            self._frames.popleft()
            self._duration -= head_duration


class STTService(AIService):
    """Base class for speech-to-text services.

    Provides common functionality for STT services including audio passthrough,
    muting, settings management, and audio processing. Subclasses must implement
    the run_stt method to provide actual speech recognition.

    Input audio reaches :meth:`run_stt` at :attr:`send_sample_rate`, resampled
    when it arrives at another rate. A service whose provider takes only some
    rates overrides :attr:`send_sample_rate` and gives the provider that rate.

    Includes an optional keepalive mechanism that sends silent audio when no real
    audio has been sent for a configurable timeout, preventing servers from closing
    idle connections (e.g. when behind a ServiceSwitcher). Subclasses that enable
    keepalive must override ``_send_keepalive()`` to deliver the silence in the
    appropriate service-specific protocol.

    A streaming STT reports latency through TTFB — speech end to final transcript —
    and not through processing metrics. Audio arrives continuously, so there is no
    discrete request whose duration a
    :meth:`~pipecat.processors.frame_processor.FrameProcessor.start_processing_metrics`
    window could measure; anchoring one to a speech or turn boundary measures how
    long the user talked. :class:`SegmentedSTTService` does issue a discrete
    request per utterance, so its subclasses time that call and report both.

    Services that support speaker diarization put each transcript's speaker,
    from :meth:`_speaker`, in the frame's ``speaker``, splitting a final result into
    one frame per contiguous speaker run with :meth:`_diarized_runs` and pushing
    them with :meth:`_push_transcription_runs`, so only the last run is
    finalized. They declare their own enable flag and a ``speaker_format`` field
    in their ``Settings``, treated as local (changing it does not reconnect).
    ``user_id`` always remains the transport participant.

    ``text_transforms`` rewrite each transcript before the service pushes it,
    with the text type ``TranscriptionType.FINAL`` for a final transcript and
    ``TranscriptionType.INTERIM`` for an interim one. An eager transcript gets
    ``TranscriptionType.FINAL`` too, as it predicts the final one. Everything after
    the service sees only the rewritten text, observers included, so a transform
    can keep text such as a card number out of the context, the client and the
    logs. A transcription whose text a transform changed loses its ``result``,
    the provider's response with the text as heard.

    Event handlers:
        on_connected: Called when connected to the STT service.
        on_disconnected: Called when disconnected from the STT service.
        on_connection_error: Called when a connection to the STT service error occurs.

    Example::

        @stt.event_handler("on_connected")
        async def on_connected(stt: STTService):
            logger.debug(f"STT connected")

        @stt.event_handler("on_disconnected")
        async def on_disconnected(stt: STTService):
            logger.debug(f"STT disconnected")

        @stt.event_handler("on_connection_error")
        async def on_connection_error(stt: STTService, error: str):
            logger.error(f"STT connection error: {error}")
    """

    _settings: STTSettings

    def __init__(
        self,
        *,
        audio_passthrough=True,
        sample_rate: int | None = None,
        stt_ttfb_timeout: float = 2.0,
        ttfs_p99_latency: float | None = None,
        keepalive_timeout: float | None = None,
        keepalive_interval: float = 5.0,
        text_transforms: list[tuple[TranscriptionType | str, TextTransform]] | None = None,
        settings: STTSettings | None = None,
        **kwargs,
    ):
        """Initialize the STT service.

        Args:
            audio_passthrough: Whether to pass audio frames downstream after processing.
                Defaults to True.
            sample_rate: The sample rate for audio input. If None, will be determined
                from the start frame.
            stt_ttfb_timeout: Time in seconds to wait after VAD stop before reporting
                TTFB. This delay allows the final transcription to arrive. Defaults to 2.0.
                Note: STT "TTFB" differs from traditional TTFB (which measures from a discrete
                request to first response byte). Since STT receives continuous audio, we measure
                from when the user stops speaking to when the final transcript arrives—capturing
                the latency that matters for voice AI applications.
            ttfs_p99_latency: P99 latency from speech end to final transcript in seconds.
                This is broadcast via STTMetadataFrame at pipeline start for downstream
                processors (e.g., turn strategies) to optimize timing. Subclasses provide
                measured defaults; pass a value here to override for your deployment.
                Turn-based services where the server defines turn boundaries should
                override :attr:`supports_ttfs` to return False instead of supplying a value.
            keepalive_timeout: Seconds of no audio before sending silence to keep the
                connection alive. None disables keepalive. Useful for services that
                close idle connections (e.g. behind a ServiceSwitcher).
            keepalive_interval: Seconds between idle checks when keepalive is enabled.
            text_transforms: Transforms to rewrite each transcript with before it is
                pushed, as ``(text_type, transform)`` pairs: ``TranscriptionType.FINAL``,
                ``TranscriptionType.INTERIM``, or ``"*"`` for both. They run in
                order. A transform with a ``language`` argument is given the
                transcript's language.
            settings: The runtime-updatable settings for the STT service.
            **kwargs: Additional arguments passed to the parent AIService.
        """
        super().__init__(
            settings=settings
            # Here in case subclass doesn't implement more specific settings
            # (which hopefully should be rare)
            or STTSettings(),
            **kwargs,
        )

        # Convert Language enum to service-specific format at init time.
        # Runtime updates are handled by _update_settings(), but init-time
        # settings bypass that path and need explicit conversion.
        # Raw strings (e.g. "de-DE") are first converted to Language enums
        # so they go through the same resolution logic.
        if isinstance(self._settings.language, str) and not isinstance(
            self._settings.language, Language
        ):
            try:
                self._settings.language = Language(self._settings.language)
            except ValueError:
                logger.debug(
                    f"Language string '{self._settings.language}' is not a recognized "
                    f"Language code. It will be passed to the service as-is."
                )
        if isinstance(self._settings.language, Language):
            converted = self.language_to_service_language(self._settings.language)
            if converted is not None:
                self._settings.language = converted

        self._audio_passthrough = audio_passthrough
        self._init_sample_rate = sample_rate
        self._sample_rate = 0
        self._send_resampler = create_stream_resampler()

        self._muted: bool = False
        self._user_id: str = ""
        # Diarization speakers by provider label, numbered in order of first appearance.
        self._speakers: dict[str, TranscriptionSpeaker] = {}
        self._ttfs_p99_latency = ttfs_p99_latency

        # STT TTFB tracking state
        self._stt_ttfb_timeout = stt_ttfb_timeout
        self._ttfb_timeout_task: asyncio.Task | None = None
        self._user_speaking: bool = False
        self._finalize_pending: bool = False
        self._finalize_requested: bool = False
        self._last_transcript_time: float = 0

        # Keepalive state
        self._keepalive_timeout = keepalive_timeout
        self._keepalive_interval = keepalive_interval
        self._keepalive_task: asyncio.Task | None = None
        self._last_audio_time: float = 0

        self._text_transforms: list[tuple[TranscriptionType | str, TextTransform]] = (
            text_transforms or []
        )

        # Client-measured audio seconds submitted to the service since the last
        # usage report (see emit_stt_usage_metrics).
        self._stt_usage_pending_seconds: float = 0.0

        # VAD-aware reconnect state
        # Whether it is safe to reconnect right now (False while the user is speaking).
        self._can_reconnect: bool = True
        # Whether a reconnect has been requested but deferred until speaking ends.
        self._need_reconnect: bool = False
        # Whether a reconnect cycle is currently in progress.
        self._reconnecting: bool = False
        # Audio frames received while _reconnecting is True, replayed after reconnect.
        self._reconnect_audio_buffer: list[_BufferedAudio] = []

        # Whether audio stopped reaching the service since the last audio
        # resampled, so the next audio does not continue the resampler's stream.
        self._audio_gap: bool = False
        # Whether an STTAudioGate is withholding the audio arriving now.
        self._gate_withholding: bool = False
        # What an STTAudioGate says the arriving audio is, and the latest
        # silence skipped on its word, given back when silence is no longer
        # gated: it may hold the start of speech.
        self._gated_audio: STTAudioGating | None = None
        self._skipped_audio = _SkippedAudio()

        self._register_event_handler("on_connected")
        self._register_event_handler("on_disconnected")
        self._register_event_handler("on_connection_error")

    @property
    def is_muted(self) -> bool:
        """Check if the STT service is currently muted.

        Returns:
            True if the service is muted and will not process audio.
        """
        return self._muted

    def add_text_transformer(
        self, transform_function: TextTransform, text_type: TranscriptionType | str = "*"
    ):
        """Rewrite transcripts of a type with a transform before they are pushed.

        Args:
            transform_function: The transform, an async callable taking the text
                and its type and returning the rewritten text.
            text_type: ``TranscriptionType.FINAL``, ``TranscriptionType.INTERIM``, or
                ``"*"`` for both. Defaults to ``"*"``.
        """
        self._text_transforms.append((text_type, transform_function))

    def remove_text_transformer(
        self, transform_function: TextTransform, text_type: TranscriptionType | str = "*"
    ):
        """Stop rewriting transcripts of a type with a transform.

        Args:
            transform_function: The transform to remove.
            text_type: The text type it was added for.
        """
        self._text_transforms = [
            (transform_type, func)
            for transform_type, func in self._text_transforms
            if not (transform_type == text_type and func == transform_function)
        ]

    def request_finalize(self):
        """Mark that a finalize request has been sent, awaiting server confirmation.

        For providers that have explicit server confirmation of finalization
        (e.g., Deepgram's from_finalize field), call this when sending the finalize
        request. Then call confirm_finalize() when the server confirms.

        For providers without server confirmation, don't call this method - just
        send the finalize/flush/commit command and rely on the TTFB timeout.
        """
        self._finalize_requested = True

    def confirm_finalize(self):
        """Confirm that the server has acknowledged the finalize request.

        Call this when the server response confirms finalization (e.g., Deepgram's
        from_finalize=True). The next TranscriptionFrame pushed will be marked
        as finalized. When the confirmation comes with no text to push, follow
        it with :meth:`_push_transcription_finalized`.

        Only has effect if request_finalize() was previously called.
        """
        if self._finalize_requested:
            self._finalize_pending = True
            self._finalize_requested = False

    @property
    def sample_rate(self) -> int:
        """Get the current sample rate for audio processing.

        Returns:
            The sample rate in Hz.
        """
        return self._sample_rate

    @property
    def send_sample_rate(self) -> int:
        """Get the sample rate audio is sent to the provider at.

        Input audio at another rate is resampled to it before :meth:`run_stt`.
        Defaults to :attr:`sample_rate`.

        Returns:
            The sample rate in Hz.
        """
        return self.sample_rate

    async def _resample_audio_frame(self, frame: InputAudioRawFrame) -> bytes:
        """Return the frame's audio at the send sample rate.

        After a gap in the audio (see :meth:`_handle_audio_gap`), the resampler
        starts a new stream, so this audio does not continue the audio before.
        """
        if self._audio_gap:
            self._audio_gap = False
            await self._send_resampler.reset()
        return await self._send_resampler.resample(
            frame.audio, frame.sample_rate, self.send_sample_rate
        )

    def _record_stt_audio_usage(self, audio: bytes | bytearray):
        """Accumulate client-measured audio seconds for usage metrics.

        Args:
            audio: Raw 16-bit mono PCM audio bytes submitted to the service, at
                the send sample rate.
        """
        if self.send_sample_rate > 0:
            self._stt_usage_pending_seconds += len(audio) / (self.send_sample_rate * 2)

    async def emit_stt_usage_metrics(self):
        """Emit an incremental STT usage metrics event.

        Reports the audio seconds accumulated since the last report as an
        :class:`~pipecat.metrics.metrics.STTUsageMetricsData` in a
        ``MetricsFrame``. Services call this once per billing event (e.g. on
        each final transcript); the base class calls it a final time on
        stop/cancel to flush trailing audio. Does nothing if there is no usage
        to report.
        """
        audio_seconds = self._stt_usage_pending_seconds
        self._stt_usage_pending_seconds = 0.0
        if audio_seconds == 0.0:
            return
        await self.start_stt_usage_metrics(STTUsage(audio_seconds=audio_seconds))

    async def _flush_stt_usage_metrics(self):
        """Flush any trailing audio usage not yet reported by a billing event."""
        await self.emit_stt_usage_metrics()

    @deprecated(
        "`STTService.set_model` is deprecated since 0.0.104 and will be removed in 2.0.0. "
        "Use `STTUpdateSettingsFrame(model=...)` instead."
    )
    async def set_model(self, model: str):
        """Set the speech recognition model.

        .. deprecated:: 0.0.104
            Use ``STTUpdateSettingsFrame(model=...)`` instead.
            Will be removed in 2.0.0.

        Args:
            model: The name of the model to use for speech recognition.
        """
        logger.info(f"Switching STT model to: [{model}]")
        settings_cls = type(self._settings)
        await self._apply_settings_update(settings_cls(model=model))

    @deprecated(
        "`STTService.set_language` is deprecated since 0.0.104 and will be removed in 2.0.0. "
        "Use `STTUpdateSettingsFrame(language=...)` instead."
    )
    async def set_language(self, language: Language):
        """Set the language for speech recognition.

        .. deprecated:: 0.0.104
            Use ``STTUpdateSettingsFrame(language=...)`` instead.
            Will be removed in 2.0.0.

        Args:
            language: The language to use for speech recognition.
        """
        logger.info(f"Switching STT language to: [{language}]")
        settings_cls = type(self._settings)
        await self._apply_settings_update(settings_cls(language=language))

    def language_to_service_language(self, language: Language) -> str | None:
        """Convert a language to the service-specific language format.

        Args:
            language: The language to convert.

        Returns:
            The service-specific language identifier. Return ``None`` to
            indicate an unsupported language. This optional return is an
            extension hook for future or third-party subclasses; as of
            2026-04-28, first-party services return a string.
        """
        return Language(language)

    @staticmethod
    def _frame_language(language: str | None) -> Language | None:
        """Return a language code as a ``Language`` for transcription frames.

        Args:
            language: A language code, or ``None`` when there is no language.

        Returns:
            The matching ``Language``, or ``None`` for a missing or unknown code.
        """
        try:
            return Language(language)
        except ValueError:
            return None

    @staticmethod
    def _speaker_runs(
        transcript: str, words: list[tuple[str, _SpeakerT | None]]
    ) -> list[tuple[_SpeakerT, str]]:
        """Split a transcript into contiguous speaker runs.

        Each word is located in ``transcript`` in order, and the transcript is cut
        where the speaker changes, so each run keeps the provider's text and
        punctuation. Runs are stripped of surrounding whitespace.

        Args:
            transcript: The full transcript of one result.
            words: ``(text, speaker)`` pairs in transcript order.

        Returns:
            ``(speaker, text)`` runs, or an empty list if any word has no speaker
            or cannot be located in the transcript.
        """
        if not transcript or not words:
            return []

        # Where each run starts. The first starts at 0, so text before the first
        # word (e.g. an audio event) stays in it.
        boundaries: list[tuple[_SpeakerT, int]] = []
        cursor = 0
        for text, speaker in words:
            if speaker is None or not text:
                return []
            start = transcript.find(text, cursor)
            if start < 0:
                return []
            if not boundaries:
                boundaries.append((speaker, 0))
            elif speaker != boundaries[-1][0]:
                boundaries.append((speaker, start))
            cursor = start + len(text)

        runs: list[tuple[_SpeakerT, str]] = []
        for index, (speaker, start) in enumerate(boundaries):
            end = boundaries[index + 1][1] if index + 1 < len(boundaries) else len(transcript)
            text = transcript[start:end].strip()
            if text:
                runs.append((speaker, text))
        return runs

    def _speaker(self, label: Any) -> TranscriptionSpeaker | None:
        """Return the speaker for a provider's diarization label.

        A label seen for the first time is numbered after the speakers before it,
        so numbers follow the order speakers first appeared in the session.

        Args:
            label: The provider's speaker label, of any type, or ``None``.

        Returns:
            The speaker, or ``None`` when there is no label.
        """
        if label is None:
            return None
        label = str(label)
        speaker = self._speakers.get(label)
        if speaker is None:
            speaker = TranscriptionSpeaker(label=label, number=len(self._speakers) + 1)
            self._speakers[label] = speaker
        return speaker

    def _apply_speaker_format(self, text: str, speaker: TranscriptionSpeaker | None) -> str:
        """Apply the service's ``speaker_format`` setting to a diarized transcript.

        ``speaker_format`` uses ``{speaker}`` for the provider's speaker label,
        ``{speaker_number}`` for the speaker's number, which stays the same
        whatever labels the provider uses, and ``{text}`` for the transcript text
        (e.g. ``"Speaker {speaker_number}: {text}"``). Services without that
        setting leave text unchanged.

        Args:
            text: The transcript text.
            speaker: The speaker of ``text``, if any.

        Returns:
            The formatted text, or ``text`` unchanged when there is no format or
            no speaker.
        """
        speaker_format = getattr(self._settings, "speaker_format", None)
        if speaker_format and speaker is not None:
            return speaker_format.format(
                speaker=speaker.label, speaker_number=speaker.number, text=text
            )
        return text

    def _diarized_runs(
        self, transcript: str, words: list[tuple[str, Any]] | None
    ) -> list[tuple[TranscriptionSpeaker | None, str]]:
        """Split a diarized result into runs by speaker, with formatted text.

        Args:
            transcript: The full transcript of one result.
            words: ``(text, label)`` pairs in transcript order, with the provider's
                speaker label for each word, or ``None`` when the result has no
                speaker information.

        Returns:
            One ``(speaker, text)`` pair per contiguous speaker run, with the text
            formatted by ``speaker_format``. When ``words`` is empty or can't be
            matched to the transcript (see :meth:`_speaker_runs`), a single
            ``(None, transcript)``.
        """
        if words is None:
            return [(None, transcript)]

        runs = self._speaker_runs(transcript, words)
        if not runs:
            logger.debug(f"{self} could not split result by speaker, emitting it unsplit")
            return [(None, transcript)]

        diarized_runs: list[tuple[TranscriptionSpeaker | None, str]] = []
        for label, text in runs:
            speaker = self._speaker(label)
            diarized_runs.append((speaker, self._apply_speaker_format(text, speaker)))
        return diarized_runs

    async def _push_transcription_runs(
        self,
        runs: list[tuple[TranscriptionSpeaker | None, str]],
        *,
        language: Language | None = None,
        result: Any | None = None,
        finalized: bool = False,
    ) -> None:
        """Push one :class:`TranscriptionFrame` per run of a final result.

        Only the last frame can be finalized, whether by ``finalized`` or by a
        pending :meth:`confirm_finalize`: a finalized transcript ends the user's
        turn, which must not happen before every run has arrived.

        Args:
            runs: ``(speaker, text)`` pairs, as from :meth:`_diarized_runs`.
            language: Language of the transcript.
            result: Raw result from the STT service, attached to every frame.
            finalized: Whether the result closes the utterance.
        """
        finalized = finalized or self._finalize_pending
        self._finalize_pending = False
        timestamp = time_now_iso8601()
        for index, (speaker, text) in enumerate(runs):
            last = index == len(runs) - 1
            await self.push_frame(
                TranscriptionFrame(
                    text,
                    self._user_id,
                    timestamp,
                    language,
                    result=result,
                    finalized=finalized and last,
                    speaker=speaker,
                )
            )

    async def _push_transcription_finalized(self) -> None:
        """Push a confirmed finalization that has no transcript to carry it.

        A service's own endpointing can deliver the last of the text before the
        service is asked to finalize, so its confirmation arrives empty. Call
        this after :meth:`confirm_finalize` in that case: the transcripts
        already pushed are confirmed with a
        :class:`~pipecat.frames.frames.TranscriptionFinalizedFrame`, which the
        pipeline treats as it does a finalized transcript.

        Only has effect while a confirmed finalization is waiting for a
        transcript, so a confirmation that arrives after the user started
        speaking again finalizes nothing.
        """
        if not self._finalize_pending:
            return
        self._finalize_pending = False
        await self.push_frame(
            TranscriptionFinalizedFrame(user_id=self._user_id, timestamp=time_now_iso8601())
        )

    async def _process_assistant_turn(self, text: str) -> None:
        """Called when the assistant's turn completes with the aggregated reply text.

        Override in subclasses to react to each completed bot reply — for
        example, to feed the text to a provider-side context carryover API.
        The default implementation is a no-op.

        Args:
            text: The assistant's aggregated spoken text for this turn.
        """
        pass

    @abstractmethod
    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        """Run speech-to-text on the provided audio data.

        This method must be implemented by subclasses to provide actual speech
        recognition functionality.

        Args:
            audio: Raw audio bytes to transcribe, at :attr:`send_sample_rate`.

        Yields:
            Frame: Frames containing transcription results (typically TextFrame).
        """
        raise NotImplementedError
        yield  # pragma: no cover

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the service.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        self._sample_rate = self._init_sample_rate or setup.audio_in_sample_rate

    async def cleanup(self):
        """Clean up STT service resources."""
        await super().cleanup()
        await self._cancel_ttfb_timeout()
        await self._cancel_keepalive_task()
        self._reconnect_audio_buffer.clear()

    async def stop(self, frame: EndFrame):
        """Stop the STT service on a graceful end.

        Args:
            frame: The end frame.
        """
        await super().stop(frame)
        await self._flush_stt_usage_metrics()

    async def cancel(self, frame: CancelFrame):
        """Cancel the STT service immediately.

        Args:
            frame: The cancel frame.
        """
        await super().cancel(frame)
        await self._flush_stt_usage_metrics()

    async def _update_settings(self, delta: STTSettings) -> dict[str, Any]:
        """Apply an STT settings delta.

        Handles ``model`` (via parent). Translates ``Language`` enum values
        before applying so the stored value is a service-specific string.
        Concrete services should override this method and handle language
        changes (including any reconnect logic) based on the returned
        changed-field dict.

        Args:
            delta: An STT settings delta.

        Returns:
            Dict mapping changed field names to their previous values.
        """
        # Translate language *before* applying so the stored value is canonical.
        # Raw strings are first converted to Language enums for proper resolution.
        if (
            is_given(delta.language)
            and isinstance(delta.language, str)
            and not isinstance(delta.language, Language)
        ):
            try:
                delta.language = Language(delta.language)
            except ValueError:
                logger.debug(
                    f"Language string '{delta.language}' is not a recognized "
                    f"Language code. It will be passed to the service as-is."
                )
        if is_given(delta.language) and isinstance(delta.language, Language):
            converted = self.language_to_service_language(delta.language)
            if converted is not None:
                delta.language = converted

        changed = await super()._update_settings(delta)
        return changed

    async def process_audio_frame(self, frame: InputAudioRawFrame, direction: FrameDirection):
        """Process an audio frame for speech recognition.

        If a reconnect is in progress, the frame is buffered and replayed
        once the connection is restored. If the service is muted, the frame
        is dropped. Otherwise the frame's audio is resampled to
        :attr:`send_sample_rate` and sent to the STT service and, if a user_id
        is present, it is stored for use in transcription results.

        Args:
            frame: The audio frame to process.
            direction: The direction of frame processing.
        """
        if self._reconnecting:
            self._reconnect_audio_buffer.append(_BufferedAudio(frame, direction, self._audio_gap))
            self._audio_gap = False
            return

        if self._muted:
            return

        # A service that can no longer work can't transcribe anything, and
        # services that connect on demand would attempt a handshake per chunk.
        if not self.is_usable:
            return

        self._last_audio_time = time.monotonic()

        # UserAudioRawFrame contains a user_id (e.g. Daily, Livekit)
        if isinstance(frame, UserAudioRawFrame):
            self._user_id = frame.user_id
        # InputAudioRawFrame does not have a user_id (e.g. SmallWebRTCTransport, websockets)
        else:
            self._user_id = ""

        if not frame.audio:
            # Ignoring in case we don't have audio to transcribe.
            logger.warning(
                f"Empty audio frame received for STT service: {self.name} {frame.num_frames}"
            )
            return

        audio = await self._resample_audio_frame(frame)

        self._record_stt_audio_usage(audio)

        await self.process_generator(self.run_stt(audio))

    def _skips_gated_audio(self) -> bool:
        # The service's current gating decides: audio gated before the gate
        # heard of a change in that gating is still transcribed.
        gated = self._gated_audio
        return gated is not None and self.audio_gating.allows(gated)

    async def _settle_skipped_audio(self):
        """Give back the skipped silence once silence is no longer skipped."""
        if self._gated_audio == STTAudioGating.MUTE:
            # The user is muted, so the silence before it is never needed.
            self._skipped_audio.clear()
        elif not self._skips_gated_audio():
            frames = self._skipped_audio.drain()
            if frames:
                self._gate_withholding = False
            for frame in frames:
                await self.process_audio_frame(frame, FrameDirection.DOWNSTREAM)

    async def _handle_audio_gap(self):
        """Handle audio no longer reaching the service.

        Called when the service is muted and when an ``STTAudioGate`` starts
        withholding audio from it. The audio after the gap does not continue
        the audio before it. Services that keep audio from before speech
        override this to drop it, calling the parent.
        """
        self._audio_gap = True

    async def _apply_settings_update(self, delta: STTSettings):
        gating = self.audio_gating
        await self._update_settings(delta)
        if not self._skips_gated_audio():
            # The silence kept so far is dropped, not sent: a settings update
            # runs beside the incoming audio, so it would arrive after newer
            # audio, and it may reach a service a ServiceSwitcher no longer
            # feeds.
            self._skipped_audio.clear()
        if self.audio_gating != gating:
            # Tell an STTAudioGate how far it may gate this service now. Only
            # the gate needs it, so it goes upstream and the rest of the
            # pipeline keeps what the metadata at start told it.
            await self.push_frame(self.service_metadata_frame(), FrameDirection.UPSTREAM)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process frames, handling VAD events and audio segmentation.

        Args:
            frame: The frame to process.
            direction: The direction of frame processing.
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, InputAudioRawFrame):
            # In this service we accumulate audio internally and at the end we
            # push a TextFrame. We also push audio downstream in case someone
            # else needs it.
            if self._skips_gated_audio():
                if self._gated_audio == STTAudioGating.FULL and not self._muted:
                    self._skipped_audio.append(frame)
                if not self._gate_withholding:
                    self._gate_withholding = True
                    await self._handle_audio_gap()
            else:
                self._gate_withholding = False
                await self.process_audio_frame(frame, direction)
            if self._audio_passthrough:
                await self.push_frame(frame, direction)
        elif isinstance(frame, STTAudioGatingFrame):
            # Meant for this service alone.
            self._gated_audio = frame.gated
            self._skipped_audio.resize(frame.preroll_secs)
            await self._settle_skipped_audio()
        elif isinstance(frame, ServiceSwitcherRequestMetadataFrame):
            # Made the active service of a ServiceSwitcher: what it was told and
            # skipped before belongs to an earlier stretch of the call, and the
            # gate tells it again once it has this service's metadata.
            self._gated_audio = None
            self._skipped_audio.clear()
            await self.push_frame(frame, direction)
        elif isinstance(frame, VADUserStartedSpeakingFrame):
            await self._handle_vad_user_started_speaking(frame)
            await self.push_frame(frame, direction)
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            await self._handle_vad_user_stopped_speaking(frame)
            await self.push_frame(frame, direction)
        elif isinstance(frame, UserStoppedSpeakingFrame):
            await self._maybe_reconnect_on_user_stopped_speaking()
            await self.push_frame(frame, direction)
        elif isinstance(frame, STTUpdateSettingsFrame):
            if frame.service is not None and frame.service is not self:
                await self.push_frame(frame, direction)
            elif frame.delta is not None:
                await self._apply_settings_update(frame.delta)
            elif frame.settings:
                # Backward-compatible path: convert legacy dict to settings object.
                warn_deprecated(
                    "`STTUpdateSettingsFrame(settings={...})` is deprecated since 0.0.104 and "
                    "will be removed in 2.0.0. Use "
                    "`STTUpdateSettingsFrame(delta=STTSettings(...))` instead.",
                    stacklevel=2,
                )
                delta = type(self._settings).from_mapping(frame.settings)
                await self._apply_settings_update(delta)
        elif isinstance(frame, STTMuteFrame):
            await self._handle_stt_mute(frame)
        elif isinstance(frame, InterruptionFrame):
            await self._reset_stt_ttfb_state()
            await self.push_frame(frame, direction)
        elif isinstance(frame, LLMContextAssistantTurnFrame):
            await self._process_assistant_turn(frame.text)
            await self.push_frame(frame, direction)
        else:
            await self.push_frame(frame, direction)

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        """Push a frame downstream, tracking TranscriptionFrame timestamps for TTFB.

        A transcription going downstream is rewritten with the text transforms
        first, so nothing after this service sees the text as heard.

        Stores the timestamp of each TranscriptionFrame for TTFB calculation.
        If the frame is marked as finalized (via request_finalize/confirm_finalize),
        reports TTFB immediately and cancels any pending timeout. Otherwise, TTFB is
        reported after a timeout. A TranscriptionFinalizedFrame reports TTFB the
        same way a finalized transcript does.

        Args:
            frame: The frame to push.
            direction: The direction to push the frame.
        """
        if direction == FrameDirection.DOWNSTREAM and isinstance(
            frame, (TranscriptionFrame, InterimTranscriptionFrame, EagerTranscriptionFrame)
        ):
            await self._transform_transcription(frame)

        if isinstance(frame, TranscriptionFrame):
            # Store the transcript time for TTFB calculation
            self._last_transcript_time = time.time()

            # Set finalized from pending state and auto-reset
            if self._finalize_pending:
                frame.finalized = True
                self._finalize_pending = False

            # If this is a finalized transcription, report TTFB immediately
            if frame.finalized:
                await self.stop_ttfb_metrics()
                # Cancel the timeout since we've already reported
                await self._cancel_ttfb_timeout()
        elif isinstance(frame, TranscriptionFinalizedFrame):
            # The service has confirmed nothing more is coming, so the wait
            # for the final transcript ends here.
            await self.stop_ttfb_metrics()
            await self._cancel_ttfb_timeout()

        await super().push_frame(frame, direction)

    async def _transform_transcription(
        self, frame: TranscriptionFrame | InterimTranscriptionFrame | EagerTranscriptionFrame
    ):
        """Rewrite a transcription's text with the text transforms that apply to it."""
        if not self._text_transforms:
            return
        if isinstance(frame, (TranscriptionFrame, EagerTranscriptionFrame)):
            text_type = TranscriptionType.FINAL
        else:
            text_type = TranscriptionType.INTERIM
        text = frame.text
        for transform_type, transform in self._text_transforms:
            if transform_type in (text_type, "*"):
                text = await apply_text_transform(transform, text, text_type, frame.language)
        if text != frame.text:
            frame.text = text
            frame.result = None

    @property
    def supports_ttfs(self) -> bool:
        """Whether this STT service has a meaningful TTFS-to-final-transcript metric.

        Returns False for turn-based STTs where the server defines the turn
        boundary, so there is no separate "speech end → final transcript"
        interval to measure. Downstream turn-stop strategies that consume
        :class:`STTMetadataFrame` treat a 0 latency as "no extra wait."
        """
        return True

    @property
    def audio_gating(self) -> STTAudioGating:
        """How far an upstream ``STTAudioGate`` may withhold audio from this service.

        Follows from :attr:`_needs_every_frame` and :attr:`_needs_silence`,
        which services override to describe themselves. None without audio
        passthrough.

        Returns:
            The gating this service allows, broadcast in its ``STTMetadataFrame``.
        """
        # Without audio passthrough, a VAD after the service hears no audio,
        # so nothing would report the speech that ends the gating.
        if self._needs_every_frame or not self._audio_passthrough:
            return STTAudioGating.NONE
        if self._needs_silence:
            return STTAudioGating.MUTE
        return STTAudioGating.FULL

    @property
    def _needs_every_frame(self) -> bool:
        """Whether the service breaks when audio stops reaching it.

        True unless the service has keepalive, which keeps its connection open
        without audio.
        """
        return self._keepalive_timeout is None

    @property
    def _needs_silence(self) -> bool:
        """Whether the service decides where speech ends from the silence it hears.

        False by default.
        """
        return False

    def service_metadata_frame(self) -> STTMetadataFrame:
        """Build the STT metadata frame broadcast at start.

        Overrides :meth:`AIService.service_metadata_frame` to return an
        :class:`~pipecat.frames.frames.STTMetadataFrame` carrying the service's TTFS
        P99 latency. A service that does its own server-side end-of-turn detection
        overrides this (calling ``super()``) to set ``user_turn_strategies`` on the
        returned frame.
        """
        if not self.supports_ttfs:
            ttfs = 0.0
        else:
            ttfs = self._ttfs_p99_latency
            if ttfs is None:
                ttfs = DEFAULT_TTFS_P99
                logger.warning(f"{self.name}: ttfs_p99_latency not set, using default {ttfs}s")
        return STTMetadataFrame(
            service_name=self.name,
            ttfs_p99_latency=ttfs,
            audio_gating=self.audio_gating,
        )

    async def _cancel_ttfb_timeout(self):
        """Cancel any pending TTFB timeout task."""
        if self._ttfb_timeout_task:
            await self.cancel_task(self._ttfb_timeout_task)
            self._ttfb_timeout_task = None

    async def _reset_stt_ttfb_state(self):
        """Reset STT TTFB measurement state.

        Called when starting a new utterance or on interruption to ensure
        we don't use stale state for TTFB calculations. This specifically guards
        against the case where a TranscriptionFrame is received without corresponding
        VADUserStartedSpeakingFrame and VADUserStoppedSpeakingFrame frames.

        Note: Does not reset _user_speaking since InterruptionFrame can arrive
        while user is still speaking.
        """
        await self._cancel_ttfb_timeout()
        await self.cancel_ttfb_metrics()

    async def _handle_vad_user_started_speaking(self, frame: VADUserStartedSpeakingFrame):
        """Handle VAD user started speaking frame to start tracking transcriptions.

        Cancels any pending TTFB timeout, resets TTFB tracking state, and marks user as speaking.
        Also resets finalization state to prevent stale finalization from a previous utterance.

        Args:
            frame: The VAD user started speaking frame.
        """
        await self._reset_stt_ttfb_state()
        self._user_speaking = True
        self._can_reconnect = False
        self._finalize_requested = False
        self._finalize_pending = False
        self._last_transcript_time = 0

    async def _maybe_reconnect_on_user_stopped_speaking(self):
        """Check if reconnection is needed after the user stops speaking.

        Called when the user's full turn has ended and the transcription has been
        received. Re-enables reconnection and triggers any deferred reconnect that
        was requested while the user was speaking.
        """
        self._can_reconnect = True
        if self._need_reconnect:
            await self._reconnect()

    async def _handle_vad_user_stopped_speaking(self, frame: VADUserStoppedSpeakingFrame):
        """Handle VAD user stopped speaking frame.

        Calculates the actual speech end time and starts a timeout task to wait
        for the final transcription before reporting TTFB.

        Args:
            frame: The VAD user stopped speaking frame.
        """
        self._user_speaking = False

        # Skip TTFB measurement if stop_secs is not set
        if frame.stop_secs == 0.0:
            return

        # Calculate the actual speech end time (current time minus VAD stop delay).
        # This approximates when the last user audio was sent to the STT service,
        # which we use to measure against the eventual transcription response.
        speech_end_time = frame.timestamp - frame.stop_secs
        await self.start_ttfb_metrics(start_time=speech_end_time)

        # Start timeout task (any previous timeout was cancelled by VADUserStartedSpeakingFrame
        # or InterruptionFrame)
        self._ttfb_timeout_task = self.create_task(
            self._ttfb_timeout_handler(), name="stt_ttfb_timeout"
        )

    async def _handle_stt_mute(self, frame: STTMuteFrame):
        """Mute or unmute transcription."""
        self._muted = frame.mute
        logger.debug(f"STT service {'muted' if frame.mute else 'unmuted'}")
        if frame.mute:
            self._skipped_audio.clear()
            await self._handle_audio_gap()

    async def _ttfb_timeout_handler(self):
        """Wait for timeout then report TTFB using the last transcript timestamp.

        This timeout allows the final transcription to arrive before we calculate
        and report TTFB. Uses _last_transcript_time as the end time so we measure
        to when the transcript actually arrived, not when the timeout fired.

        A transcript that predates the end of speech belongs to an earlier
        segment the service finalized on its own endpointing; the metrics
        collector refuses it rather than report the negative interval it would
        produce.
        """
        try:
            await asyncio.sleep(self._stt_ttfb_timeout)
            if self._last_transcript_time > 0:
                await self.stop_ttfb_metrics(end_time=self._last_transcript_time)
            else:
                # No transcript at all, so there is no end time to measure to.
                # Close the measurement rather than leave it open for the next
                # transcript to be measured against.
                await self.cancel_ttfb_metrics()
        except asyncio.CancelledError:
            # Task was cancelled (new utterance or interruption), which is expected behavior
            pass
        finally:
            self._ttfb_timeout_task = None

    def _create_keepalive_task(self):
        """Start the keepalive task if keepalive is enabled."""
        if self._keepalive_timeout is not None:
            self._last_audio_time = time.monotonic()
            self._keepalive_task = self.create_task(
                self._keepalive_task_handler(), name="keepalive"
            )

    async def _cancel_keepalive_task(self):
        """Stop the keepalive task if running."""
        if self._keepalive_task:
            await self.cancel_task(self._keepalive_task)
            self._keepalive_task = None

    async def _reconnect(self):
        """Perform a full reconnect cycle with audio buffering.

        Sets ``_reconnecting`` so incoming audio frames are buffered rather than
        sent to a dead connection. Delegates the actual connection reset to
        ``_do_reconnect()``. After the new connection is established all buffered
        frames are replayed. On failure the error is reported via ``push_error``
        and the ``on_connection_error`` event handler.
        """
        logger.info(f"{self} reconnecting...")
        self._reconnect_audio_buffer.clear()
        self._reconnecting = True
        self._need_reconnect = False
        try:
            await self._do_reconnect()
        except Exception as e:
            logger.error(f"{self} reconnect failed: {e}")
            await self._call_event_handler("on_connection_error", str(e))
            await self.push_error(f"{self} reconnect failed: {e}", exception=e)
            # The audio held during the reconnect is dropped, leaving a gap.
            self._audio_gap = True
            return
        finally:
            self._reconnecting = False

        # Replay audio frames that arrived while the connection was down. A gap
        # after the last of them belongs before the audio that comes next.
        trailing_gap, self._audio_gap = self._audio_gap, False
        for buffered in self._reconnect_audio_buffer:
            self._audio_gap = self._audio_gap or buffered.after_gap
            await self.process_audio_frame(buffered.frame, buffered.direction)
        self._reconnect_audio_buffer.clear()
        self._audio_gap = self._audio_gap or trailing_gap

    async def _do_reconnect(self):
        """Perform the service-specific connection reset.

        Called by ``_reconnect()`` inside the reconnecting guard. The default
        implementation is a no-op. Subclasses that support explicit reconnection
        (e.g. ``WebsocketSTTService``) should override this to tear down and
        re-establish their connection.
        """
        pass

    async def _request_reconnect(self):
        """Reconnect immediately if safe, or defer until after the current user turn.

        Reconnection is unsafe while the user is speaking because the service is
        actively receiving audio. Calling this method while the user is speaking
        schedules a reconnect that fires as soon as ``UserStoppedSpeakingFrame``
        is received.
        """
        logger.debug(f"{self} requesting to reconnect!")
        if self._can_reconnect:
            await self._reconnect()
        else:
            self._need_reconnect = True

    async def _keepalive_task_handler(self):
        """Send periodic silent audio to prevent the server from closing the connection.

        When keepalive is enabled, this task checks periodically if the connection
        has been idle (no audio sent) for longer than keepalive_timeout seconds.
        If so, it generates silent 16-bit mono PCM audio and passes it to
        _send_keepalive() for service-specific formatting and sending. A failed
        send is logged and the loop keeps going.
        """
        # This task is only started when a keepalive timeout is configured.
        assert self._keepalive_timeout is not None

        while True:
            await asyncio.sleep(self._keepalive_interval)
            try:
                if not self._is_keepalive_ready():
                    continue
                elapsed = time.monotonic() - self._last_audio_time
                if elapsed < self._keepalive_timeout:
                    continue
                num_samples = int(self.send_sample_rate * _KEEPALIVE_SILENCE_DURATION)
                silence = b"\x00" * (num_samples * 2)
                await self._send_keepalive(silence)
                self._last_audio_time = time.monotonic()
                logger.trace(f"{self} sent keepalive silence")
            except Exception as e:
                logger.warning(f"{self} keepalive error: {e}")

    def _is_keepalive_ready(self) -> bool:
        """Check if the service is ready to send keepalive.

        Subclasses should override this to check their connection state.

        Returns:
            True if keepalive can be sent.
        """
        return True

    async def _send_keepalive(self, silence: bytes):
        """Send silent audio to keep the connection alive.

        Subclasses that enable keepalive must override this to deliver silence
        in their service-specific protocol.

        Args:
            silence: Silent 16-bit mono PCM audio bytes.
        """
        raise NotImplementedError("Subclasses must override _send_keepalive")


class SegmentedSTTService(STTService):
    """STT service that processes speech in segments using VAD events.

    Uses Voice Activity Detection (VAD) events to detect speech segments and runs
    speech-to-text only on those segments, rather than continuously.

    Requires VAD to be enabled in the pipeline to function properly. Maintains a
    small audio buffer to account for the delay between actual speech start and
    VAD detection.

    The buffered segment is passed to :meth:`run_stt` as a WAV container by
    default, which is what cloud providers want for their upload APIs. Local
    models that consume raw 16-bit PCM directly override
    :attr:`wants_wav_segments` to return ``False`` so they receive the
    unwrapped buffer instead. This is a subclass-level contract, not a
    user-configurable option: the format is dictated by what the model expects.
    Likewise, a model that reads one sample rate overrides
    :attr:`segment_sample_rate`, and each segment is resampled to it.

    A segment ends right where the VAD stopped, and models tend to drop or
    garble the final word when the audio ends that abruptly, so each segment
    is padded with ``trailing_silence_secs`` of silence before transcription.

    Transcription runs off the audio path. When the VAD stops, the segment is
    queued and one background task transcribes queued segments in order,
    pushing each transcript as it completes; meanwhile audio and other frames
    keep flowing through the service, as they do through a streaming STT whose
    transcripts arrive asynchronously. A graceful stop transcribes what is
    queued before the service stops; a cancel drops it.
    """

    def __init__(
        self,
        *,
        sample_rate: int | None = None,
        trailing_silence_secs: float = 0.5,
        **kwargs,
    ):
        """Initialize the segmented STT service.

        Args:
            sample_rate: The sample rate for audio input. If None, will be determined
                from the start frame.
            trailing_silence_secs: Seconds of silence appended to each segment
                before it is transcribed, so the model hears the end of speech
                and can finish the last word. Set to 0 to disable.
            **kwargs: Additional arguments passed to the parent STTService.
        """
        super().__init__(sample_rate=sample_rate, **kwargs)
        self._trailing_silence_secs = trailing_silence_secs
        self._content = None
        self._wave = None
        self._speech_buffer = SpeechSegmentBuffer()
        self._segment_resampler = create_file_resampler()
        # Numbers the user's speech segments, so a transcript can tell whether
        # its segment is still the latest.
        self._segment_count = 0
        self._transcribing_segment = 0
        # Segments awaiting transcription, with their numbers, drained in order
        # by _segment_task; None tells the task to finish.
        self._segment_queue: asyncio.Queue[tuple[bytes, int] | None] = asyncio.Queue()
        self._segment_task: asyncio.Task | None = None
        # Set while a segment's transcript has more frames to come, so the one
        # being pushed is not finalized.
        self._segment_has_more_transcripts = False

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the service.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        self._speech_buffer.set_sample_rate(self.sample_rate)

    async def start(self, frame: StartFrame):
        """Start the service and its transcription task.

        Args:
            frame: The start frame.
        """
        await super().start(frame)
        self._segment_task = self.create_task(self._segment_task_handler())

    async def stop(self, frame: EndFrame):
        """Transcribe the queued segments, then stop the service.

        Args:
            frame: The end frame.
        """
        if self._segment_task is not None:
            await self._segment_queue.put(None)
            await self._segment_task
            self._segment_task = None
        await super().stop(frame)

    async def cancel(self, frame: CancelFrame):
        """Stop the service at once, dropping any queued segments.

        Args:
            frame: The cancel frame.
        """
        await self._cancel_segment_task()
        await super().cancel(frame)

    async def cleanup(self):
        """Stop the transcription task at teardown."""
        await super().cleanup()
        await self._cancel_segment_task()

    @property
    def _needs_every_frame(self) -> bool:
        return False

    @property
    def _needs_silence(self) -> bool:
        # The audio kept from before speech, which opens each segment, comes
        # from the silence.
        return True

    @property
    def wants_wav_segments(self) -> bool:
        """Whether segments are passed to :meth:`run_stt` as a WAV container.

        Returns True (the default) for cloud providers whose upload APIs expect
        a WAV file. Local models that read the buffer as raw 16-bit PCM override
        this to return False; otherwise they would misinterpret the 44-byte WAV
        header as audio samples.
        """
        return True

    @property
    def segment_sample_rate(self) -> int:
        """The sample rate of the segments passed to :meth:`run_stt`.

        Defaults to the service's input sample rate. Local models that read a
        fixed rate override this to receive their segments at that rate.
        """
        return self.sample_rate

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        """Push a frame, marking a TranscriptionFrame finalized when its segment is the latest.

        Once the user speaks again, the transcript of an earlier segment covers
        only the words before they resumed, so it isn't finalized, the same way
        :class:`STTService` drops a pending finalize when the user starts
        speaking. When a segment's transcript arrives as several diarized
        TranscriptionFrames (one per speaker run), only the last one can be.

        Args:
            frame: The frame to push.
            direction: The direction of frame flow in the pipeline.
        """
        if isinstance(frame, TranscriptionFrame):
            frame.finalized = (
                self._transcribing_segment == self._segment_count
                and not self._segment_has_more_transcripts
            )
        await super().push_frame(frame, direction)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process frames, handling VAD events and audio segmentation."""
        await super().process_frame(frame, direction)

        if isinstance(frame, VADUserStartedSpeakingFrame):
            await self._handle_user_started_speaking(frame)
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            await self._handle_user_stopped_speaking(frame)

    async def _handle_user_started_speaking(self, frame: VADUserStartedSpeakingFrame):
        self._speech_buffer.start()
        self._segment_count += 1

    async def _handle_audio_gap(self):
        """Drop the audio kept from before speech when audio stops reaching the service."""
        await super()._handle_audio_gap()
        # Outside a segment, the buffer holds the audio from before speech, which
        # would open the next segment: a turn spoken entirely while muted would
        # still be transcribed. A segment already under way keeps what was said
        # before the gap.
        if not self._speech_buffer.speaking:
            self._speech_buffer.stop()

    async def _handle_user_stopped_speaking(self, frame: VADUserStoppedSpeakingFrame):
        segment = self._speech_buffer.stop()

        # No audio was kept, e.g. the whole turn was spoken while muted. The
        # trailing silence alone is nothing to transcribe, and with no segment
        # queued for this turn, the one before it is still the latest.
        if not segment:
            self._segment_count -= 1
            return

        # A service that can no longer work can't transcribe this segment.
        if not self.is_usable:
            return

        pcm = segment + self._trailing_silence()

        # The padded segment is what the provider receives, so it is what
        # usage measures. Usage is reported before transcription so tracing
        # can attach it to the STT span the resulting TranscriptionFrame closes.
        self._record_stt_audio_usage(pcm)
        await self.emit_stt_usage_metrics()

        pcm = await self._segment_resampler.resample(
            pcm, self.sample_rate, self.segment_sample_rate
        )

        if self.wants_wav_segments:
            audio = pcm_to_wav(pcm, self.segment_sample_rate)
        else:
            # Local models read the buffer as raw 16-bit PCM; wrapping it in a
            # WAV container would make them misread the 44-byte header as audio.
            audio = pcm

        await self._segment_queue.put((audio, self._segment_count))

    async def _segment_task_handler(self):
        """Transcribe queued segments one at a time, in order, until told to finish."""
        running = True
        while running:
            segment = await self._segment_queue.get()
            running = segment is not None
            if segment:
                audio, self._transcribing_segment = segment
                try:
                    await self._push_segment_frames(audio)
                except Exception as e:
                    await self.push_error(f"{self}: transcription failed: {e}", exception=e)

    async def _push_segment_frames(self, audio: bytes):
        """Transcribe one segment and push the frames ``run_stt`` yields, in order.

        A diarized transcription frame (one with a ``speaker``) is held
        until the next frame arrives, so that only the last of a segment's
        speaker runs is finalized. Any other frame is pushed as soon as it is
        yielded.
        """
        held: TranscriptionFrame | None = None
        async for frame in self.run_stt(audio):
            if not frame:
                continue
            if held is not None:
                self._segment_has_more_transcripts = isinstance(frame, TranscriptionFrame)
                try:
                    await self.push_frame(held)
                finally:
                    self._segment_has_more_transcripts = False
                held = None
            if isinstance(frame, TranscriptionFrame) and frame.speaker is not None:
                held = frame
            elif isinstance(frame, ErrorFrame):
                await self.push_error_frame(frame)
            else:
                await self.push_frame(frame)
        if held is not None:
            await self.push_frame(held)

    async def _cancel_segment_task(self):
        if self._segment_task is not None:
            await self.cancel_task(self._segment_task)
            self._segment_task = None

    def _trailing_silence(self) -> bytes:
        """Silence appended to a segment, as 16-bit mono PCM at the service sample rate."""
        num_samples = max(0, int(self.sample_rate * self._trailing_silence_secs))
        return bytes(num_samples * 2)

    async def process_audio_frame(self, frame: InputAudioRawFrame, direction: FrameDirection):
        """Process audio frames by buffering them for segmented transcription.

        Continuously buffers audio, growing the buffer while user is speaking and
        maintaining a small buffer when not speaking to account for VAD delay.

        If the service is muted, the frame is dropped. If the frame has a
        user_id, it is stored for later use in transcription.

        Args:
            frame: The audio frame to process.
            direction: The direction of frame processing.
        """
        if self._muted:
            return

        # UserAudioRawFrame contains a user_id (e.g. Daily, Livekit)
        if isinstance(frame, UserAudioRawFrame):
            self._user_id = frame.user_id
        # InputAudioRawFrame does not have a user_id (e.g. SmallWebRTCTransport, websockets)
        else:
            self._user_id = ""

        self._speech_buffer.append(frame.audio)


class WebsocketSTTService(STTService, WebsocketService):
    """Base class for websocket-based STT services.

    Combines STT functionality with websocket connectivity, providing automatic
    error handling, reconnection capabilities, and optional silence-based keepalive.

    The keepalive feature (inherited from STTService) sends silent audio when no
    real audio has been sent for a configurable timeout, preventing servers from
    closing idle connections (e.g. when behind a ServiceSwitcher). Subclasses can
    override ``_send_keepalive()`` to wrap the silence in a service-specific protocol.
    """

    def __init__(
        self,
        *,
        reconnect_on_error: bool = True,
        **kwargs,
    ):
        """Initialize the Websocket STT service.

        Args:
            reconnect_on_error: Whether to automatically reconnect on websocket errors.
            **kwargs: Additional arguments passed to parent classes (including
                keepalive_timeout and keepalive_interval for STTService).
        """
        STTService.__init__(self, **kwargs)
        WebsocketService.__init__(self, reconnect_on_error=reconnect_on_error, **kwargs)

    async def stop(self, frame: EndFrame):
        """Stop the websocket STT service on a graceful end.

        Args:
            frame: The end frame.
        """
        await super().stop(frame)
        await self._disconnect()

    async def cancel(self, frame: CancelFrame):
        """Cancel the websocket STT service immediately.

        Disconnecting here is the prompt teardown: the websocket receive loop
        runs independently and keeps reading transcripts from the provider until
        the socket is closed.

        Args:
            frame: The cancel frame.
        """
        await super().cancel(frame)
        await self._disconnect()

    async def cleanup(self):
        """Release websocket STT resources at teardown."""
        await super().cleanup()
        await self._disconnect()

    async def _connect(self):
        """Connect and start keepalive task if enabled."""
        await super()._connect()
        self._create_keepalive_task()

    async def _disconnect(self):
        """Disconnect and cancel keepalive task."""
        await super()._disconnect()
        await self._cancel_keepalive_task()

    async def _do_reconnect(self):
        """Disconnect and reconnect the websocket.

        Called by ``STTService._reconnect()`` inside the reconnecting guard.
        Tears down the current websocket connection and re-establishes it.
        Keepalive management is handled by ``_connect`` / ``_disconnect``.
        """
        await self._disconnect()
        await self._connect()

    def _is_keepalive_ready(self) -> bool:
        """Check if the websocket is open and ready for keepalive."""
        return self._websocket is not None and self._websocket.state is State.OPEN

    async def _send_keepalive(self, silence: bytes):
        """Send silent audio over the websocket to keep the connection alive.

        The default implementation sends raw PCM bytes directly. Subclasses
        can override this to wrap the silence in a service-specific protocol.

        Args:
            silence: Silent 16-bit mono PCM audio bytes.
        """
        if (
            self._websocket is None
        ):  # should never happen — caller should gate on _is_keepalive_ready()
            return
        await self._websocket.send(silence)
        # Keepalive silence is real audio submitted to the service, so it
        # counts toward usage.
        self._record_stt_audio_usage(silence)

    async def _report_error(self, error: ErrorFrame, force_treat_as_permanent: bool = False):
        await self._call_event_handler("on_connection_error", error.error)
        await self.push_error_frame(error, force_treat_as_permanent=force_treat_as_permanent)
