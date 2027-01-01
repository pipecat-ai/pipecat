#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Scripted STT, LLM, and TTS services for offline testing and bug reports.

These services subclass :class:`~pipecat.services.stt_service.SegmentedSTTService`,
:class:`~pipecat.services.llm_service.LLMService`, and
:class:`~pipecat.services.tts_service.TTSService` so they follow the same frame
contracts as real services without requiring network access or API keys.
"""

import copy
from collections.abc import AsyncGenerator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from pipecat.frames.frames import (
    Frame,
    FunctionCallFromLLM,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import LLMService
from pipecat.services.settings import LLMSettings, STTSettings, TTSSettings
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.services.tts_service import TTSService
from pipecat.utils.text.word_count import count_spoken_words
from pipecat.utils.time import time_now_iso8601


@dataclass
class FunctionCall:
    """A scripted function call emitted by :class:`ScriptedLLMService`.

    Parameters:
        name: Name of the function to call.
        arguments: Arguments mapping passed to the function handler.
        tool_call_id: Optional tool call ID. Generated deterministically if omitted.
    """

    name: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    tool_call_id: str | None = None


ScriptedLLMReply = str | FunctionCall | Sequence[str | FunctionCall]


class ScriptedSTTService(SegmentedSTTService):
    """STT service that emits scripted transcripts, one per speech segment.

    Subclasses :class:`~pipecat.services.stt_service.SegmentedSTTService`, so it
    follows the real segmented STT lifecycle: mute handling, participant
    ``user_id`` propagation, ``finalized`` marking, and text transforms all run
    through the base class.

    Example::

        stt = ScriptedSTTService(transcripts=["What is the weather in Paris?"])
    """

    def __init__(
        self,
        transcripts: Sequence[str] = (),
        *,
        sample_rate: int | None = None,
        trailing_silence_secs: float = 0.0,
        ttfs_p99_latency: float = 0.0,
        settings: STTSettings | None = None,
        **kwargs,
    ):
        """Initialize the scripted STT service.

        Args:
            transcripts: Transcripts to yield in order, one per speech segment.
                Empty strings produce no frame. Once exhausted, additional
                segments yield nothing.
            sample_rate: Optional input sample rate in Hz. Defaults to the
                pipeline's ``audio_in_sample_rate``.
            trailing_silence_secs: Seconds of silence appended to each buffered
                segment before :meth:`run_stt`. Defaults to 0.0.
            ttfs_p99_latency: P99 speech-end-to-final-transcript latency in
                seconds advertised in ``STTMetadataFrame``. Defaults to 0.0.
            settings: Optional STT settings store. Defaults to
                ``STTSettings(model="scripted", language=None)``.
            **kwargs: Additional arguments passed to
                :class:`~pipecat.services.stt_service.SegmentedSTTService`.
        """
        super().__init__(
            sample_rate=sample_rate,
            trailing_silence_secs=trailing_silence_secs,
            ttfs_p99_latency=ttfs_p99_latency,
            settings=settings or STTSettings(model="scripted", language=None),
            **kwargs,
        )
        self._transcripts: list[str] = list(transcripts)
        self._transcript_index = 0

    @property
    def wants_wav_segments(self) -> bool:
        """Return False so segments are passed as raw PCM without a WAV header.

        Returns:
            Always False.
        """
        return False

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        """Yield the next scripted transcript for a speech segment.

        Args:
            audio: Raw PCM audio bytes for the speech segment (unused).

        Yields:
            A :class:`~pipecat.frames.frames.TranscriptionFrame` when a
            non-empty transcript remains in the script.
        """
        if self._transcript_index >= len(self._transcripts):
            return
        transcript = self._transcripts[self._transcript_index]
        self._transcript_index += 1
        if not transcript:
            return
        language = (
            self._frame_language(self._settings.language)
            if isinstance(self._settings.language, str)
            else None
        )
        yield TranscriptionFrame(
            text=transcript,
            user_id=self._user_id,
            timestamp=time_now_iso8601(),
            language=language,
        )


class ScriptedLLMService(LLMService):
    """LLM service that plays back scripted text and function-call replies.

    Each incoming :class:`~pipecat.frames.frames.LLMContextFrame` consumes one
    entry from ``replies`` and wraps its output in
    ``LLMFullResponseStartFrame`` and ``LLMFullResponseEndFrame``. Function
    calls run through :meth:`LLMService.run_function_calls`, so registered
    handlers, start/in-progress/result frames, and grouping all behave as in a
    real LLM service.

    Each reply entry may be:

    - A ``str`` pushed via ``_push_llm_text`` (an empty string emits only start
      and end frames).
    - A :class:`FunctionCall` executed via ``run_function_calls``.
    - A sequence of ``str`` and :class:`FunctionCall` items emitted in a single
      turn (text items are pushed first, and all function calls are run as one
      batch).

    Example::

        llm = ScriptedLLMService(
            replies=[
                FunctionCall("get_weather", {"city": "Paris"}),
                "It's sunny in Paris.",
            ]
        )
    """

    def __init__(
        self,
        replies: Sequence[ScriptedLLMReply] = (),
        *,
        settings: LLMSettings | None = None,
        **kwargs,
    ):
        """Initialize the scripted LLM service.

        Args:
            replies: Replies to emit in order, one per inference request. Once
                exhausted, additional requests emit an empty response (start and
                end frames only).
            settings: Optional LLM settings store. Defaults to an
                ``LLMSettings`` instance with ``model="scripted"`` and all other
                fields initialized to ``None``.
            **kwargs: Additional arguments passed to
                :class:`~pipecat.services.llm_service.LLMService`.
        """
        super().__init__(
            settings=settings
            or LLMSettings(
                model="scripted",
                system_instruction=None,
                temperature=None,
                max_tokens=None,
                top_p=None,
                top_k=None,
                frequency_penalty=None,
                presence_penalty=None,
                seed=None,
                filter_incomplete_user_turns=None,
                user_turn_completion_config=None,
            ),
            **kwargs,
        )
        self._replies: list[ScriptedLLMReply] = list(replies)
        self._reply_index = 0
        self._call_counter = 0
        self.contexts: list[list[Any]] = []

    def _next_reply(self) -> ScriptedLLMReply | None:
        if self._reply_index >= len(self._replies):
            return None
        reply = self._replies[self._reply_index]
        self._reply_index += 1
        return reply

    def _next_tool_call_id(self) -> str:
        self._call_counter += 1
        return f"call_{self._call_counter}"

    def _record_context(self, context: LLMContext) -> None:
        self.contexts.append(copy.deepcopy(list(context.get_messages())))

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process incoming frames, responding to ``LLMContextFrame`` from the script.

        Args:
            frame: The incoming frame.
            direction: Direction the frame is traveling.
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMContextFrame):
            await self._process_context(frame.context)
        else:
            await self.push_frame(frame, direction)

    async def _process_context(self, context: LLMContext) -> None:
        self._record_context(context)
        reply = self._next_reply()

        if reply is None:
            items: Sequence[str | FunctionCall] = ()
        elif isinstance(reply, (str, FunctionCall)):
            items = (reply,)
        else:
            items = reply

        calls: list[FunctionCallFromLLM] = []
        await self.push_frame(LLMFullResponseStartFrame())
        for item in items:
            if isinstance(item, str):
                if item:
                    await self._push_llm_text(item)
            else:
                calls.append(
                    FunctionCallFromLLM(
                        function_name=item.name,
                        tool_call_id=item.tool_call_id or self._next_tool_call_id(),
                        arguments=dict(item.arguments),
                        context=context,
                    )
                )
        if calls:
            await self.run_function_calls(calls)
        await self.push_frame(LLMFullResponseEndFrame())

    async def run_inference(
        self,
        context: LLMContext,
        max_tokens: int | None = None,
        system_instruction: str | None = None,
        response_schema: dict[str, Any] | None = None,
    ) -> str | None:
        """Consume the next scripted reply for an out-of-band inference call.

        Args:
            context: The LLM context containing conversation history.
            max_tokens: Ignored by the scripted service.
            system_instruction: Ignored by the scripted service.
            response_schema: Ignored by the scripted service.

        Returns:
            The scripted reply text, or ``None`` if the script is exhausted or
            the next reply contains only function calls.
        """
        self._record_context(context)
        reply = self._next_reply()
        if isinstance(reply, str):
            return reply
        if isinstance(reply, Sequence):
            text = "".join(item for item in reply if isinstance(item, str))
            return text or None
        return None


class ScriptedTTSService(TTSService):
    """TTS service that generates silence sized to how long the text would take to say.

    Configures ``push_start_frame``, ``push_stop_frames``, and
    ``push_text_frames`` to ``True`` by default and yields 16-bit mono PCM
    silence tagged with the request's ``context_id``, matching the audio-context
    lifecycle of an HTTP-style TTS service without waiting in wall-clock time.

    Example::

        tts = ScriptedTTSService(words_per_minute=150, sample_rate=16000)
    """

    def __init__(
        self,
        *,
        words_per_minute: float = 150.0,
        sample_rate: int | None = None,
        chunk_duration_s: float = 0.02,
        push_start_frame: bool = True,
        push_stop_frames: bool = True,
        push_text_frames: bool = True,
        settings: TTSSettings | None = None,
        **kwargs,
    ):
        """Initialize the scripted TTS service.

        Args:
            words_per_minute: Speaking rate used to compute silence duration
                from ``count_spoken_words(text)``. Must be positive. Defaults
                to 150.0.
            sample_rate: Optional output sample rate in Hz. Defaults to the
                pipeline's ``audio_out_sample_rate``.
            chunk_duration_s: Target duration in seconds of each yielded
                ``TTSAudioRawFrame``. Must be positive. Defaults to 0.02.
            push_start_frame: Whether the base class opens audio contexts and
                emits ``TTSStartedFrame``. Defaults to True.
            push_stop_frames: Whether the base class emits ``TTSStoppedFrame``
                when a context completes. Defaults to True.
            push_text_frames: Whether the base class emits ``TTSTextFrame``
                after synthesis. Defaults to True.
            settings: Optional TTS settings store. Defaults to
                ``TTSSettings(model="scripted", voice="scripted", language=None)``.
            **kwargs: Additional arguments passed to
                :class:`~pipecat.services.tts_service.TTSService`.

        Raises:
            ValueError: If ``words_per_minute`` or ``chunk_duration_s`` is not
                positive.
        """
        if words_per_minute <= 0:
            raise ValueError(f"words_per_minute must be positive, got {words_per_minute}")
        if chunk_duration_s <= 0:
            raise ValueError(f"chunk_duration_s must be positive, got {chunk_duration_s}")
        super().__init__(
            sample_rate=sample_rate,
            push_start_frame=push_start_frame,
            push_stop_frames=push_stop_frames,
            push_text_frames=push_text_frames,
            settings=settings or TTSSettings(model="scripted", voice="scripted", language=None),
            **kwargs,
        )
        self._words_per_minute = words_per_minute
        self._chunk_duration_s = chunk_duration_s
        self.spoken_texts: list[str] = []

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        """Yield silent PCM audio matching the estimated spoken duration of ``text``.

        Args:
            text: Text to synthesize.
            context_id: Audio context ID for the yielded frames.

        Yields:
            :class:`~pipecat.frames.frames.TTSAudioRawFrame` chunks of 16-bit
            mono PCM silence carrying ``context_id``.
        """
        self.spoken_texts.append(text)
        words = count_spoken_words(text)
        duration_s = (words / self._words_per_minute) * 60.0 if words else 0.0
        total_samples = max(1, round(duration_s * self.sample_rate))
        chunk_samples = max(1, round(self._chunk_duration_s * self.sample_rate))

        remaining = total_samples
        while remaining > 0:
            samples = min(remaining, chunk_samples)
            yield TTSAudioRawFrame(
                audio=bytes(samples * 2),
                sample_rate=self.sample_rate,
                num_channels=1,
                context_id=context_id,
            )
            remaining -= samples
