#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Detection of a phone call put on hold by the other side.

When a caller presses hold, many phone networks and PBXs play a recorded
announcement on a loop, such as "The person you are speaking with has put
your call on hold. Please stay on the line." The STT service transcribes every
repeat, so a bot takes the recording for the user talking: it answers each
repeat, and its user idle timer never fires, so the call can run on for as long
as the hold lasts.

:class:`HoldDetector` keeps the announcement out of the conversation and tells
the bot when a hold starts and ends.
"""

import asyncio
import re
import time
import unicodedata
from collections import deque
from collections.abc import Sequence
from typing import Literal

from loguru import logger

from pipecat.frames.frames import Frame, InterimTranscriptionFrame, TranscriptionFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

#: Phrases of common English hold announcements. Each one alone marks a
#: transcript as part of an announcement. "The person you are" on its own is
#: left out: it is also how voicemail greetings start ("The person you are
#: trying to reach is not available").
DEFAULT_HOLD_PATTERNS: tuple[str, ...] = (
    r"\b(?:put|placed) (?:your|this|the) call on hold\b",
    r"\b(?:your|this|the) call (?:is|has been|was) (?:placed |put )?on hold\b",
    r"\bplaced you on hold\b",
    r"\bthe person you are speaking (?:with|to)\b",
    r"\bstay on the line\b",
)

#: Seconds of transcripts before a hold starts whose words count as part of the
#: announcement. The STT service splits an announcement into pieces, and the
#: first piece ("The person you are") often reaches the conversation before a
#: later piece matches a pattern; this keeps that piece from ending the hold
#: when the loop repeats it.
_LOOKBACK_SECS = 8.0

HoldEndReason = Literal["user_spoke", "announcement_stopped"]


def _words(text: str) -> set[str]:
    """The words of a transcript, lowercased, without punctuation.

    Splits on whitespace rather than on regex word characters, so that words in scripts with
    combining vowel signs, such as Devanagari, stay whole.
    """
    words = set()
    for token in text.lower().split():
        word = "".join(c for c in token if not unicodedata.category(c).startswith(("P", "S")))
        if word:
            words.add(word)
    return words


class HoldDetector(FrameProcessor):
    """Detects a hold announcement and keeps it out of the conversation.

    Place it right after the STT service, after a
    :class:`~pipecat.extensions.voicemail.voicemail_detector.VoicemailDetector`
    if the pipeline has one, and before the user aggregator. It:

    - drops every transcript that matches one of ``patterns``, so the
      announcement never starts a user turn or reaches the LLM;
    - while on hold, also drops interim transcripts and final ones made only
      of words the announcement used, so only new words count as the user
      being back;
    - fires events the bot uses to stay quiet on hold, check that the user is
      back when the announcement stops, and end the call if the hold lasts too
      long.

    Example::

        hold = HoldDetector()

        @hold.event_handler("on_hold_ended")
        async def on_hold_ended(detector, reason):
            if reason == "announcement_stopped":
                # Nobody has spoken yet: ask whether the user is back.
                await detector.push_frame(
                    LLMMessagesAppendFrame(
                        [{"role": "developer", "content": "Ask if they are back."}],
                        run_llm=True,
                    )
                )

        @user_aggregator.event_handler("on_user_turn_idle")
        async def on_user_turn_idle(aggregator):
            if hold.on_hold:
                return  # no "are you still there?" into the hold announcement

        pipeline = Pipeline([transport.input(), stt, hold, user_aggregator, ...])

    Announcements in other languages need their own patterns, for example::

        HoldDetector(patterns=[*DEFAULT_HOLD_PATTERNS, r"hold पर रखा है", r"line पर बने रहें"])

    Event handlers available:

    - on_hold_started: The first announcement of a hold was heard.
    - on_hold_ended: The hold is over. The handler receives the reason:
      ``"user_spoke"`` (their transcript goes on to the user aggregator) or
      ``"announcement_stopped"`` (no announcement for ``hold_ended_secs``,
      nobody has spoken yet).
    - on_hold_timeout: The call has been on hold for ``max_hold_secs``. Later
      announcements are still dropped, but never start another hold.
    """

    def __init__(
        self,
        *,
        patterns: Sequence[str] | None = None,
        hold_ended_secs: float = 15.0,
        max_hold_secs: float | None = 90.0,
        **kwargs,
    ):
        """Initialize the hold detector.

        Args:
            patterns: Regular expressions, matched case-insensitively against
                each transcript, any of which marks it as part of a hold
                announcement. Defaults to :data:`DEFAULT_HOLD_PATTERNS`.
            hold_ended_secs: Seconds without an announcement after which the
                hold is over. Longer than the gap between two repeats of the
                announcement.
            max_hold_secs: Seconds on hold after which ``on_hold_timeout``
                fires. None to wait for as long as the hold lasts.
            **kwargs: Additional arguments passed to the parent class.
        """
        super().__init__(**kwargs)
        self._patterns = [re.compile(p, re.IGNORECASE) for p in (patterns or DEFAULT_HOLD_PATTERNS)]
        self._hold_ended_secs = hold_ended_secs
        self._max_hold_secs = max_hold_secs

        self._on_hold = False
        # Set once a hold timed out: later announcements are still dropped,
        # but never start a new hold.
        self._closed = False
        self._hold_started_at = 0.0
        self._lines_dropped = 0
        # Words the current hold's announcement used, and recent final
        # transcripts that may be its first piece.
        self._announcement_words: set[str] = set()
        self._recent: deque[tuple[float, str]] = deque(maxlen=20)

        self._ended_task: asyncio.Task | None = None
        self._timeout_task: asyncio.Task | None = None

        self._register_event_handler("on_hold_started")
        self._register_event_handler("on_hold_ended")
        self._register_event_handler("on_hold_timeout")

    @property
    def on_hold(self) -> bool:
        """Whether the call is on hold."""
        return self._on_hold

    async def cleanup(self):
        """Clean up the processor."""
        await super().cleanup()
        await self._cancel_timers()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Drop the announcement's transcripts and track the hold.

        Args:
            frame: The frame to process.
            direction: The direction of frame flow in the pipeline.
        """
        await super().process_frame(frame, direction)

        if direction == FrameDirection.DOWNSTREAM and isinstance(
            frame, (TranscriptionFrame, InterimTranscriptionFrame)
        ):
            if await self._drop_transcription(frame):
                return

        await self.push_frame(frame, direction)

    async def _drop_transcription(
        self, frame: TranscriptionFrame | InterimTranscriptionFrame
    ) -> bool:
        """Track the hold from a transcript; whether to drop it."""
        text = frame.text or ""
        now = time.monotonic()
        final = isinstance(frame, TranscriptionFrame)

        if any(p.search(text) for p in self._patterns):
            await self._announcement_heard(text, now, final)
            return True

        if not self._on_hold:
            if final:
                self._recent.append((now, text))
            return False

        # On hold: wait for a final transcript before deciding the user is back.
        if not final:
            return True
        words = _words(text)
        if not words:
            return True  # no words at all: noise
        if words <= self._announcement_words:
            # Another piece of the announcement.
            await self._announcement_heard(text, now, final)
            return True
        await self._end_hold("user_spoke")
        return False

    async def _announcement_heard(self, text: str, now: float, final: bool):
        """Count an announcement line; start a hold at the first one."""
        self._lines_dropped += 1
        if final:
            # Interim transcripts end in half words, so only final ones count.
            self._announcement_words |= _words(text)
        if self._closed:
            return
        if not self._on_hold:
            self._on_hold = True
            self._hold_started_at = now
            # The announcement's first piece may have passed already.
            for heard_at, recent_text in self._recent:
                if now - heard_at <= _LOOKBACK_SECS:
                    self._announcement_words |= _words(recent_text)
            self._recent.clear()
            logger.info(f"{self}: hold announcement heard, the call is on hold")
            if self._max_hold_secs:
                self._timeout_task = self.create_task(self._time_out_after(self._max_hold_secs))
            await self._restart_ended_timer()
            await self._call_event_handler("on_hold_started")
        else:
            logger.debug(f"{self}: dropped hold announcement {text!r}")
            await self._restart_ended_timer()

    async def _end_hold(self, reason: HoldEndReason):
        """Leave the hold and tell the bot why."""
        logger.info(
            f"{self}: off hold ({reason}) after {time.monotonic() - self._hold_started_at:.0f}s, "
            f"{self._lines_dropped} announcement lines dropped"
        )
        self._reset_hold()
        await self._cancel_timers()
        await self._call_event_handler("on_hold_ended", reason)

    def _reset_hold(self):
        self._on_hold = False
        self._lines_dropped = 0
        self._announcement_words = set()

    async def _restart_ended_timer(self):
        if self._ended_task:
            await self.cancel_task(self._ended_task)
        self._ended_task = self.create_task(self._end_after_quiet())

    async def _end_after_quiet(self):
        await asyncio.sleep(self._hold_ended_secs)
        # This task is ending: keep _end_hold from cancelling it.
        self._ended_task = None
        await self._end_hold("announcement_stopped")

    async def _time_out_after(self, secs: float):
        await asyncio.sleep(secs)
        logger.info(f"{self}: on hold for {secs:.0f}s, timing out")
        self._timeout_task = None
        self._closed = True
        self._reset_hold()
        await self._cancel_timers()
        await self._call_event_handler("on_hold_timeout")

    async def _cancel_timers(self):
        if self._ended_task:
            await self.cancel_task(self._ended_task)
            self._ended_task = None
        if self._timeout_task:
            await self.cancel_task(self._timeout_task)
            self._timeout_task = None
