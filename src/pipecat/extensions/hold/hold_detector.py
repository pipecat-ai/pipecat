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

#: How far back, in seconds, the final transcripts before the first
#: announcement line can be pieces of it, and at most how many of them. The STT
#: service splits an announcement into pieces, and the first pieces ("The
#: person", "you are") often reach the conversation before a later piece
#: matches a pattern.
_LOOKBACK_SECS = 8.0
_LOOKBACK_PIECES = 4

HoldEndReason = Literal["user_spoke", "announcement_stopped"]


def _words(text: str) -> set[str]:
    """The words of a transcript, lowercased, without punctuation.

    Splits on whitespace rather than on regex word characters, so that words in
    scripts with combining vowel signs, such as Devanagari, stay whole.
    """
    words = set()
    for token in text.lower().split():
        word = "".join(c for c in token if not unicodedata.category(c).startswith(("P", "S")))
        if word:
            words.add(word)
    return words


def _strip_end_punctuation(text: str) -> str:
    text = text.rstrip()
    while text and unicodedata.category(text[-1]).startswith("P"):
        text = text[:-1].rstrip()
    return text


class HoldDetector(FrameProcessor):
    """Detects a hold announcement and keeps it out of the conversation.

    Place it right after the STT service, after a
    :class:`~pipecat.extensions.voicemail.voicemail_detector.VoicemailDetector`
    if the pipeline has one, and before the user aggregator. It:

    - drops every transcript that matches one of ``patterns``, so the
      announcement never reaches the LLM;
    - while on hold, drops interim transcripts and final ones made only of
      words the announcement used, so only new words count as the user being
      back;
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

    The detector works on transcripts and leaves audio untouched, so VAD keeps
    running: a segmented STT service keeps its speech boundaries, and a user
    back from the hold reaches every user turn strategy. The announcement's
    audio can still start a VAD-based user turn, which interrupts the bot. To
    start turns only on real speech, have them need a transcript: start them
    with ``MinWordsUserTurnStartStrategy`` or
    ``TranscriptionUserTurnStartStrategy``, or keep the default strategies and
    have them all agree::

        user_params = LLMUserAggregatorParams(
            user_turn_strategies_params=UserTurnStrategiesParams(
                start_mode=StrategyMode.ALL
            ),
        )

    Announcements in other languages need their own patterns, for example::

        HoldDetector(patterns=[*DEFAULT_HOLD_PATTERNS, r"hold पर रखा है", r"line पर बने रहें"])

    Event handlers available:

    - on_hold_started: The first announcement of a hold was heard.
    - on_hold_ended: The hold is over. The handler receives the reason:
      ``"user_spoke"`` (their transcript goes on to the user aggregator) or
      ``"announcement_stopped"`` (no announcement for ``hold_ended_secs``,
      nobody has spoken yet).
    - on_hold_timeout: The call has been on hold for ``max_hold_secs``. The
      announcement is still dropped while it plays, with no further events,
      and a later announcement never starts another hold.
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

        # On hold: between on_hold_started and on_hold_ended or on_hold_timeout.
        self._on_hold = False
        # The announcement is playing: an announcement line was heard less than
        # hold_ended_secs ago. True whenever on hold, and also after a timeout
        # while the announcement goes on.
        self._playing = False
        # Set once a hold timed out: a later announcement never starts a hold.
        self._timed_out = False
        self._hold_started_at = 0.0
        self._lines_dropped = 0
        # Words the playing announcement used, and recent final transcripts
        # that may turn out to be its first piece.
        self._announcement_words: set[str] = set()
        self._recent: deque[tuple[float, str]] = deque(maxlen=20)

        self._quiet_task: asyncio.Task | None = None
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
        await self._cancel(self._take_timers())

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

        if not self._playing:
            if final:
                self._recent.append((now, text))
            return False

        # The announcement is playing: wait for a final transcript before
        # deciding the user is back.
        if not final:
            return True
        words = _words(text)
        if not words:
            return True  # no words at all: noise
        if words <= self._announcement_words:
            # Another piece of the announcement.
            await self._announcement_heard(text, now, final)
            return True
        await self._announcement_over("user_spoke")
        return False

    async def _announcement_heard(self, text: str, now: float, final: bool):
        """Count an announcement line; start a hold at the first one."""
        self._lines_dropped += 1
        if final:
            # Interim transcripts end in half words, so only final ones count.
            self._announcement_words |= _words(text)

        if self._playing:
            logger.debug(f"{self}: dropped hold announcement {text!r}")
            await self._restart_quiet_timer()
            return

        self._playing = True
        self._take_split_pieces(text, now)
        self._recent.clear()
        await self._restart_quiet_timer()
        if self._timed_out:
            return
        self._on_hold = True
        self._hold_started_at = now
        logger.info(f"{self}: hold announcement heard, the call is on hold")
        if self._max_hold_secs is not None:
            self._timeout_task = self.create_task(self._time_out_after(self._max_hold_secs))
        await self._call_event_handler("on_hold_started")

    def _take_split_pieces(self, text: str, now: float):
        """Count as announcement the final transcripts just before its first line.

        Only the words a pattern match covers count, once the pieces are joined
        to each other and to the line: "The person" and "you are" before
        "speaking with has put your call on hold." do, and so do "The person"
        and "you are speaking with" before "has put your call on hold.", since
        "the person you are speaking with" covers them. A piece can't match on
        its own, or it would have been dropped, and only the matched words of a
        piece count, so what the user said before the hold ("Yes.") stays
        theirs, even in the same piece as the announcement's start.
        """
        pieces = [p for heard_at, p in self._recent if now - heard_at <= _LOOKBACK_SECS]
        pieces = pieces[-_LOOKBACK_PIECES:]
        if not pieces:
            return
        # Where each part starts and ends in the joined text; the line is last.
        parts = [_strip_end_punctuation(p) for p in pieces] + [text]
        spans = []
        offset = 0
        for part in parts:
            spans.append((offset, offset + len(part)))
            offset += len(part) + 1
        joined = " ".join(parts)
        matches = [m.span() for p in self._patterns for m in p.finditer(joined)]
        for start, end in spans[:-1]:
            for m_start, m_end in matches:
                # Only the words the match touches, whole: "Yes. The person"
                # teaches "the" and "person", not "yes", and a match that ends
                # inside "rakhen" teaches "rakhen", not "rakh".
                if m_start < end and m_end > start:
                    lo, hi = max(start, m_start), min(end, m_end)
                    while lo > start and not joined[lo - 1].isspace():
                        lo -= 1
                    while hi < end and not joined[hi].isspace():
                        hi += 1
                    self._announcement_words |= _words(joined[lo:hi])

    async def _announcement_over(self, reason: HoldEndReason):
        """The announcement stopped or the user spoke: end the hold, if any."""
        was_on_hold = self._on_hold
        held = time.monotonic() - self._hold_started_at
        lines = self._lines_dropped
        self._on_hold = False
        self._playing = False
        self._lines_dropped = 0
        self._announcement_words = set()
        tasks = self._take_timers()
        if was_on_hold:
            logger.info(
                f"{self}: off hold ({reason}) after {held:.0f}s, {lines} announcement lines dropped"
            )
            await self._call_event_handler("on_hold_ended", reason)
        await self._cancel(tasks)

    async def _restart_quiet_timer(self):
        # The new timer is in place before the old one is awaited, so nothing
        # that runs during the cancellation can lose it.
        old, self._quiet_task = self._quiet_task, self.create_task(self._end_after_quiet())
        if old:
            old.cancel()
            await self.cancel_task(old)

    async def _end_after_quiet(self):
        await asyncio.sleep(self._hold_ended_secs)
        # This task is ending: keep _announcement_over from cancelling it.
        self._quiet_task = None
        await self._announcement_over("announcement_stopped")

    async def _time_out_after(self, secs: float):
        await asyncio.sleep(secs)
        self._timeout_task = None
        logger.info(f"{self}: on hold for {secs:.0f}s, timing out")
        self._timed_out = True
        self._on_hold = False
        # The announcement may go on: it stays dropped until it stops.
        await self._call_event_handler("on_hold_timeout")

    def _take_timers(self) -> list[asyncio.Task]:
        """Clear both timer handles and request both cancellations, before anything awaits.

        A timer that is due can't run while this runs, and once cancelled it
        never does, so a timeout can't follow the hold's end.
        """
        tasks = [t for t in (self._quiet_task, self._timeout_task) if t]
        self._quiet_task = None
        self._timeout_task = None
        for task in tasks:
            task.cancel()
        return tasks

    async def _cancel(self, tasks: list[asyncio.Task]):
        for task in tasks:
            await self.cancel_task(task)
