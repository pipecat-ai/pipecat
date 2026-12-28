#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Playback tracking for Soniox Omnio's outputs.

Omnio records what the user heard of each output from the client's
``position`` reports, and ends its turn only on the output's final report
(``done``). The pipeline can't tell when audio reaches the listener, so the
tracker runs a clock from the moment the output transport starts writing an
output, and reports a little less than that clock to allow for the delay
between the transport and the listener's ear.
"""

from collections.abc import Callable
from dataclasses import dataclass

REPORT_INTERVAL_SECS = 0.25
# How long a new output's audio waits for the transport to start writing it
# before its clock starts anyway. Starting late under-reports, the safe side.
CLOCK_START_TIMEOUT_SECS = 1.0


@dataclass
class PositionReport:
    """One ``position`` report to send.

    Parameters:
        output_index: The output reported on.
        played_s: Seconds of the output the user has heard.
        done: Whether this is the output's final report.
    """

    output_index: int
    played_s: float
    done: bool


@dataclass
class _Output:
    """The tracker's view of one output.

    Parameters:
        index: The output's index.
        pushed_s: Seconds of audio pushed into the pipeline.
        played_s: Seconds played, by the clock.
        ended: Whether all its audio was pushed.
        clock_started: Whether its clock is running.
        reported_s: The last position reported.
    """

    index: int
    pushed_s: float = 0.0
    played_s: float = 0.0
    ended: bool = False
    clock_started: bool = False
    reported_s: float = 0.0


# TODO: Drive the tracker from playback marks through the output transport once Pipecat has them.
class PlaybackTracker:
    """Turns the pipeline's playback of Omnio's outputs into position reports.

    Outputs play one at a time, in the order they start. Each output gets
    exactly one final report: when it has played out, or when it is cancelled.

    The clock of an output starts when the transport starts writing it, or
    :data:`CLOCK_START_TIMEOUT_SECS` after its first audio if that never
    happens, and runs while the output has audio left to play. An output
    plays out when it has ended and the clock has played all its audio; its
    final report follows ``playout_delay_secs`` later.
    """

    def __init__(self, *, playout_delay_secs: float, clock: Callable[[], float]):
        """Initialize the tracker.

        Args:
            playout_delay_secs: Delay between the output transport and the
                listener's ear, subtracted from every report.
            clock: Monotonic time in seconds.
        """
        self._delay = playout_delay_secs
        self._clock = clock
        # Started outputs that haven't finished, in start order; the head plays.
        self._queue: list[_Output] = []
        # Outputs whose final report is sent or pending.
        self._finished: set[int] = set()
        # (output_index, played_s, due) of final reports waiting for the playout delay.
        self._pending_done: list[tuple[int, float, float]] = []
        self._running = False
        self._clock_at = 0.0
        self._waiting_since: float | None = None
        self._bot_speaking = False

    def start_output(self, output_index: int):
        """Track a new output, queued behind any output still playing."""
        if output_index in self._finished or self._find(output_index):
            return
        self._queue.append(_Output(output_index))

    def add_audio(self, output_index: int, duration_secs: float):
        """Count audio of an output pushed into the pipeline.

        Audio of an output that isn't playing, or has ended, is ignored.
        """
        now = self._advance()
        head = self._queue[0] if self._queue else None
        if not head or head.index != output_index or head.ended:
            return
        head.pushed_s += duration_secs
        if self._running:
            return
        # A transport writes new audio at once when the clock stopped only
        # because the audio ran out, or while it still speaks the previous
        # output, for which it signals no new start.
        if head.clock_started or self._bot_speaking:
            self._start_clock(now)
        elif self._waiting_since is None:
            self._waiting_since = now

    def end_output(self, output_index: int):
        """Mark that an output has no more audio."""
        self._advance()
        output = self._find(output_index)
        if output:
            output.ended = True
            self._advance()

    def on_bot_started_speaking(self):
        """Start the clock of the playing output: the transport began writing it."""
        self._bot_speaking = True
        now = self._advance()
        if not self._running and self._queue and not self._queue[0].clock_started:
            self._start_clock(now)

    def on_bot_stopped_speaking(self):
        """Note that the transport stopped writing audio."""
        self._bot_speaking = False

    def cancel_output(self, output_index: int) -> PositionReport | None:
        """Stop an output and return its final report, unless it already had one."""
        self._advance()
        if output_index in self._finished:
            return None
        self._finished.add(output_index)
        output = self._find(output_index)
        if not output:
            return PositionReport(output_index, 0.0, True)
        if output is self._queue[0]:
            self._running = False
            self._waiting_since = None
            # Cancelling the playing output flushes it from the transport.
            self._bot_speaking = False
        self._queue.remove(output)
        return PositionReport(output_index, max(0.0, output.played_s - self._delay), True)

    def poll(self) -> list[PositionReport]:
        """Return the reports due now: progress of the playing output, and final reports."""
        now = self._advance()
        reports = [
            PositionReport(i, played, True) for i, played, due in self._pending_done if due <= now
        ]
        self._pending_done = [d for d in self._pending_done if d[2] > now]
        if self._queue:
            head = self._queue[0]
            played = max(0.0, head.played_s - self._delay)
            if played - head.reported_s >= REPORT_INTERVAL_SECS:
                head.reported_s = played
                reports.append(PositionReport(head.index, played, False))
        return reports

    def is_played_out(self, output_index: int) -> bool:
        """Whether an output has played to its end or been cancelled, so the next one may start."""
        self._advance()
        return output_index in self._finished

    def _find(self, output_index: int) -> _Output | None:
        return next((o for o in self._queue if o.index == output_index), None)

    def _start_clock(self, at: float):
        self._running = True
        self._clock_at = at
        self._waiting_since = None
        self._queue[0].clock_started = True

    def _advance(self) -> float:
        """Play the queue up to now, finishing each output that plays out, and return now."""
        now = self._clock()
        if (
            not self._running
            and self._waiting_since is not None
            and now - self._waiting_since >= CLOCK_START_TIMEOUT_SECS
        ):
            self._start_clock(self._waiting_since + CLOCK_START_TIMEOUT_SECS)
        available = now - self._clock_at if self._running else 0.0
        self._clock_at = now
        while self._queue:
            head = self._queue[0]
            remaining = head.pushed_s - head.played_s
            if available < remaining:
                head.played_s += available
                break
            head.played_s = head.pushed_s
            available -= remaining
            if not head.ended:
                self._running = False
                break
            self._queue.pop(0)
            self._finished.add(head.index)
            # The last sample needs the playout delay to reach the listener.
            self._pending_done.append((head.index, head.pushed_s, now - available + self._delay))
            # The next output's clock waits for the transport to start writing it.
            self._running = False
            self._waiting_since = None
            available = 0.0
        return now
