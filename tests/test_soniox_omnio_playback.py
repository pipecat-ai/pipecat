#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the Soniox Omnio playback tracker, driven by a fake clock.

Times and durations are multiples of 1/8 s, so the arithmetic is exact.
"""

import pytest

from pipecat.services.soniox.omnio.playback import (
    CLOCK_START_TIMEOUT_SECS,
    REPORT_INTERVAL_SECS,
    PlaybackTracker,
    PositionReport,
)

DELAY = 0.25


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def tracker(clock) -> PlaybackTracker:
    return PlaybackTracker(playout_delay_secs=DELAY, clock=clock)


def _poll_every_tick(tracker, clock, until):
    reports = []
    while clock.now < until:
        clock.now += REPORT_INTERVAL_SECS / 2
        reports += tracker.poll()
    return reports


def test_clock_waits_for_bot_started_and_reports_every_interval_minus_delay(tracker, clock):
    tracker.start_output(0)
    tracker.add_audio(0, 2.0)
    clock.now = 0.5
    assert tracker.poll() == []

    tracker.on_bot_started_speaking()
    reports = _poll_every_tick(tracker, clock, until=1.5)

    assert reports == [
        PositionReport(0, 0.25, False),
        PositionReport(0, 0.5, False),
        PositionReport(0, 0.75, False),
    ]


def test_clock_starts_after_timeout_without_bot_started(tracker, clock):
    tracker.start_output(0)
    tracker.add_audio(0, 2.0)
    clock.now = CLOCK_START_TIMEOUT_SECS - 0.125
    assert tracker.poll() == []

    clock.now = CLOCK_START_TIMEOUT_SECS + 0.5

    assert tracker.poll() == [PositionReport(0, 0.25, False)]


def test_done_only_after_end_all_played_and_delay(tracker, clock):
    tracker.start_output(0)
    tracker.add_audio(0, 1.0)
    tracker.on_bot_started_speaking()

    clock.now = 2.0
    assert not tracker.is_played_out(0)
    assert all(not r.done for r in tracker.poll())

    tracker.end_output(0)
    assert tracker.is_played_out(0)
    clock.now = 2.0 + DELAY - 0.125
    assert tracker.poll() == []

    clock.now = 2.0 + DELAY
    assert tracker.poll() == [PositionReport(0, 1.0, True)]


def test_done_exactly_once_with_all_pushed_audio(tracker, clock):
    tracker.start_output(0)
    tracker.add_audio(0, 0.5)
    tracker.add_audio(0, 0.5)
    tracker.end_output(0)
    tracker.on_bot_started_speaking()

    reports = _poll_every_tick(tracker, clock, until=3.0)

    done = [r for r in reports if r.done]
    assert done == [PositionReport(0, 1.0, True)]
    assert reports[-1] == done[0]
    assert tracker.cancel_output(0) is None


def test_back_to_back_outputs_play_in_turn(tracker, clock):
    tracker.start_output(0)
    tracker.start_output(1)
    tracker.add_audio(0, 1.0)
    tracker.end_output(0)
    tracker.on_bot_started_speaking()

    clock.now = 1.0
    assert tracker.is_played_out(0)
    tracker.add_audio(1, 1.0)
    tracker.end_output(1)
    clock.now = 1.125
    tracker.on_bot_started_speaking()

    reports = _poll_every_tick(tracker, clock, until=3.0)

    assert [r for r in reports if r.done] == [
        PositionReport(0, 1.0, True),
        PositionReport(1, 1.0, True),
    ]
    progress = [r for r in reports if not r.done and r.output_index == 1]
    assert progress[0] == PositionReport(1, 0.25, False)
    assert tracker.is_played_out(1)


def test_audio_of_an_output_that_is_not_playing_is_dropped(tracker, clock):
    tracker.start_output(0)
    tracker.start_output(1)
    tracker.add_audio(1, 5.0)
    tracker.add_audio(0, 1.0)
    tracker.end_output(0)
    tracker.on_bot_started_speaking()
    clock.now = 1.0
    tracker.end_output(1)

    assert tracker.is_played_out(1)


def test_cancel_reports_played_minus_delay_then_next_waits_for_bot_started(tracker, clock):
    tracker.start_output(0)
    tracker.start_output(1)
    tracker.add_audio(0, 2.0)
    tracker.on_bot_started_speaking()
    clock.now = 1.0

    assert tracker.cancel_output(0) == PositionReport(0, 1.0 - DELAY, True)
    assert tracker.is_played_out(0)

    tracker.add_audio(1, 1.0)
    clock.now = 1.5
    assert tracker.poll() == []
    tracker.on_bot_started_speaking()
    clock.now = 2.0
    assert tracker.poll() == [PositionReport(1, 0.25, False)]


def test_cancel_of_a_queued_or_unknown_output_reports_zero(tracker, clock):
    tracker.start_output(0)
    tracker.start_output(1)
    tracker.add_audio(0, 2.0)
    tracker.on_bot_started_speaking()
    clock.now = 1.0

    assert tracker.cancel_output(1) == PositionReport(1, 0.0, True)
    assert tracker.cancel_output(7) == PositionReport(7, 0.0, True)
    assert tracker.cancel_output(7) is None
    assert tracker.poll() == [PositionReport(0, 1.0 - DELAY, False)]


def test_cancel_before_any_play_reports_zero(tracker, clock):
    tracker.start_output(0)
    tracker.add_audio(0, 2.0)
    tracker.on_bot_started_speaking()
    clock.now = 0.125

    assert tracker.cancel_output(0) == PositionReport(0, 0.0, True)


def test_cancel_after_done_reports_nothing(tracker, clock):
    tracker.start_output(0)
    tracker.add_audio(0, 1.0)
    tracker.end_output(0)
    tracker.on_bot_started_speaking()
    clock.now = 2.0
    assert tracker.poll() == [PositionReport(0, 1.0, True)]

    assert tracker.cancel_output(0) is None
    assert tracker.poll() == []


def test_cancel_during_pending_done_reports_nothing_and_done_still_fires(tracker, clock):
    tracker.start_output(0)
    tracker.add_audio(0, 1.0)
    tracker.end_output(0)
    tracker.on_bot_started_speaking()
    clock.now = 1.125

    assert tracker.cancel_output(0) is None
    assert tracker.poll() == []

    clock.now = 1.0 + DELAY
    assert tracker.poll() == [PositionReport(0, 1.0, True)]


def test_starvation_pauses_the_clock_and_the_next_push_resumes_it(tracker, clock):
    tracker.start_output(0)
    tracker.add_audio(0, 0.5)
    tracker.on_bot_started_speaking()

    clock.now = 2.0
    assert tracker.poll() == [PositionReport(0, 0.5 - DELAY, False)]
    assert not tracker.is_played_out(0)

    tracker.add_audio(0, 1.0)
    clock.now = 2.5
    assert tracker.poll() == [PositionReport(0, 1.0 - DELAY, False)]

    tracker.end_output(0)
    clock.now = 3.0 + DELAY - 0.125
    assert tracker.poll() == []
    clock.now = 3.0 + DELAY
    assert tracker.poll() == [PositionReport(0, 1.5, True)]


def test_end_after_starvation_plays_out_at_the_end(tracker, clock):
    tracker.start_output(0)
    tracker.add_audio(0, 0.5)
    tracker.on_bot_started_speaking()
    clock.now = 2.0
    tracker.end_output(0)

    clock.now = 2.0 + DELAY
    assert tracker.poll() == [PositionReport(0, 0.5, True)]


def test_reports_never_go_back(tracker, clock):
    tracker.start_output(0)
    tracker.add_audio(0, 1.0)
    tracker.on_bot_started_speaking()
    reports = _poll_every_tick(tracker, clock, until=1.5)
    tracker.add_audio(0, 1.0)
    tracker.end_output(0)
    reports += _poll_every_tick(tracker, clock, until=4.0)

    played = [r.played_s for r in reports]
    assert played == sorted(played)
    assert reports[-1] == PositionReport(0, 2.0, True)


def test_output_after_another_starts_its_clock_while_the_bot_still_speaks(tracker, clock):
    tracker.start_output(0)
    tracker.add_audio(0, 0.5)
    tracker.end_output(0)
    tracker.on_bot_started_speaking()
    _poll_every_tick(tracker, clock, until=0.5)
    assert tracker.is_played_out(0)

    tracker.start_output(1)
    tracker.add_audio(1, 0.5)
    tracker.end_output(1)
    reports = _poll_every_tick(tracker, clock, until=1.25)

    assert PositionReport(1, 0.5, True) in reports
    assert clock.now - 0.5 < CLOCK_START_TIMEOUT_SECS


def test_output_after_the_bot_stopped_waits_for_bot_started(tracker, clock):
    tracker.start_output(0)
    tracker.add_audio(0, 0.5)
    tracker.end_output(0)
    tracker.on_bot_started_speaking()
    _poll_every_tick(tracker, clock, until=1.0)
    tracker.on_bot_stopped_speaking()

    tracker.start_output(1)
    tracker.add_audio(1, 0.5)
    clock.now = 1.5
    assert tracker.poll() == []
    tracker.on_bot_started_speaking()
    assert _poll_every_tick(tracker, clock, until=2.0)[0] == PositionReport(1, 0.25, False)
