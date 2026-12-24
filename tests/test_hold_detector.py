#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import unittest

from pipecat.extensions.hold.hold_detector import DEFAULT_HOLD_PATTERNS, HoldDetector
from pipecat.frames.frames import InterimTranscriptionFrame, TranscriptionFrame
from pipecat.tests.utils import SleepFrame, run_test

ANNOUNCEMENT = "The person you are speaking with has put your call on hold."
STAY = "Please stay on the line."
# Long enough for a dropped or passed frame to be processed.
SETTLE = 0.1


def _said(text: str) -> TranscriptionFrame:
    return TranscriptionFrame(text=text, user_id="", timestamp="")


def _partial(text: str) -> InterimTranscriptionFrame:
    return InterimTranscriptionFrame(text=text, user_id="", timestamp="")


def _texts(frames) -> list[str]:
    return [
        f.text for f in frames if isinstance(f, (TranscriptionFrame, InterimTranscriptionFrame))
    ]


def _detector(**kwargs) -> tuple[HoldDetector, list]:
    """A detector whose events are recorded in order."""
    detector = HoldDetector(**{"hold_ended_secs": 10.0, **kwargs})
    events: list = []

    @detector.event_handler("on_hold_started")
    async def _on_started(_detector):
        events.append("started")

    @detector.event_handler("on_hold_ended")
    async def _on_ended(_detector, reason):
        events.append(("ended", reason))

    @detector.event_handler("on_hold_timeout")
    async def _on_timeout(_detector):
        events.append("timeout")

    return detector, events


async def _run(detector: HoldDetector, frames: list) -> list[str]:
    """Send the frames with a pause after each; the texts that passed."""
    paced = []
    for frame in frames:
        paced += [frame, SleepFrame(SETTLE)]
    down, _ = await run_test(detector, frames_to_send=paced, start_timeout=5.0)
    return _texts(down)


class TestHoldDetector(unittest.IsolatedAsyncioTestCase):
    async def test_normal_speech_passes_through(self):
        detector, events = _detector()
        passed = await _run(detector, [_partial("Hello"), _said("Hello, who is this?")])
        self.assertEqual(passed, ["Hello", "Hello, who is this?"])
        self.assertEqual(events, [])
        self.assertFalse(detector.on_hold)

    async def test_announcement_is_dropped_and_starts_one_hold(self):
        detector, events = _detector()
        passed = await _run(
            detector, [_partial("has put your call on hold"), _said(ANNOUNCEMENT), _said(STAY)]
        )
        self.assertEqual(passed, [])
        self.assertEqual(events, ["started"])

    async def test_repeats_of_the_loop_stay_in_one_hold(self):
        detector, events = _detector()
        passed = await _run(detector, [_said(ANNOUNCEMENT), _said(STAY)] * 3)
        self.assertEqual(passed, [])
        self.assertEqual(events, ["started"])

    async def test_user_speech_ends_the_hold_and_passes_through(self):
        detector, events = _detector()
        passed = await _run(
            detector,
            [_said(ANNOUNCEMENT), _partial("Hi, I'm"), _said("Hi, I'm back. Sorry about that.")],
        )
        self.assertEqual(passed, ["Hi, I'm back. Sorry about that."])
        self.assertEqual(events, ["started", ("ended", "user_spoke")])
        self.assertFalse(detector.on_hold)

    async def test_a_split_announcement_piece_does_not_end_the_hold(self):
        # The STT service splits the announcement; the first piece matches no
        # pattern, so it passes once, then counts as announcement on repeats.
        detector, events = _detector()
        passed = await _run(
            detector,
            [
                _said("The person you are"),
                _said("speaking with has put your call on hold."),
                _said(STAY),
                _said("The person you are"),
                _said("speaking with has put your call on hold."),
            ],
        )
        self.assertEqual(passed, ["The person you are"])
        self.assertEqual(events, ["started"])
        self.assertTrue(detector.on_hold)

    async def test_the_hold_ends_when_the_announcement_stops(self):
        detector, events = _detector(hold_ended_secs=0.3)
        await _run(detector, [_said(ANNOUNCEMENT), SleepFrame(0.6)])
        self.assertEqual(events, ["started", ("ended", "announcement_stopped")])
        self.assertFalse(detector.on_hold)

    async def test_a_long_hold_times_out_once(self):
        detector, events = _detector(max_hold_secs=0.4)
        passed = await _run(detector, [_said(ANNOUNCEMENT)] * 8)
        self.assertEqual(passed, [])
        self.assertEqual(events, ["started", "timeout"])
        self.assertFalse(detector.on_hold)

    async def test_no_timeout_when_max_hold_is_none(self):
        detector, events = _detector(max_hold_secs=None)
        await _run(detector, [_said(ANNOUNCEMENT)] * 5)
        self.assertEqual(events, ["started"])

    async def test_a_voicemail_greeting_is_not_a_hold(self):
        detector, events = _detector()
        greeting = "The person you are trying to reach is not available."
        passed = await _run(detector, [_said(greeting)])
        self.assertEqual(passed, [greeting])
        self.assertEqual(events, [])

    async def test_custom_patterns_for_another_language(self):
        detector, events = _detector(
            patterns=[*DEFAULT_HOLD_PATTERNS, r"hold पर रखा है", r"line पर बने रहें"]
        )
        passed = await _run(
            detector,
            [
                _said("आप जिस व्यक्ति से बात कर रहे हैं उन्होंने आपके call को hold पर रखा है।"),
                _said("कृपया line पर बने रहें।"),
                _said("हाँ जी, मैं वापस आ गया।"),
            ],
        )
        self.assertEqual(passed, ["हाँ जी, मैं वापस आ गया।"])
        self.assertEqual(events, ["started", ("ended", "user_spoke")])


if __name__ == "__main__":
    unittest.main()
