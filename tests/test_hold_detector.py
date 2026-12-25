#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import unittest

import numpy as np

from pipecat.audio.vad.vad_analyzer import VADAnalyzer, VADParams, VADState
from pipecat.extensions.hold.hold_detector import DEFAULT_HOLD_PATTERNS, HoldDetector
from pipecat.frames.frames import (
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMUserAggregator,
    LLMUserAggregatorParams,
)
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.turns.user_start import VADUserTurnStartStrategy
from pipecat.turns.user_turn_strategies import (
    StrategyMode,
    UserTurnStrategies,
    UserTurnStrategiesParams,
)

ANNOUNCEMENT = "The person you are speaking with has put your call on hold."
STAY = "Please stay on the line."
# Long enough for a dropped or passed frame to be processed.
SETTLE = 0.1


def _said(text: str) -> TranscriptionFrame:
    return TranscriptionFrame(text=text, user_id="", timestamp="")


def _partial(text: str) -> InterimTranscriptionFrame:
    return InterimTranscriptionFrame(text=text, user_id="", timestamp="")


SAMPLE_RATE = 16000
FRAME_MS = 20
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000


def _audio(seconds: float, loud: bool) -> list:
    """Audio at the rate a transport delivers it: one 20 ms frame, then a pause."""
    rng = np.random.default_rng(0)
    frames: list = []
    for _ in range(int(seconds * 1000 / FRAME_MS)):
        pcm = (
            rng.integers(-9000, 9000, FRAME_SAMPLES, dtype=np.int16).tobytes()
            if loud
            else bytes(FRAME_SAMPLES * 2)
        )
        frames += [
            InputAudioRawFrame(audio=pcm, sample_rate=SAMPLE_RATE, num_channels=1),
            SleepFrame(FRAME_MS / 1000),
        ]
    return frames


class _EnergyVAD(VADAnalyzer):
    """VAD driven by frame energy, so loud noise counts as speech."""

    async def analyze_audio(self, buffer: bytes) -> VADState:
        return self._run_analyzer(buffer)

    def num_frames_required(self) -> int:
        return FRAME_SAMPLES

    def voice_confidence(self, buffer: bytes) -> float:
        samples = np.frombuffer(buffer, dtype=np.int16).astype(np.float32)
        rms = float(np.sqrt(np.mean(samples**2))) / 32768.0 if samples.size else 0.0
        return 1.0 if rms > 0.05 else 0.0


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

    async def test_audio_and_voice_activity_pass_during_the_hold(self):
        detector, events = _detector()
        before = InputAudioRawFrame(audio=bytes(640), sample_rate=SAMPLE_RATE, num_channels=1)
        during = InputAudioRawFrame(audio=bytes(640), sample_rate=SAMPLE_RATE, num_channels=1)
        after = InputAudioRawFrame(audio=bytes(640), sample_rate=SAMPLE_RATE, num_channels=1)
        frames = [
            before,
            _said(ANNOUNCEMENT),
            during,
            VADUserStartedSpeakingFrame(),
            VADUserStoppedSpeakingFrame(),
            _said("Hi, I'm back."),
            after,
        ]
        paced = []
        for frame in frames:
            paced += [frame, SleepFrame(SETTLE)]
        down, _ = await run_test(detector, frames_to_send=paced, start_timeout=5.0)
        # VAD keeps running for whatever needs it, such as a segmented STT service.
        audio = [f for f in down if isinstance(f, InputAudioRawFrame)]
        self.assertEqual([f.id for f in audio], [before.id, during.id, after.id])
        self.assertTrue(any(isinstance(f, VADUserStartedSpeakingFrame) for f in down))
        self.assertTrue(any(isinstance(f, VADUserStoppedSpeakingFrame) for f in down))
        self.assertEqual(events, ["started", ("ended", "user_spoke")])

    async def _behind_aggregator(self, frames: list, **params) -> tuple[int, list, list]:
        """User turns started, hold events, and upstream frames, with a user aggregator."""
        detector, events = _detector()
        aggregator = LLMUserAggregator(
            LLMContext(),
            params=LLMUserAggregatorParams(
                vad_analyzer=_EnergyVAD(
                    params=VADParams(confidence=0.7, start_secs=0.1, stop_secs=0.2, min_volume=0.0)
                ),
                **params,
            ),
        )
        turns = 0

        @aggregator.event_handler("on_user_turn_started")
        async def _on_turn_started(_aggregator, _strategy):
            nonlocal turns
            turns += 1

        _, up = await run_test(
            Pipeline([detector, aggregator]), frames_to_send=frames, start_timeout=5.0
        )
        return turns, events, up

    async def test_announcement_starts_no_turn_when_turns_need_a_transcript(self):
        # The default strategies with start_mode ALL: a turn needs both voice
        # activity and a transcript, and the announcement's transcripts are dropped.
        turns, events, up = await self._behind_aggregator(
            [_said(ANNOUNCEMENT), SleepFrame(SETTLE)]
            + _audio(0.6, loud=True)
            + _audio(0.4, loud=False),
            user_turn_strategies_params=UserTurnStrategiesParams(start_mode=StrategyMode.ALL),
        )
        self.assertEqual(turns, 0)
        self.assertEqual(events, ["started"])
        # VAD kept running, so a segmented STT service upstream gets its boundaries.
        self.assertTrue(any(isinstance(f, VADUserStartedSpeakingFrame) for f in up))

    async def test_a_returning_user_starts_a_turn_when_turns_need_a_transcript(self):
        turns, events, _ = await self._behind_aggregator(
            [_said(ANNOUNCEMENT), SleepFrame(SETTLE)]
            + _audio(0.6, loud=True)
            + [_said("Hi, I'm back.")]
            + _audio(0.4, loud=False),
            user_turn_strategies_params=UserTurnStrategiesParams(start_mode=StrategyMode.ALL),
        )
        self.assertGreaterEqual(turns, 1)
        self.assertEqual(events, ["started", ("ended", "user_spoke")])

    async def test_a_returning_user_starts_a_turn_with_vad_only_turn_starts(self):
        turns, events, _ = await self._behind_aggregator(
            [_said(ANNOUNCEMENT), SleepFrame(SETTLE)]
            + _audio(0.6, loud=True)
            + [_said("Hi, I'm back.")]
            + _audio(0.4, loud=False),
            user_turn_strategies=UserTurnStrategies(start=[VADUserTurnStartStrategy()]),
        )
        self.assertGreaterEqual(turns, 1)
        self.assertEqual(events, ["started", ("ended", "user_spoke")])

    async def test_a_three_piece_split_announcement_does_not_end_the_hold(self):
        detector, events = _detector()
        passed = await _run(
            detector,
            [
                _said("Yes."),
                _said("The person"),
                _said("you are"),
                _said("speaking with has put your call on hold."),
                _said(STAY),
                _said("The person"),
                _said("you are"),
                _said("speaking with has put your call on hold."),
                _said("Yes."),
            ],
        )
        # The first pieces pass once; on repeats they count as the announcement,
        # while "Yes." said before the hold stays the user's.
        self.assertEqual(passed, ["Yes.", "The person", "you are", "Yes."])
        self.assertEqual(events, ["started", ("ended", "user_spoke")])

    async def test_what_the_user_said_before_the_hold_is_not_announcement(self):
        detector, events = _detector()
        passed = await _run(
            detector, [_said("Yes."), _said(ANNOUNCEMENT), _said(STAY), _said("Yes.")]
        )
        self.assertEqual(passed, ["Yes.", "Yes."])
        self.assertEqual(events, ["started", ("ended", "user_spoke")])

    async def test_announcement_pieces_stay_dropped_after_the_timeout(self):
        detector, events = _detector(max_hold_secs=0.3)
        passed = await _run(
            detector,
            [
                _said("The person you are"),
                _said("speaking with has put your call on hold."),
                SleepFrame(0.4),
                _said("The person you are"),
                _said("speaking with has put your call on hold."),
                _said(STAY),
            ],
        )
        self.assertEqual(passed, ["The person you are"])
        self.assertEqual(events, ["started", "timeout"])

    async def test_after_the_timeout_user_speech_passes_with_no_event(self):
        detector, events = _detector(max_hold_secs=0.3)
        passed = await _run(
            detector, [_said(ANNOUNCEMENT), SleepFrame(0.4), _said("Hello? Are you there?")]
        )
        self.assertEqual(passed, ["Hello? Are you there?"])
        self.assertEqual(events, ["started", "timeout"])
        self.assertFalse(detector.on_hold)

    async def test_a_new_hold_can_start_after_one_ends(self):
        detector, events = _detector(hold_ended_secs=0.2)
        await _run(detector, [_said(ANNOUNCEMENT), SleepFrame(0.4), _said(ANNOUNCEMENT)])
        self.assertEqual(events, ["started", ("ended", "announcement_stopped"), "started"])
        self.assertTrue(detector.on_hold)

    async def test_a_zero_max_hold_times_out_at_once(self):
        detector, events = _detector(max_hold_secs=0)
        await _run(detector, [_said(ANNOUNCEMENT)])
        self.assertEqual(events, ["started", "timeout"])

    async def test_a_split_matched_inside_the_pieces_does_not_end_the_hold(self):
        # "the person you are speaking with" is all in the first two pieces.
        detector, events = _detector()
        loop = [
            _said("The person"),
            _said("you are speaking with"),
            _said("has put your call on hold."),
        ]
        passed = await _run(detector, loop + loop)
        self.assertEqual(passed, ["The person", "you are speaking with"])
        self.assertEqual(events, ["started"])
        self.assertTrue(detector.on_hold)

    async def test_a_timeout_due_as_the_hold_ends_never_fires(self):
        detector, events = _detector(max_hold_secs=0.3)
        cancel_task = detector.cancel_task

        async def slow_cancel_task(task, timeout=1.0):
            # Keep each cancellation open past the moment the timeout is due.
            await asyncio.sleep(0.2)
            await cancel_task(task, timeout)

        detector.cancel_task = slow_cancel_task
        await run_test(
            detector,
            frames_to_send=[
                _said(ANNOUNCEMENT),
                SleepFrame(0.15),
                _said("Hi, I'm back."),
                SleepFrame(0.6),
            ],
            start_timeout=5.0,
        )
        self.assertEqual(events, ["started", ("ended", "user_spoke")])

    async def test_user_words_in_the_same_piece_as_the_announcement_stay_theirs(self):
        # The STT service put the user's "Yes." and the announcement's start
        # in one transcript.
        detector, events = _detector()
        passed = await _run(
            detector,
            [
                _said("Yes. The person"),
                _said("you are speaking with"),
                _said("has put your call on hold."),
                _said("Yes."),
            ],
        )
        self.assertEqual(passed, ["Yes. The person", "you are speaking with", "Yes."])
        self.assertEqual(events, ["started", ("ended", "user_spoke")])

    async def test_a_custom_pattern_ending_inside_a_word_learns_the_whole_word(self):
        # No trailing \b: "line pe rakh" ends inside "rakhen".
        detector, events = _detector(patterns=[r"line pe rakh", r"stay"])
        loop = [_said("line pe"), _said("rakhen"), _said("stay")]
        passed = await _run(detector, loop + loop)
        self.assertEqual(passed, ["line pe", "rakhen"])
        self.assertEqual(events, ["started"])


if __name__ == "__main__":
    unittest.main()
