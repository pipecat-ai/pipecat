#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import unittest

from pipecat.frames.frames import (
    InputTextRawFrame,
    InterruptionFrame,
    LLMContextFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMUserAggregator,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.tests.utils import SleepFrame, WaitUntilFrame, run_test
from pipecat.turns.user_stop import SpeechTimeoutUserTurnStopStrategy
from pipecat.turns.user_turn_processor import UserTurnProcessor
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies, UserTurnStrategies

USER_TURN_STOP_TIMEOUT = 0.2
TRANSCRIPTION_TIMEOUT = 0.1


class TestUserTurnProcessor(unittest.IsolatedAsyncioTestCase):
    async def test_external_turn_start_overtakes_previous_stop(self):
        class ExternalSTT(FrameProcessor):
            def __init__(self):
                super().__init__()
                self.sent_stop = asyncio.Event()

            async def process_frame(self, frame, direction):
                await super().process_frame(frame, direction)
                if isinstance(frame, InputTextRawFrame):
                    await self.broadcast_frame(ProposedUserStartedSpeakingFrame)
                elif isinstance(frame, TranscriptionFrame):
                    await self.push_frame(frame, direction)
                    await self.broadcast_frame(ProposedUserStoppedSpeakingFrame)
                    self.sent_stop.set()
                else:
                    await self.push_frame(frame, direction)

        class TranscriptLookup(FrameProcessor):
            def __init__(self, *, hold_first_transcript):
                super().__init__()
                self.hold_first_transcript = hold_first_transcript
                self.second_start = asyncio.Event()

            async def process_frame(self, frame, direction):
                await super().process_frame(frame, direction)
                if isinstance(frame, ProposedUserStartedSpeakingFrame):
                    await self.push_frame(frame, direction)
                    if stt.sent_stop.is_set():
                        self.second_start.set()
                    return
                if isinstance(frame, TranscriptionFrame):
                    if self.hold_first_transcript and frame.text == "First turn":
                        await self.second_start.wait()
                    await asyncio.sleep(0.02)
                await self.push_frame(frame, direction)

        class ContextRecorder(FrameProcessor):
            def __init__(self):
                super().__init__()
                self.requests = []

            async def process_frame(self, frame, direction):
                await super().process_frame(frame, direction)
                if isinstance(frame, LLMContextFrame):
                    self.requests.append(
                        [message["content"] for message in frame.context.get_messages()]
                    )
                await self.push_frame(frame, direction)

        for gap in (0.2, 0):
            with self.subTest(gap=gap):
                aggregator = LLMUserAggregator(
                    LLMContext(),
                    params=LLMUserAggregatorParams(
                        user_turn_strategies=ExternalUserTurnStrategies()
                    ),
                )
                stt = ExternalSTT()
                recorder = ContextRecorder()
                down, _ = await run_test(
                    Pipeline(
                        [
                            stt,
                            TranscriptLookup(hold_first_transcript=gap == 0),
                            aggregator,
                            recorder,
                        ]
                    ),
                    frames_to_send=[
                        InputTextRawFrame("First turn"),
                        SleepFrame(sleep=0.05),
                        TranscriptionFrame("First turn", "user", "now", finalized=True),
                        WaitUntilFrame(stt.sent_stop.is_set),
                        SleepFrame(sleep=gap),
                        InputTextRawFrame("Second turn"),
                        SleepFrame(sleep=0.1),
                        TranscriptionFrame("Second turn", "user", "now", finalized=True),
                    ],
                )

                self.assertEqual(recorder.requests, [["First turn"], ["First turn", "Second turn"]])
                for frame_type in (
                    UserStartedSpeakingFrame,
                    InterruptionFrame,
                    UserStoppedSpeakingFrame,
                ):
                    self.assertEqual(sum(isinstance(frame, frame_type) for frame in down), 2)

    async def test_deferred_start_replayed_before_queued_next_turn_frames(self):
        processor = UserTurnProcessor(
            user_turn_strategies=ExternalUserTurnStrategies(enable_interruptions=False)
        )
        first_start = ProposedUserStartedSpeakingFrame()
        first_transcript = TranscriptionFrame("First turn", "user", "now", finalized=True)
        first_stop = ProposedUserStoppedSpeakingFrame()
        second_start = ProposedUserStartedSpeakingFrame()
        second_transcript = TranscriptionFrame("Second turn", "user", "now", finalized=True)
        second_stop = ProposedUserStoppedSpeakingFrame()
        second_start_processed = asyncio.Event()
        first_stop_processing = asyncio.Event()
        second_turn_queued = asyncio.Event()

        @processor.event_handler("on_after_process_frame")
        async def on_after_process_frame(processor, frame):
            if frame is second_start:
                second_start_processed.set()

        @processor.event_handler("on_before_process_frame")
        async def on_before_process_frame(processor, frame):
            if frame is first_stop:
                first_stop_processing.set()
                await second_turn_queued.wait()

        def next_turn_is_queued():
            if first_stop_processing.is_set() and processor.has_queued_frame(
                ProposedUserStoppedSpeakingFrame
            ):
                second_turn_queued.set()
            return second_turn_queued.is_set()

        await run_test(
            processor,
            frames_to_send=[
                first_start,
                second_start,
                # The deferred marker is queued before the first transcript and stop.
                WaitUntilFrame(second_start_processed.is_set),
                first_transcript,
                first_stop,
                second_transcript,
                second_stop,
                WaitUntilFrame(next_turn_is_queued),
            ],
            expected_down_frames=[
                UserStartedSpeakingFrame,
                TranscriptionFrame,
                UserStoppedSpeakingFrame,
                UserStartedSpeakingFrame,
                TranscriptionFrame,
                UserStoppedSpeakingFrame,
            ],
        )

    async def test_interruption_preserves_deferred_external_turn_start(self):
        processor = UserTurnProcessor(user_turn_strategies=ExternalUserTurnStrategies())
        first_start = ProposedUserStartedSpeakingFrame()
        first_stop = ProposedUserStoppedSpeakingFrame()
        second_start = ProposedUserStartedSpeakingFrame()
        first_stop.interruptible = False
        interruption = InterruptionFrame()
        first_start_processed = asyncio.Event()
        second_start_processed = asyncio.Event()
        stop_in_progress = asyncio.Event()
        interruption_processed = asyncio.Event()

        @processor.event_handler("on_before_process_frame")
        async def on_before_process_frame(processor, frame):
            if frame is first_stop:
                stop_in_progress.set()
                await interruption_processed.wait()

        @processor.event_handler("on_after_process_frame")
        async def on_after_process_frame(processor, frame):
            if frame is first_start:
                first_start_processed.set()
            elif frame is second_start:
                second_start_processed.set()
            elif frame is interruption:
                interruption_processed.set()

        await run_test(
            processor,
            frames_to_send=[
                first_start,
                WaitUntilFrame(first_start_processed.is_set),
                TranscriptionFrame("First turn", "user", "now", finalized=True),
                first_stop,
                WaitUntilFrame(stop_in_progress.is_set),
                second_start,
                WaitUntilFrame(second_start_processed.is_set),
                TranscriptionFrame("Discarded", "user", "now", finalized=True),
                WaitUntilFrame(lambda: processor.has_queued_frame(TranscriptionFrame)),
                interruption,
                WaitUntilFrame(interruption_processed.is_set),
            ],
            expected_down_frames=[
                UserStartedSpeakingFrame,
                InterruptionFrame,
                TranscriptionFrame,
                InterruptionFrame,
                UserStoppedSpeakingFrame,
                UserStartedSpeakingFrame,
                InterruptionFrame,
            ],
        )

    async def test_default_user_turn_strategies(self):
        user_turn_processor = UserTurnProcessor(
            user_turn_strategies=UserTurnStrategies(
                stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=TRANSCRIPTION_TIMEOUT)],
            )
        )

        should_start = None
        should_stop = None

        @user_turn_processor.event_handler("on_user_turn_started")
        async def on_user_turn_started(processor, strategy):
            nonlocal should_start
            should_start = True

        @user_turn_processor.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(processor, strategy):
            nonlocal should_stop
            should_stop = True

        pipeline = Pipeline([user_turn_processor])

        frames_to_send = [
            VADUserStartedSpeakingFrame(),
            TranscriptionFrame(text="Hello!", user_id="", timestamp="now"),
            SleepFrame(),
            VADUserStoppedSpeakingFrame(),
            # Wait for user_speech_timeout to elapse
            SleepFrame(sleep=TRANSCRIPTION_TIMEOUT + 0.1),
        ]
        expected_down_frames = [
            VADUserStartedSpeakingFrame,
            UserStartedSpeakingFrame,
            InterruptionFrame,
            TranscriptionFrame,
            VADUserStoppedSpeakingFrame,
            UserStoppedSpeakingFrame,
        ]
        await run_test(
            pipeline,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
        )
        self.assertTrue(should_start)
        self.assertTrue(should_stop)

    async def test_user_turn_stop_timeout_no_transcription(self):
        user_turn_processor = UserTurnProcessor(
            user_turn_strategies=UserTurnStrategies(),
            user_turn_stop_timeout=USER_TURN_STOP_TIMEOUT,
        )

        should_start = None
        should_stop = None
        timeout = None

        @user_turn_processor.event_handler("on_user_turn_started")
        async def on_user_turn_started(processor, strategy):
            nonlocal should_start
            should_start = True

        @user_turn_processor.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(processor, strategy):
            nonlocal should_stop
            should_stop = True

        @user_turn_processor.event_handler("on_user_turn_stop_timeout")
        async def on_user_turn_stop_timeout(processor):
            nonlocal timeout
            timeout = True

        pipeline = Pipeline([user_turn_processor])

        frames_to_send = [
            VADUserStartedSpeakingFrame(),
            VADUserStoppedSpeakingFrame(),
            SleepFrame(sleep=USER_TURN_STOP_TIMEOUT + 0.1),
        ]
        await run_test(
            pipeline,
            frames_to_send=frames_to_send,
        )

        self.assertTrue(should_start)
        self.assertTrue(should_stop)
        self.assertTrue(timeout)

    async def test_user_turn_stop_timeout_transcription(self):
        user_turn_processor = UserTurnProcessor(
            user_turn_strategies=UserTurnStrategies(
                stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=TRANSCRIPTION_TIMEOUT)],
            ),
            user_turn_stop_timeout=USER_TURN_STOP_TIMEOUT,
        )

        should_start = None
        should_stop = None
        timeout = None

        @user_turn_processor.event_handler("on_user_turn_started")
        async def on_user_turn_started(processor, strategy):
            nonlocal should_start
            should_start = True

        @user_turn_processor.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(processor, strategy):
            nonlocal should_stop
            should_stop = True

        @user_turn_processor.event_handler("on_user_turn_stop_timeout")
        async def on_user_turn_stop_timeout(processor):
            nonlocal timeout
            timeout = True

        pipeline = Pipeline([user_turn_processor])

        # Transcript arrives before VAD stop, then we wait for user_speech_timeout
        frames_to_send = [
            VADUserStartedSpeakingFrame(),
            TranscriptionFrame(text="Hello!", user_id="", timestamp="now"),
            VADUserStoppedSpeakingFrame(),
            # Wait for user_speech_timeout (TRANSCRIPTION_TIMEOUT=0.1s) to elapse
            SleepFrame(sleep=TRANSCRIPTION_TIMEOUT + 0.05),
        ]
        await run_test(
            pipeline,
            frames_to_send=frames_to_send,
        )

        # The transcription strategy should kick-in before the user turn end timeout.
        self.assertTrue(should_start)
        self.assertTrue(should_stop)
        self.assertFalse(timeout)

    async def test_proposal_is_resolved_once_with_an_aggregator_downstream(self):
        """Two resolvers in one pipeline must not decide the same turn twice.

        The processor resolves the proposal and consumes it, so the aggregator
        downstream sees only the turn frames it emitted and adopts them.
        """
        user_turn_processor = UserTurnProcessor(user_turn_strategies=ExternalUserTurnStrategies())
        user_aggregator = LLMUserAggregator(
            LLMContext(),
            params=LLMUserAggregatorParams(user_turn_strategies=ExternalUserTurnStrategies()),
        )

        frames_to_send = [
            ProposedUserStartedSpeakingFrame(),
            TranscriptionFrame(text="Hello!", user_id="", timestamp="now"),
            ProposedUserStoppedSpeakingFrame(),
            SleepFrame(sleep=1.0),
        ]
        received_down, _ = await run_test(
            Pipeline([user_turn_processor, user_aggregator]),
            frames_to_send=frames_to_send,
            expected_down_frames=None,
        )

        names = [type(f).__name__ for f in received_down]
        self.assertEqual(names.count("UserStartedSpeakingFrame"), 1)
        self.assertEqual(names.count("UserStoppedSpeakingFrame"), 1)
        self.assertEqual(names.count("InterruptionFrame"), 1)
        self.assertEqual(names.count("ProposedUserStartedSpeakingFrame"), 0)
        self.assertEqual(names.count("ProposedUserStoppedSpeakingFrame"), 0)

    async def test_user_turn_resumed(self):
        user_turn_processor = UserTurnProcessor(
            user_turn_strategies=UserTurnStrategies(
                stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=1.0)],
            )
        )
        resumes = []

        @user_turn_processor.event_handler("on_user_turn_resumed")
        async def on_user_turn_resumed(processor, params):
            resumes.append(params.inference_triggered)

        frames_to_send = [
            VADUserStartedSpeakingFrame(),
            TranscriptionFrame(text="Book a flight", user_id="", timestamp="now"),
            SleepFrame(),
            VADUserStoppedSpeakingFrame(),
            SleepFrame(),
            # The turn is still open, so speaking again resumes it.
            VADUserStartedSpeakingFrame(),
            SleepFrame(),
        ]
        await run_test(
            Pipeline([user_turn_processor]),
            frames_to_send=frames_to_send,
            expected_down_frames=None,
        )

        self.assertEqual(resumes, [False])


if __name__ == "__main__":
    unittest.main()
