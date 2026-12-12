#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import gc
import unittest
import weakref

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    StartFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import FramePushed
from pipecat.observers.turn_tracking_observer import TurnTrackingObserver
from pipecat.processors.filters.identity_filter import IdentityFilter
from pipecat.processors.frame_processor import FrameDirection
from pipecat.tests.utils import SleepFrame, run_test


class TestTurnTrackingObserver(unittest.IsolatedAsyncioTestCase):
    """Tests for TurnTrackingObserver."""

    async def test_normal_conversation_flow(self):
        """Test a normal conversation with two complete turns."""
        # Create observer with a short timeout
        turn_observer = TurnTrackingObserver(turn_end_timeout_secs=0.2)

        # Create identity filter (passes all frames through)
        processor = IdentityFilter()

        # Record start/end events with turn numbers
        turn_events = []

        @turn_observer.event_handler("on_turn_started")
        async def on_turn_started(observer, turn_number):
            turn_events.append(f"Turn {turn_number} started")

        @turn_observer.event_handler("on_turn_ended")
        async def on_turn_ended(observer, turn_number, duration, was_interrupted):
            turn_events.append(f"Turn {turn_number} ended (interrupted: {was_interrupted})")

        frames_to_send = [
            # Turn 1
            UserStartedSpeakingFrame(),
            UserStoppedSpeakingFrame(),
            BotStartedSpeakingFrame(),
            BotStoppedSpeakingFrame(),
            SleepFrame(sleep=0.05),  # < 0.2 seconds turn_end_timeout
            # Turn 2
            UserStartedSpeakingFrame(),  # New turn starts
            UserStoppedSpeakingFrame(),
            BotStartedSpeakingFrame(),
            BotStoppedSpeakingFrame(),
            # Add a sleep frame to allow turn timeout to occur
            SleepFrame(sleep=0.4),  # > 0.2 seconds turn_end_timeout
        ]

        expected_down_frames = [
            UserStartedSpeakingFrame,
            UserStoppedSpeakingFrame,
            BotStartedSpeakingFrame,
            BotStoppedSpeakingFrame,
            UserStartedSpeakingFrame,
            UserStoppedSpeakingFrame,
            BotStartedSpeakingFrame,
            BotStoppedSpeakingFrame,
        ]

        await run_test(
            processor,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
            observers=[turn_observer],
        )

        # Verify turn events
        expected_events = [
            "Turn 1 started",
            "Turn 1 ended (interrupted: False)",
            "Turn 2 started",
            "Turn 2 ended (interrupted: False)",
        ]
        self.assertEqual(turn_events, expected_events)
        self.assertEqual(turn_observer._turn_count, 2)

    async def test_user_speaks_twice_before_bot(self):
        """Test when user speaks twice before bot responds, should be same turn."""
        # Create observer with a short timeout
        turn_observer = TurnTrackingObserver(turn_end_timeout_secs=0.2)

        # Create identity filter (passes all frames through)
        processor = IdentityFilter()

        # Record start/end events with turn numbers
        turn_events = []

        @turn_observer.event_handler("on_turn_started")
        async def on_turn_started(observer, turn_number):
            turn_events.append(f"Turn {turn_number} started")

        @turn_observer.event_handler("on_turn_ended")
        async def on_turn_ended(observer, turn_number, duration, was_interrupted):
            turn_events.append(f"Turn {turn_number} ended (interrupted: {was_interrupted})")

        frames_to_send = [
            # Turn 1 - User speaks twice before bot responds
            UserStartedSpeakingFrame(),
            UserStoppedSpeakingFrame(),
            UserStartedSpeakingFrame(),  # Second user speaking event should not start a new turn
            UserStoppedSpeakingFrame(),
            BotStartedSpeakingFrame(),
            BotStoppedSpeakingFrame(),
            # Turn 2
            UserStartedSpeakingFrame(),
            UserStoppedSpeakingFrame(),
            BotStartedSpeakingFrame(),
            BotStoppedSpeakingFrame(),
            # Add a sleep frame to allow turn timeout to occur
            SleepFrame(sleep=0.4),  # > 0.2 seconds turn_end_timeout
        ]

        expected_down_frames = [
            UserStartedSpeakingFrame,
            UserStoppedSpeakingFrame,
            UserStartedSpeakingFrame,
            UserStoppedSpeakingFrame,
            BotStartedSpeakingFrame,
            BotStoppedSpeakingFrame,
            UserStartedSpeakingFrame,
            UserStoppedSpeakingFrame,
            BotStartedSpeakingFrame,
            BotStoppedSpeakingFrame,
        ]

        await run_test(
            processor,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
            observers=[turn_observer],
        )

        # Verify turn events - should only see two turns despite user speaking twice
        expected_events = [
            "Turn 1 started",
            "Turn 1 ended (interrupted: False)",
            "Turn 2 started",
            "Turn 2 ended (interrupted: False)",
        ]
        self.assertEqual(turn_events, expected_events)
        self.assertEqual(turn_observer._turn_count, 2)

    async def test_user_interrupts_bot(self):
        """Test when user interrupts bot speaking, should end current turn and start new one.

        Note: This test also verifies that the EndFrame ends the turn correctly.
        """
        # Create observer with a short timeout
        turn_observer = TurnTrackingObserver(turn_end_timeout_secs=0.2)

        # Create identity filter (passes all frames through)
        processor = IdentityFilter()

        # Record start/end events with turn numbers
        turn_events = []

        @turn_observer.event_handler("on_turn_started")
        async def on_turn_started(observer, turn_number):
            turn_events.append(f"Turn {turn_number} started")

        @turn_observer.event_handler("on_turn_ended")
        async def on_turn_ended(observer, turn_number, duration, was_interrupted):
            turn_events.append(f"Turn {turn_number} ended (interrupted: {was_interrupted})")

        frames_to_send = [
            # Turn 1
            UserStartedSpeakingFrame(),
            UserStoppedSpeakingFrame(),
            BotStartedSpeakingFrame(),
            # Interruption here - user starts speaking while bot is still speaking
            UserStartedSpeakingFrame(),  # This should end Turn 1 and start Turn 2
            SleepFrame(sleep=0.4),  # > 0.2 seconds turn_end_timeout
        ]

        expected_down_frames = [
            UserStartedSpeakingFrame,
            UserStoppedSpeakingFrame,
            BotStartedSpeakingFrame,
            UserStartedSpeakingFrame,
        ]

        await run_test(
            processor,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
            observers=[turn_observer],
        )

        # Verify turn events - should see Turn 1 interrupted
        expected_events = [
            "Turn 1 started",
            "Turn 1 ended (interrupted: True)",  # First turn was interrupted
            "Turn 2 started",  # New turn started after interruption
            "Turn 2 ended (interrupted: True)",  # Second turn ends due to EndFrame
        ]
        self.assertEqual(turn_events, expected_events)
        self.assertEqual(turn_observer._turn_count, 2)

    async def test_bot_starts_stops_multiple_times(self):
        """Test that multiple bot start/stop frames in the same turn work correctly."""
        # Create observer with a short timeout
        turn_observer = TurnTrackingObserver(turn_end_timeout_secs=0.2)

        # Create identity filter (passes all frames through)
        processor = IdentityFilter()

        turn_events = []

        @turn_observer.event_handler("on_turn_started")
        async def on_turn_started(observer, turn_number):
            turn_events.append(f"Turn {turn_number} started")

        @turn_observer.event_handler("on_turn_ended")
        async def on_turn_ended(observer, turn_number, duration, was_interrupted):
            turn_events.append(f"Turn {turn_number} ended (interrupted: {was_interrupted})")

        frames_to_send = [
            # Start turn with user speaking
            UserStartedSpeakingFrame(),
            UserStoppedSpeakingFrame(),
            # Bot speaks, stops, speaks again (simulating HTTP TTS or function calls)
            BotStartedSpeakingFrame(),
            BotStoppedSpeakingFrame(),
            BotStartedSpeakingFrame(),  # Bot speaks again, should not end turn
            BotStoppedSpeakingFrame(),
            # Add a sleep frame to allow turn timeout to occur
            SleepFrame(sleep=0.4),  # > 0.2 seconds turn_end_timeout
        ]

        expected_down_frames = [
            UserStartedSpeakingFrame,
            UserStoppedSpeakingFrame,
            BotStartedSpeakingFrame,
            BotStoppedSpeakingFrame,
            BotStartedSpeakingFrame,
            BotStoppedSpeakingFrame,
        ]

        await run_test(
            processor,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
            observers=[turn_observer],
        )

        # Should only be one turn with a normal end
        expected_events = [
            "Turn 1 started",
            "Turn 1 ended (interrupted: False)",
        ]
        self.assertEqual(turn_events, expected_events)
        self.assertEqual(turn_observer._turn_count, 1)

    async def test_cancel_frame_flushes_active_turn(self):
        """Test that CancelFrame properly flushes an active turn."""
        # Create observer with a long timeout to ensure CancelFrame is what ends the turn
        turn_observer = TurnTrackingObserver(turn_end_timeout_secs=5.0)

        # Create identity filter (passes all frames through)
        processor = IdentityFilter()

        # Record start/end events with turn numbers
        turn_events = []

        @turn_observer.event_handler("on_turn_started")
        async def on_turn_started(observer, turn_number):
            turn_events.append(f"Turn {turn_number} started")

        @turn_observer.event_handler("on_turn_ended")
        async def on_turn_ended(observer, turn_number, duration, was_interrupted):
            turn_events.append(f"Turn {turn_number} ended (interrupted: {was_interrupted})")

        frames_to_send = [
            # Start a turn but don't complete it naturally
            UserStartedSpeakingFrame(),
            UserStoppedSpeakingFrame(),
            BotStartedSpeakingFrame(),
            # Send CancelFrame while bot is still speaking
            CancelFrame(),
        ]

        expected_down_frames = [
            UserStartedSpeakingFrame,
            UserStoppedSpeakingFrame,
            BotStartedSpeakingFrame,
            CancelFrame,
        ]

        await run_test(
            processor,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
            observers=[turn_observer],
            send_end_frame=False,  # Don't send EndFrame since we're testing CancelFrame
        )

        # Verify that the turn was ended due to CancelFrame (marked as interrupted)
        expected_events = [
            "Turn 1 started",
            "Turn 1 ended (interrupted: True)",  # Should be interrupted due to CancelFrame
        ]
        self.assertEqual(turn_events, expected_events)
        self.assertEqual(turn_observer._turn_count, 1)

    async def test_end_frame_with_no_active_turn(self):
        """Test that EndFrame doesn't cause issues when no turn is active."""
        # Create observer
        turn_observer = TurnTrackingObserver(turn_end_timeout_secs=0.2)

        # Create identity filter (passes all frames through)
        processor = IdentityFilter()

        # Record start/end events with turn numbers
        turn_events = []

        @turn_observer.event_handler("on_turn_started")
        async def on_turn_started(observer, turn_number):
            turn_events.append(f"Turn {turn_number} started")

        @turn_observer.event_handler("on_turn_ended")
        async def on_turn_ended(observer, turn_number, duration, was_interrupted):
            turn_events.append(f"Turn {turn_number} ended (interrupted: {was_interrupted})")

        frames_to_send = [
            # Complete a turn normally
            UserStartedSpeakingFrame(),
            UserStoppedSpeakingFrame(),
            BotStartedSpeakingFrame(),
            BotStoppedSpeakingFrame(),
            SleepFrame(sleep=0.4),  # Let turn end naturally due to timeout
            # EndFrame will be sent by run_test when no turn is active
        ]

        expected_down_frames = [
            UserStartedSpeakingFrame,
            UserStoppedSpeakingFrame,
            BotStartedSpeakingFrame,
            BotStoppedSpeakingFrame,
        ]

        await run_test(
            processor,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
            observers=[turn_observer],
            send_end_frame=True,
        )

        # Should only see one turn that ends naturally, EndFrame shouldn't create additional events
        expected_events = [
            "Turn 1 started",
            "Turn 1 ended (interrupted: False)",  # Ends due to timeout, not EndFrame
        ]
        self.assertEqual(turn_events, expected_events)
        self.assertEqual(turn_observer._turn_count, 1)

    async def test_end_frame_after_bot_finished_speaking_completes_turn(self):
        """A turn whose bot speech finished before the EndFrame is completed.

        The EndFrame arrives within the turn end timeout, before the timeout
        could close the turn. The turn still ends when the bot stopped speaking.
        """
        turn_observer = TurnTrackingObserver(turn_end_timeout_secs=5.0)
        processor = IdentityFilter()

        turn_events = []

        @turn_observer.event_handler("on_turn_ended")
        async def on_turn_ended(observer, turn_number, duration, was_interrupted):
            turn_events.append(f"Turn {turn_number} ended (interrupted: {was_interrupted})")

        frames_to_send = [
            UserStartedSpeakingFrame(),
            UserStoppedSpeakingFrame(),
            BotStartedSpeakingFrame(),
            BotStoppedSpeakingFrame(),
            # The EndFrame run_test sends next arrives well within the timeout.
        ]

        expected_down_frames = [
            UserStartedSpeakingFrame,
            UserStoppedSpeakingFrame,
            BotStartedSpeakingFrame,
            BotStoppedSpeakingFrame,
        ]

        await run_test(
            processor,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
            observers=[turn_observer],
        )

        self.assertEqual(turn_events, ["Turn 1 ended (interrupted: False)"])

    async def test_end_frame_turn_duration_ends_when_bot_stopped_speaking(self):
        """A turn closed at the pipeline end lasts until the bot stopped speaking."""
        turn_observer = TurnTrackingObserver(turn_end_timeout_secs=5.0)
        turn_ended = self._record_turn_ended(turn_observer)

        await turn_observer.on_push_frame(self._pushed(StartFrame(), secs=0))
        await turn_observer.on_push_frame(self._pushed(BotStartedSpeakingFrame(), secs=0.5))
        await turn_observer.on_push_frame(self._pushed(BotStoppedSpeakingFrame(), secs=1.0))
        await turn_observer.on_push_frame(self._pushed(EndFrame(), secs=2.0))
        await turn_observer.cleanup()

        self.assertEqual(turn_ended, [(1, 1.0, False)])

    async def test_end_frame_queued_behind_bot_speech_waits_for_it(self):
        """The bot speech queued ahead of the EndFrame belongs to the turn.

        The observer sees the EndFrame when it enters the pipeline, before the
        output transport has played the goodbye queued ahead of it. The turn
        must stay open for that speech, not end before the bot says a word.
        """
        turn_observer = TurnTrackingObserver(turn_end_timeout_secs=5.0)
        turn_ended = self._record_turn_ended(turn_observer)

        await turn_observer.on_push_frame(self._pushed(StartFrame(), secs=0))
        await turn_observer.on_push_frame(self._pushed(EndFrame(), secs=1.0))
        await turn_observer.on_push_frame(self._pushed(BotStartedSpeakingFrame(), secs=1.1))
        await turn_observer.on_push_frame(self._pushed(BotStoppedSpeakingFrame(), secs=2.0))
        await turn_observer.cleanup()

        self.assertEqual(turn_ended, [(1, 2.0, False)])

    async def test_end_frame_before_bot_speaks_interrupts_turn(self):
        """A turn the bot never answered is still interrupted at the pipeline end."""
        turn_observer = TurnTrackingObserver(turn_end_timeout_secs=5.0)
        turn_ended = self._record_turn_ended(turn_observer)

        await turn_observer.on_push_frame(self._pushed(StartFrame(), secs=0))
        await turn_observer.on_push_frame(self._pushed(UserStartedSpeakingFrame(), secs=0.5))
        await turn_observer.on_push_frame(self._pushed(EndFrame(), secs=1.0))
        await turn_observer.cleanup()

        self.assertEqual(turn_ended, [(1, 1.0, True)])

    async def test_cancel_frame_after_bot_finished_speaking_completes_turn(self):
        """Cancelling after the bot finished speaking doesn't interrupt the turn."""
        turn_observer = TurnTrackingObserver(turn_end_timeout_secs=5.0)
        turn_ended = self._record_turn_ended(turn_observer)

        await turn_observer.on_push_frame(self._pushed(StartFrame(), secs=0))
        await turn_observer.on_push_frame(self._pushed(BotStartedSpeakingFrame(), secs=0.5))
        await turn_observer.on_push_frame(self._pushed(BotStoppedSpeakingFrame(), secs=1.0))
        await turn_observer.on_push_frame(self._pushed(CancelFrame(), secs=2.0))
        await turn_observer.cleanup()

        self.assertEqual(turn_ended, [(1, 1.0, False)])

    def _record_turn_ended(self, turn_observer):
        turn_ended = []

        @turn_observer.event_handler("on_turn_ended")
        async def on_turn_ended(observer, turn_number, duration, was_interrupted):
            turn_ended.append((turn_number, round(duration, 3), was_interrupted))

        return turn_ended

    def _pushed(self, frame, secs):
        processor = IdentityFilter()
        return FramePushed(
            source=processor,
            destination=processor,
            frame=frame,
            direction=FrameDirection.DOWNSTREAM,
            timestamp=int(secs * 1_000_000_000),
        )

    async def test_cleanup_cancels_pending_turn_end_timer(self):
        """Test that cleanup cancels the turn end timer and releases what it holds.

        The pipeline can be torn down before the observer receives its EndFrame
        or CancelFrame, so cleanup is the last chance to cancel the timer.
        """
        turn_observer = TurnTrackingObserver(turn_end_timeout_secs=10)
        processor = IdentityFilter()

        turn_ended = []

        @turn_observer.event_handler("on_turn_ended")
        async def on_turn_ended(observer, turn_number, duration, was_interrupted):
            turn_ended.append(turn_number)

        def pushed(frame):
            return FramePushed(
                source=processor,
                destination=processor,
                frame=frame,
                direction=FrameDirection.DOWNSTREAM,
                timestamp=0,
            )

        await turn_observer.on_push_frame(pushed(StartFrame()))
        await turn_observer.on_push_frame(pushed(BotStartedSpeakingFrame()))
        stopped = pushed(BotStoppedSpeakingFrame())
        stopped_ref = weakref.ref(stopped)
        await turn_observer.on_push_frame(stopped)
        del stopped

        timer = turn_observer._end_turn_timer
        self.assertIsNotNone(timer)

        await turn_observer.cleanup()

        self.assertTrue(timer.cancelled())
        self.assertIsNone(turn_observer._end_turn_timer)
        # The timer's callback no longer holds the frame data (and the pipeline).
        gc.collect()
        self.assertIsNone(stopped_ref())
        await asyncio.sleep(0)
        self.assertEqual(turn_ended, [])


if __name__ == "__main__":
    unittest.main()
