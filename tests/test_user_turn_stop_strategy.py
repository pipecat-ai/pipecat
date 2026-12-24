#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import time
import unittest
import warnings
from unittest.mock import patch

from loguru import logger

from pipecat.frames.frames import (
    InterimTranscriptionFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    STTMetadataFrame,
    TranscriptionFinalizedFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    UserTurnInferenceCompletedFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.turns.types import UserTurnSpeculation
from pipecat.turns.user_stop import (
    BaseUserTurnStopStrategy,
    ExternalUserTurnCompletionStopStrategy,
    ExternalUserTurnStopStrategy,
    SpeechTimeoutUserTurnStopStrategy,
)
from pipecat.turns.user_stop.speech_timeout_user_turn_stop_strategy import LATE_TURN_START_SECS
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup

AGGREGATION_TIMEOUT = 0.1
# Use 0 STT timeout for deterministic test timing
STT_TIMEOUT = 0.0


class TestSpeechTimeoutUserTurnStopStrategy(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.task_manager = TaskManager()

    async def _create_strategy(self, user_speech_timeout=AGGREGATION_TIMEOUT):
        """Create strategy and configure STT timeout via metadata frame."""
        strategy = SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=user_speech_timeout)
        await strategy.setup(frame_processor_setup(self.task_manager))
        # Set STT timeout via metadata frame (as would happen in real pipeline)
        await strategy.process_frame(
            STTMetadataFrame(service_name="test", ttfs_p99_latency=STT_TIMEOUT)
        )
        return strategy

    async def test_ste(self):
        strategy = await self._create_strategy()

        should_start = None

        @strategy.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(strategy, params):
            nonlocal should_start
            should_start = True

        # S
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        self.assertIsNone(should_start)

        # T
        await strategy.process_frame(TranscriptionFrame(text="Hello!", user_id="cat", timestamp=""))
        self.assertIsNone(should_start)

        # E
        await strategy.process_frame(VADUserStoppedSpeakingFrame())
        self.assertIsNone(should_start)

        # Transcription came in between user started/stopped. Now we wait for
        # timeout before triggering.
        await asyncio.sleep(AGGREGATION_TIMEOUT + 0.1)
        self.assertTrue(should_start)

    async def test_site(self):
        strategy = await self._create_strategy()

        should_start = None

        @strategy.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(strategy, params):
            nonlocal should_start
            should_start = True

        # S
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        self.assertIsNone(should_start)

        # I
        await strategy.process_frame(
            InterimTranscriptionFrame(text="Hello!", user_id="cat", timestamp="")
        )
        self.assertIsNone(should_start)

        # T
        await strategy.process_frame(TranscriptionFrame(text="Hello!", user_id="cat", timestamp=""))
        self.assertIsNone(should_start)

        # E
        await strategy.process_frame(VADUserStoppedSpeakingFrame())
        self.assertIsNone(should_start)

        # Transcription came in between user started/stopped. Now we wait for
        # timeout before triggering.
        await asyncio.sleep(AGGREGATION_TIMEOUT + 0.1)
        self.assertTrue(should_start)

    async def test_st1iest2e(self):
        strategy = await self._create_strategy()

        should_start = None

        @strategy.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(strategy, params):
            nonlocal should_start
            should_start = True

        # S
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        self.assertIsNone(should_start)

        # T1
        await strategy.process_frame(TranscriptionFrame(text="Hello!", user_id="cat", timestamp=""))
        self.assertIsNone(should_start)

        # I
        await strategy.process_frame(
            InterimTranscriptionFrame(text="Hello!", user_id="cat", timestamp="")
        )
        self.assertIsNone(should_start)

        # E
        await strategy.process_frame(VADUserStoppedSpeakingFrame())
        self.assertIsNone(should_start)

        # S
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        self.assertIsNone(should_start)

        # T2
        await strategy.process_frame(
            TranscriptionFrame(text="How are you?", user_id="cat", timestamp="")
        )
        self.assertIsNone(should_start)

        # E
        await strategy.process_frame(VADUserStoppedSpeakingFrame())
        self.assertIsNone(should_start)

        # Now we wait for timeout before triggering.
        await asyncio.sleep(AGGREGATION_TIMEOUT + 0.1)
        self.assertTrue(should_start)

    async def test_siet(self):
        strategy = await self._create_strategy()

        should_start = None

        @strategy.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(strategy, params):
            nonlocal should_start
            should_start = True

        # S
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        self.assertIsNone(should_start)

        # I
        await strategy.process_frame(
            InterimTranscriptionFrame(text="How", user_id="cat", timestamp="")
        )
        self.assertIsNone(should_start)

        # E
        await strategy.process_frame(VADUserStoppedSpeakingFrame())
        self.assertIsNone(should_start)

        # T
        await strategy.process_frame(TranscriptionFrame(text="Hello!", user_id="cat", timestamp=""))
        self.assertIsNone(should_start)

        # Transcription comes after user stopped speaking, we need to wait for
        # at least the aggregation timeout.
        await asyncio.sleep(AGGREGATION_TIMEOUT + 0.1)
        self.assertTrue(should_start)

    async def test_sieit(self):
        strategy = await self._create_strategy()

        should_start = None

        @strategy.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(strategy, params):
            nonlocal should_start
            should_start = True

        # S
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        self.assertIsNone(should_start)

        # I
        await strategy.process_frame(
            InterimTranscriptionFrame(text="How", user_id="cat", timestamp="")
        )
        self.assertIsNone(should_start)

        # E
        await strategy.process_frame(VADUserStoppedSpeakingFrame())
        self.assertIsNone(should_start)

        # I
        await strategy.process_frame(
            InterimTranscriptionFrame(text="are you?", user_id="cat", timestamp="")
        )
        self.assertIsNone(should_start)

        # T
        await strategy.process_frame(
            TranscriptionFrame(text="How are you?", user_id="cat", timestamp="")
        )
        self.assertIsNone(should_start)

        # Transcription comes after user stopped speaking, we need to wait for
        # at least the aggregation timeout.
        await asyncio.sleep(AGGREGATION_TIMEOUT + 0.1)
        self.assertTrue(should_start)

    async def test_set(self):
        strategy = await self._create_strategy()

        should_start = None

        @strategy.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(strategy, params):
            nonlocal should_start
            should_start = True

        # S
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        self.assertIsNone(should_start)

        # E
        await strategy.process_frame(VADUserStoppedSpeakingFrame())
        self.assertIsNone(should_start)

        # T
        await strategy.process_frame(
            TranscriptionFrame(text="How are you?", user_id="cat", timestamp="")
        )
        self.assertIsNone(should_start)

        # Transcription comes after user stopped speaking, we need to wait for
        # at least the aggregation timeout.
        await asyncio.sleep(AGGREGATION_TIMEOUT + 0.1)
        self.assertTrue(should_start)

    async def test_seit(self):
        strategy = await self._create_strategy()

        should_start = None

        @strategy.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(strategy, params):
            nonlocal should_start
            should_start = True

        # S
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        self.assertIsNone(should_start)

        # E
        await strategy.process_frame(VADUserStoppedSpeakingFrame())
        self.assertIsNone(should_start)

        # I
        await strategy.process_frame(
            InterimTranscriptionFrame(text="How", user_id="cat", timestamp="")
        )
        self.assertIsNone(should_start)

        # T
        await strategy.process_frame(
            TranscriptionFrame(text="How are you?", user_id="cat", timestamp="")
        )
        self.assertIsNone(should_start)

        # Transcription comes after user stopped speaking, we need to wait for
        # at least the aggregation timeout.
        await asyncio.sleep(AGGREGATION_TIMEOUT + 0.1)
        self.assertTrue(should_start)

    async def test_st1et2(self):
        strategy = await self._create_strategy()

        should_start = None

        @strategy.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(strategy, params):
            nonlocal should_start
            should_start = True

        # S
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        self.assertIsNone(should_start)

        # T1
        await strategy.process_frame(TranscriptionFrame(text="Hello!", user_id="cat", timestamp=""))
        self.assertIsNone(should_start)

        # E
        await strategy.process_frame(VADUserStoppedSpeakingFrame())
        self.assertIsNone(should_start)

        # Transcription came between user start/stopped speaking, wait for timeout.
        await asyncio.sleep(AGGREGATION_TIMEOUT + 0.1)
        self.assertTrue(should_start)
        should_start = None

        # Arm for the next turn (the controller notifies stop strategies at turn start)
        await strategy.handle_user_turn_started()

        # S - new turn starts
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        self.assertIsNone(should_start)

        # T2
        await strategy.process_frame(
            TranscriptionFrame(text="How are you?", user_id="cat", timestamp="")
        )
        self.assertIsNone(should_start)

        # E
        await strategy.process_frame(VADUserStoppedSpeakingFrame())
        self.assertIsNone(should_start)

        # Transcription comes after user stopped speaking, we need to wait for
        # at least the aggregation timeout.
        await asyncio.sleep(AGGREGATION_TIMEOUT + 0.1)
        self.assertTrue(should_start)

    async def test_set1t2(self):
        strategy = await self._create_strategy()

        should_start = None

        @strategy.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(strategy, params):
            nonlocal should_start
            should_start = True

        # S
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        self.assertIsNone(should_start)

        # E
        await strategy.process_frame(VADUserStoppedSpeakingFrame())
        self.assertIsNone(should_start)

        # T1
        await strategy.process_frame(TranscriptionFrame(text="Hello!", user_id="cat", timestamp=""))
        self.assertIsNone(should_start)

        # T2
        await strategy.process_frame(
            TranscriptionFrame(text="How are you?", user_id="cat", timestamp="")
        )
        self.assertIsNone(should_start)

        # Transcription comes after user stopped speaking, we need to wait for
        # at least the aggregation timeout.
        await asyncio.sleep(AGGREGATION_TIMEOUT + 0.1)
        self.assertTrue(should_start)

    async def test_siet1it2(self):
        strategy = await self._create_strategy()

        should_start = None

        @strategy.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(strategy, params):
            nonlocal should_start
            should_start = True

        # S
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        self.assertIsNone(should_start)

        # I
        await strategy.process_frame(
            InterimTranscriptionFrame(text="Hello!", user_id="cat", timestamp="")
        )

        # E
        await strategy.process_frame(VADUserStoppedSpeakingFrame())
        self.assertIsNone(should_start)

        # T1
        await strategy.process_frame(TranscriptionFrame(text="Hello!", user_id="cat", timestamp=""))
        self.assertIsNone(should_start)

        # I
        await strategy.process_frame(
            InterimTranscriptionFrame(text="How", user_id="cat", timestamp="")
        )
        self.assertIsNone(should_start)

        # T2
        await strategy.process_frame(
            TranscriptionFrame(text="How are you?", user_id="cat", timestamp="")
        )
        self.assertIsNone(should_start)

        # Transcription comes after user stopped speaking, we need to wait for
        # at least the aggregation timeout.
        await asyncio.sleep(AGGREGATION_TIMEOUT + 0.1)
        self.assertTrue(should_start)

    async def test_t(self):
        """Transcription without VAD - uses fallback timeout."""
        strategy = await self._create_strategy()

        should_start = None

        @strategy.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(strategy, params):
            nonlocal should_start
            should_start = True

        # T
        await strategy.process_frame(TranscriptionFrame(text="Hello!", user_id="cat", timestamp=""))
        self.assertIsNone(should_start)

        # Transcription without VAD triggers fallback timeout.
        await asyncio.sleep(AGGREGATION_TIMEOUT + 0.1)
        self.assertTrue(should_start)

    async def test_it(self):
        """Interim + Transcription without VAD - uses fallback timeout."""
        strategy = await self._create_strategy()

        should_start = None

        @strategy.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(strategy, params):
            nonlocal should_start
            should_start = True

        # I
        await strategy.process_frame(
            InterimTranscriptionFrame(text="Hello!", user_id="cat", timestamp="")
        )

        # T
        await strategy.process_frame(TranscriptionFrame(text="Hello!", user_id="cat", timestamp=""))
        self.assertIsNone(should_start)

        # Transcription without VAD triggers fallback timeout.
        await asyncio.sleep(AGGREGATION_TIMEOUT + 0.1)
        self.assertTrue(should_start)

    async def test_sie_delay_it(self):
        strategy = await self._create_strategy()

        should_start = None

        @strategy.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(strategy, params):
            nonlocal should_start
            should_start = True

        # S
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        self.assertIsNone(should_start)

        # I
        await strategy.process_frame(
            InterimTranscriptionFrame(text="Hello!", user_id="cat", timestamp="")
        )

        # E
        await strategy.process_frame(VADUserStoppedSpeakingFrame())
        self.assertIsNone(should_start)

        # Delay - timeout expires but no transcript yet
        await asyncio.sleep(AGGREGATION_TIMEOUT + 0.1)
        # Still no trigger because no transcript received
        self.assertIsNone(should_start)

        # I
        await strategy.process_frame(
            InterimTranscriptionFrame(text="How", user_id="cat", timestamp="")
        )

        # T (finalized) - triggers immediately since timeout already elapsed
        await strategy.process_frame(
            TranscriptionFrame(text="How are you?", user_id="cat", timestamp="", finalized=True)
        )

        # Finalized transcript received after timeout, triggers immediately
        self.assertTrue(should_start)

    async def test_sie_delay_t(self):
        """Non-finalized transcript arriving after timeout triggers immediately."""
        strategy = await self._create_strategy()

        should_start = None

        @strategy.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(strategy, params):
            nonlocal should_start
            should_start = True

        # S
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        self.assertIsNone(should_start)

        # I
        await strategy.process_frame(
            InterimTranscriptionFrame(text="Hello!", user_id="cat", timestamp="")
        )

        # E
        await strategy.process_frame(VADUserStoppedSpeakingFrame())
        self.assertIsNone(should_start)

        # Delay - timeout expires but no transcript yet
        await asyncio.sleep(AGGREGATION_TIMEOUT + 0.1)
        # Still no trigger because no finalized transcript received
        self.assertIsNone(should_start)

        # T (non-finalized) - triggers immediately since timeout already elapsed
        await strategy.process_frame(TranscriptionFrame(text="Hello!", user_id="cat", timestamp=""))

        # Non-finalized transcript received after timeout, triggers immediately
        self.assertTrue(should_start)

    async def test_finalized_short_circuits_stt_wait(self):
        """Finalized transcript cancels the stt_timeout safety net.

        user_speech_timeout still runs to completion as a policy floor,
        but stt_timeout is skipped once STT says it's done. Net effect:
        the turn stops at user_speech_timeout, not stt_timeout.
        """
        stt_timeout = AGGREGATION_TIMEOUT * 4
        strategy = SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=AGGREGATION_TIMEOUT)
        await strategy.setup(frame_processor_setup(self.task_manager))
        await strategy.process_frame(
            STTMetadataFrame(service_name="test", ttfs_p99_latency=stt_timeout)
        )

        should_start = None

        @strategy.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(strategy, params):
            nonlocal should_start
            should_start = True

        # S → E: starts user_speech_timeout (short) and stt_timeout (long).
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        await strategy.process_frame(VADUserStoppedSpeakingFrame())

        # Finalized transcript arrives before user_speech_timeout elapses.
        await strategy.process_frame(
            TranscriptionFrame(text="Hello!", user_id="cat", timestamp="", finalized=True)
        )
        # user_speech_timeout is still running, so no trigger yet.
        self.assertIsNone(should_start)

        # user_speech_timeout elapses — stt_timeout was short-circuited,
        # so the turn stops now rather than waiting for stt_timeout.
        await asyncio.sleep(AGGREGATION_TIMEOUT + 0.1)
        self.assertTrue(should_start)

    async def test_finalized_frame_short_circuits_stt_wait(self):
        """A finalization confirmed after its text cancels the stt_timeout too.

        An STT's own endpointing can deliver the transcript before the VAD
        stop asks it to finalize; the confirmation then arrives without text,
        as a TranscriptionFinalizedFrame.
        """
        stt_timeout = AGGREGATION_TIMEOUT * 4
        strategy = SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=AGGREGATION_TIMEOUT)
        await strategy.setup(frame_processor_setup(self.task_manager))
        await strategy.process_frame(
            STTMetadataFrame(service_name="test", ttfs_p99_latency=stt_timeout)
        )

        should_start = None

        @strategy.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(strategy, params):
            nonlocal should_start
            should_start = True

        # S → T → E: the transcript is not finalized, so stt_timeout is armed.
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        await strategy.process_frame(TranscriptionFrame(text="Hello!", user_id="cat", timestamp=""))
        await strategy.process_frame(VADUserStoppedSpeakingFrame())

        await strategy.process_frame(TranscriptionFinalizedFrame())
        self.assertIsNone(should_start)

        # The turn stops at user_speech_timeout rather than at stt_timeout.
        await asyncio.sleep(AGGREGATION_TIMEOUT + 0.1)
        self.assertTrue(should_start)

    async def test_non_finalized_waits_full_stt_timeout(self):
        """Non-finalized transcript does not short-circuit stt_timeout.

        When STT never signals finalization, the stt_timeout safety net
        must run its full course — the turn should not stop until the
        longer of the two timers has elapsed.
        """
        stt_timeout = AGGREGATION_TIMEOUT * 4
        strategy = SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=AGGREGATION_TIMEOUT)
        await strategy.setup(frame_processor_setup(self.task_manager))
        await strategy.process_frame(
            STTMetadataFrame(service_name="test", ttfs_p99_latency=stt_timeout)
        )

        should_start = None

        @strategy.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(strategy, params):
            nonlocal should_start
            should_start = True

        # S → E: both timers start.
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        await strategy.process_frame(VADUserStoppedSpeakingFrame())

        # Non-finalized transcript during the wait.
        await strategy.process_frame(TranscriptionFrame(text="Hello!", user_id="cat", timestamp=""))

        # user_speech_timeout elapses but stt_timeout has not — no trigger.
        await asyncio.sleep(AGGREGATION_TIMEOUT + 0.1)
        self.assertIsNone(should_start)

        # Wait for the remainder of stt_timeout.
        await asyncio.sleep(stt_timeout - AGGREGATION_TIMEOUT + 0.1)
        self.assertTrue(should_start)

    async def test_fallback_uses_only_user_speech_timeout(self):
        """Fallback path (no VAD) ignores stt_timeout and uses only user_speech_timeout.

        stt_timeout is defined as "p99 after VAD stop" — without a VAD
        reference point it has no meaning. The fallback measures
        inactivity since the last transcript, which is user_speech_timeout.
        """
        stt_timeout = AGGREGATION_TIMEOUT * 4
        strategy = SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=AGGREGATION_TIMEOUT)
        await strategy.setup(frame_processor_setup(self.task_manager))
        await strategy.process_frame(
            STTMetadataFrame(service_name="test", ttfs_p99_latency=stt_timeout)
        )

        should_start = None

        @strategy.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(strategy, params):
            nonlocal should_start
            should_start = True

        # Transcript arrives without any VAD frame — fallback path.
        await strategy.process_frame(TranscriptionFrame(text="Hello!", user_id="cat", timestamp=""))

        # The fallback timer is user_speech_timeout, not stt_timeout.
        await asyncio.sleep(AGGREGATION_TIMEOUT + 0.1)
        self.assertTrue(should_start)

    async def test_turn_start_mid_utterance_falsely_stops_turn(self):
        """Test that a mid-utterance turn start does not falsely stop the turn.

        ``UserTurnController`` calls ``handle_user_turn_started`` on all stop
        strategies when a turn starts (see ``_trigger_user_turn_start``),
        which can happen right after a ``VADUserStartedSpeakingFrame`` with
        no matching stop yet — the user is still speaking. The callback must
        preserve that live VAD state so a finalized transcript for a
        mid-utterance segment (as streaming STT services emit) is not
        treated as the no-VAD fallback and stopped by ``user_speech_timeout``
        while the user never stopped talking.
        """
        strategy = await self._create_strategy()

        stop_count = 0

        @strategy.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(strategy, params):
            nonlocal stop_count
            stop_count += 1

        # User starts speaking; VAD reports start.
        await strategy.process_frame(VADUserStartedSpeakingFrame())

        # Turn start, as UserTurnController performs when the turn begins.
        # No VADUserStoppedSpeakingFrame has been received — the user is
        # still speaking.
        await strategy.handle_user_turn_started()

        # Streaming STT finalizes a mid-utterance segment while the user is
        # still talking (no VAD stop event was ever emitted).
        await strategy.process_frame(
            TranscriptionFrame(
                text="So I was thinking", user_id="cat", timestamp="", finalized=True
            )
        )

        # The user never stopped speaking, so the turn must not stop just
        # because user_speech_timeout elapses.
        await asyncio.sleep(AGGREGATION_TIMEOUT + 0.1)
        self.assertEqual(stop_count, 0)

    async def test_turn_callbacks_clear_stale_text_no_premature_stop(self):
        """Turn callbacks clear stale text and cancel timeouts, preventing premature stop.

        Reproduces the bug from issue #4053: after turn 1 completes and the
        stop callback runs, a late transcription sets _text. Arming at turn 2
        start (handle_user_turn_started) should clear the stale _text so no
        premature stop occurs on VAD stop.
        """
        strategy = await self._create_strategy()

        stop_count = 0

        @strategy.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(strategy, params):
            nonlocal stop_count
            stop_count += 1

        # === Turn 1: S-T-E ===
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        await strategy.process_frame(TranscriptionFrame(text="Hello!", user_id="cat", timestamp=""))
        await strategy.process_frame(VADUserStoppedSpeakingFrame())
        await asyncio.sleep(AGGREGATION_TIMEOUT + 0.1)
        self.assertEqual(stop_count, 1)

        # Turn 1 ends (as the controller notifies stop strategies at turn stop)
        await strategy.handle_user_turn_stopped()

        # === Late transcription arrives between turns ===
        await strategy.process_frame(TranscriptionFrame(text="Hello!", user_id="cat", timestamp=""))

        # Turn 2 arms (the controller notifies stop strategies at turn start)
        await strategy.handle_user_turn_started()

        # === Turn 2: S-T-E (transcription arrives during turn) ===
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        await strategy.process_frame(
            TranscriptionFrame(text="How are you?", user_id="cat", timestamp="")
        )
        await strategy.process_frame(VADUserStoppedSpeakingFrame())

        # Wait for timeout — should get turn 2 stop with the real transcription
        await asyncio.sleep(AGGREGATION_TIMEOUT + 0.1)
        self.assertEqual(stop_count, 2)

    async def test_late_turn_start_keeps_the_vad_stop(self):
        """A transcript that starts the turn after the VAD stop is timed from that stop.

        A start strategy that starts the turn from a transcript can do so after
        VAD has stopped. user_speech_timeout already ran from the VAD stop, so
        the turn ends on the transcript.
        """
        strategy = await self._create_strategy()

        stop_count = 0

        @strategy.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(strategy, params):
            nonlocal stop_count
            stop_count += 1

        vad_stop = VADUserStoppedSpeakingFrame()
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        await strategy.process_frame(vad_stop)

        # user_speech_timeout elapses before the transcript arrives.
        await asyncio.sleep(AGGREGATION_TIMEOUT + 0.1)
        self.assertEqual(stop_count, 0)

        # The transcript starts the turn within the window (pinned, so a slow
        # runner can't age the VAD stop out), then reaches the strategy.
        with patch(
            "pipecat.turns.user_stop.speech_timeout_user_turn_stop_strategy.time.time",
            return_value=vad_stop.timestamp + LATE_TURN_START_SECS / 2,
        ):
            await strategy.handle_user_turn_started()
        await strategy.process_frame(TranscriptionFrame(text="Yes.", user_id="cat", timestamp=""))
        self.assertEqual(stop_count, 1)

    async def test_late_turn_start_after_an_old_vad_stop_falls_back(self):
        """A VAD stop older than LATE_TURN_START_SECS doesn't time the turn.

        It belongs to speech that started no turn, so the turn is timed from
        its transcript, as in the no-VAD fallback.
        """
        strategy = await self._create_strategy()

        stop_count = 0

        @strategy.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(strategy, params):
            nonlocal stop_count
            stop_count += 1

        await strategy.process_frame(VADUserStartedSpeakingFrame())
        await strategy.process_frame(
            VADUserStoppedSpeakingFrame(timestamp=time.time() - 2 * LATE_TURN_START_SECS)
        )
        await asyncio.sleep(AGGREGATION_TIMEOUT + 0.1)

        await strategy.handle_user_turn_started()
        await strategy.process_frame(TranscriptionFrame(text="Okay.", user_id="cat", timestamp=""))
        self.assertEqual(stop_count, 0)

        await asyncio.sleep(AGGREGATION_TIMEOUT + 0.1)
        self.assertEqual(stop_count, 1)

    async def test_cleanup_drops_a_pending_vad_stop(self):
        """An instance set up again doesn't keep a VAD stop whose timers were cancelled.

        Re-applying strategies cleans them up and sets them up again. A turn a
        transcript then starts is timed from the transcript.
        """
        strategy = await self._create_strategy()

        stop_count = 0

        @strategy.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(strategy, params):
            nonlocal stop_count
            stop_count += 1

        await strategy.process_frame(VADUserStartedSpeakingFrame())
        await strategy.process_frame(VADUserStoppedSpeakingFrame())

        # The strategies are re-applied while user_speech_timeout is running.
        await strategy.cleanup()
        await strategy.setup(frame_processor_setup(self.task_manager))

        await strategy.handle_user_turn_started()
        await strategy.process_frame(TranscriptionFrame(text="Yes.", user_id="cat", timestamp=""))
        await asyncio.sleep(AGGREGATION_TIMEOUT + 0.1)
        self.assertEqual(stop_count, 1)


class TestSpeechTimeoutStopSecsWarnings(unittest.IsolatedAsyncioTestCase):
    """Tests for stop_secs misconfiguration warnings."""

    async def asyncSetUp(self) -> None:
        self.task_manager = TaskManager()

    async def _create_strategy(self, stt_timeout=0.35):
        strategy = SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=AGGREGATION_TIMEOUT)
        await strategy.setup(frame_processor_setup(self.task_manager))
        await strategy.process_frame(
            STTMetadataFrame(service_name="test", ttfs_p99_latency=stt_timeout)
        )
        return strategy

    @patch("pipecat.turns.user_stop.speech_timeout_user_turn_stop_strategy.logger")
    async def test_warns_on_non_default_stop_secs(self, mock_logger):
        # Use high stt_timeout so only Warning A fires (stop_secs < stt_timeout)
        strategy = await self._create_strategy(stt_timeout=1.0)

        await strategy.process_frame(VADUserStartedSpeakingFrame())
        await strategy.process_frame(VADUserStoppedSpeakingFrame(stop_secs=0.5))

        mock_logger.warning.assert_called_once()
        self.assertIn("differs from the recommended default", mock_logger.warning.call_args[0][0])

    @patch("pipecat.turns.user_stop.speech_timeout_user_turn_stop_strategy.logger")
    async def test_warns_on_stop_secs_gte_stt_timeout(self, mock_logger):
        strategy = await self._create_strategy(stt_timeout=0.35)

        await strategy.process_frame(VADUserStartedSpeakingFrame())
        await strategy.process_frame(VADUserStoppedSpeakingFrame(stop_secs=0.5))

        # Both warnings fire: non-default stop_secs AND stop_secs >= stt_timeout
        self.assertEqual(mock_logger.warning.call_count, 2)
        self.assertIn("collapsed to 0s", mock_logger.warning.call_args_list[1][0][0])

    @patch("pipecat.turns.user_stop.speech_timeout_user_turn_stop_strategy.logger")
    async def test_warns_only_once(self, mock_logger):
        # Use high stt_timeout so only Warning A fires
        strategy = await self._create_strategy(stt_timeout=1.0)

        # First VAD stop — triggers warning
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        await strategy.process_frame(VADUserStoppedSpeakingFrame(stop_secs=0.5))
        self.assertEqual(mock_logger.warning.call_count, 1)

        # Second VAD stop — no duplicate warning
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        await strategy.process_frame(VADUserStoppedSpeakingFrame(stop_secs=0.5))
        self.assertEqual(mock_logger.warning.call_count, 1)

    @patch("pipecat.turns.user_stop.speech_timeout_user_turn_stop_strategy.logger")
    async def test_warning_resets_on_new_stt_metadata(self, mock_logger):
        # Use high stt_timeout so only Warning A fires
        strategy = await self._create_strategy(stt_timeout=1.0)

        await strategy.process_frame(VADUserStartedSpeakingFrame())
        await strategy.process_frame(VADUserStoppedSpeakingFrame(stop_secs=0.5))
        self.assertEqual(mock_logger.warning.call_count, 1)

        # New STTMetadataFrame resets the warned flag
        await strategy.process_frame(STTMetadataFrame(service_name="test", ttfs_p99_latency=1.0))

        await strategy.process_frame(VADUserStartedSpeakingFrame())
        await strategy.process_frame(VADUserStoppedSpeakingFrame(stop_secs=0.5))
        self.assertEqual(mock_logger.warning.call_count, 2)

    @patch("pipecat.turns.user_stop.speech_timeout_user_turn_stop_strategy.logger")
    async def test_no_warning_on_default_stop_secs(self, mock_logger):
        strategy = await self._create_strategy()

        await strategy.process_frame(VADUserStartedSpeakingFrame())
        await strategy.process_frame(VADUserStoppedSpeakingFrame(stop_secs=0.2))

        mock_logger.warning.assert_not_called()


class TestExternalUserTurnCompletionStopStrategy(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.task_manager = TaskManager()

    async def _create_strategy(self):
        strategy = ExternalUserTurnCompletionStopStrategy()
        await strategy.setup(frame_processor_setup(self.task_manager))
        return strategy

    async def test_finalizes_on_completion(self):
        """The strategy fires on_user_turn_stopped on UserTurnInferenceCompletedFrame.

        The stale-completion-while-speaking gate lives in the controller (which
        holds the authoritative user-speaking state), not in this strategy; see
        test_user_turn_controller.py.
        """
        strategy = await self._create_strategy()

        finalized = False

        @strategy.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(strategy, params):
            nonlocal finalized
            finalized = True

        await strategy.process_frame(UserTurnInferenceCompletedFrame())
        self.assertTrue(finalized)


class TestExternalUserTurnStopStrategy(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.task_manager = TaskManager()

    async def _run_turn(self, strategy, *, started, stopped):
        """Drive one turn through the strategy and return the stop params."""
        params = None

        @strategy.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(strategy, stop_params):
            nonlocal params
            params = stop_params

        await strategy.process_frame(started)
        await strategy.process_frame(TranscriptionFrame(text="Hello!", user_id="", timestamp="now"))
        await strategy.process_frame(stopped)
        return params

    async def test_external_strategy(self):
        strategy = ExternalUserTurnStopStrategy()
        await strategy.setup(frame_processor_setup(self.task_manager))

        should_start = None

        @strategy.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(strategy, params):
            nonlocal should_start
            should_start = True

        await strategy.process_frame(VADUserStartedSpeakingFrame())
        self.assertFalse(should_start)

        await strategy.process_frame(UserStartedSpeakingFrame())
        self.assertFalse(should_start)

        await strategy.process_frame(UserStoppedSpeakingFrame())
        self.assertFalse(should_start)

        await strategy.process_frame(UserStartedSpeakingFrame())
        self.assertFalse(should_start)

        await strategy.process_frame(
            TranscriptionFrame(text="How are you?", user_id="cat", timestamp="")
        )
        self.assertFalse(should_start)

        await strategy.process_frame(UserStoppedSpeakingFrame())
        self.assertTrue(should_start)
        await strategy.cleanup()

    async def test_proposal_finalizes_with_emission_enabled(self):
        strategy = ExternalUserTurnStopStrategy()
        await strategy.setup(frame_processor_setup(self.task_manager))
        params = await self._run_turn(
            strategy,
            started=ProposedUserStartedSpeakingFrame(),
            stopped=ProposedUserStoppedSpeakingFrame(),
        )
        self.assertIsNotNone(params)
        self.assertTrue(params.enable_user_speaking_frames)
        await strategy.cleanup()

    async def test_real_turn_frame_finalizes_with_emission_suppressed(self):
        strategy = ExternalUserTurnStopStrategy()
        await strategy.setup(frame_processor_setup(self.task_manager))
        params = await self._run_turn(
            strategy,
            started=UserStartedSpeakingFrame(),
            stopped=UserStoppedSpeakingFrame(),
        )
        self.assertIsNotNone(params)
        self.assertFalse(params.enable_user_speaking_frames)
        await strategy.cleanup()

    async def test_no_decisions_while_no_turn_is_open(self):
        """The strategy stays quiet between turns, with wait_for_transcript off too.

        That's how realtime mode configures this strategy.
        """
        strategy = ExternalUserTurnStopStrategy(timeout=0.05, wait_for_transcript=False)
        await strategy.setup(frame_processor_setup(self.task_manager))

        fired = 0

        @strategy.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(strategy, params):
            nonlocal fired
            fired += 1

        # Never started a turn: nothing decides.
        await asyncio.sleep(0.3)
        self.assertEqual(fired, 0)

        # Once a turn opens, the stop signal ends it.
        await strategy.handle_user_turn_started()
        await strategy.process_frame(ProposedUserStoppedSpeakingFrame())
        self.assertEqual(fired, 1)

        # And falls silent again after the turn ends.
        await strategy.handle_user_turn_stopped()
        await asyncio.sleep(0.3)
        self.assertEqual(fired, 1)

        await strategy.cleanup()

    async def test_deferred_finalization_keeps_the_signals_emission_flags(self):
        """Finalization from the transcript timeout carries the right flags.

        A transcript that arrives after the stop signal closes the turn from
        the transcript timer, long after the signal that determined whether
        emission is suppressed. This ordering happens with services whose
        stop signal and transcript come from independent events; a service
        that pushes the transcript before proposing the stop takes the
        immediate path instead.
        """
        strategy = ExternalUserTurnStopStrategy(timeout=0.05)
        await strategy.setup(frame_processor_setup(self.task_manager))

        params = None

        @strategy.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(strategy, stop_params):
            nonlocal params
            params = stop_params

        # The controller opens the turn on every stop strategy before any
        # signals arrive; the timer path only runs while a turn is open.
        await strategy.handle_user_turn_started()

        # Stop signal first, transcript after: the stop resolves from the
        # transcript timer.
        await strategy.process_frame(UserStartedSpeakingFrame())
        await strategy.process_frame(UserStoppedSpeakingFrame())
        self.assertIsNone(params)

        await strategy.process_frame(TranscriptionFrame(text="Hello!", user_id="", timestamp="now"))
        await asyncio.sleep(0.15)
        self.assertIsNotNone(params)
        self.assertFalse(params.enable_user_speaking_frames)
        await strategy.cleanup()

    async def test_a_finalized_transcript_after_the_stop_signal_ends_the_turn_at_once(self):
        """A finalized transcript is the last of the turn's text, so nothing is left to wait for."""
        strategy = ExternalUserTurnStopStrategy(timeout=10.0)
        decisions = await self._open_turn(strategy)

        await strategy.process_frame(ProposedUserStartedSpeakingFrame())
        await strategy.process_frame(ProposedUserStoppedSpeakingFrame())
        self.assertEqual(decisions, [])

        await strategy.process_frame(
            TranscriptionFrame(text="Hello!", user_id="", timestamp="now", finalized=True)
        )
        self.assertEqual(len(decisions), 1)
        await strategy.cleanup()

    async def test_a_finalized_frame_after_the_text_ends_the_turn_at_once(self):
        """The text came first and its finalization after, with no text of its own."""
        strategy = ExternalUserTurnStopStrategy(timeout=10.0)
        decisions = await self._open_turn(strategy)

        await strategy.process_frame(ProposedUserStartedSpeakingFrame())
        await strategy.process_frame(ProposedUserStoppedSpeakingFrame())
        await strategy.process_frame(TranscriptionFrame(text="Hello!", user_id="", timestamp="now"))
        self.assertEqual(decisions, [])

        await strategy.process_frame(TranscriptionFinalizedFrame())
        self.assertEqual(len(decisions), 1)

        # It brings no new text, so it is not worth a second decision.
        await strategy.process_frame(TranscriptionFinalizedFrame())
        self.assertEqual(len(decisions), 1)
        await strategy.cleanup()

    async def test_a_finalized_transcript_while_the_user_speaks_waits_for_the_stop_signal(self):
        strategy = ExternalUserTurnStopStrategy(timeout=10.0)
        decisions = await self._open_turn(strategy)

        await strategy.process_frame(ProposedUserStartedSpeakingFrame())
        await strategy.process_frame(
            TranscriptionFrame(text="Hello!", user_id="", timestamp="now", finalized=True)
        )
        self.assertEqual(decisions, [])

        await strategy.process_frame(ProposedUserStoppedSpeakingFrame())
        self.assertEqual(len(decisions), 1)
        await strategy.cleanup()

    async def _open_turn(self, strategy) -> list:
        decisions = []

        @strategy.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(strategy, params):
            decisions.append(params)

        await strategy.setup(frame_processor_setup(self.task_manager))
        await strategy.handle_user_turn_started()
        return decisions

    async def _say(self, strategy, text: str):
        await strategy.process_frame(ProposedUserStartedSpeakingFrame())
        await strategy.process_frame(TranscriptionFrame(text=text, user_id="", timestamp="now"))
        await strategy.process_frame(ProposedUserStoppedSpeakingFrame())

    async def test_it_decides_once_while_the_turn_stays_open(self):
        strategy = ExternalUserTurnStopStrategy(timeout=0.05)
        decisions = await self._open_turn(strategy)

        await self._say(strategy, "Hello!")
        await asyncio.sleep(0.3)

        self.assertEqual(len(decisions), 1)
        await strategy.cleanup()

    async def test_speech_the_service_did_not_hear_lets_it_decide_again(self):
        """VAD hearing a cough clears the controller's decisions, so it decides again after it."""
        strategy = ExternalUserTurnStopStrategy(timeout=0.05)
        decisions = await self._open_turn(strategy)
        await self._say(strategy, "Hello!")

        await strategy.process_frame(VADUserStartedSpeakingFrame())
        await strategy.process_frame(VADUserStoppedSpeakingFrame())

        self.assertEqual(len(decisions), 2)
        await strategy.cleanup()

    async def test_speech_the_service_heard_waits_for_its_stop(self):
        strategy = ExternalUserTurnStopStrategy(timeout=0.05)
        decisions = await self._open_turn(strategy)
        await self._say(strategy, "Hello!")

        await strategy.process_frame(ProposedUserStartedSpeakingFrame())
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        await strategy.process_frame(VADUserStoppedSpeakingFrame())
        self.assertEqual(len(decisions), 1)

        await strategy.process_frame(ProposedUserStoppedSpeakingFrame())
        self.assertEqual(len(decisions), 2)
        await strategy.cleanup()

    async def test_new_text_after_the_decision_gets_a_decision_of_its_own(self):
        strategy = ExternalUserTurnStopStrategy(timeout=0.05)
        decisions = await self._open_turn(strategy)
        await self._say(strategy, "Book a flight")

        await strategy.process_frame(
            TranscriptionFrame(text=" to Boston", user_id="", timestamp="now")
        )
        await asyncio.sleep(0.15)

        self.assertEqual(len(decisions), 2)
        await strategy.cleanup()

    async def test_a_transcription_in_pieces_after_the_stop_gets_one_decision(self):
        strategy = ExternalUserTurnStopStrategy(timeout=0.1)
        decisions = await self._open_turn(strategy)
        await strategy.process_frame(ProposedUserStartedSpeakingFrame())
        await strategy.process_frame(ProposedUserStoppedSpeakingFrame())

        await strategy.process_frame(
            TranscriptionFrame(text="Book a flight", user_id="", timestamp="now")
        )
        await asyncio.sleep(0.05)
        await strategy.process_frame(
            TranscriptionFrame(text=" to Boston", user_id="", timestamp="now")
        )
        self.assertEqual(decisions, [])

        await asyncio.sleep(0.2)
        self.assertEqual(len(decisions), 1)
        await strategy.cleanup()

    async def test_subclass_can_delay_finalization(self):
        """A subclass can shift turn-stop timing — the motivator for proposals.

        Mirrors ``GracePeriodUserTurnStopStrategy`` from
        ``examples/turn-management/turn-management-custom-external-turn-strategy.py``.
        """

        class DelayedStopStrategy(ExternalUserTurnStopStrategy):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.pending = None

            async def process_frame(self, frame):
                if isinstance(frame, ProposedUserStartedSpeakingFrame) and self.pending:
                    task, self.pending = self.pending, None
                    await self.cancel_task(task)
                return await super().process_frame(frame)

            async def report_user_turn_stopped(self, *, enable_user_speaking_frames=None):
                if self.pending:
                    return
                self.pending = self.create_task(self._finalize_later(enable_user_speaking_frames))

            async def _finalize_later(self, enable_user_speaking_frames):
                await asyncio.sleep(0.2)
                self.pending = None
                await super().report_user_turn_stopped(
                    enable_user_speaking_frames=enable_user_speaking_frames
                )

        strategy = DelayedStopStrategy()
        await strategy.setup(frame_processor_setup(self.task_manager))

        stop_params = None

        @strategy.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(strategy, params):
            nonlocal stop_params
            stop_params = params

        await strategy.process_frame(ProposedUserStartedSpeakingFrame())
        await strategy.process_frame(TranscriptionFrame(text="Hello!", user_id="", timestamp="now"))
        await strategy.process_frame(ProposedUserStoppedSpeakingFrame())
        # The base strategy would have finalized by now; this one holds the turn.
        self.assertIsNone(stop_params)

        # Resuming within the grace period keeps the turn open.
        await strategy.process_frame(ProposedUserStartedSpeakingFrame())
        await asyncio.sleep(0.3)
        self.assertIsNone(stop_params)

        # Falling silent again lets the delayed finalization through, still
        # carrying the emission setting the decide path handed the override.
        await strategy.process_frame(ProposedUserStoppedSpeakingFrame())
        await asyncio.sleep(0.3)
        self.assertIsNotNone(stop_params)
        self.assertTrue(stop_params.enable_user_speaking_frames)

        await strategy.cleanup()


class TestBaseUserTurnStopStrategyDeprecations(unittest.IsolatedAsyncioTestCase):
    async def _capture_params(self, strategy):
        captured = []

        @strategy.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(strategy, params):
            captured.append(params)

        return captured

    async def test_enable_user_speaking_frames_warns(self):
        with self.assertWarns(DeprecationWarning) as caught:
            BaseUserTurnStopStrategy(enable_user_speaking_frames=False)
        self.assertIn("enable_user_speaking_frames", str(caught.warning))

    async def test_enable_user_speaking_frames_applies(self):
        with self.assertWarns(DeprecationWarning):
            strategy = BaseUserTurnStopStrategy(enable_user_speaking_frames=False)
        captured = await self._capture_params(strategy)

        await strategy.report_user_turn_stopped()
        self.assertFalse(captured[0].enable_user_speaking_frames)

    async def test_omitting_enable_user_speaking_frames_is_silent(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            strategy = BaseUserTurnStopStrategy()
        captured = await self._capture_params(strategy)

        await strategy.report_user_turn_stopped()
        self.assertTrue(captured[0].enable_user_speaking_frames)

    async def test_an_override_of_the_deprecated_trigger_still_gets_reports(self):
        with self.assertWarns(DeprecationWarning):

            class OldStopStrategy(BaseUserTurnStopStrategy):
                def __init__(self):
                    super().__init__()
                    self.calls = 0

                async def trigger_user_turn_stopped(self, *, enable_user_speaking_frames=None):
                    self.calls += 1
                    await super().trigger_user_turn_stopped(
                        enable_user_speaking_frames=enable_user_speaking_frames
                    )

        strategy = OldStopStrategy()
        captured = await self._capture_params(strategy)

        await strategy.report_user_turn_stopped(enable_user_speaking_frames=False)
        self.assertEqual(strategy.calls, 1)
        self.assertEqual([p.enable_user_speaking_frames for p in captured], [False])

        # The old method never confirmed a speculation, so a confirmation skips it.
        await strategy.report_user_turn_stopped(confirms_speculation=True)
        self.assertEqual(strategy.calls, 1)
        self.assertTrue(captured[-1].confirms_speculation)

    async def test_a_half_migrated_override_reports_once(self):
        """An override of the old method that calls the new one through super()."""
        with self.assertWarns(DeprecationWarning):

            class HalfMigrated(BaseUserTurnStopStrategy):
                def __init__(self):
                    super().__init__()
                    self.calls = 0

                async def trigger_user_turn_stopped(self, *, enable_user_speaking_frames=None):
                    self.calls += 1
                    await super().report_user_turn_stopped(
                        enable_user_speaking_frames=enable_user_speaking_frames
                    )

        strategy = HalfMigrated()
        captured = await self._capture_params(strategy)

        await strategy.report_user_turn_stopped(enable_user_speaking_frames=False)

        self.assertEqual(strategy.calls, 1)
        self.assertEqual([p.enable_user_speaking_frames for p in captured], [False])

    async def test_a_half_migrated_override_reports_once_from_its_own_task(self):
        """As the custom external turn strategy example does after a grace period."""
        with self.assertWarns(DeprecationWarning):

            class DelayedHalfMigrated(BaseUserTurnStopStrategy):
                def __init__(self):
                    super().__init__()
                    self.calls = 0

                async def trigger_user_turn_stopped(self, *, enable_user_speaking_frames=None):
                    self.calls += 1
                    self.create_task(self._report_later(enable_user_speaking_frames))

                async def _report_later(self, enable_user_speaking_frames):
                    await asyncio.sleep(0.05)
                    await super().report_user_turn_stopped(
                        enable_user_speaking_frames=enable_user_speaking_frames
                    )

        strategy = DelayedHalfMigrated()
        await strategy.setup(frame_processor_setup(TaskManager()))
        captured = await self._capture_params(strategy)

        await strategy.report_user_turn_stopped()
        await asyncio.sleep(0.2)

        self.assertEqual(strategy.calls, 1)
        self.assertEqual(len(captured), 1)
        await strategy.cleanup()

    async def test_the_deprecated_speculation_methods_still_fire(self):
        strategy = BaseUserTurnStopStrategy()
        speculations, cancels = [], []

        @strategy.event_handler("on_user_turn_inference_triggered")
        async def on_user_turn_inference_triggered(strategy, speculation):
            speculations.append(speculation)

        @strategy.event_handler("on_user_turn_speculation_cancelled")
        async def on_user_turn_speculation_cancelled(strategy):
            cancels.append(None)

        speculation = UserTurnSpeculation("Hello")
        await strategy.trigger_user_turn_inference_triggered(speculation=speculation)
        await strategy.trigger_user_turn_speculation_cancelled()

        self.assertEqual(speculations, [speculation])
        self.assertEqual(cancels, [None])


class TestInferenceWithoutSpeculation(unittest.IsolatedAsyncioTestCase):
    async def test_a_call_without_a_speculation_warns_once_and_is_ignored(self):
        strategy = BaseUserTurnStopStrategy()
        await strategy.setup(frame_processor_setup(TaskManager()))
        fired = []

        @strategy.event_handler("on_user_turn_inference_triggered")
        async def on_user_turn_inference_triggered(strategy, speculation):
            fired.append(speculation)

        messages = []
        sink = logger.add(lambda m: messages.append(m.record["message"]), level="WARNING")
        try:
            await strategy.trigger_user_turn_inference_triggered()
            await strategy.trigger_user_turn_inference_triggered()
        finally:
            logger.remove(sink)

        self.assertEqual(fired, [])
        warned = [m for m in messages if "without a speculation" in m]
        self.assertEqual(len(warned), 1)
        await strategy.cleanup()


if __name__ == "__main__":
    unittest.main()
