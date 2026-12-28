#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import contextlib
import os
import unittest
from unittest.mock import patch

import numpy as np

# First: it imports Pipecat's Krisp modules with a stand-in krisp_audio.
from tests.krisp_helpers import install_fake_krisp, model_file  # isort: split

from pipecat.audio.krisp_instance import krisp_sdk_ip_accepts_bot_speaking
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    InputAudioRawFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.turns.user_start import BaseUserTurnStartStrategy
from pipecat.turns.user_start.krisp_viva_ip_user_turn_start_strategy import (
    KrispVivaIPUserTurnStartStrategy,
)
from pipecat.turns.user_stop import ExternalUserTurnStopStrategy
from pipecat.turns.user_turn_controller import UserTurnController
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup


def _samples(num_samples: int, start: int = 0) -> np.ndarray:
    """Distinct int16 samples, so a test can tell which ones were processed."""
    return (np.arange(start, start + num_samples) % 20000 - 10000).astype(np.int16)


def _audio_frame(samples: np.ndarray | None = None, sample_rate: int = 16000):
    """An audio frame, by default one 20 ms IP frame at 16 kHz."""
    if samples is None:
        samples = _samples(sample_rate // 50)
    return InputAudioRawFrame(audio=samples.tobytes(), sample_rate=sample_rate, num_channels=1)


def _as_float(samples: np.ndarray) -> np.ndarray:
    return samples.astype(np.float32) / 32768.0


class TestKrispVivaIPUserTurnStartStrategy(unittest.IsolatedAsyncioTestCase):
    """Tests for KrispVivaIPUserTurnStartStrategy on a fake Krisp SDK."""

    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.model_path = stack.enter_context(model_file())
        self.krisp, self.sdk_manager = stack.enter_context(install_fake_krisp(version=(1, 14, 0)))

    def ip_calls(self) -> list[tuple]:
        """Every IP process() call, across sessions."""
        return [call for session in self.krisp.sessions_of("ip") for call in session.calls]

    def set_probability(self, probability: float):
        self.krisp.probabilities["ip"] = probability

    def use_old_sdk(self):
        """Make the SDK an older one, whose IP process() takes no bot-speaking flag."""
        self.krisp.version = (1, 13, 3)

    def make_strategy(
        self, *, threshold: float = 0.5, frame_duration_ms: int = 20
    ) -> KrispVivaIPUserTurnStartStrategy:
        strategy = KrispVivaIPUserTurnStartStrategy(
            model_path=self.model_path,
            threshold=threshold,
            frame_duration_ms=frame_duration_ms,
            api_key="test-key",
        )
        self.addAsyncCleanup(strategy.cleanup)
        return strategy

    def count_turns(self, strategy: KrispVivaIPUserTurnStartStrategy) -> list:
        """Record every user turn the strategy starts."""
        turns = []

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            turns.append(params)

        return turns

    async def test_interruption_detected_emits_turn(self):
        self.set_probability(0.87)
        strategy = self.make_strategy(threshold=0.5)
        turns = self.count_turns(strategy)

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        self.assertEqual(len(turns), 0)
        samples = _samples(320)
        await strategy.process_frame(_audio_frame(samples))

        self.assertEqual(len(turns), 1)
        [(frame, speech_active, bot_speaking)] = self.ip_calls()
        np.testing.assert_array_equal(frame, _as_float(samples))
        self.assertEqual((speech_active, bot_speaking), (True, True))

    async def test_session_configuration(self):
        """The session uses the model, the audio's sample rate and the frame duration."""
        strategy = self.make_strategy(frame_duration_ms=10)

        await strategy.process_frame(_audio_frame(_samples(480), sample_rate=48000))

        [session] = self.krisp.sessions_of("ip")
        self.assertEqual(session.model_path, self.model_path)
        self.assertEqual(session.sample_rate, 48000)
        self.assertEqual(session.frame_duration, 10)
        self.assertEqual([len(frame) for frame in session.frames], [480])

    async def test_session_recreated_on_sample_rate_change(self):
        """Audio at a new sample rate gets a new session; the same rate keeps it."""
        strategy = self.make_strategy()

        await strategy.process_frame(_audio_frame(_samples(320), sample_rate=16000))
        await strategy.process_frame(_audio_frame(_samples(320), sample_rate=16000))
        await strategy.process_frame(_audio_frame(_samples(960), sample_rate=48000))

        first, second = self.krisp.sessions_of("ip")
        self.assertEqual((first.sample_rate, second.sample_rate), (16000, 48000))
        self.assertEqual((len(first.calls), len(second.calls)), (2, 1))
        self.assertTrue(first.released)

    async def test_backchannel_suppressed(self):
        self.set_probability(0.23)
        strategy = self.make_strategy(threshold=0.5)
        turns = self.count_turns(strategy)

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        await strategy.process_frame(_audio_frame())

        self.assertEqual(turns, [])
        self.assertEqual(len(self.ip_calls()), 1)

    async def test_reset_on_vad_stopped_clears_state(self):
        self.set_probability(0.1)
        strategy = self.make_strategy(threshold=0.5)
        turns = self.count_turns(strategy)

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        await strategy.process_frame(_audio_frame())
        await strategy.process_frame(VADUserStoppedSpeakingFrame())
        # A high probability no longer starts a turn: the user stopped speaking.
        self.set_probability(0.99)
        await strategy.process_frame(_audio_frame())

        # process() is still called (continuous state), but with speech inactive.
        self.assertEqual([call[1] for call in self.ip_calls()], [True, False])
        self.assertEqual(turns, [])

    async def test_reset_on_bot_stopped_clears_state(self):
        self.set_probability(0.1)
        strategy = self.make_strategy(threshold=0.5)
        turns = self.count_turns(strategy)

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        await strategy.process_frame(_audio_frame())
        await strategy.process_frame(BotStoppedSpeakingFrame())
        self.assertEqual(len(turns), 1)
        # The user turn controller resets the strategy once the turn starts.
        await strategy.handle_user_turn_started()
        self.set_probability(0.99)
        await strategy.process_frame(_audio_frame())

        self.assertEqual([call[1] for call in self.ip_calls()], [True, False])
        self.assertEqual(len(turns), 1)

    async def test_no_op_before_vad_start(self):
        self.set_probability(0.99)
        strategy = self.make_strategy()
        turns = self.count_turns(strategy)

        await strategy.process_frame(_audio_frame())

        # process() is called (continuous state) even before VAD start, but a
        # high probability doesn't start a turn without speech.
        self.assertEqual([call[1:] for call in self.ip_calls()], [(False, False)])
        self.assertEqual(turns, [])

    async def test_bot_speaking_flag_is_forwarded_to_model(self):
        self.set_probability(0.1)
        strategy = self.make_strategy()

        await strategy.process_frame(_audio_frame())
        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(_audio_frame())
        await strategy.process_frame(BotStoppedSpeakingFrame())
        await strategy.process_frame(_audio_frame())

        self.assertEqual([call[2] for call in self.ip_calls()], [False, True, False])

    async def test_vad_start_while_bot_silent_triggers_turn_immediately(self):
        strategy = self.make_strategy()
        turns = self.count_turns(strategy)

        await strategy.process_frame(VADUserStartedSpeakingFrame())

        self.assertEqual(len(turns), 1)
        self.assertEqual(self.ip_calls(), [])

    async def test_silent_bot_turn_does_not_trigger_twice(self):
        self.set_probability(0.99)
        strategy = self.make_strategy()
        turns = self.count_turns(strategy)

        await strategy.process_frame(VADUserStartedSpeakingFrame())
        await strategy.process_frame(_audio_frame())

        self.assertEqual(len(turns), 1)

    async def test_old_ip_api_calls_process_without_bot_speaking(self):
        self.use_old_sdk()
        strategy = self.make_strategy()

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        await strategy.process_frame(_audio_frame())

        [call] = self.ip_calls()
        self.assertEqual(len(call), 2)
        self.assertTrue(call[1])

    async def test_old_ip_api_silent_bot_still_classifies_with_model(self):
        self.use_old_sdk()
        self.set_probability(0.1)
        strategy = self.make_strategy(threshold=0.5)
        turns = self.count_turns(strategy)

        await strategy.process_frame(VADUserStartedSpeakingFrame())
        self.assertEqual(turns, [])
        await strategy.process_frame(_audio_frame())
        self.assertEqual(turns, [])

        self.set_probability(0.9)
        await strategy.process_frame(_audio_frame())
        self.assertEqual(len(turns), 1)

    async def test_old_ip_api_bot_stop_only_resets(self):
        self.use_old_sdk()
        self.set_probability(0.1)
        strategy = self.make_strategy()
        turns = self.count_turns(strategy)

        await strategy.process_frame(VADUserStartedSpeakingFrame())
        await strategy.process_frame(BotStoppedSpeakingFrame())
        self.assertEqual(turns, [])

        # The reset ended the speech: a high probability no longer starts a turn.
        self.set_probability(0.9)
        await strategy.process_frame(_audio_frame())
        self.assertEqual(turns, [])
        self.assertEqual([call[1] for call in self.ip_calls()], [False])

    async def test_new_ip_api_version_gate(self):
        for version, expected in [((1, 13, 3), False), ((1, 14, 0), True), ((2, 0, 0), True)]:
            with self.subTest(version=version):
                self.krisp.version = version
                self.assertEqual(krisp_sdk_ip_accepts_bot_speaking(), expected)

    async def test_bot_stops_while_user_still_speaking_triggers_turn(self):
        self.set_probability(0.1)
        strategy = self.make_strategy()
        turns = self.count_turns(strategy)

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        await strategy.process_frame(_audio_frame())
        self.assertEqual(turns, [])

        await strategy.process_frame(BotStoppedSpeakingFrame())

        self.assertEqual(len(turns), 1)

    async def test_bot_stopped_reaches_strategies_after_it(self):
        self.set_probability(0.1)
        seen = []

        class RecordingStrategy(BaseUserTurnStartStrategy):
            async def process_frame(self, frame):
                seen.append(frame)

        controller = UserTurnController(
            user_turn_strategies=UserTurnStrategies(
                start=[self.make_strategy(), RecordingStrategy()],
                stop=[ExternalUserTurnStopStrategy()],
            )
        )
        await controller.setup(frame_processor_setup(TaskManager()))
        await controller.start()
        self.addAsyncCleanup(controller.cleanup)
        turns = 0

        @controller.event_handler("on_user_turn_started")
        async def on_user_turn_started(controller, strategy, params):
            nonlocal turns
            turns += 1

        await controller.process_frame(BotStartedSpeakingFrame())
        await controller.process_frame(VADUserStartedSpeakingFrame())
        await controller.process_frame(_audio_frame())
        bot_stopped = BotStoppedSpeakingFrame()
        await controller.process_frame(bot_stopped)

        self.assertEqual(turns, 1)
        self.assertIn(bot_stopped, seen)

    async def test_bot_stops_after_interruption_does_not_trigger_twice(self):
        self.set_probability(0.9)
        strategy = self.make_strategy()
        turns = self.count_turns(strategy)

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        await strategy.process_frame(_audio_frame())
        await strategy.process_frame(BotStoppedSpeakingFrame())

        self.assertEqual(len(turns), 1)

    async def test_bot_stops_without_user_speech_does_not_trigger(self):
        strategy = self.make_strategy()
        turns = self.count_turns(strategy)

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(BotStoppedSpeakingFrame())

        self.assertEqual(turns, [])

    async def test_decision_sticks_no_double_trigger(self):
        self.set_probability(0.9)
        strategy = self.make_strategy(threshold=0.5)
        turns = self.count_turns(strategy)

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        await strategy.process_frame(_audio_frame())
        await strategy.process_frame(_audio_frame())

        self.assertEqual(len(turns), 1)

    async def test_buffers_audio_short_of_a_frame(self):
        """Audio short of an IP frame waits for the rest; the remainder starts the next."""
        strategy = self.make_strategy()
        samples = _samples(800)

        await strategy.process_frame(_audio_frame(samples[:100]))
        self.assertEqual(self.ip_calls(), [])
        await strategy.process_frame(_audio_frame(samples[100:500]))
        await strategy.process_frame(_audio_frame(samples[500:]))

        frames = [call[0] for call in self.ip_calls()]
        self.assertEqual(len(frames), 2)
        np.testing.assert_array_equal(frames[0], _as_float(samples[:320]))
        np.testing.assert_array_equal(frames[1], _as_float(samples[320:640]))

    async def test_reset_clears_audio_buffer(self):
        """Audio short of a frame when the user stops speaking is dropped."""
        self.set_probability(0.1)
        strategy = self.make_strategy(threshold=0.5)

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        await strategy.process_frame(_audio_frame(_samples(10)))
        await strategy.process_frame(VADUserStoppedSpeakingFrame())
        samples = _samples(320, start=5000)
        await strategy.process_frame(_audio_frame(samples))

        [call] = self.ip_calls()
        np.testing.assert_array_equal(call[0], _as_float(samples))

    async def test_handle_user_turn_started_clears_audio_buffer(self):
        """Audio short of a frame when a turn starts is dropped, and speech ends."""
        self.set_probability(0.1)
        strategy = self.make_strategy(threshold=0.5)

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        await strategy.process_frame(_audio_frame(_samples(10)))

        await strategy.handle_user_turn_started()

        samples = _samples(320, start=5000)
        await strategy.process_frame(_audio_frame(samples))
        [call] = self.ip_calls()
        np.testing.assert_array_equal(call[0], _as_float(samples))
        self.assertFalse(call[1])

    async def test_unrelated_frames_continue(self):
        strategy = self.make_strategy()
        turns = self.count_turns(strategy)

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(TranscriptionFrame(text="hi", user_id="", timestamp=""))

        self.assertEqual(turns, [])
        self.assertEqual(self.krisp.sessions, [])

    async def test_init_acquires_sdk_with_api_key(self):
        self.make_strategy()

        self.assertEqual(self.sdk_manager.get_reference_count(), 1)
        self.assertEqual([init[:2] for init in self.krisp.global_inits], [("", "test-key")])

    async def test_cleanup_releases_sdk(self):
        self.sdk_manager.acquire()
        strategy = self.make_strategy()
        await strategy.process_frame(_audio_frame())

        await strategy.cleanup()

        self.assertEqual(self.sdk_manager.get_reference_count(), 1)
        [session] = self.krisp.sessions_of("ip")
        self.assertTrue(session.released)

        # A second cleanup doesn't release a reference the strategy no longer holds.
        await strategy.cleanup()
        self.assertEqual(self.sdk_manager.get_reference_count(), 1)

    def test_init_raises_if_no_model_path(self):
        # Cleared, since the constructor falls back to KRISP_VIVA_IP_MODEL_PATH
        # and an ambient value would satisfy it.
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                KrispVivaIPUserTurnStartStrategy(api_key="test-key")
        self.assertEqual(self.sdk_manager.get_reference_count(), 0)

    def test_init_raises_if_wrong_extension(self):
        with self.assertRaises(ValueError):
            KrispVivaIPUserTurnStartStrategy(model_path="/some/model.bin", api_key="test-key")
        self.assertEqual(self.sdk_manager.get_reference_count(), 0)

    def test_init_raises_if_file_not_found(self):
        with self.assertRaises(FileNotFoundError):
            KrispVivaIPUserTurnStartStrategy(
                model_path="/nonexistent/model.kef", api_key="test-key"
            )
        self.assertEqual(self.sdk_manager.get_reference_count(), 0)

    def test_init_raises_if_sdk_fails(self):
        self.krisp.init_error = RuntimeError("SDK error")
        with self.assertRaisesRegex(RuntimeError, "SDK error"):
            KrispVivaIPUserTurnStartStrategy(model_path=self.model_path, api_key="test-key")
        self.assertEqual(self.sdk_manager.get_reference_count(), 0)

    async def test_init_uses_env_var_for_model_path(self):
        with patch.dict(os.environ, {"KRISP_VIVA_IP_MODEL_PATH": self.model_path}):
            strategy = KrispVivaIPUserTurnStartStrategy(api_key="test-key")
        self.addAsyncCleanup(strategy.cleanup)

        await strategy.process_frame(_audio_frame())

        self.assertEqual(self.krisp.sessions_of("ip")[0].model_path, self.model_path)

    async def test_vad_stopped_when_speech_inactive_is_no_op(self):
        strategy = self.make_strategy()
        turns = self.count_turns(strategy)

        await strategy.process_frame(VADUserStoppedSpeakingFrame())
        await strategy.process_frame(_audio_frame())

        self.assertEqual(turns, [])
        self.assertEqual([call[1] for call in self.ip_calls()], [False])

    async def test_interruption_at_exact_threshold_triggers(self):
        threshold = 0.5
        self.set_probability(threshold)
        strategy = self.make_strategy(threshold=threshold)
        turns = self.count_turns(strategy)

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        await strategy.process_frame(_audio_frame())

        self.assertEqual(len(turns), 1)


if __name__ == "__main__":
    unittest.main()
