#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import unittest
from unittest.mock import patch

from pipecat.audio.vad.vad_analyzer import VADAnalyzer, VADParams, VADState
from pipecat.audio.vad.vad_controller import VADController
from pipecat.frames.frames import Frame, InputAudioRawFrame, SpeechControlParamsFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup


class MockVADAnalyzer(VADAnalyzer):
    """A mock VAD analyzer that returns a configurable state."""

    def __init__(self):
        """Initialize with default QUIET state."""
        super().__init__(sample_rate=16000)
        self._next_state = VADState.QUIET

    def set_next_state(self, state: VADState):
        """Set the state to return on the next analyze_audio call.

        Args:
            state: The VADState to return.
        """
        self._next_state = state

    def num_frames_required(self) -> int:
        return 512

    def voice_confidence(self, buffer: bytes) -> float:
        return 0.9

    async def analyze_audio(self, buffer: bytes) -> VADState:
        """Return the configured state."""
        return self._next_state


class TestVADController(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.task_manager = TaskManager()

    async def test_speech_started_event(self):
        """Test that on_speech_started event is triggered when speech begins."""
        analyzer = MockVADAnalyzer()
        controller = VADController(analyzer)

        speech_started = False

        @controller.event_handler("on_speech_started")
        async def on_speech_started(_controller):
            nonlocal speech_started
            speech_started = True

        await controller.setup(frame_processor_setup(self.task_manager))

        audio_frame = InputAudioRawFrame(audio=b"\x00" * 1024, sample_rate=16000, num_channels=1)

        # Process with QUIET state - no event should fire
        analyzer.set_next_state(VADState.QUIET)
        await controller.process_frame(audio_frame)
        self.assertFalse(speech_started)

        # Process with SPEAKING state - event should fire
        analyzer.set_next_state(VADState.SPEAKING)
        await controller.process_frame(audio_frame)
        self.assertTrue(speech_started)
        await controller.cleanup()

    async def test_speech_stopped_event(self):
        """Test that on_speech_stopped event is triggered when speech ends."""
        analyzer = MockVADAnalyzer()
        controller = VADController(analyzer)

        speech_stopped = False

        @controller.event_handler("on_speech_stopped")
        async def on_speech_stopped(_controller):
            nonlocal speech_stopped
            speech_stopped = True

        await controller.setup(frame_processor_setup(self.task_manager))

        audio_frame = InputAudioRawFrame(audio=b"\x00" * 1024, sample_rate=16000, num_channels=1)

        # Start speaking
        analyzer.set_next_state(VADState.SPEAKING)
        await controller.process_frame(audio_frame)
        self.assertFalse(speech_stopped)

        # Stop speaking - event should fire
        analyzer.set_next_state(VADState.QUIET)
        await controller.process_frame(audio_frame)
        self.assertTrue(speech_stopped)
        await controller.cleanup()

    async def test_speech_activity_event(self):
        """Test that speech activity is limited to one event per activity period."""
        analyzer = MockVADAnalyzer()
        controller = VADController(analyzer)

        activity_count = 0

        @controller.event_handler("on_speech_activity")
        async def on_speech_activity(_controller):
            nonlocal activity_count
            activity_count += 1

        await controller.setup(frame_processor_setup(self.task_manager))

        audio_frame = InputAudioRawFrame(audio=b"\x00" * 1024, sample_rate=16000, num_channels=1)
        analyzer.set_next_state(VADState.SPEAKING)

        times = iter([1.0, 1.0, *(1.0 + i * 0.02 for i in range(1, 10))])
        with patch("pipecat.audio.vad.vad_controller.time.time", side_effect=times):
            for _ in range(10):
                await controller.process_frame(audio_frame)

        self.assertEqual(activity_count, 1)
        await controller.cleanup()

    async def test_push_frame_event(self):
        """Test that push_frame emits on_push_frame event."""
        analyzer = MockVADAnalyzer()
        controller = VADController(analyzer)

        pushed_frames: list[tuple] = []

        @controller.event_handler("on_push_frame")
        async def on_push_frame(_controller, frame: Frame, direction: FrameDirection):
            pushed_frames.append((frame, direction))

        test_frame = InputAudioRawFrame(audio=b"\x00" * 1024, sample_rate=16000, num_channels=1)
        await controller.push_frame(test_frame, FrameDirection.DOWNSTREAM)

        self.assertEqual(len(pushed_frames), 1)
        self.assertEqual(pushed_frames[0][0], test_frame)
        self.assertEqual(pushed_frames[0][1], FrameDirection.DOWNSTREAM)

    async def test_broadcast_frame_event(self):
        """Test that broadcast_frame emits on_broadcast_frame event."""
        analyzer = MockVADAnalyzer()
        controller = VADController(analyzer)

        broadcast_calls: list[tuple] = []

        @controller.event_handler("on_broadcast_frame")
        async def on_broadcast_frame(_controller, frame_cls, **kwargs):
            broadcast_calls.append((frame_cls, kwargs))

        await controller.broadcast_frame(
            InputAudioRawFrame, audio=b"\x00", sample_rate=16000, num_channels=1
        )

        self.assertEqual(len(broadcast_calls), 1)
        self.assertEqual(broadcast_calls[0][0], InputAudioRawFrame)
        self.assertEqual(broadcast_calls[0][1]["sample_rate"], 16000)

    async def test_no_event_on_transitional_states(self):
        """Test that STARTING and STOPPING states don't trigger events."""
        analyzer = MockVADAnalyzer()
        controller = VADController(analyzer)

        events_triggered = []

        @controller.event_handler("on_speech_started")
        async def on_speech_started(_controller):
            events_triggered.append("started")

        @controller.event_handler("on_speech_stopped")
        async def on_speech_stopped(_controller):
            events_triggered.append("stopped")

        await controller.setup(frame_processor_setup(self.task_manager))

        audio_frame = InputAudioRawFrame(audio=b"\x00" * 1024, sample_rate=16000, num_channels=1)

        # STARTING is a transitional state - no event
        analyzer.set_next_state(VADState.STARTING)
        await controller.process_frame(audio_frame)
        self.assertEqual(events_triggered, [])

        # STOPPING is a transitional state - no event
        analyzer.set_next_state(VADState.STOPPING)
        await controller.process_frame(audio_frame)
        self.assertEqual(events_triggered, [])
        await controller.cleanup()

    async def test_start_broadcasts_vad_params(self):
        """Test that start() broadcasts SpeechControlParamsFrame with VAD params."""
        analyzer = MockVADAnalyzer()
        controller = VADController(analyzer)

        broadcast_calls: list[tuple] = []

        @controller.event_handler("on_broadcast_frame")
        async def on_broadcast_frame(_controller, frame_cls, **kwargs):
            broadcast_calls.append((frame_cls, kwargs))

        await controller.setup(frame_processor_setup(self.task_manager))
        await controller.start()

        # Should have broadcast SpeechControlParamsFrame with VAD params
        self.assertEqual(len(broadcast_calls), 1)
        self.assertEqual(broadcast_calls[0][0], SpeechControlParamsFrame)
        self.assertIn("vad_params", broadcast_calls[0][1])
        self.assertIsInstance(broadcast_calls[0][1]["vad_params"], VADParams)
        await controller.cleanup()


AUDIO_IDLE_TIMEOUT = 0.1


class TestVADControllerAudioIdle(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.task_manager = TaskManager()

    async def test_audio_idle_forces_speech_stop(self):
        """Test that on_speech_stopped fires when no audio arrives while SPEAKING."""
        analyzer = MockVADAnalyzer()
        controller = VADController(analyzer, audio_idle_timeout=AUDIO_IDLE_TIMEOUT)

        speech_stopped = False

        @controller.event_handler("on_speech_stopped")
        async def on_speech_stopped(_controller):
            nonlocal speech_stopped
            speech_stopped = True

        await controller.setup(frame_processor_setup(self.task_manager))
        await controller.start()

        # Enter SPEAKING state
        audio_frame = InputAudioRawFrame(audio=b"\x00" * 1024, sample_rate=16000, num_channels=1)
        analyzer.set_next_state(VADState.SPEAKING)
        await controller.process_frame(audio_frame)
        self.assertFalse(speech_stopped)

        # Stop sending audio, wait for idle timeout
        await asyncio.sleep(AUDIO_IDLE_TIMEOUT + 0.1)
        self.assertTrue(speech_stopped)

        await controller.cleanup()

    async def test_audio_idle_does_not_fire_when_quiet(self):
        """Test that idle timeout does NOT fire when VAD is in QUIET state."""
        analyzer = MockVADAnalyzer()
        controller = VADController(analyzer, audio_idle_timeout=AUDIO_IDLE_TIMEOUT)

        speech_stopped = False

        @controller.event_handler("on_speech_stopped")
        async def on_speech_stopped(_controller):
            nonlocal speech_stopped
            speech_stopped = True

        await controller.setup(frame_processor_setup(self.task_manager))
        await controller.start()

        # Stay in QUIET state, wait past idle timeout
        await asyncio.sleep(AUDIO_IDLE_TIMEOUT + 0.1)
        self.assertFalse(speech_stopped)

        await controller.cleanup()

    async def test_audio_after_idle_stop_starts_from_quiet(self):
        """Test that silence after a forced idle stop does not report speech again."""
        analyzer = LoudnessVADAnalyzer()
        controller = VADController(analyzer, audio_idle_timeout=AUDIO_IDLE_TIMEOUT)

        events = []

        @controller.event_handler("on_speech_started")
        async def on_speech_started(_controller):
            events.append("started")

        @controller.event_handler("on_speech_stopped")
        async def on_speech_stopped(_controller):
            events.append("stopped")

        await controller.setup(frame_processor_setup(self.task_manager))
        await controller.start()

        # 20 ms chunks, smaller than the analyzer's 32 ms analysis frame.
        speech = InputAudioRawFrame(audio=b"\x00\x40" * 320, sample_rate=16000, num_channels=1)
        silence = InputAudioRawFrame(audio=b"\x00\x00" * 320, sample_rate=16000, num_channels=1)

        for _ in range(20):
            await controller.process_frame(speech)
        self.assertEqual(events, ["started"])

        # The audio stops mid-speech (e.g. a muted microphone).
        await asyncio.sleep(AUDIO_IDLE_TIMEOUT + 0.1)
        self.assertEqual(events, ["started", "stopped"])

        # The audio comes back as silence.
        for _ in range(20):
            await controller.process_frame(silence)
        self.assertEqual(events, ["started", "stopped"])

        # Speech after the gap is still detected.
        for _ in range(20):
            await controller.process_frame(speech)
        self.assertEqual(events, ["started", "stopped", "started"])

        await controller.cleanup()


class LoudnessVADAnalyzer(VADAnalyzer):
    """A VAD analyzer that reports speech for any non-silent analysis frame."""

    def __init__(self):
        super().__init__(sample_rate=16000, params=VADParams(min_volume=0.0))

    def num_frames_required(self) -> int:
        return 512

    def voice_confidence(self, buffer: bytes) -> float:
        return 1.0 if any(buffer) else 0.0


class TestVADAnalyzerReset(unittest.TestCase):
    def test_reset_returns_to_quiet_and_drops_buffered_audio(self):
        analyzer = LoudnessVADAnalyzer()
        analyzer.set_sample_rate(16000)
        speech = b"\x00\x40" * 320

        for _ in range(20):
            state = analyzer._run_analyzer(speech)
        self.assertEqual(state, VADState.SPEAKING)

        analyzer.reset()

        # Less than one analysis frame: nothing is analyzed yet.
        self.assertEqual(analyzer._run_analyzer(b"\x00\x00" * 320), VADState.QUIET)
        # The first analysis frame holds only the silence after the reset.
        self.assertEqual(analyzer._run_analyzer(b"\x00\x00" * 320), VADState.QUIET)


if __name__ == "__main__":
    unittest.main()
