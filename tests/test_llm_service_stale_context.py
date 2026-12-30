#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for dropping stale LLMContextFrames after interruptions or during user speech."""

import asyncio
import unittest

from pipecat.frames.frames import (
    DataFrame,
    Frame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
    LLMServiceKind,
    LLMServiceMetadataFrame,
    LLMTextFrame,
    ManuallySwitchServiceFrame,
    TextFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.service_switcher import ServiceSwitcher
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.llm_service import LLMService
from pipecat.services.settings import LLMSettings
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.turns.user_start import BaseUserTurnStartStrategy, VADUserTurnStartStrategy
from pipecat.turns.user_stop import SpeechTimeoutUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies


class _SilentVADStartStrategy(BaseUserTurnStartStrategy):
    """Starts a user turn on VAD without emitting UserStartedSpeakingFrame."""

    async def process_frame(self, frame: Frame):
        await super().process_frame(frame)
        if isinstance(frame, VADUserStartedSpeakingFrame):
            await self.report_user_turn_started(enable_user_speaking_frames=False)


class _WaitIsOver(DataFrame):
    """Triggers an assistant-side LLMMessagesAppendFrame(run_llm=True)."""


class _RecordingLLM(LLMService):
    """Records context runs and speaking/interruption events seen by the service."""

    def __init__(self, *, kind: LLMServiceKind = LLMServiceKind.CASCADE, **kwargs):
        super().__init__(settings=LLMSettings(model="fake"), **kwargs)
        self.kind = kind
        self.events: list[str] = []
        self.runs: list[tuple[FrameDirection, bool, list]] = []
        self.turn_open = False
        self.interruption_id = 0
        self.turn_started = asyncio.Event()

    def service_metadata_frame(self) -> LLMServiceMetadataFrame:
        return LLMServiceMetadataFrame(service_name=self.name, kind=self.kind)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, _WaitIsOver):
            message = {"role": "developer", "content": "The user is waiting."}
            await self.push_frame(LLMMessagesAppendFrame([message], run_llm=True))
            return
        if isinstance(frame, LLMContextFrame):
            self.events.append("run")
            self.runs.append((direction, self.turn_open, list(frame.context.get_messages())))
            await self.push_frame(LLMFullResponseStartFrame())
            await self.push_frame(LLMTextFrame("Done."))
            await self.push_frame(LLMFullResponseEndFrame())
            return
        if isinstance(frame, UserStartedSpeakingFrame):
            self.turn_open = True
            self.events.append("UserStartedSpeakingFrame")
            self.turn_started.set()
        elif isinstance(frame, UserStoppedSpeakingFrame):
            self.turn_open = False
            self.events.append("UserStoppedSpeakingFrame")
        elif isinstance(frame, InterruptionFrame):
            self.interruption_id = frame.id
            self.events.append("InterruptionFrame")
        await self.push_frame(frame, direction)


class _UserSpeaksOnUpstreamContext(FrameProcessor):
    """Starts the user's turn as an upstream LLMContextFrame leaves the assistant aggregator.

    Forwards the upstream frame immediately (without sleeping inside this
    processor, where the interruption would cancel it) so it lands behind
    ``UserStartedSpeakingFrame`` and ``InterruptionFrame`` in the LLM service's
    input queue.
    """

    def __init__(self, user_aggregator: FrameProcessor):
        super().__init__()
        self.user_aggregator = user_aggregator
        self.triggered = False

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if (
            isinstance(frame, LLMContextFrame)
            and direction == FrameDirection.UPSTREAM
            and not self.triggered
        ):
            self.triggered = True
            await self.user_aggregator.queue_frame(VADUserStartedSpeakingFrame())
        await self.push_frame(frame, direction)


class _HoldSpeakingFrames(FrameProcessor):
    """Delays downstream UserStartedSpeakingFrame/InterruptionFrame until released."""

    def __init__(self):
        super().__init__()
        self.release = asyncio.Event()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if (
            direction == FrameDirection.DOWNSTREAM
            and isinstance(frame, (UserStartedSpeakingFrame, InterruptionFrame))
            and not self.release.is_set()
        ):
            self.create_task(self.forward_later(frame, direction))
            return
        await self.push_frame(frame, direction)

    async def forward_later(self, frame: Frame, direction: FrameDirection):
        await self.release.wait()
        await self.push_frame(frame, direction)


class _Passthrough(FrameProcessor):
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)


class _ContextThenInterruption(FrameProcessor):
    """Pushes a context frame and immediately interrupts it in the same tick."""

    def __init__(
        self,
        *,
        direction: FrameDirection = FrameDirection.DOWNSTREAM,
        interruptible: bool = True,
    ):
        super().__init__()
        self.direction = direction
        self.interruptible = interruptible

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TextFrame) and frame.text == "go":
            context_frame = LLMContextFrame(context=LLMContext())
            context_frame.interruptible = self.interruptible
            await self.push_frame(context_frame, self.direction)
            await self.broadcast_interruption()
            return
        await self.push_frame(frame, direction)


class _SwitchAndInject(FrameProcessor):
    """Switches to ``target`` and immediately pushes an upstream LLMContextFrame."""

    def __init__(self, target: FrameProcessor):
        super().__init__()
        self.target = target

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TextFrame) and frame.text == "switch_and_run":
            await self.push_frame(
                ManuallySwitchServiceFrame(service=self.target),
                FrameDirection.UPSTREAM,
            )
            await self.push_frame(LLMContextFrame(LLMContext()), FrameDirection.UPSTREAM)
            return
        await self.push_frame(frame, direction)


class TestStaleContextAfterInterruption(unittest.IsolatedAsyncioTestCase):
    def _make_pair(self, *, enable_user_speaking_frames: bool = True):
        start_strategy = (
            VADUserTurnStartStrategy() if enable_user_speaking_frames else _SilentVADStartStrategy()
        )
        return LLMContextAggregatorPair(
            LLMContext(),
            user_params=LLMUserAggregatorParams(
                user_turn_strategies=UserTurnStrategies(
                    start=[start_strategy],
                    stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=0.05)],
                ),
                user_turn_stop_timeout=0.5,
            ),
        )

    async def test_assistant_context_overtaken_by_interruption_is_dropped(self):
        llm = _RecordingLLM()
        user, assistant = self._make_pair()
        await run_test(
            Pipeline([user, llm, _UserSpeaksOnUpstreamContext(user), assistant]),
            frames_to_send=[_WaitIsOver(), SleepFrame(0.2)],
            expected_down_frames=None,
        )
        self.assertEqual(llm.events, ["UserStartedSpeakingFrame", "InterruptionFrame"])
        self.assertEqual(llm.runs, [])

    async def test_post_interruption_user_turn_still_runs_with_appended_message(self):
        llm = _RecordingLLM()
        user, assistant = self._make_pair()
        await run_test(
            Pipeline([user, llm, _UserSpeaksOnUpstreamContext(user), assistant]),
            frames_to_send=[
                _WaitIsOver(),
                SleepFrame(0.15),
                TranscriptionFrame("How long?", "user", "2026-01-01T00:00:00Z"),
                VADUserStoppedSpeakingFrame(),
                SleepFrame(0.25),
            ],
            expected_down_frames=None,
        )
        self.assertEqual(len(llm.runs), 1)
        direction, turn_open, messages = llm.runs[0]
        self.assertEqual(direction, FrameDirection.DOWNSTREAM)
        self.assertFalse(turn_open)
        contents = [m["content"] for m in messages if isinstance(m, dict)]
        self.assertIn("The user is waiting.", contents)
        self.assertIn("How long?", contents)

    async def test_append_after_interruption_before_assistant_sees_turn_start(self):
        """Even when LLMMessagesAppendFrame runs after InterruptionFrame is broadcast
        but before UserStartedSpeakingFrame reaches the assistant aggregator, the
        bot must not answer over the user."""
        llm = _RecordingLLM()
        user, assistant = self._make_pair()
        gate = _HoldSpeakingFrames()

        async def trigger_append_then_finish():
            await asyncio.wait_for(llm.turn_started.wait(), timeout=2.0)
            await assistant.queue_frame(
                LLMMessagesAppendFrame(
                    [{"role": "developer", "content": "The order has shipped."}],
                    run_llm=True,
                )
            )
            await asyncio.sleep(0.05)
            gate.release.set()
            await user.queue_frame(TranscriptionFrame("How long?", "user", "2026-01-01T00:00:00Z"))
            await user.queue_frame(VADUserStoppedSpeakingFrame())

        driver = asyncio.create_task(trigger_append_then_finish())
        try:
            await run_test(
                Pipeline([user, llm, gate, assistant]),
                frames_to_send=[VADUserStartedSpeakingFrame(), SleepFrame(0.45)],
                expected_down_frames=None,
            )
            await driver
        finally:
            if not driver.done():
                driver.cancel()

        self.assertEqual(len(llm.runs), 1)
        _, turn_open, messages = llm.runs[0]
        self.assertFalse(turn_open)
        contents = [m["content"] for m in messages if isinstance(m, dict)]
        self.assertIn("The order has shipped.", contents)
        self.assertIn("How long?", contents)

    async def test_append_after_turn_start_without_speaking_frames_is_held(self):
        """When UserStartedSpeakingFrame is disabled, the paired user aggregator's
        open turn still prevents the assistant aggregator from running mid-turn."""
        llm = _RecordingLLM()
        user, assistant = self._make_pair(enable_user_speaking_frames=False)
        gate = _HoldSpeakingFrames()
        user_turn_started = asyncio.Event()

        @user.event_handler("on_user_turn_started")
        async def _on_started(_agg, _strategy):
            user_turn_started.set()

        async def trigger_append_then_finish():
            await asyncio.wait_for(user_turn_started.wait(), timeout=2.0)
            await assistant.queue_frame(
                LLMMessagesAppendFrame(
                    [{"role": "developer", "content": "The order has shipped."}],
                    run_llm=True,
                )
            )
            await asyncio.sleep(0.05)
            gate.release.set()
            await user.queue_frame(TranscriptionFrame("How long?", "user", "2026-01-01T00:00:00Z"))
            await user.queue_frame(VADUserStoppedSpeakingFrame())

        driver = asyncio.create_task(trigger_append_then_finish())
        try:
            await run_test(
                Pipeline([user, llm, gate, assistant]),
                frames_to_send=[VADUserStartedSpeakingFrame(), SleepFrame(0.45)],
                expected_down_frames=None,
            )
            await driver
        finally:
            if not driver.done():
                driver.cancel()

        self.assertEqual(len(llm.runs), 1)
        contents = [m["content"] for m in llm.runs[0][2] if isinstance(m, dict)]
        self.assertIn("The order has shipped.", contents)
        self.assertIn("How long?", contents)

    async def test_unpaired_upstream_context_during_user_speech_is_dropped_then_allowed_after(self):
        llm = _RecordingLLM()
        seen_mid_turn = asyncio.Event()

        class _UpstreamInjector(FrameProcessor):
            async def process_frame(self, frame: Frame, direction: FrameDirection):
                await super().process_frame(frame, direction)
                if isinstance(frame, InterruptionFrame) and not seen_mid_turn.is_set():
                    seen_mid_turn.set()
                    await self.push_frame(LLMContextFrame(LLMContext()), FrameDirection.UPSTREAM)
                elif isinstance(frame, UserStoppedSpeakingFrame):
                    await self.push_frame(LLMContextFrame(LLMContext()), FrameDirection.UPSTREAM)
                await self.push_frame(frame, direction)

        await run_test(
            Pipeline([llm, _UpstreamInjector()]),
            frames_to_send=[
                UserStartedSpeakingFrame(),
                InterruptionFrame(),
                SleepFrame(0.05),
                UserStoppedSpeakingFrame(),
                SleepFrame(0.05),
            ],
            expected_down_frames=None,
        )
        self.assertEqual(len(llm.runs), 1)
        self.assertFalse(llm.runs[0][1])

    async def test_normal_append_without_interruption_runs_llm(self):
        llm = _RecordingLLM()
        user, assistant = self._make_pair()
        await run_test(
            Pipeline([user, llm, assistant]),
            frames_to_send=[_WaitIsOver(), SleepFrame(0.15)],
            expected_down_frames=None,
        )
        self.assertEqual(len(llm.runs), 1)
        direction, turn_open, messages = llm.runs[0]
        self.assertEqual(direction, FrameDirection.UPSTREAM)
        self.assertFalse(turn_open)
        contents = [m["content"] for m in messages if isinstance(m, dict)]
        self.assertIn("The user is waiting.", contents)

    async def test_context_overtaken_upstream_of_direct_mode_service_is_dropped(self):
        llm = _RecordingLLM(enable_direct_mode=True)
        await run_test(
            Pipeline([_ContextThenInterruption(), _Passthrough(), llm]),
            frames_to_send=[TextFrame("go"), SleepFrame(0.05)],
            expected_down_frames=None,
        )
        self.assertEqual(llm.runs, [])

    async def test_non_interruptible_context_is_kept(self):
        llm = _RecordingLLM()
        await run_test(
            Pipeline([_ContextThenInterruption(interruptible=False), llm]),
            frames_to_send=[TextFrame("go"), SleepFrame(0.05)],
            expected_down_frames=None,
        )
        self.assertEqual(len(llm.runs), 1)

    async def test_realtime_service_keeps_overtaken_context(self):
        llm = _RecordingLLM(kind=LLMServiceKind.REALTIME)
        await run_test(
            Pipeline([_ContextThenInterruption(), llm]),
            frames_to_send=[TextFrame("go"), SleepFrame(0.05)],
            expected_down_frames=None,
        )
        self.assertEqual(len(llm.runs), 1)

    async def test_service_switcher_switch_back_after_turn_stop_allows_upstream_context(self):
        """Switching A -> B -> stop -> A must not leave A stuck in user-speaking state."""
        for direct_mode in (False, True):
            with self.subTest(enable_direct_mode=direct_mode):
                llm_a = _RecordingLLM(enable_direct_mode=direct_mode)
                llm_b = _RecordingLLM(enable_direct_mode=direct_mode)
                switcher = ServiceSwitcher([llm_a, llm_b])

                await run_test(
                    Pipeline([switcher, _SwitchAndInject(llm_a)]),
                    frames_to_send=[
                        UserStartedSpeakingFrame(),
                        SleepFrame(0.02),
                        ManuallySwitchServiceFrame(service=llm_b),
                        SleepFrame(0.02),
                        UserStoppedSpeakingFrame(),
                        SleepFrame(0.02),
                        TextFrame("switch_and_run"),
                        SleepFrame(0.05),
                    ],
                    expected_down_frames=None,
                )
                self.assertEqual(len(llm_a.runs), 1)
                self.assertEqual(len(llm_b.runs), 0)

    async def test_service_switcher_switch_in_mid_turn_drops_upstream_context(self):
        """Switching to B while the user is still speaking must keep B gated."""
        for direct_mode in (False, True):
            with self.subTest(enable_direct_mode=direct_mode):
                llm_a = _RecordingLLM(enable_direct_mode=direct_mode)
                llm_b = _RecordingLLM(enable_direct_mode=direct_mode)
                switcher = ServiceSwitcher([llm_a, llm_b])

                await run_test(
                    Pipeline([switcher, _SwitchAndInject(llm_b)]),
                    frames_to_send=[
                        UserStartedSpeakingFrame(),
                        SleepFrame(0.02),
                        TextFrame("switch_and_run"),
                        SleepFrame(0.05),
                    ],
                    expected_down_frames=None,
                )
                self.assertEqual(len(llm_a.runs), 0)
                self.assertEqual(len(llm_b.runs), 0)

    async def test_stale_user_started_frame_ignored_after_newer_sync(self):
        """An older queued UserStartedSpeakingFrame must not undo a newer sync_user_speaking."""
        llm = _RecordingLLM()
        stale_started = UserStartedSpeakingFrame()
        newer_stopped = UserStoppedSpeakingFrame()
        llm.sync_user_speaking(False, newer_stopped.id)

        class _ReplayStaleStartThenInject(FrameProcessor):
            async def process_frame(self, frame: Frame, direction: FrameDirection):
                await super().process_frame(frame, direction)
                if isinstance(frame, TextFrame) and frame.text == "go":
                    await self.push_frame(stale_started, FrameDirection.UPSTREAM)
                    await self.push_frame(LLMContextFrame(LLMContext()), FrameDirection.UPSTREAM)
                    return
                await self.push_frame(frame, direction)

        await run_test(
            Pipeline([llm, _ReplayStaleStartThenInject()]),
            frames_to_send=[TextFrame("go"), SleepFrame(0.05)],
            expected_down_frames=None,
        )
        self.assertEqual(len(llm.runs), 1)


if __name__ == "__main__":
    unittest.main()
