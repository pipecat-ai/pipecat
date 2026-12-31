#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import contextlib
import functools
import io
import json
import unittest
from dataclasses import dataclass

from loguru import logger

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import AdapterType, ToolsSchema
from pipecat.frames.frames import (
    AggregatedTextFrame,
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    DataFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    FunctionCallCancelFrame,
    FunctionCallFromLLM,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallResultProperties,
    FunctionCallsStartedFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMAssistantPushAggregationFrame,
    LLMCancelFunctionCallsFrame,
    LLMContextAssistantTimestampFrame,
    LLMContextAssistantTurnFrame,
    LLMContextFrame,
    LLMContextRealtimeAttachFrame,
    LLMContextRealtimeMessageWrittenFrame,
    LLMContextUserTurnFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMarkerFrame,
    LLMMarkerResponseFrame,
    LLMMessagesAppendFrame,
    LLMMessagesTransformFrame,
    LLMMessagesUpdateFrame,
    LLMRunFrame,
    LLMServiceKind,
    LLMServiceMetadataFrame,
    LLMSetToolsFrame,
    LLMTextFrame,
    LLMThoughtEndFrame,
    LLMThoughtStartFrame,
    LLMThoughtTextFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    SpeechControlParamsFrame,
    StartFrame,
    STTMetadataFrame,
    TextFrame,
    TranscriptionFrame,
    TranslationFrame,
    TTSStartedFrame,
    TTSTextFrame,
    UserBackchannelFrame,
    UserFileRawFrame,
    UserImageRawFrame,
    UserMuteStartedFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    UserTurnInferenceCompletedFrame,
    UserTurnResponseCancelFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators import async_tool_messages
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_context_realtime_patch import LLMContextRealtimePatch
from pipecat.processors.aggregators.llm_response_universal import (
    AssistantBackchannelMessage,
    AssistantThoughtMessage,
    AssistantTurnStoppedMessage,
    LLMAssistantAggregator,
    LLMAssistantAggregatorParams,
    LLMContextAggregatorPair,
    LLMUserAggregator,
    LLMUserAggregatorParams,
    UserBackchannelMessage,
    UserTurnMessageAddedMessage,
    UserTurnStoppedMessage,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.tests.utils import SleepFrame, WaitUntilFrame, run_test
from pipecat.turns.empty_user_turn import DEFAULT_EMPTY_USER_TURN_INTERRUPTED_PROMPT
from pipecat.turns.user_mute import (
    FirstSpeechUserMuteStrategy,
    FunctionCallUserMuteStrategy,
    MuteUntilFirstBotCompleteUserMuteStrategy,
)
from pipecat.turns.user_start import (
    ExternalUserTurnStartStrategy,
    TranscriptionUserTurnStartStrategy,
    VADUserTurnStartStrategy,
)
from pipecat.turns.user_stop import (
    BaseUserTurnStopStrategy,
    ExternalUserTurnStopStrategy,
    SpeechTimeoutUserTurnStopStrategy,
)
from pipecat.turns.user_turn_strategies import (
    ExternalUserTurnStrategies,
    FilterIncompleteUserTurnStrategies,
    MergeMode,
    UserTurnStrategies,
    UserTurnStrategiesParams,
)
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.utils.text.base_text_aggregator import TextType
from tests.frame_processor_helpers import frame_processor_setup

USER_TURN_STOP_TIMEOUT = 0.2
TRANSCRIPTION_TIMEOUT = 0.1


class CompletionStopStrategy(BaseUserTurnStopStrategy):
    """Decides the user is done when a ``UserTurnInferenceCompletedFrame`` arrives."""

    @property
    def waits_for_inference(self) -> bool:
        return True

    async def process_frame(self, frame: Frame):
        if isinstance(frame, UserTurnInferenceCompletedFrame):
            await self.report_user_turn_stopped()


class EndAfterTurnStop(FrameProcessor):
    """Holds ``EndFrame`` until the turn stops, so ending the session can't stop it first."""

    def __init__(self, turn_stopped: asyncio.Event):
        super().__init__()
        self._turn_stopped = turn_stopped

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, EndFrame):
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._turn_stopped.wait(), timeout=5.0)
        await self.push_frame(frame, direction)


class _LoggedSpeechTimeoutStop(SpeechTimeoutUserTurnStopStrategy):
    """Adds itself and each frame it processes to a shared log."""

    def __init__(self, log: list, **kwargs):
        super().__init__(**kwargs)
        self.log = log

    async def process_frame(self, frame: Frame):
        self.log.append((self, frame))
        return await super().process_frame(frame)


class _LoggedExternalStop(ExternalUserTurnStopStrategy):
    """Adds itself and each frame it processes to a shared log."""

    def __init__(self, log: list, **kwargs):
        super().__init__(**kwargs)
        self.log = log

    async def process_frame(self, frame: Frame):
        self.log.append((self, frame))
        return await super().process_frame(frame)


def _transcription(text: str = "Hello") -> TranscriptionFrame:
    return TranscriptionFrame(text=text, user_id="", timestamp="now")


async def _run_user_turns(
    user_aggregator: LLMUserAggregator, frames: list[Frame], *, pipeline: Pipeline | None = None
) -> tuple[list, list]:
    """Run frames through the user aggregator.

    Returns the strategies that started and stopped user turns, in order. A
    turn the session end closes is stopped by no strategy (None).
    """
    started = []
    stopped = []

    @user_aggregator.event_handler("on_user_turn_started")
    async def on_user_turn_started(aggregator, strategy):
        started.append(strategy)

    @user_aggregator.event_handler("on_user_turn_stopped")
    async def on_user_turn_stopped(aggregator, strategy, message):
        stopped.append(strategy)

    await run_test(
        pipeline or Pipeline([user_aggregator]), frames_to_send=[*frames, SleepFrame(sleep=0.1)]
    )
    return started, stopped


class ContextFrameRecorder(FrameProcessor):
    """Records ``LLMContextFrame`` instances by direction between user and assistant halves."""

    def __init__(self):
        super().__init__()
        self.downstream_contexts: list[LLMContextFrame] = []
        self.upstream_contexts: list[LLMContextFrame] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame):
            if direction == FrameDirection.DOWNSTREAM:
                self.downstream_contexts.append(frame)
            else:
                self.upstream_contexts.append(frame)
        await self.push_frame(frame, direction)


class TestLLMUserAggregator(unittest.IsolatedAsyncioTestCase):
    async def test_llm_run(self):
        context = LLMContext()

        pipeline = Pipeline([LLMUserAggregator(context)])

        frames_to_send = [LLMRunFrame()]
        expected_down_frames = [SpeechControlParamsFrame, SpeechControlParamsFrame, LLMContextFrame]
        await run_test(
            pipeline,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
        )

    async def test_llm_messages_append(self):
        context = LLMContext()

        pipeline = Pipeline([LLMUserAggregator(context)])

        frames_to_send = [
            LLMMessagesAppendFrame(
                messages=[
                    {
                        "role": "user",
                        "content": "Hi there!",
                    }
                ]
            )
        ]
        expected_down_frames = [
            SpeechControlParamsFrame,
            SpeechControlParamsFrame,  # no LLMContextFrame expected, run_llm defaults to False
        ]
        await run_test(
            pipeline,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
        )
        assert context.messages[0]["content"] == "Hi there!"

    async def test_llm_messages_update_cancels_the_calls_it_removes(self):
        context = LLMContext(
            messages=[
                {"role": "tool", "content": "IN_PROGRESS", "tool_call_id": "1"},
                async_tool_messages.build_started_message("2"),
                {"role": "tool", "content": "done", "tool_call_id": "3"},
            ]
        )
        pipeline = Pipeline([LLMUserAggregator(context)])
        down_frames, _ = await run_test(
            pipeline,
            frames_to_send=[LLMMessagesUpdateFrame(messages=[])],
            expected_down_frames=[
                SpeechControlParamsFrame,
                SpeechControlParamsFrame,
                LLMCancelFunctionCallsFrame,
            ],
        )
        assert down_frames[-1].tool_call_ids == ["1", "2"]

    async def test_llm_messages_append_run(self):
        context = LLMContext()
        pipeline = Pipeline([LLMUserAggregator(context)])

        frames_to_send = [
            LLMMessagesAppendFrame(
                messages=[
                    {
                        "role": "user",
                        "content": "Hi there!",
                    }
                ],
                run_llm=True,
            )
        ]
        expected_down_frames = [SpeechControlParamsFrame, SpeechControlParamsFrame, LLMContextFrame]
        await run_test(
            pipeline,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
        )
        assert context.messages[0]["content"] == "Hi there!"

    async def test_llm_messages_update(self):
        context = LLMContext()
        pipeline = Pipeline([LLMUserAggregator(context)])

        frames_to_send = [
            LLMMessagesUpdateFrame(
                messages=[
                    {
                        "role": "user",
                        "content": "Hi there!",
                    }
                ]
            )
        ]
        expected_down_frames = [
            SpeechControlParamsFrame,
            SpeechControlParamsFrame,  # no LLMContextFrame expected, run_llm defaults to False
        ]
        await run_test(
            pipeline,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
        )
        assert context.messages[0]["content"] == "Hi there!"

    async def test_llm_messages_update_run(self):
        context = LLMContext()
        pipeline = Pipeline([LLMUserAggregator(context)])

        frames_to_send = [
            LLMMessagesUpdateFrame(
                messages=[
                    {
                        "role": "user",
                        "content": "Hi there!",
                    }
                ],
                run_llm=True,
            )
        ]
        await run_test(
            pipeline,
            frames_to_send=frames_to_send,
        )
        assert context.messages[0]["content"] == "Hi there!"

    async def test_llm_messages_update_does_not_inject_turn_completion_into_context(self):
        context = LLMContext()
        params = LLMUserAggregatorParams(
            user_turn_strategies=FilterIncompleteUserTurnStrategies(),
        )
        pipeline = Pipeline([LLMUserAggregator(context, params=params)])

        new_messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello!"},
        ]
        frames_to_send = [LLMMessagesUpdateFrame(messages=new_messages)]
        await run_test(
            pipeline,
            frames_to_send=frames_to_send,
        )
        # Turn completion instructions are now set via system_instruction on the
        # LLM service, not injected into context messages.
        assert len(context.messages) == 2
        assert context.messages[0]["content"] == "You are a helpful assistant."
        assert context.messages[1]["content"] == "Hello!"

    async def test_llm_messages_transform(self):
        context = LLMContext()
        # Set up initial messages
        context.set_messages(
            [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there!"},
                {"role": "user", "content": "How are you?"},
            ]
        )

        pipeline = Pipeline([LLMUserAggregator(context)])

        # Transform that keeps only user messages
        def keep_user_messages(messages):
            return [m for m in messages if m["role"] == "user"]

        frames_to_send = [LLMMessagesTransformFrame(transform=keep_user_messages)]
        expected_down_frames = [
            SpeechControlParamsFrame,
            SpeechControlParamsFrame,  # no LLMContextFrame expected, run_llm defaults to False
        ]
        await run_test(
            pipeline,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
        )
        assert len(context.messages) == 2
        assert context.messages[0]["content"] == "Hello"
        assert context.messages[1]["content"] == "How are you?"

    async def test_llm_messages_transform_run(self):
        context = LLMContext()
        # Set up initial messages
        context.set_messages([{"role": "user", "content": "Hello"}])

        pipeline = Pipeline([LLMUserAggregator(context)])

        # Transform that modifies the content
        def uppercase_content(messages):
            return [{"role": m["role"], "content": m["content"].upper()} for m in messages]

        frames_to_send = [LLMMessagesTransformFrame(transform=uppercase_content, run_llm=True)]
        expected_down_frames = [SpeechControlParamsFrame, SpeechControlParamsFrame, LLMContextFrame]
        await run_test(
            pipeline,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
        )
        assert context.messages[0]["content"] == "HELLO"

    async def test_default_user_turn_strategies(self):
        context = LLMContext()
        user_aggregator = LLMUserAggregator(
            context,
            params=LLMUserAggregatorParams(
                user_turn_strategies=UserTurnStrategies(
                    stop=[
                        SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=TRANSCRIPTION_TIMEOUT)
                    ],
                ),
            ),
        )

        should_start = None
        should_stop = None
        stop_message = None

        @user_aggregator.event_handler("on_user_turn_started")
        async def on_user_turn_started(aggregator, strategy):
            nonlocal should_start
            should_start = True

        @user_aggregator.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(aggregator, strategy, message):
            nonlocal should_stop, stop_message
            should_stop = True
            stop_message = message

        pipeline = Pipeline([user_aggregator])

        frames_to_send = [
            VADUserStartedSpeakingFrame(),
            TranscriptionFrame(text="Hello!", user_id="", timestamp="now"),
            SleepFrame(),
            VADUserStoppedSpeakingFrame(),
            # Wait for user_speech_timeout to elapse
            SleepFrame(sleep=TRANSCRIPTION_TIMEOUT + 0.1),
        ]
        expected_down_frames = [
            SpeechControlParamsFrame,
            VADUserStartedSpeakingFrame,
            UserStartedSpeakingFrame,
            InterruptionFrame,
            VADUserStoppedSpeakingFrame,
            LLMContextUserTurnFrame,
            LLMContextFrame,
            UserStoppedSpeakingFrame,
        ]
        expected_up_frames = [
            SpeechControlParamsFrame,
            UserStartedSpeakingFrame,
            InterruptionFrame,
            LLMContextUserTurnFrame,
            UserStoppedSpeakingFrame,
        ]
        await run_test(
            pipeline,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
            expected_up_frames=expected_up_frames,
        )
        self.assertTrue(should_start)
        self.assertTrue(should_stop)
        self.assertEqual(stop_message.content, "Hello!")

    async def test_service_requested_turn_strategies_applied(self):
        """An STTMetadataFrame swaps the defaults when the user set none."""
        log = []
        recommended_start = ExternalUserTurnStartStrategy()
        recommended_stop = _LoggedExternalStop(log)
        user_aggregator = LLMUserAggregator(LLMContext())  # no user_turn_strategies

        frame = STTMetadataFrame(
            service_name="some-stt",
            ttfs_p99_latency=0.0,
            user_turn_strategies=UserTurnStrategies(
                start=[recommended_start], stop=[recommended_stop]
            ),
        )
        probe = _transcription()
        started, _ = await _run_user_turns(
            user_aggregator, [frame, probe, SleepFrame(), UserStartedSpeakingFrame()]
        )

        # The service's start strategy starts the turn, not the transcription.
        self.assertEqual(started, [recommended_start])
        self.assertIn((recommended_stop, probe), log)

    async def test_user_strategies_override_service_request(self):
        """A user-provided strategy wins; the service's request is ignored."""
        log = []
        existing_stop = SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=TRANSCRIPTION_TIMEOUT)
        recommended_stop = _LoggedExternalStop(log)
        user_aggregator = LLMUserAggregator(
            LLMContext(),
            params=LLMUserAggregatorParams(
                user_turn_strategies=UserTurnStrategies(stop=[existing_stop])
            ),
        )

        frame = STTMetadataFrame(
            service_name="some-stt",
            ttfs_p99_latency=0.0,
            user_turn_strategies=UserTurnStrategies(
                start=[ExternalUserTurnStartStrategy()], stop=[recommended_stop]
            ),
        )
        started, stopped = await _run_user_turns(
            user_aggregator,
            [
                frame,
                VADUserStartedSpeakingFrame(),
                _transcription(),
                SleepFrame(),
                VADUserStoppedSpeakingFrame(),
                SleepFrame(sleep=TRANSCRIPTION_TIMEOUT + 0.1),
            ],
        )

        self.assertEqual([type(s) for s in started], [VADUserTurnStartStrategy])
        self.assertEqual(stopped, [existing_stop])
        self.assertEqual(log, [])

    async def test_an_extending_list_joins_the_service_request(self):
        """An extending stop list is added to the service's."""
        log = []
        existing_stop = _LoggedSpeechTimeoutStop(log, user_speech_timeout=TRANSCRIPTION_TIMEOUT)
        recommended_stop = _LoggedExternalStop(log)
        user_aggregator = LLMUserAggregator(
            LLMContext(),
            params=LLMUserAggregatorParams(
                user_turn_strategies=UserTurnStrategies(stop=[existing_stop]),
                user_turn_strategies_params=UserTurnStrategiesParams(
                    stop_merge_mode=MergeMode.EXTEND
                ),
            ),
        )

        frame = STTMetadataFrame(
            service_name="some-stt",
            ttfs_p99_latency=0.0,
            user_turn_strategies=UserTurnStrategies(
                start=[ExternalUserTurnStartStrategy()], stop=[recommended_stop]
            ),
        )
        probe = _transcription()
        await _run_user_turns(user_aggregator, [frame, probe])

        # Both stop strategies see the frame, the service's first.
        self.assertEqual(
            [strategy for strategy, f in log if f is probe], [recommended_stop, existing_stop]
        )

    async def test_an_extending_list_joins_the_defaults_without_a_service(self):
        """With no service recommending strategies, an extending stop list joins the defaults."""
        log = []
        existing_stop = _LoggedSpeechTimeoutStop(log, user_speech_timeout=TRANSCRIPTION_TIMEOUT)
        user_aggregator = LLMUserAggregator(
            LLMContext(),
            params=LLMUserAggregatorParams(
                user_turn_strategies=UserTurnStrategies(stop=[existing_stop]),
                user_turn_strategies_params=UserTurnStrategiesParams(
                    stop_merge_mode=MergeMode.EXTEND
                ),
            ),
        )

        probe = _transcription()
        down_frames, _ = await run_test(Pipeline([user_aggregator]), frames_to_send=[probe])

        # The default turn analyzer stop strategy announces its parameters.
        self.assertTrue(
            any(isinstance(f, SpeechControlParamsFrame) and f.turn_params for f in down_frames)
        )
        self.assertIn((existing_stop, probe), log)

    async def _resume_after_the_answer_started(
        self, start: UserTurnStrategies, *after: Frame, **params
    ) -> list[Frame]:
        """Run a turn whose inference starts, then have the user speak again, then send `after`."""
        user_aggregator = LLMUserAggregator(
            LLMContext(),
            params=LLMUserAggregatorParams(user_turn_strategies=start, **params),
        )
        down, _ = await run_test(
            user_aggregator,
            frames_to_send=[
                VADUserStartedSpeakingFrame(),
                TranscriptionFrame(text="Hi", user_id="", timestamp="now"),
                SleepFrame(),
                VADUserStoppedSpeakingFrame(),
                SleepFrame(sleep=TRANSCRIPTION_TIMEOUT + 0.1),
                VADUserStartedSpeakingFrame(),
                SleepFrame(),
                *after,
            ],
        )
        return down

    async def test_new_speech_interrupts_the_turns_answer(self):
        """The user speaking again after the answer started voids it."""
        down = await self._resume_after_the_answer_started(
            FilterIncompleteUserTurnStrategies(
                stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=TRANSCRIPTION_TIMEOUT)]
            )
        )

        answer = next(i for i, f in enumerate(down) if isinstance(f, LLMContextFrame))
        self.assertTrue(any(isinstance(f, InterruptionFrame) for f in down[answer:]))

    async def test_a_turn_that_does_not_interrupt_only_cancels_its_answer(self):
        down = await self._resume_after_the_answer_started(
            FilterIncompleteUserTurnStrategies(
                start=[VADUserTurnStartStrategy(enable_interruptions=False)],
                stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=TRANSCRIPTION_TIMEOUT)],
            )
        )

        answer = next(i for i, f in enumerate(down) if isinstance(f, LLMContextFrame))
        self.assertFalse(any(isinstance(f, InterruptionFrame) for f in down))
        self.assertTrue(any(isinstance(f, UserTurnResponseCancelFrame) for f in down[answer:]))

    async def test_speech_without_words_recovers_the_voided_answer(self):
        """The voided answer is recovered like an empty user turn that interrupted the bot."""
        down = await self._resume_after_the_answer_started(
            FilterIncompleteUserTurnStrategies(
                stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=TRANSCRIPTION_TIMEOUT)]
            ),
            VADUserStoppedSpeakingFrame(),
            SleepFrame(sleep=TRANSCRIPTION_TIMEOUT + 0.1),
        )

        answers = [f for f in down if isinstance(f, LLMContextFrame)]
        self.assertEqual(len(answers), 2)
        self.assertEqual(
            answers[-1].context.messages[-1],
            {"role": "developer", "content": DEFAULT_EMPTY_USER_TURN_INTERRUPTED_PROMPT},
        )

    async def test_speech_without_words_leaves_the_voided_answer_without_recovery(self):
        down = await self._resume_after_the_answer_started(
            FilterIncompleteUserTurnStrategies(
                stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=TRANSCRIPTION_TIMEOUT)]
            ),
            VADUserStoppedSpeakingFrame(),
            SleepFrame(sleep=TRANSCRIPTION_TIMEOUT + 0.1),
            empty_user_turn=None,
        )

        self.assertEqual(len([f for f in down if isinstance(f, LLMContextFrame)]), 1)

    async def test_session_end_does_not_recover_the_voided_answer(self):
        """The session ending in the turn that voided the answer doesn't recover it."""
        down = await self._resume_after_the_answer_started(
            FilterIncompleteUserTurnStrategies(
                stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=TRANSCRIPTION_TIMEOUT)]
            )
        )

        context = next(f.context for f in down if isinstance(f, LLMContextFrame))
        self.assertNotIn(
            {"role": "developer", "content": DEFAULT_EMPTY_USER_TURN_INTERRUPTED_PROMPT},
            context.messages,
        )

    async def test_speech_without_words_does_not_run_an_answer_it_did_not_interrupt(self):
        down = await self._resume_after_the_answer_started(
            FilterIncompleteUserTurnStrategies(
                start=[VADUserTurnStartStrategy(enable_interruptions=False)],
                stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=TRANSCRIPTION_TIMEOUT)],
            ),
            VADUserStoppedSpeakingFrame(),
            SleepFrame(sleep=TRANSCRIPTION_TIMEOUT + 0.1),
        )

        self.assertEqual(len([f for f in down if isinstance(f, LLMContextFrame)]), 1)

    async def test_speaking_again_before_the_answer_started_interrupts_nothing(self):
        user_aggregator = LLMUserAggregator(
            LLMContext(),
            params=LLMUserAggregatorParams(
                user_turn_strategies=FilterIncompleteUserTurnStrategies(
                    stop=[
                        SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=TRANSCRIPTION_TIMEOUT)
                    ]
                )
            ),
        )
        down, _ = await run_test(
            user_aggregator,
            frames_to_send=[
                VADUserStartedSpeakingFrame(),
                TranscriptionFrame(text="Hi", user_id="", timestamp="now"),
                VADUserStoppedSpeakingFrame(),
                VADUserStartedSpeakingFrame(),
                SleepFrame(),
            ],
        )

        resumed = max(i for i, f in enumerate(down) if isinstance(f, VADUserStartedSpeakingFrame))
        self.assertFalse(any(isinstance(f, InterruptionFrame) for f in down[resumed:]))

    async def test_proposed_frames_produce_turn_frames_and_interruption(self):
        """A proposal leaves the decision here, so the aggregator emits."""
        context = LLMContext()
        user_aggregator = LLMUserAggregator(
            context,
            params=LLMUserAggregatorParams(user_turn_strategies=ExternalUserTurnStrategies()),
        )

        frames_to_send = [
            ProposedUserStartedSpeakingFrame(),
            TranscriptionFrame(text="Hello!", user_id="", timestamp="now"),
            ProposedUserStoppedSpeakingFrame(),
            SleepFrame(sleep=1.0),
        ]
        expected_down_frames = [
            UserStartedSpeakingFrame,
            InterruptionFrame,
            LLMContextUserTurnFrame,
            LLMContextFrame,
            UserStoppedSpeakingFrame,
        ]
        await run_test(
            Pipeline([user_aggregator]),
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
        )

    async def test_a_start_proposed_while_the_stop_awaits_its_transcript_extends_the_turn(self):
        """A service that proposes the stop before its transcript can see the user resume.

        The stop strategy holds the turn while it waits on the transcript. A
        start proposed in that window keeps the turn open, so both halves land
        in one user message and the bot is interrupted only once.

        The hold is set far longer than the test runs, so the turn can only
        close on the stop proposed after the final transcript.
        """
        context = LLMContext()
        user_aggregator = LLMUserAggregator(
            context,
            params=LLMUserAggregatorParams(
                user_turn_strategies=UserTurnStrategies(
                    start=[ExternalUserTurnStartStrategy()],
                    stop=[ExternalUserTurnStopStrategy(timeout=60.0)],
                )
            ),
        )

        frames_to_send = [
            ProposedUserStartedSpeakingFrame(),
            InterimTranscriptionFrame(text="I'd like to book a", user_id="", timestamp="now"),
            ProposedUserStoppedSpeakingFrame(),
            TranscriptionFrame(text="I'd like to book a", user_id="", timestamp="now"),
            ProposedUserStartedSpeakingFrame(),
            InterimTranscriptionFrame(text="table for", user_id="", timestamp="now"),
            TranscriptionFrame(text="table for two", user_id="", timestamp="now"),
            ProposedUserStoppedSpeakingFrame(),
            SleepFrame(sleep=0.3),
        ]
        received_down, _ = await run_test(
            Pipeline([user_aggregator]),
            frames_to_send=frames_to_send,
            expected_down_frames=None,
        )
        names = [type(f).__name__ for f in received_down]
        self.assertEqual(names.count("UserStartedSpeakingFrame"), 1)
        self.assertEqual(names.count("InterruptionFrame"), 1)
        self.assertEqual(names.count("UserStoppedSpeakingFrame"), 1)
        self.assertEqual(
            [m["content"] for m in context.get_messages() if m["role"] == "user"],
            ["I'd like to book a table for two"],
        )

    async def test_turn_closes_on_the_stop_signal_when_the_transcript_precedes_it(self):
        """A service that pushes the transcript before proposing the stop closes at once.

        The aggregation timer is set far longer than the test runs, so the turn
        can only close from the stop signal itself. That path needs the final
        transcript to have arrived first, which holds only while
        ``ProposedUserStoppedSpeakingFrame`` stays ordered against it.
        """

        class TurnDetectingSTT(FrameProcessor):
            """Stands in for an STT whose provider reports turn boundaries."""

            async def process_frame(self, frame: Frame, direction: FrameDirection):
                await super().process_frame(frame, direction)
                await self.push_frame(frame, direction)
                if isinstance(frame, InterimTranscriptionFrame):
                    await self.push_frame(
                        TranscriptionFrame(text="Hello!", user_id="", timestamp="now")
                    )
                    await self.broadcast_frame(ProposedUserStoppedSpeakingFrame)

        context = LLMContext()
        user_aggregator = LLMUserAggregator(
            context,
            params=LLMUserAggregatorParams(
                user_turn_strategies=ExternalUserTurnStrategies(
                    stop=[ExternalUserTurnStopStrategy(timeout=30.0)]
                )
            ),
        )

        frames_to_send = [
            ProposedUserStartedSpeakingFrame(),
            InterimTranscriptionFrame(text="Hel", user_id="", timestamp="now"),
            SleepFrame(sleep=0.3),
        ]
        expected_down_frames = [
            UserStartedSpeakingFrame,
            InterruptionFrame,
            LLMContextUserTurnFrame,
            LLMContextFrame,
            UserStoppedSpeakingFrame,
        ]
        await run_test(
            Pipeline([TurnDetectingSTT(), user_aggregator]),
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
        )

    async def test_proposed_frames_go_unresolved_while_the_user_is_muted(self):
        """Muting gates the proposal, so no turn is decided from it."""
        context = LLMContext()
        user_aggregator = LLMUserAggregator(
            context,
            params=LLMUserAggregatorParams(
                user_turn_strategies=ExternalUserTurnStrategies(),
                user_mute_strategies=[FirstSpeechUserMuteStrategy()],
            ),
        )

        frames_to_send = [
            # Bot is speaking, so the user is muted.
            BotStartedSpeakingFrame(),
            SleepFrame(),
            ProposedUserStartedSpeakingFrame(),
            TranscriptionFrame(text="Hello!", user_id="", timestamp="now"),
            ProposedUserStoppedSpeakingFrame(),
            SleepFrame(sleep=1.0),
        ]
        received_down, _ = await run_test(
            Pipeline([user_aggregator]),
            frames_to_send=frames_to_send,
            expected_down_frames=None,
        )
        names = [type(f).__name__ for f in received_down]
        self.assertNotIn("UserStartedSpeakingFrame", names)
        self.assertNotIn("UserStoppedSpeakingFrame", names)
        self.assertNotIn("InterruptionFrame", names)

    async def test_proposed_frames_are_consumed_by_the_resolver(self):
        """The resolver owns the proposal, so it doesn't reach a second resolver."""
        context = LLMContext()
        user_aggregator = LLMUserAggregator(
            context,
            params=LLMUserAggregatorParams(user_turn_strategies=ExternalUserTurnStrategies()),
        )

        received_down, _ = await run_test(
            Pipeline([user_aggregator]),
            frames_to_send=[ProposedUserStartedSpeakingFrame(), SleepFrame(sleep=0.2)],
            expected_down_frames=None,
        )
        self.assertFalse(
            any(isinstance(f, ProposedUserStartedSpeakingFrame) for f in received_down)
        )

    async def test_real_turn_frames_are_adopted_without_re_emission(self):
        """The emitter already announced the turn, so the aggregator emits nothing."""
        context = LLMContext()
        user_aggregator = LLMUserAggregator(
            context,
            params=LLMUserAggregatorParams(user_turn_strategies=ExternalUserTurnStrategies()),
        )

        frames_to_send = [
            UserStartedSpeakingFrame(),
            TranscriptionFrame(text="Hello!", user_id="", timestamp="now"),
            UserStoppedSpeakingFrame(),
            SleepFrame(sleep=1.0),
        ]
        # Only the two frames we sent, passed through — no second pair, no
        # interruption.
        expected_down_frames = [
            UserStartedSpeakingFrame,
            UserStoppedSpeakingFrame,
            LLMContextUserTurnFrame,
            LLMContextFrame,
        ]
        await run_test(
            Pipeline([user_aggregator]),
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
        )

    async def test_pinned_non_external_strategies_ignore_proposals(self):
        """Proposals go unresolved when nothing consumes them; the pin drives turns."""
        context = LLMContext()
        user_aggregator = LLMUserAggregator(
            context,
            params=LLMUserAggregatorParams(
                user_turn_strategies=UserTurnStrategies(
                    start=[VADUserTurnStartStrategy()],
                    stop=[
                        SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=TRANSCRIPTION_TIMEOUT)
                    ],
                )
            ),
        )

        frames_to_send = [
            ProposedUserStartedSpeakingFrame(),
            VADUserStartedSpeakingFrame(),
            TranscriptionFrame(text="Hello!", user_id="", timestamp="now"),
            ProposedUserStoppedSpeakingFrame(),
            VADUserStoppedSpeakingFrame(),
            SleepFrame(sleep=1.0),
        ]
        received_down, _ = await run_test(
            Pipeline([user_aggregator]),
            frames_to_send=frames_to_send,
            expected_down_frames=None,
        )
        names = [type(f).__name__ for f in received_down]
        self.assertEqual(names.count("UserStartedSpeakingFrame"), 1)
        self.assertEqual(names.count("UserStoppedSpeakingFrame"), 1)

    async def test_warns_when_pin_discards_the_services_interruption_setting(self):
        """A pin that re-enables interruptions the service turned off is called out."""
        context = LLMContext()
        user_aggregator = LLMUserAggregator(
            context,
            params=LLMUserAggregatorParams(user_turn_strategies=ExternalUserTurnStrategies()),
        )

        frame = STTMetadataFrame(
            service_name="some-stt",
            ttfs_p99_latency=0.0,
            user_turn_strategies=ExternalUserTurnStrategies(enable_interruptions=False),
        )
        sink = io.StringIO()
        handler_id = logger.add(sink, level="WARNING", format="{message}")
        try:
            await run_test(Pipeline([user_aggregator]), frames_to_send=[frame])
        finally:
            logger.remove(handler_id)
        self.assertIn("interruptions to stay off", sink.getvalue())
        self.assertIn("enable_interruptions=False", sink.getvalue())

    async def test_user_turn_stop_timeout_no_transcription(self):
        context = LLMContext()

        user_aggregator = LLMUserAggregator(
            context,
            params=LLMUserAggregatorParams(user_turn_stop_timeout=USER_TURN_STOP_TIMEOUT),
        )

        should_start = None
        should_stop = None
        timeout = None

        @user_aggregator.event_handler("on_user_turn_started")
        async def on_user_turn_started(aggregator, strategy):
            nonlocal should_start
            should_start = True

        @user_aggregator.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(aggregator, strategy, message):
            nonlocal should_stop
            should_stop = True

        @user_aggregator.event_handler("on_user_turn_stop_timeout")
        async def on_user_turn_stop_timeout(aggregator):
            nonlocal timeout
            timeout = True

        pipeline = Pipeline([user_aggregator])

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
        context = LLMContext()

        user_aggregator = LLMUserAggregator(
            context,
            params=LLMUserAggregatorParams(
                user_turn_strategies=UserTurnStrategies(
                    stop=[
                        SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=TRANSCRIPTION_TIMEOUT)
                    ],
                ),
                user_turn_stop_timeout=USER_TURN_STOP_TIMEOUT,
            ),
        )

        should_start = None
        should_stop = None
        stop_message = None
        timeout = None
        turn_stopped = asyncio.Event()

        @user_aggregator.event_handler("on_user_turn_started")
        async def on_user_turn_started(aggregator, strategy):
            nonlocal should_start
            should_start = True

        @user_aggregator.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(aggregator, strategy, message):
            nonlocal should_stop, stop_message
            should_stop = True
            stop_message = message
            turn_stopped.set()

        @user_aggregator.event_handler("on_user_turn_stop_timeout")
        async def on_user_turn_stop_timeout(aggregator):
            nonlocal timeout
            timeout = True

        pipeline = Pipeline([EndAfterTurnStop(turn_stopped), user_aggregator])

        # Transcript arrives before VAD stop, then user_speech_timeout ends the turn.
        frames_to_send = [
            VADUserStartedSpeakingFrame(),
            TranscriptionFrame(text="Hello!", user_id="", timestamp="now"),
            VADUserStoppedSpeakingFrame(),
        ]
        await run_test(
            pipeline,
            frames_to_send=frames_to_send,
        )

        # The transcription strategy should kick-in before the user turn end timeout.
        self.assertTrue(should_start)
        self.assertTrue(should_stop)
        self.assertEqual(stop_message.content, "Hello!")
        self.assertFalse(timeout)

    async def test_user_mute_strategies(self):
        context = LLMContext()

        user_aggregator = LLMUserAggregator(
            context,
            params=LLMUserAggregatorParams(
                user_mute_strategies=[
                    FirstSpeechUserMuteStrategy(),
                    FunctionCallUserMuteStrategy(),
                ]
            ),
        )

        user_turn = False

        @user_aggregator.event_handler("on_user_turn_started")
        async def on_user_turn_started(aggregator, strategy):
            nonlocal user_turn
            user_turn = True

        pipeline = Pipeline([user_aggregator])

        frames_to_send = [
            # Bot is speaking, user should be muted.
            BotStartedSpeakingFrame(),
            VADUserStartedSpeakingFrame(),
            VADUserStoppedSpeakingFrame(),
            TranscriptionFrame(text="Hello!", user_id="", timestamp="now"),
            SleepFrame(),
            BotStoppedSpeakingFrame(),
            # Function call is executing, user should be muted.
            FunctionCallsStartedFrame(
                function_calls=[
                    FunctionCallFromLLM(
                        function_name="fn_1", tool_call_id="1", arguments={}, context=None
                    )
                ]
            ),
            SleepFrame(),
            VADUserStartedSpeakingFrame(),
            VADUserStoppedSpeakingFrame(),
            TranscriptionFrame(text="Hello!", user_id="", timestamp="now"),
            FunctionCallResultFrame(
                function_name="fn_1", tool_call_id="1", arguments={}, result={}
            ),
            SleepFrame(),
        ]
        await run_test(
            pipeline,
            frames_to_send=frames_to_send,
        )

        # The user mute strategies should have muted the user.
        self.assertFalse(user_turn)

    async def test_pending_transcription_emitted_on_end_frame(self):
        """Pending user transcription should be emitted when EndFrame arrives."""
        context = LLMContext()

        user_aggregator = LLMUserAggregator(context)

        stop_messages = []

        @user_aggregator.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(aggregator, strategy, message):
            stop_messages.append((strategy, message))

        pipeline = Pipeline([user_aggregator])

        # Start turn and send transcription, but don't trigger normal turn stop
        frames_to_send = [
            VADUserStartedSpeakingFrame(),
            TranscriptionFrame(text="Hello!", user_id="", timestamp="now"),
            # No VADUserStoppedSpeakingFrame - turn doesn't stop normally
            # EndFrame will be sent by run_test, triggering emission
        ]
        await run_test(pipeline, frames_to_send=frames_to_send)

        # The pending transcription should be emitted on EndFrame
        self.assertEqual(len(stop_messages), 1)
        strategy, message = stop_messages[0]
        self.assertIsNone(strategy)  # strategy is None for end/cancel
        self.assertEqual(message.content, "Hello!")

    async def test_start_frame_before_mute_event(self):
        """StartFrame must reach downstream before mute events are broadcast.

        With MuteUntilFirstBotCompleteUserMuteStrategy, the mute logic should
        not run on control frames (StartFrame, EndFrame, CancelFrame). This
        ensures StartFrame reaches downstream processors before
        UserMuteStartedFrame is broadcast.

        The default TurnAnalyzerUserTurnStopStrategy broadcasts a
        SpeechControlParamsFrame when it processes StartFrame, which gets
        re-queued to the aggregator. That non-control frame legitimately
        triggers the mute state change, so UserMuteStartedFrame follows
        StartFrame — but crucially, after it.
        """
        context = LLMContext()

        user_aggregator = LLMUserAggregator(
            context,
            params=LLMUserAggregatorParams(
                user_mute_strategies=[MuteUntilFirstBotCompleteUserMuteStrategy()],
            ),
        )

        pipeline = Pipeline([user_aggregator])

        # run_test internally sends StartFrame via WorkerRunner. With
        # ignore_start=False we can verify ordering: StartFrame must arrive
        # before UserMuteStartedFrame. Before the fix, UserMuteStartedFrame
        # was broadcast before StartFrame reached downstream processors.
        (down_frames, _) = await run_test(
            pipeline,
            frames_to_send=[],
            expected_down_frames=[
                StartFrame,
                UserMuteStartedFrame,
                SpeechControlParamsFrame,
                SpeechControlParamsFrame,
            ],
            ignore_start=False,
        )

    async def test_interim_transcription_not_pushed_downstream(self):
        """InterimTranscriptionFrame should be consumed and not pushed downstream."""
        context = LLMContext()
        pipeline = Pipeline([LLMUserAggregator(context)])

        frames_to_send = [
            InterimTranscriptionFrame(text="Hel", user_id="", timestamp="now"),
            InterimTranscriptionFrame(text="Hello", user_id="", timestamp="now"),
        ]
        # The interim transcription triggers a user turn start via the default
        # TranscriptionUserTurnStartStrategy, so we expect turn-related frames
        # but NOT the InterimTranscriptionFrame itself.
        expected_down_frames = [
            SpeechControlParamsFrame,
            SpeechControlParamsFrame,
            UserStartedSpeakingFrame,
            InterruptionFrame,
        ]
        (down_frames, _) = await run_test(
            pipeline,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
        )
        self.assertFalse(any(isinstance(f, InterimTranscriptionFrame) for f in down_frames))

    async def test_translation_not_pushed_downstream(self):
        """TranslationFrame should be consumed and not pushed downstream."""
        context = LLMContext()
        pipeline = Pipeline([LLMUserAggregator(context)])

        frames_to_send = [
            TranslationFrame(text="Hola!", user_id="", timestamp="now", language="es"),
        ]
        # Only the SpeechControlParamsFrames from the default VAD and turn
        # strategy on start are expected — the translation itself is consumed.
        await run_test(
            pipeline,
            frames_to_send=frames_to_send,
            expected_down_frames=[SpeechControlParamsFrame, SpeechControlParamsFrame],
        )

    async def test_inference_triggered_event_fires_on_default_strategies(self):
        """Default flow fires inference-triggered before stopped, both with the same strategy."""
        from pipecat.frames.frames import UserTurnInferenceCompletedFrame  # noqa: F401

        context = LLMContext()
        user_aggregator = LLMUserAggregator(
            context,
            params=LLMUserAggregatorParams(
                user_turn_strategies=UserTurnStrategies(
                    stop=[
                        SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=TRANSCRIPTION_TIMEOUT)
                    ]
                ),
            ),
        )

        events: list[str] = []

        @user_aggregator.event_handler("on_user_turn_inference_triggered")
        async def on_inference_triggered(aggregator, strategy):
            events.append("inference_triggered")

        @user_aggregator.event_handler("on_user_turn_stopped")
        async def on_stopped(aggregator, strategy, message):
            events.append(f"stopped:{message.content}")

        pipeline = Pipeline([user_aggregator])
        frames_to_send = [
            VADUserStartedSpeakingFrame(),
            TranscriptionFrame(text="Hi!", user_id="", timestamp="now"),
            SleepFrame(),
            VADUserStoppedSpeakingFrame(),
            SleepFrame(sleep=TRANSCRIPTION_TIMEOUT + 0.1),
        ]
        await run_test(pipeline, frames_to_send=frames_to_send)

        self.assertEqual(events, ["inference_triggered", "stopped:Hi!"])

    async def test_filter_incomplete_user_turns_emits_deprecation_warning(self):
        """Setting the legacy flag emits a DeprecationWarning."""
        import warnings

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            LLMUserAggregatorParams(filter_incomplete_user_turns=True)
            matched = [
                x
                for x in w
                if issubclass(x.category, DeprecationWarning)
                and "filter_incomplete_user_turns" in str(x.message)
            ]
            self.assertTrue(matched, "expected a DeprecationWarning")

    async def test_filter_incomplete_user_turns_installs_strategy(self):
        """Legacy flag keeps the existing stops and appends the LLM strategy."""
        import warnings

        from pipecat.turns.user_stop import (
            LLMTurnCompletionUserTurnStopStrategy,
            SpeechTimeoutUserTurnStopStrategy,
        )

        existing = SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=TRANSCRIPTION_TIMEOUT)

        context = LLMContext()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            params = LLMUserAggregatorParams(
                filter_incomplete_user_turns=True,
                user_turn_strategies=UserTurnStrategies(stop=[existing]),
            )
            LLMUserAggregator(context, params=params)

        stop_strategies = params.user_turn_strategies.stop
        self.assertEqual(len(stop_strategies), 2)
        self.assertIs(stop_strategies[0], existing)
        self.assertIsInstance(stop_strategies[1], LLMTurnCompletionUserTurnStopStrategy)

    async def test_llm_completion_strategy_configures_inactive_llms(self):
        """The startup settings update reaches every LLM behind a switcher.

        The strategy configures the LLM once, at startup, and then waits on the
        completion frame from whichever LLM is active. An LLM that missed the
        update would emit no markers, leaving user turns to the stop timeout.
        """
        from pipecat.frames.frames import LLMUpdateSettingsFrame
        from pipecat.turns.user_stop import LLMTurnCompletionUserTurnStopStrategy

        user_aggregator = LLMUserAggregator(
            LLMContext(),
            params=LLMUserAggregatorParams(
                user_turn_strategies=UserTurnStrategies(
                    stop=[
                        SpeechTimeoutUserTurnStopStrategy(
                            user_speech_timeout=TRANSCRIPTION_TIMEOUT
                        ),
                        LLMTurnCompletionUserTurnStopStrategy(),
                    ],
                ),
            ),
        )

        received_down, _ = await run_test(user_aggregator, frames_to_send=[])

        updates = [f for f in received_down if isinstance(f, LLMUpdateSettingsFrame)]
        self.assertEqual(len(updates), 1)
        self.assertTrue(updates[0].reach_inactive_services)

    async def test_multiple_inferences_in_one_turn_preserve_aggregation(self):
        """Two inference triggers before finalization should preserve the full user transcript.

        When nothing has decided on the first inference and the user keeps
        speaking, the stop strategies' next decisions run a second inference. Both
        the public ``on_user_turn_stopped`` event and the conversation context
        should reflect the full user utterance, not just the segment from the
        last inference.
        """
        speech_timeout = SpeechTimeoutUserTurnStopStrategy(
            user_speech_timeout=TRANSCRIPTION_TIMEOUT
        )
        context = LLMContext()
        user_aggregator = LLMUserAggregator(
            context,
            params=LLMUserAggregatorParams(
                user_turn_strategies=UserTurnStrategies(
                    stop=[speech_timeout, CompletionStopStrategy()]
                ),
            ),
        )

        inference_count = 0
        stop_message = None

        @user_aggregator.event_handler("on_user_turn_inference_triggered")
        async def on_inference_triggered(aggregator, strategy):
            nonlocal inference_count
            inference_count += 1

        @user_aggregator.event_handler("on_user_turn_stopped")
        async def on_stopped(aggregator, strategy, message):
            nonlocal stop_message
            stop_message = message

        pipeline = Pipeline([user_aggregator])

        frames_to_send = [
            VADUserStartedSpeakingFrame(),
            TranscriptionFrame(text="I'm thinking", user_id="", timestamp="now"),
            SleepFrame(),
            VADUserStoppedSpeakingFrame(),
            SleepFrame(sleep=TRANSCRIPTION_TIMEOUT + 0.1),
            # First inference fired here. Nothing decided on it, so the
            # turn stays open and the user keeps talking.
            VADUserStartedSpeakingFrame(),
            TranscriptionFrame(text="about pizza", user_id="", timestamp="now"),
            SleepFrame(),
            VADUserStoppedSpeakingFrame(),
            SleepFrame(sleep=TRANSCRIPTION_TIMEOUT + 0.1),
            # Second inference fired here, and the decision on it ends the turn.
            UserTurnInferenceCompletedFrame(),
            SleepFrame(),
        ]
        down, _ = await run_test(pipeline, frames_to_send=frames_to_send)

        self.assertEqual(inference_count, 2)
        # The decision on the inference ended the turn, not the session ending.
        self.assertTrue(any(isinstance(f, UserStoppedSpeakingFrame) for f in down))
        self.assertIsNotNone(stop_message)
        # The public event should report the full transcript, even
        # though each inference push only writes its own segment to
        # the context.
        self.assertEqual(stop_message.content, "I'm thinking about pizza")

        user_messages = [m for m in context.get_messages() if m.get("role") == "user"]
        self.assertEqual([m["content"] for m in user_messages], ["I'm thinking", "about pizza"])

    async def test_user_backchannel(self):
        context = LLMContext()
        aggregator = LLMUserAggregator(context)
        messages = []

        @aggregator.event_handler("on_user_backchannel")
        async def on_user_backchannel(aggregator, message: UserBackchannelMessage):
            messages.append(message)

        await run_test(
            aggregator,
            frames_to_send=[UserBackchannelFrame(text="mhm", user_id="user", timestamp="now")],
            expected_down_frames=[
                SpeechControlParamsFrame,
                SpeechControlParamsFrame,
                UserBackchannelFrame,
            ],
        )

        self.assertEqual(
            messages, [UserBackchannelMessage(content="mhm", timestamp="now", user_id="user")]
        )
        self.assertEqual(context.messages, [])

    async def test_user_backchannel_is_suppressed_while_the_user_is_muted(self):
        user_aggregator = LLMUserAggregator(
            LLMContext(),
            params=LLMUserAggregatorParams(user_mute_strategies=[FirstSpeechUserMuteStrategy()]),
        )
        messages = []

        @user_aggregator.event_handler("on_user_backchannel")
        async def on_user_backchannel(aggregator, message: UserBackchannelMessage):
            messages.append(message)

        received_down, _ = await run_test(
            user_aggregator,
            frames_to_send=[
                # Bot is speaking, so the user is muted.
                BotStartedSpeakingFrame(),
                SleepFrame(),
                UserBackchannelFrame(text="mhm", user_id="user", timestamp="now"),
            ],
            expected_down_frames=None,
        )

        self.assertFalse(any(isinstance(f, UserBackchannelFrame) for f in received_down))
        self.assertEqual(messages, [])


class TestLLMAssistantAggregator(unittest.IsolatedAsyncioTestCase):
    async def test_empty(self):
        context = LLMContext()

        aggregator = LLMAssistantAggregator(context)

        should_start = None
        should_stop = None
        stop_message = None

        @aggregator.event_handler("on_assistant_turn_started")
        async def on_assistant_turn_started(aggregator):
            nonlocal should_start
            should_start = True

        @aggregator.event_handler("on_assistant_turn_stopped")
        async def on_assistant_turn_stopped(aggregator, message: AssistantTurnStoppedMessage):
            nonlocal should_stop, stop_message
            should_stop = True
            stop_message = message

        frames_to_send = [LLMFullResponseStartFrame(), LLMFullResponseEndFrame()]
        await run_test(aggregator, frames_to_send=frames_to_send)
        self.assertTrue(should_start)
        self.assertTrue(should_stop)
        self.assertIsNotNone(stop_message)
        self.assertFalse(stop_message.interrupted)
        self.assertEqual(stop_message.content, "")

    async def test_simple(self):
        context = LLMContext()

        aggregator = LLMAssistantAggregator(context)

        should_start = None
        should_stop = None
        stop_message = None

        @aggregator.event_handler("on_assistant_turn_started")
        async def on_assistant_turn_started(aggregator):
            nonlocal should_start
            should_start = True

        @aggregator.event_handler("on_assistant_turn_stopped")
        async def on_assistant_turn_stopped(aggregator, message: AssistantTurnStoppedMessage):
            nonlocal should_stop, stop_message
            should_stop = True
            stop_message = message

        frames_to_send = [
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hello from Pipecat!"),
            LLMFullResponseEndFrame(),
        ]
        expected_down_frames = [
            LLMContextFrame,
            LLMContextAssistantTimestampFrame,
            LLMContextAssistantTurnFrame,
        ]
        await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
        )
        self.assertTrue(should_start)
        self.assertTrue(should_stop)
        self.assertFalse(stop_message.interrupted)
        self.assertEqual(stop_message.content, "Hello from Pipecat!")

    async def test_multiple(self):
        context = LLMContext()

        aggregator = LLMAssistantAggregator(context)

        should_start = None
        should_stop = None
        stop_message = None

        @aggregator.event_handler("on_assistant_turn_started")
        async def on_assistant_turn_started(aggregator):
            nonlocal should_start
            should_start = True

        @aggregator.event_handler("on_assistant_turn_stopped")
        async def on_assistant_turn_stopped(aggregator, message: AssistantTurnStoppedMessage):
            nonlocal should_stop, stop_message
            should_stop = True
            stop_message = message

        frames_to_send = [
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hello "),
            LLMTextFrame("from "),
            LLMTextFrame("Pipecat!"),
            LLMFullResponseEndFrame(),
        ]
        expected_down_frames = [
            LLMContextFrame,
            LLMContextAssistantTimestampFrame,
            LLMContextAssistantTurnFrame,
        ]
        await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
        )
        self.assertTrue(should_start)
        self.assertTrue(should_stop)
        self.assertFalse(stop_message.interrupted)
        self.assertEqual(stop_message.content, "Hello from Pipecat!")

    async def test_multiple_text_with_spaces(self):
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)

        def make_text_frame(text: str) -> TextFrame:
            frame = TextFrame(text=text)
            frame.includes_inter_frame_spaces = True
            return frame

        frames_to_send = [
            LLMFullResponseStartFrame(),
            make_text_frame("Hello "),
            make_text_frame("Pipecat. "),
            make_text_frame("How are "),
            make_text_frame("you?"),
            LLMFullResponseEndFrame(),
        ]
        expected_down_frames = [
            LLMContextFrame,
            LLMContextAssistantTimestampFrame,
            LLMContextAssistantTurnFrame,
        ]
        await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
        )
        assert context.messages[0]["content"] == "Hello Pipecat. How are you?"

    async def test_multiple_text_stripped(self):
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)
        frames_to_send = [
            LLMFullResponseStartFrame(),
            TextFrame(text="Hello"),
            TextFrame(text="Pipecat."),
            TextFrame(text="How are"),
            TextFrame(text="you?"),
            LLMFullResponseEndFrame(),
        ]
        expected_down_frames = [
            LLMContextFrame,
            LLMContextAssistantTimestampFrame,
            LLMContextAssistantTurnFrame,
        ]
        await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
        )
        assert context.messages[0]["content"] == "Hello Pipecat. How are you?"

    async def test_multiple_text_mixed_spaces(self):
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)

        def make_text_frame(text: str, includes_spaces: bool) -> TextFrame:
            frame = TextFrame(text=text)
            frame.includes_inter_frame_spaces = includes_spaces
            return frame

        frames_to_send = [
            LLMFullResponseStartFrame(),
            make_text_frame("Hello ", includes_spaces=True),
            make_text_frame("Pipecat. ", includes_spaces=True),
            make_text_frame("Here's some", includes_spaces=True),
            make_text_frame(
                " code:", includes_spaces=True
            ),  # Validates ending includes_inter_frame_spaces run with no space
            make_text_frame("```python\nprint('Hello, World!')\n```", includes_spaces=False),
            make_text_frame(
                "```javascript\nconsole.log('Hello, World!');\n```", includes_spaces=False
            ),
            make_text_frame(
                " And some more: ", includes_spaces=True
            ),  # Validates starting includes_inter_frame_spaces run with a space and ending it with no space
            make_text_frame("```html\n<div>Hello, World!</div>\n```", includes_spaces=False),
            make_text_frame(
                "Hope that ", includes_spaces=True
            ),  # Validates starting includes_inter_frame_spaces run with no space
            make_text_frame("helps!", includes_spaces=True),
            LLMFullResponseEndFrame(),
        ]
        expected_down_frames = [
            LLMContextFrame,
            LLMContextAssistantTimestampFrame,
            LLMContextAssistantTurnFrame,
        ]
        await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
        )
        assert context.messages[0]["content"] == (
            "Hello Pipecat. Here's some code: "
            "```python\nprint('Hello, World!')\n``` "
            "```javascript\nconsole.log('Hello, World!');\n``` "
            "And some more: "
            "```html\n<div>Hello, World!</div>\n``` "
            "Hope that helps!"
        )

    async def test_multiple_responses(self):
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)

        def make_text_frame(text: str) -> TextFrame:
            frame = TextFrame(text=text)
            frame.includes_inter_frame_spaces = True
            return frame

        frames_to_send = [
            LLMFullResponseStartFrame(),
            make_text_frame("Hello "),
            make_text_frame("Pipecat."),
            LLMFullResponseEndFrame(),
            LLMFullResponseStartFrame(),
            make_text_frame(text="How are "),
            make_text_frame(text="you?"),
            LLMFullResponseEndFrame(),
        ]
        expected_down_frames = [
            LLMContextFrame,
            LLMContextAssistantTimestampFrame,
            LLMContextAssistantTurnFrame,
            LLMContextFrame,
            LLMContextAssistantTimestampFrame,
            LLMContextAssistantTurnFrame,
        ]
        await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
        )
        assert context.messages[0]["content"] == "Hello Pipecat."
        assert context.messages[1]["content"] == "How are you?"

    async def test_multiple_responses_interruption(self):
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)

        def make_text_frame(text: str) -> TextFrame:
            frame = TextFrame(text=text)
            frame.includes_inter_frame_spaces = True
            return frame

        frames_to_send = [
            LLMFullResponseStartFrame(),
            make_text_frame("Hello "),
            make_text_frame("Pipecat."),
            LLMFullResponseEndFrame(),
            SleepFrame(0.15),
            InterruptionFrame(),
            LLMFullResponseStartFrame(),
            make_text_frame("How are "),
            make_text_frame("you?"),
            LLMFullResponseEndFrame(),
        ]
        expected_down_frames = [
            LLMContextFrame,
            LLMContextAssistantTimestampFrame,
            LLMContextAssistantTurnFrame,
            InterruptionFrame,
            LLMContextFrame,
            LLMContextAssistantTimestampFrame,
            LLMContextAssistantTurnFrame,
        ]
        await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
        )
        assert context.messages[0]["content"] == "Hello Pipecat."
        assert context.messages[1]["content"] == "How are you?"

    async def test_interruption(self):
        context = LLMContext()

        aggregator = LLMAssistantAggregator(context)

        should_start = 0
        should_stop = 0
        stop_messages = []

        @aggregator.event_handler("on_assistant_turn_started")
        async def on_assistant_turn_started(aggregator):
            nonlocal should_start
            should_start += 1

        @aggregator.event_handler("on_assistant_turn_stopped")
        async def on_assistant_turn_stopped(aggregator, message: AssistantTurnStoppedMessage):
            nonlocal should_stop, stop_messages
            should_stop += 1
            stop_messages.append(message)

        frames_to_send = [
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hello "),
            SleepFrame(),
            InterruptionFrame(),
            # The next reply follows the user's turn, well behind the interruption.
            SleepFrame(),
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hello "),
            LLMTextFrame("there!"),
            LLMFullResponseEndFrame(),
        ]
        expected_down_frames = [
            InterruptionFrame,
            LLMContextFrame,
            LLMContextAssistantTimestampFrame,
            LLMContextAssistantTurnFrame,
            LLMContextFrame,
            LLMContextAssistantTimestampFrame,
            LLMContextAssistantTurnFrame,
        ]
        await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
        )
        self.assertEqual(should_start, 2)
        self.assertEqual(should_stop, 2)
        self.assertTrue(stop_messages[0].interrupted)
        self.assertEqual(stop_messages[0].content, "Hello")
        self.assertFalse(stop_messages[1].interrupted)
        self.assertEqual(stop_messages[1].content, "Hello there!")

    async def test_interruption_keeps_overtaken_text_in_the_interrupted_turn(self):
        """Text the interruption overtook in the queue lands in the interrupted turn.

        The output transport releases each word downstream as it is played, and
        the InterruptionFrame is a system frame, so it is dequeued ahead of words
        that arrived before it. The user heard those words: they are written to
        the interrupted turn, reported in its turn-stopped message, and kept off
        the front of the next turn.
        """
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)

        stop_messages = []

        @aggregator.event_handler("on_assistant_turn_stopped")
        async def on_assistant_turn_stopped(aggregator, message: AssistantTurnStoppedMessage):
            stop_messages.append(message)

        def word(text: str) -> TTSTextFrame:
            return TTSTextFrame(text, text_type=TextType.WORD)

        frames_to_send = [
            LLMFullResponseStartFrame(),
            word("The"),
            word("pool"),
            word("opens"),
            SleepFrame(),
            # Sent back-to-back with the interruption, so both words sit in the
            # aggregator's queue when the interruption is dequeued past them.
            word("at"),
            word("six"),
            InterruptionFrame(),
            SleepFrame(),
            LLMFullResponseStartFrame(),
            word("We"),
            word("close"),
            word("at"),
            word("nine."),
            LLMFullResponseEndFrame(),
        ]
        expected_down_frames = [
            InterruptionFrame,
            LLMContextFrame,
            LLMContextAssistantTimestampFrame,
            LLMContextAssistantTurnFrame,
            LLMContextFrame,
            LLMContextAssistantTimestampFrame,
            LLMContextAssistantTurnFrame,
        ]
        await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
        )
        self.assertEqual(context.messages[0]["content"], "The pool opens at six")
        self.assertEqual(context.messages[1]["content"], "We close at nine.")
        self.assertEqual(len(stop_messages), 2)
        self.assertTrue(stop_messages[0].interrupted)
        self.assertEqual(stop_messages[0].content, "The pool opens at six")
        self.assertFalse(stop_messages[1].interrupted)
        self.assertEqual(stop_messages[1].content, "We close at nine.")

    async def test_interruption_drops_the_push_waiting_for_the_bot_to_stop(self):
        """The BotStoppedSpeakingFrame that follows an interruption runs no LLM."""
        aggregator = LLMAssistantAggregator(LLMContext())
        _, up_frames = await run_test(
            aggregator,
            frames_to_send=[
                BotStartedSpeakingFrame(),
                LLMFullResponseStartFrame(),
                TTSTextFrame("Checking", text_type=TextType.WORD),
                # Asks to run while the bot speaks, so the push waits for it to stop.
                LLMMessagesAppendFrame(
                    messages=[{"role": "developer", "content": "Backend: Done."}], run_llm=True
                ),
                SleepFrame(),
                InterruptionFrame(),
                BotStoppedSpeakingFrame(),
                SleepFrame(),
            ],
        )
        self.assertFalse([f for f in up_frames if isinstance(f, LLMContextFrame)])

    async def test_a_result_held_for_the_bot_survives_the_reply_closing_first(self):
        """A TTS holds the reply's end frame behind its audio, so the turn can close before the bot stops."""
        aggregator = LLMAssistantAggregator(LLMContext())
        _, up_frames = await run_test(
            aggregator,
            frames_to_send=[
                BotStartedSpeakingFrame(),
                LLMFullResponseStartFrame(),
                TTSTextFrame("Let me check on that.", text_type=TextType.SENTENCE),
                FunctionCallInProgressFrame(
                    function_name="lookup",
                    tool_call_id="1",
                    arguments={},
                    cancel_on_interruption=True,
                ),
                SleepFrame(),
                # Arrives while the bot speaks, so the push waits for it to stop.
                FunctionCallResultFrame(
                    function_name="lookup",
                    tool_call_id="1",
                    arguments={},
                    result={"answer": 42},
                ),
                SleepFrame(),
                LLMFullResponseEndFrame(),
                SleepFrame(),
                BotStoppedSpeakingFrame(),
                SleepFrame(),
            ],
        )
        self.assertEqual(len([f for f in up_frames if isinstance(f, LLMContextFrame)]), 1)

    async def test_an_append_held_for_the_bot_survives_a_spoken_turn_closing_first(self):
        """Committing a TTSSpeakFrame-driven turn leaves the held run in place."""
        aggregator = LLMAssistantAggregator(LLMContext())
        _, up_frames = await run_test(
            aggregator,
            frames_to_send=[
                BotStartedSpeakingFrame(),
                TTSStartedFrame(append_to_context=True),
                TTSTextFrame("One moment.", text_type=TextType.SENTENCE),
                LLMMessagesAppendFrame(
                    messages=[{"role": "developer", "content": "Backend: Done."}], run_llm=True
                ),
                SleepFrame(),
                LLMAssistantPushAggregationFrame(),
                SleepFrame(),
                BotStoppedSpeakingFrame(),
                SleepFrame(),
            ],
        )
        self.assertEqual(len([f for f in up_frames if isinstance(f, LLMContextFrame)]), 1)

    async def test_a_response_started_elsewhere_settles_a_held_result(self):
        """A user turn that doesn't interrupt runs the LLM, and that response answers the result."""
        aggregator = LLMAssistantAggregator(LLMContext())
        _, up_frames = await run_test(
            aggregator,
            frames_to_send=[
                BotStartedSpeakingFrame(),
                LLMFullResponseStartFrame(),
                TTSTextFrame("Let me check.", text_type=TextType.SENTENCE),
                FunctionCallInProgressFrame(
                    function_name="lookup",
                    tool_call_id="1",
                    arguments={},
                    cancel_on_interruption=False,
                ),
                SleepFrame(),
                FunctionCallResultFrame(
                    function_name="lookup",
                    tool_call_id="1",
                    arguments={},
                    result={"answer": 42},
                ),
                SleepFrame(),
                UserStartedSpeakingFrame(),
                LLMFullResponseEndFrame(),
                SleepFrame(),
                # The user is speaking, so the held push waits.
                BotStoppedSpeakingFrame(),
                SleepFrame(),
                # The user's turn runs the LLM from the user aggregator.
                UserStoppedSpeakingFrame(),
                BotStartedSpeakingFrame(),
                LLMFullResponseStartFrame(),
                TTSTextFrame("The answer is 42.", text_type=TextType.SENTENCE),
                LLMFullResponseEndFrame(),
                SleepFrame(),
                BotStoppedSpeakingFrame(),
                SleepFrame(),
            ],
        )
        self.assertFalse([f for f in up_frames if isinstance(f, LLMContextFrame)])

    async def test_a_turn_closing_with_nothing_held_runs_no_llm(self):
        """Closing a turn only keeps a run that was already waiting; it never starts one."""
        aggregator = LLMAssistantAggregator(LLMContext())
        _, up_frames = await run_test(
            aggregator,
            frames_to_send=[
                BotStartedSpeakingFrame(),
                LLMFullResponseStartFrame(),
                TTSTextFrame("Have a great day.", text_type=TextType.SENTENCE),
                LLMFullResponseEndFrame(),
                SleepFrame(),
                BotStoppedSpeakingFrame(),
                SleepFrame(),
            ],
        )
        self.assertFalse([f for f in up_frames if isinstance(f, LLMContextFrame)])

    async def test_interruption_with_no_open_turn_writes_nothing(self):
        """An interruption between turns leaves the context alone."""
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)

        stop_messages = []

        @aggregator.event_handler("on_assistant_turn_stopped")
        async def on_assistant_turn_stopped(aggregator, message: AssistantTurnStoppedMessage):
            stop_messages.append(message)

        frames_to_send = [
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hello there!"),
            LLMFullResponseEndFrame(),
            SleepFrame(),
            InterruptionFrame(),
            SleepFrame(),
        ]
        expected_down_frames = [
            LLMContextFrame,
            LLMContextAssistantTimestampFrame,
            LLMContextAssistantTurnFrame,
            InterruptionFrame,
        ]
        await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
        )
        self.assertEqual([m["content"] for m in context.messages], ["Hello there!"])
        self.assertEqual(len(stop_messages), 1)
        self.assertFalse(stop_messages[0].interrupted)

    async def test_function_call(self):
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)
        frames_to_send = [
            FunctionCallInProgressFrame(
                function_name="get_weather",
                tool_call_id="1",
                arguments={"location": "Los Angeles"},
                cancel_on_interruption=True,
            ),
            SleepFrame(),
            FunctionCallResultFrame(
                function_name="get_weather",
                tool_call_id="1",
                arguments={"location": "Los Angeles"},
                result={"conditions": "Sunny"},
            ),
        ]
        expected_down_frames = []
        await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
        )
        assert json.loads(context.messages[-1]["content"]) == {"conditions": "Sunny"}

    async def test_function_call_result_for_another_function_is_ignored(self):
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)
        frames_to_send = [
            FunctionCallInProgressFrame(
                function_name="verify_identity",
                tool_call_id="1",
                arguments={},
                cancel_on_interruption=True,
            ),
            SleepFrame(),
            FunctionCallResultFrame(
                function_name="get_location",
                tool_call_id="1",
                arguments={},
                result={"verified": True},
            ),
            SleepFrame(),
            FunctionCallResultFrame(
                function_name="verify_identity",
                tool_call_id="1",
                arguments={},
                result={"verified": False},
            ),
        ]
        expected_down_frames = []
        await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
        )
        assert json.loads(context.messages[-1]["content"]) == {"verified": False}

    async def test_function_call_falsy_result_runs_llm(self):
        """A falsy final result is a real result: it runs the LLM and is kept as is."""
        for result in [{}, [], 0, False, ""]:
            with self.subTest(result=result):
                context = LLMContext()
                aggregator = LLMAssistantAggregator(context)
                frames_to_send = [
                    FunctionCallInProgressFrame(
                        function_name="lookup",
                        tool_call_id="1",
                        arguments={},
                        cancel_on_interruption=True,
                    ),
                    SleepFrame(),
                    FunctionCallResultFrame(
                        function_name="lookup", tool_call_id="1", arguments={}, result=result
                    ),
                ]
                await run_test(
                    aggregator,
                    frames_to_send=frames_to_send,
                    expected_down_frames=[],
                    expected_up_frames=[LLMContextFrame],
                )
                self.assertEqual(json.loads(context.messages[-1]["content"]), result)

    async def test_function_call_none_result_completes_without_llm(self):
        """A None result completes the call without running the LLM."""
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)
        frames_to_send = [
            FunctionCallInProgressFrame(
                function_name="lookup",
                tool_call_id="1",
                arguments={},
                cancel_on_interruption=True,
            ),
            SleepFrame(),
            FunctionCallResultFrame(
                function_name="lookup", tool_call_id="1", arguments={}, result=None
            ),
        ]
        await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=[],
            expected_up_frames=[],
        )
        self.assertEqual(context.messages[-1]["content"], "COMPLETED")

    async def test_function_call_cancel(self):
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)
        frames_to_send = [
            FunctionCallInProgressFrame(
                function_name="get_weather",
                tool_call_id="1",
                arguments={"location": "Los Angeles"},
                cancel_on_interruption=True,
            ),
            SleepFrame(),
            FunctionCallCancelFrame(function_name="get_weather", tool_call_id="1"),
        ]
        await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=[],
        )
        assert context.messages[-1]["content"] == "CANCELLED"
        assert not aggregator.has_function_calls_in_progress

    async def test_fast_async_function_call_settles_in_place(self):
        """An async call whose result lands before anything else settles like a sync one."""
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)
        frames_to_send = [
            FunctionCallInProgressFrame(
                function_name="book_table",
                tool_call_id="1",
                arguments={"size": 2},
                cancel_on_interruption=False,
            ),
            SleepFrame(),
            FunctionCallResultFrame(
                function_name="book_table",
                tool_call_id="1",
                arguments={"size": 2},
                result={"status": "booked"},
                run_llm=False,
            ),
        ]
        await run_test(aggregator, frames_to_send=frames_to_send, expected_down_frames=[])
        tool_messages = [m for m in context.messages if m.get("role") == "tool"]
        assert len(tool_messages) == 1
        assert tool_messages[0]["tool_call_id"] == "1"
        assert tool_messages[0]["content"] == '{"status": "booked"}'
        assert all(async_tool_messages.parse_message(m) is None for m in context.messages)
        assert not aggregator.has_function_calls_in_progress

    async def test_parallel_fast_async_function_calls_settle_in_place(self):
        """Sibling placeholders and results are protocol bookkeeping, not the conversation moving on."""
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)

        def start(tool_call_id):
            return FunctionCallInProgressFrame(
                function_name="lookup",
                tool_call_id=tool_call_id,
                arguments={},
                cancel_on_interruption=False,
                group_id="batch",
            )

        def result(tool_call_id):
            return FunctionCallResultFrame(
                function_name="lookup",
                tool_call_id=tool_call_id,
                arguments={},
                result={"answer": tool_call_id},
                run_llm=False,
            )

        frames_to_send = [
            start("1"),
            start("2"),
            SleepFrame(),
            result("1"),
            SleepFrame(),
            result("2"),
        ]
        await run_test(aggregator, frames_to_send=frames_to_send, expected_down_frames=[])
        tool_messages = [m for m in context.messages if m.get("role") == "tool"]
        assert [m["content"] for m in tool_messages] == ['{"answer": "1"}', '{"answer": "2"}']
        assert all(async_tool_messages.parse_message(m) is None for m in context.messages)

    async def test_result_during_model_response_settles_in_place(self):
        """A response in flight has left nothing in the context yet, so the context cannot see it."""
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)
        frames_to_send = [
            FunctionCallInProgressFrame(
                function_name="lookup",
                tool_call_id="1",
                arguments={},
                cancel_on_interruption=False,
            ),
            SleepFrame(),
            LLMFullResponseStartFrame(),
            SleepFrame(),
            FunctionCallResultFrame(
                function_name="lookup",
                tool_call_id="1",
                arguments={},
                result={"answer": 42},
                run_llm=False,
            ),
            SleepFrame(),
            LLMFullResponseEndFrame(),
        ]
        await run_test(aggregator, frames_to_send=frames_to_send)
        tool_messages = [m for m in context.messages if m.get("role") == "tool"]
        assert tool_messages[0]["content"] == '{"answer": 42}'
        assert all(async_tool_messages.parse_message(m) is None for m in context.messages)

    async def test_async_function_call_after_spoken_filler_settles_in_place(self):
        """Filler spoken with a TTSSpeakFrame while the call runs does not defer it."""
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)
        frames_to_send = [
            FunctionCallInProgressFrame(
                function_name="lookup",
                tool_call_id="1",
                arguments={},
                cancel_on_interruption=False,
            ),
            SleepFrame(),
            TTSStartedFrame(append_to_context=True),
            TTSTextFrame("Let me check on that.", text_type=TextType.SENTENCE),
            LLMAssistantPushAggregationFrame(),
            SleepFrame(),
            FunctionCallResultFrame(
                function_name="lookup",
                tool_call_id="1",
                arguments={},
                result={"answer": 42},
                run_llm=False,
            ),
        ]
        await run_test(aggregator, frames_to_send=frames_to_send)
        tool_messages = [m for m in context.messages if m.get("role") == "tool"]
        assert tool_messages[0]["content"] == '{"answer": 42}'
        assert all(async_tool_messages.parse_message(m) is None for m in context.messages)
        assert context.messages[-1] == {"role": "assistant", "content": "Let me check on that."}

    async def test_async_function_call_after_user_message_is_deferred(self):
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)
        frames_to_send = [
            FunctionCallInProgressFrame(
                function_name="lookup",
                tool_call_id="1",
                arguments={},
                cancel_on_interruption=False,
            ),
            SleepFrame(),
            LLMMessagesAppendFrame(messages=[{"role": "user", "content": "Any news?"}]),
            SleepFrame(),
            FunctionCallResultFrame(
                function_name="lookup",
                tool_call_id="1",
                arguments={},
                result={"answer": 42},
                run_llm=False,
            ),
        ]
        await run_test(aggregator, frames_to_send=frames_to_send, expected_down_frames=[])
        payload = async_tool_messages.parse_message(context.messages[-1])
        assert payload is not None and payload.kind == "final"
        assert payload.tool_call_id == "1"

    async def test_async_function_call_after_model_response_settles_in_place(self):
        """Assistant text with no user turn since the placeholder does not defer the call."""
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)
        frames_to_send = [
            FunctionCallInProgressFrame(
                function_name="lookup",
                tool_call_id="1",
                arguments={},
                cancel_on_interruption=False,
            ),
            SleepFrame(),
            LLMFullResponseStartFrame(),
            LLMTextFrame("Still looking."),
            LLMFullResponseEndFrame(),
            SleepFrame(),
            FunctionCallResultFrame(
                function_name="lookup",
                tool_call_id="1",
                arguments={},
                result={"answer": 42},
                run_llm=False,
            ),
        ]
        await run_test(aggregator, frames_to_send=frames_to_send)
        tool_messages = [m for m in context.messages if m.get("role") == "tool"]
        assert tool_messages[0]["content"] == '{"answer": 42}'
        assert all(async_tool_messages.parse_message(m) is None for m in context.messages)

    async def test_async_function_call_after_developer_message_is_deferred(self):
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)
        frames_to_send = [
            FunctionCallInProgressFrame(
                function_name="lookup",
                tool_call_id="1",
                arguments={},
                cancel_on_interruption=False,
            ),
            SleepFrame(),
            LLMMessagesAppendFrame(
                messages=[{"role": "developer", "content": "Now help with billing."}]
            ),
            SleepFrame(),
            FunctionCallResultFrame(
                function_name="lookup",
                tool_call_id="1",
                arguments={},
                result={"answer": 42},
                run_llm=False,
            ),
        ]
        await run_test(aggregator, frames_to_send=frames_to_send, expected_down_frames=[])
        payload = async_tool_messages.parse_message(context.messages[-1])
        assert payload is not None and payload.kind == "final"

    async def test_context_update_cancels_the_calls_it_removes(self):
        """A replaced context leaves a call's result nowhere to go, sync or async."""
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)
        frames_to_send = [
            FunctionCallInProgressFrame(
                function_name="get_weather",
                tool_call_id="1",
                arguments={},
                cancel_on_interruption=True,
            ),
            FunctionCallInProgressFrame(
                function_name="lookup",
                tool_call_id="2",
                arguments={},
                cancel_on_interruption=False,
            ),
            SleepFrame(),
            LLMMessagesUpdateFrame(messages=[{"role": "developer", "content": "Fresh start."}]),
            SleepFrame(),
            # Results already on their way when the calls were cancelled.
            FunctionCallResultFrame(
                function_name="get_weather",
                tool_call_id="1",
                arguments={},
                result={"sky": "clear"},
            ),
            FunctionCallResultFrame(
                function_name="lookup",
                tool_call_id="2",
                arguments={},
                result={"answer": 42},
            ),
        ]
        _, up_frames = await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=[],
            expected_up_frames=[LLMCancelFunctionCallsFrame],
        )
        assert up_frames[0].tool_call_ids == ["1", "2"]
        assert context.messages == [{"role": "developer", "content": "Fresh start."}]
        assert not aggregator.has_function_calls_in_progress

    async def test_cancel_of_a_removed_call_leaves_the_context_alone(self):
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)
        frames_to_send = [
            FunctionCallInProgressFrame(
                function_name="lookup",
                tool_call_id="1",
                arguments={},
                cancel_on_interruption=False,
            ),
            SleepFrame(),
            LLMMessagesUpdateFrame(messages=[{"role": "developer", "content": "Fresh start."}]),
            SleepFrame(),
            FunctionCallCancelFrame(function_name="lookup", tool_call_id="1"),
        ]
        await run_test(aggregator, frames_to_send=frames_to_send, expected_down_frames=[])
        assert context.messages == [{"role": "developer", "content": "Fresh start."}]
        assert not aggregator.has_function_calls_in_progress

    async def _settle_after_an_edit_removes_the_sibling(self, late_frame):
        """Settle call 2 after an edit removed call 1 of its group, then send ``late_frame``."""
        context = LLMContext()
        calls = [
            FunctionCallInProgressFrame(
                function_name="lookup",
                tool_call_id=tool_call_id,
                arguments={},
                cancel_on_interruption=True,
                group_id="group-1",
            )
            for tool_call_id in ("1", "2")
        ]

        def remove_first_call(messages):
            return [
                m
                for m in messages
                if m.get("tool_call_id") != "1"
                and not any(call["id"] == "1" for call in m.get("tool_calls", []))
            ]

        await run_test(
            LLMAssistantAggregator(context),
            frames_to_send=[
                *calls,
                SleepFrame(),
                LLMMessagesTransformFrame(transform=remove_first_call),
                SleepFrame(),
                FunctionCallResultFrame(
                    function_name="lookup", tool_call_id="2", arguments={}, result={"answer": 42}
                ),
                SleepFrame(),
                late_frame,
            ],
            expected_down_frames=[],
            expected_up_frames=[LLMCancelFunctionCallsFrame, LLMContextFrame],
        )
        assert [m["role"] for m in context.messages] == ["assistant", "tool"]

    async def test_a_removed_call_does_not_hold_its_group_until_its_cancel(self):
        await self._settle_after_an_edit_removes_the_sibling(
            FunctionCallCancelFrame(function_name="lookup", tool_call_id="1")
        )

    async def test_a_removed_call_does_not_hold_its_group_until_its_result(self):
        await self._settle_after_an_edit_removes_the_sibling(
            FunctionCallResultFrame(
                function_name="lookup", tool_call_id="1", arguments={}, result={"answer": 1}
            )
        )

    async def test_result_of_a_removed_call_releases_the_run_the_edit_asked_for(self):
        """The edit's run waits for the queued result, which is then dropped."""
        context = LLMContext()
        messages = [{"role": "user", "content": "Fresh start."}]
        await run_test(
            LLMAssistantAggregator(context),
            frames_to_send=[
                FunctionCallInProgressFrame(
                    function_name="lookup",
                    tool_call_id="1",
                    arguments={},
                    cancel_on_interruption=False,
                ),
                SleepFrame(),
                LLMMessagesUpdateFrame(messages=messages, run_llm=True),
                FunctionCallResultFrame(
                    function_name="lookup", tool_call_id="1", arguments={}, result={"answer": 42}
                ),
            ],
            expected_down_frames=[],
            expected_up_frames=[LLMCancelFunctionCallsFrame, LLMContextFrame],
        )
        assert context.messages == messages

    async def test_context_edit_keeping_a_call_leaves_it_running(self):
        """A call whose messages survive the edit is not cancelled and settles in place."""
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)
        frames_to_send = [
            FunctionCallInProgressFrame(
                function_name="get_weather",
                tool_call_id="1",
                arguments={},
                cancel_on_interruption=True,
            ),
            SleepFrame(),
            LLMMessagesTransformFrame(
                transform=lambda messages: [
                    {"role": "developer", "content": "Fresh start."},
                    *messages,
                ]
            ),
            SleepFrame(),
            FunctionCallResultFrame(
                function_name="get_weather",
                tool_call_id="1",
                arguments={},
                result={"sky": "clear"},
                run_llm=False,
            ),
        ]
        await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=[],
            expected_up_frames=[],
        )
        assert context.messages[-1] == {
            "role": "tool",
            "content": '{"sky": "clear"}',
            "tool_call_id": "1",
        }

    async def test_intermediate_update_keeps_the_call_deferred(self):
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)
        frames_to_send = [
            FunctionCallInProgressFrame(
                function_name="lookup",
                tool_call_id="1",
                arguments={},
                cancel_on_interruption=False,
            ),
            SleepFrame(),
            FunctionCallResultFrame(
                function_name="lookup",
                tool_call_id="1",
                arguments={},
                result={"progress": "halfway"},
                run_llm=False,
                properties=FunctionCallResultProperties(is_final=False),
            ),
            SleepFrame(),
            FunctionCallResultFrame(
                function_name="lookup",
                tool_call_id="1",
                arguments={},
                result={"answer": 42},
                run_llm=False,
            ),
        ]
        await run_test(aggregator, frames_to_send=frames_to_send, expected_down_frames=[])
        kinds = [
            p.kind for p in (async_tool_messages.parse_message(m) for m in context.messages) if p
        ]
        assert kinds == ["started", "intermediate", "final"]

    async def test_async_function_call_cancel(self):
        """A cancelled async call settles on the same channel its results use."""
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)
        frames_to_send = [
            FunctionCallInProgressFrame(
                function_name="get_weather",
                tool_call_id="1",
                arguments={"location": "Los Angeles"},
                cancel_on_interruption=False,
            ),
            SleepFrame(),
            FunctionCallCancelFrame(function_name="get_weather", tool_call_id="1"),
        ]
        await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=[],
        )
        payload = async_tool_messages.parse_message(context.messages[-1])
        assert payload is not None
        assert payload.kind == "final"
        assert payload.tool_call_id == "1"
        assert payload.result.startswith("CANCELLED")
        assert not aggregator.has_function_calls_in_progress

    async def test_run_survives_a_later_result_that_does_not_ask_to_run(self):
        """A burst runs inference once, even when its last result doesn't ask for it."""
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)
        frames_to_send = [
            FunctionCallInProgressFrame(
                function_name="lookup",
                tool_call_id="1",
                arguments={},
                cancel_on_interruption=False,
            ),
            SleepFrame(),
            # Queued together, so the first result's push is held for the second.
            FunctionCallResultFrame(
                function_name="lookup",
                tool_call_id="1",
                arguments={},
                result={"progress": "on it"},
                properties=FunctionCallResultProperties(is_final=False, run_llm=True),
            ),
            FunctionCallResultFrame(
                function_name="lookup",
                tool_call_id="1",
                arguments={},
                result={"progress": "still on it"},
                properties=FunctionCallResultProperties(is_final=False, run_llm=False),
            ),
        ]
        await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=[],
            expected_up_frames=[LLMContextFrame],
        )

    async def test_an_append_asking_to_run_waits_for_the_bot_to_stop_speaking(self):
        """Run mid-sentence, the model would answer a context that lacks its answer in progress."""
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)
        message = {"role": "developer", "content": "Backend: It's 62 and raining."}
        await run_test(
            aggregator,
            frames_to_send=[
                BotStartedSpeakingFrame(),
                LLMMessagesAppendFrame(messages=[message], run_llm=True),
                SleepFrame(),
            ],
            expected_down_frames=[BotStartedSpeakingFrame],
            expected_up_frames=[],
        )
        assert context.get_messages() == [message]

        aggregator = LLMAssistantAggregator(LLMContext())
        await run_test(
            aggregator,
            frames_to_send=[
                BotStartedSpeakingFrame(),
                LLMMessagesAppendFrame(messages=[message], run_llm=True),
                SleepFrame(),
                BotStoppedSpeakingFrame(),
            ],
            expected_down_frames=[BotStartedSpeakingFrame, BotStoppedSpeakingFrame],
            expected_up_frames=[LLMContextFrame],
        )

    async def test_an_update_asking_to_run_waits_for_the_bot_to_stop_speaking(self):
        edits = {
            "update": lambda: LLMMessagesUpdateFrame(messages=[], run_llm=True),
            "transform": lambda: LLMMessagesTransformFrame(transform=lambda m: m, run_llm=True),
        }
        for name, edit in edits.items():
            with self.subTest(edit=name):
                aggregator = LLMAssistantAggregator(LLMContext())
                await run_test(
                    aggregator,
                    frames_to_send=[BotStartedSpeakingFrame(), edit(), SleepFrame()],
                    expected_down_frames=[BotStartedSpeakingFrame],
                    expected_up_frames=[],
                )

                aggregator = LLMAssistantAggregator(LLMContext())
                await run_test(
                    aggregator,
                    frames_to_send=[
                        BotStartedSpeakingFrame(),
                        edit(),
                        SleepFrame(),
                        BotStoppedSpeakingFrame(),
                    ],
                    expected_down_frames=[BotStartedSpeakingFrame, BotStoppedSpeakingFrame],
                    expected_up_frames=[LLMContextFrame],
                )

    async def test_updates_queued_together_run_inference_once(self):
        """A burst of edits is one run, whatever the last one asks."""
        aggregator = LLMAssistantAggregator(LLMContext())
        await run_test(
            aggregator,
            frames_to_send=[
                SleepFrame(),
                LLMMessagesUpdateFrame(messages=[], run_llm=True),
                LLMMessagesTransformFrame(transform=lambda messages: messages, run_llm=True),
                LLMMessagesTransformFrame(transform=lambda messages: messages),
            ],
            expected_down_frames=[],
            expected_up_frames=[LLMContextFrame],
        )

    async def test_an_append_asking_to_run_while_the_user_speaks_is_settled_by_the_turns_run(self):
        """The run the user's turn brings sees the context as it stands, so nothing is owed after it."""
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)
        await run_test(
            aggregator,
            frames_to_send=[
                UserStartedSpeakingFrame(),
                LLMMessagesAppendFrame(
                    messages=[{"role": "developer", "content": "Backend: Done."}], run_llm=True
                ),
                SleepFrame(),
                UserStoppedSpeakingFrame(),
                LLMFullResponseStartFrame(),
                LLMFullResponseEndFrame(),
                LLMMessagesAppendFrame(
                    messages=[{"role": "developer", "content": "Backend (thinking): ..."}],
                    run_llm=False,
                ),
                SleepFrame(),
            ],
            # An empty response is not passed on; what matters is that no
            # context frame goes upstream after the run has started.
            expected_down_frames=[UserStartedSpeakingFrame, UserStoppedSpeakingFrame],
            expected_up_frames=[],
        )
        assert len(context.get_messages()) == 2

    async def test_an_append_owed_through_an_empty_user_turn_is_pushed_on_the_next_arrival(self):
        """A turn with nothing in it brings no run, so the push is still owed."""
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)
        await run_test(
            aggregator,
            frames_to_send=[
                UserStartedSpeakingFrame(),
                LLMMessagesAppendFrame(
                    messages=[{"role": "developer", "content": "Backend: Done."}], run_llm=True
                ),
                SleepFrame(),
                UserStoppedSpeakingFrame(),
                LLMMessagesAppendFrame(
                    messages=[{"role": "developer", "content": "Backend (thinking): ..."}],
                    run_llm=False,
                ),
                SleepFrame(),
            ],
            expected_down_frames=[UserStartedSpeakingFrame, UserStoppedSpeakingFrame],
            expected_up_frames=[LLMContextFrame],
        )
        assert len(context.get_messages()) == 2

    async def test_a_transform_that_raises_releases_the_run_an_earlier_append_asked_for(self):
        """The append waits for the transform queued behind it, which then fails."""

        def raising_transform(messages):
            raise ValueError("The transform failed.")

        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)
        note = {"role": "developer", "content": "Note."}
        frames_to_send = [
            LLMMessagesAppendFrame(messages=[note], run_llm=True),
            LLMMessagesTransformFrame(transform=raising_transform),
            SleepFrame(),
        ]
        _, up_frames = await run_test(aggregator, frames_to_send=frames_to_send)

        self.assertEqual(context.get_messages(), [note])
        self.assertEqual(len([f for f in up_frames if isinstance(f, LLMContextFrame)]), 1)
        self.assertEqual(len([f for f in up_frames if isinstance(f, ErrorFrame)]), 1)

    async def test_appends_queued_together_run_inference_once(self):
        """A burst of messages is one run, whatever the last one asks."""
        aggregator = LLMAssistantAggregator(LLMContext())
        await run_test(
            aggregator,
            frames_to_send=[
                SleepFrame(),
                LLMMessagesAppendFrame(
                    messages=[{"role": "developer", "content": "Backend: One."}], run_llm=True
                ),
                LLMMessagesAppendFrame(
                    messages=[{"role": "developer", "content": "Backend: Two."}], run_llm=True
                ),
                LLMMessagesAppendFrame(
                    messages=[{"role": "developer", "content": "Backend (thinking): Three."}],
                    run_llm=False,
                ),
            ],
            expected_down_frames=[],
            expected_up_frames=[LLMContextFrame],
        )

    async def test_function_call_cancel_run_llm(self):
        """A cancellation asking for inference pushes the context upstream."""
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)
        frames_to_send = [
            FunctionCallInProgressFrame(
                function_name="get_weather",
                tool_call_id="1",
                arguments={"location": "Los Angeles"},
                cancel_on_interruption=False,
            ),
            SleepFrame(),
            FunctionCallCancelFrame(function_name="get_weather", tool_call_id="1", run_llm=True),
        ]
        await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=[],
            expected_up_frames=[LLMContextFrame],
        )

    async def test_function_call_cancel_run_llm_while_user_speaking(self):
        """Inference waits for the user to finish rather than talking over them."""
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)
        frames_to_send = [
            FunctionCallInProgressFrame(
                function_name="get_weather",
                tool_call_id="1",
                arguments={"location": "Los Angeles"},
                cancel_on_interruption=False,
            ),
            UserStartedSpeakingFrame(),
            SleepFrame(),
            FunctionCallCancelFrame(function_name="get_weather", tool_call_id="1", run_llm=True),
        ]
        await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=[UserStartedSpeakingFrame],
            expected_up_frames=[],
        )

    async def test_function_call_cancel_run_llm_with_a_quiet_edit_queued_behind_it(self):
        """The cancellation's run goes out with an edit that asks for none itself.

        The cancellation is a system frame, so it is handled while the edit
        still waits in the aggregator's queue.
        """
        for queued_edit in (
            LLMMessagesUpdateFrame(messages=[{"role": "developer", "content": "Note."}]),
            LLMMessagesTransformFrame(transform=lambda messages: messages),
            LLMMessagesAppendFrame(messages=[{"role": "developer", "content": "Note."}]),
        ):
            with self.subTest(queued_edit=type(queued_edit).__name__):
                aggregator = _ParkableAssistantAggregator(LLMContext())
                frames_to_send = [
                    FunctionCallInProgressFrame(
                        function_name="get_weather",
                        tool_call_id="1",
                        arguments={"location": "Los Angeles"},
                        cancel_on_interruption=False,
                    ),
                    SleepFrame(),
                    _ParkFrame(),
                    WaitUntilFrame(condition=aggregator.parked.is_set),
                    queued_edit,
                    WaitUntilFrame(
                        condition=functools.partial(aggregator.has_queued_frame, type(queued_edit))
                    ),
                    FunctionCallCancelFrame(
                        function_name="get_weather", tool_call_id="1", run_llm=True
                    ),
                    WaitUntilFrame(condition=aggregator.cancellation_handled.is_set),
                    WaitUntilFrame(condition=aggregator.resume),
                    SleepFrame(),
                ]
                _, up_frames = await run_test(aggregator, frames_to_send=frames_to_send)

                self.assertEqual(len([f for f in up_frames if isinstance(f, LLMContextFrame)]), 1)

    async def test_function_call_cancel_run_llm_while_user_speaking_pushes_after_stop(self):
        """A cancelled call requesting inference pushes once the user stops speaking."""
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)
        frames_to_send = [
            FunctionCallInProgressFrame(
                function_name="get_weather",
                tool_call_id="1",
                arguments={"location": "Los Angeles"},
                cancel_on_interruption=False,
            ),
            UserStartedSpeakingFrame(),
            SleepFrame(),
            FunctionCallCancelFrame(function_name="get_weather", tool_call_id="1", run_llm=True),
            SleepFrame(),
            UserStoppedSpeakingFrame(),
            SleepFrame(),
        ]
        await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=[UserStartedSpeakingFrame, UserStoppedSpeakingFrame],
            expected_up_frames=[LLMContextFrame],
        )

    async def test_function_call_result_while_user_speaking_pushes_on_user_stopped_speaking(self):
        """Tool results arriving while the user speaks push context once speaking stops."""
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)
        frames_to_send = [
            FunctionCallInProgressFrame(
                function_name="get_weather",
                tool_call_id="1",
                arguments={"location": "Los Angeles"},
                cancel_on_interruption=False,
            ),
            UserStartedSpeakingFrame(),
            SleepFrame(),
            FunctionCallResultFrame(
                function_name="get_weather",
                tool_call_id="1",
                arguments={"location": "Los Angeles"},
                result={"conditions": "Sunny"},
            ),
            SleepFrame(),
            UserStoppedSpeakingFrame(),
            SleepFrame(),
        ]
        await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=[UserStartedSpeakingFrame, UserStoppedSpeakingFrame],
            expected_up_frames=[LLMContextFrame],
        )
        assert json.loads(context.messages[-1]["content"]) == {"conditions": "Sunny"}

        # Multiple results arriving in the same user-speaking window bundle into one push.
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)
        frames_to_send = [
            FunctionCallInProgressFrame(
                function_name="get_weather",
                tool_call_id="1",
                arguments={},
                cancel_on_interruption=False,
            ),
            FunctionCallInProgressFrame(
                function_name="get_time",
                tool_call_id="2",
                arguments={},
                cancel_on_interruption=False,
            ),
            UserStartedSpeakingFrame(),
            SleepFrame(),
            FunctionCallResultFrame(
                function_name="get_weather",
                tool_call_id="1",
                arguments={},
                result={"conditions": "Sunny"},
            ),
            SleepFrame(),
            FunctionCallResultFrame(
                function_name="get_time",
                tool_call_id="2",
                arguments={},
                result={"time": "12:00"},
                properties=FunctionCallResultProperties(run_llm=False),
            ),
            SleepFrame(),
            UserStoppedSpeakingFrame(),
            SleepFrame(),
        ]
        await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=[UserStartedSpeakingFrame, UserStoppedSpeakingFrame],
            expected_up_frames=[LLMContextFrame],
        )

    async def test_function_call_result_while_user_speaking_no_double_push_with_user_turn(self):
        """A paired user turn that runs the LLM settles the deferred tool-result push."""
        context = LLMContext()
        user, assistant = LLMContextAggregatorPair(
            context,
            user_params=LLMUserAggregatorParams(
                user_turn_strategies=UserTurnStrategies(
                    start=[VADUserTurnStartStrategy(enable_interruptions=False)],
                    stop=[
                        SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=TRANSCRIPTION_TIMEOUT)
                    ],
                ),
            ),
        )
        recorder = ContextFrameRecorder()

        frames_to_send = [
            FunctionCallInProgressFrame(
                function_name="get_weather",
                tool_call_id="1",
                arguments={"location": "Los Angeles"},
                cancel_on_interruption=False,
            ),
            SleepFrame(),
            VADUserStartedSpeakingFrame(),
            SleepFrame(),
            TranscriptionFrame(text="And what about tomorrow?", user_id="", timestamp="now"),
            FunctionCallResultFrame(
                function_name="get_weather",
                tool_call_id="1",
                arguments={"location": "Los Angeles"},
                result={"conditions": "Sunny"},
            ),
            SleepFrame(),
            VADUserStoppedSpeakingFrame(),
            SleepFrame(sleep=TRANSCRIPTION_TIMEOUT + 0.15),
        ]
        await run_test(Pipeline([user, recorder, assistant]), frames_to_send=frames_to_send)

        self.assertEqual(len(recorder.downstream_contexts), 1)
        self.assertEqual(len(recorder.upstream_contexts), 0)
        self.assertEqual(
            context.messages[-1], {"role": "user", "content": "And what about tomorrow?"}
        )
        tool_messages = [m for m in context.messages if m.get("role") == "tool"]
        self.assertEqual(json.loads(tool_messages[-1]["content"]), {"conditions": "Sunny"})

    async def test_function_call_result_while_user_speaking_pushes_after_empty_user_turn(self):
        """An empty paired user turn leaves inference to the deferred tool-result push."""
        context = LLMContext()
        user, assistant = LLMContextAggregatorPair(
            context,
            user_params=LLMUserAggregatorParams(
                user_turn_strategies=UserTurnStrategies(
                    start=[VADUserTurnStartStrategy(enable_interruptions=False)],
                    stop=[
                        SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=TRANSCRIPTION_TIMEOUT)
                    ],
                ),
                user_turn_stop_timeout=USER_TURN_STOP_TIMEOUT,
            ),
        )
        recorder = ContextFrameRecorder()

        frames_to_send = [
            FunctionCallInProgressFrame(
                function_name="get_weather",
                tool_call_id="1",
                arguments={"location": "Los Angeles"},
                cancel_on_interruption=False,
            ),
            SleepFrame(),
            VADUserStartedSpeakingFrame(),
            SleepFrame(),
            FunctionCallResultFrame(
                function_name="get_weather",
                tool_call_id="1",
                arguments={"location": "Los Angeles"},
                result={"conditions": "Sunny"},
            ),
            SleepFrame(),
            VADUserStoppedSpeakingFrame(),
            SleepFrame(sleep=USER_TURN_STOP_TIMEOUT + 0.2),
        ]
        await run_test(Pipeline([user, recorder, assistant]), frames_to_send=frames_to_send)

        self.assertEqual(len(recorder.downstream_contexts), 0)
        self.assertEqual(len(recorder.upstream_contexts), 1)
        self.assertEqual(
            [m for m in context.messages if m.get("role") == "developer"],
            [],
        )

    async def test_function_call_result_while_user_speaking_external_turn_stop(self):
        """With external turn strategies, the deferred push waits for the turn stop decision."""
        # Late transcript arrives after UserStoppedSpeakingFrame -> user turn pushes once.
        context = LLMContext()
        user, assistant = LLMContextAggregatorPair(
            context,
            user_params=LLMUserAggregatorParams(
                user_turn_strategies=ExternalUserTurnStrategies(
                    enable_interruptions=False,
                    stop=[ExternalUserTurnStopStrategy(timeout=0.1)],
                ),
            ),
        )
        recorder = ContextFrameRecorder()
        await run_test(
            Pipeline([user, recorder, assistant]),
            frames_to_send=[
                FunctionCallInProgressFrame(
                    function_name="get_weather",
                    tool_call_id="1",
                    arguments={},
                    cancel_on_interruption=False,
                ),
                SleepFrame(),
                UserStartedSpeakingFrame(),
                SleepFrame(),
                FunctionCallResultFrame(
                    function_name="get_weather",
                    tool_call_id="1",
                    arguments={},
                    result={"conditions": "Sunny"},
                ),
                SleepFrame(),
                UserStoppedSpeakingFrame(),
                SleepFrame(sleep=0.05),
                TranscriptionFrame(text="Check Boston too", user_id="", timestamp="now"),
                SleepFrame(sleep=0.25),
            ],
        )
        self.assertEqual(len(recorder.downstream_contexts), 1)
        self.assertEqual(len(recorder.upstream_contexts), 0)

        # No transcript arrives before the turn stop timeout -> assistant pushes once.
        context = LLMContext()
        user, assistant = LLMContextAggregatorPair(
            context,
            user_params=LLMUserAggregatorParams(
                user_turn_strategies=ExternalUserTurnStrategies(
                    enable_interruptions=False,
                    stop=[ExternalUserTurnStopStrategy(timeout=0.1)],
                ),
                user_turn_stop_timeout=USER_TURN_STOP_TIMEOUT,
            ),
        )
        recorder = ContextFrameRecorder()
        await run_test(
            Pipeline([user, recorder, assistant]),
            frames_to_send=[
                FunctionCallInProgressFrame(
                    function_name="get_weather",
                    tool_call_id="1",
                    arguments={},
                    cancel_on_interruption=False,
                ),
                SleepFrame(),
                UserStartedSpeakingFrame(),
                SleepFrame(),
                FunctionCallResultFrame(
                    function_name="get_weather",
                    tool_call_id="1",
                    arguments={},
                    result={"conditions": "Sunny"},
                ),
                SleepFrame(),
                UserStoppedSpeakingFrame(),
                SleepFrame(sleep=USER_TURN_STOP_TIMEOUT + 0.2),
            ],
        )
        self.assertEqual(len(recorder.downstream_contexts), 0)
        self.assertEqual(len(recorder.upstream_contexts), 1)

    async def test_function_call_result_while_user_speaking_no_push_when_run_llm_false(self):
        """UserStoppedSpeakingFrame does not push when the tool result opted out of inference."""
        cases = [
            (
                "frame_run_llm_false",
                FunctionCallResultFrame(
                    function_name="get_weather",
                    tool_call_id="1",
                    arguments={},
                    result={"conditions": "Sunny"},
                    run_llm=False,
                ),
            ),
            (
                "properties_run_llm_false",
                FunctionCallResultFrame(
                    function_name="get_weather",
                    tool_call_id="1",
                    arguments={},
                    result={"conditions": "Sunny"},
                    properties=FunctionCallResultProperties(run_llm=False),
                ),
            ),
            (
                "none_result",
                FunctionCallResultFrame(
                    function_name="get_weather",
                    tool_call_id="1",
                    arguments={},
                    result=None,
                ),
            ),
        ]
        for label, result_frame in cases:
            with self.subTest(case=label):
                context = LLMContext()
                aggregator = LLMAssistantAggregator(context)
                await run_test(
                    aggregator,
                    frames_to_send=[
                        FunctionCallInProgressFrame(
                            function_name="get_weather",
                            tool_call_id="1",
                            arguments={},
                            cancel_on_interruption=False,
                        ),
                        UserStartedSpeakingFrame(),
                        SleepFrame(),
                        result_frame,
                        SleepFrame(),
                        UserStoppedSpeakingFrame(),
                        SleepFrame(),
                    ],
                    expected_down_frames=[UserStartedSpeakingFrame, UserStoppedSpeakingFrame],
                    expected_up_frames=[],
                )

    async def test_function_call_result_while_user_speaking_no_push_on_interrupt_or_cancel(self):
        """An interruption, cancellation, or already-started run drops the deferred push."""
        # Interruption clears the deferred push before UserStoppedSpeakingFrame.
        aggregator = LLMAssistantAggregator(LLMContext())
        await run_test(
            aggregator,
            frames_to_send=[
                FunctionCallInProgressFrame(
                    function_name="get_weather",
                    tool_call_id="1",
                    arguments={},
                    cancel_on_interruption=False,
                ),
                UserStartedSpeakingFrame(),
                SleepFrame(),
                FunctionCallResultFrame(
                    function_name="get_weather",
                    tool_call_id="1",
                    arguments={},
                    result={"conditions": "Sunny"},
                ),
                SleepFrame(),
                InterruptionFrame(),
                SleepFrame(),
                UserStoppedSpeakingFrame(),
                SleepFrame(),
            ],
            expected_down_frames=[
                UserStartedSpeakingFrame,
                InterruptionFrame,
                UserStoppedSpeakingFrame,
            ],
            expected_up_frames=[],
        )

        # CancelFrame clears the deferred push and stops the pipeline without pushing.
        aggregator = LLMAssistantAggregator(LLMContext())
        await run_test(
            aggregator,
            frames_to_send=[
                FunctionCallInProgressFrame(
                    function_name="get_weather",
                    tool_call_id="1",
                    arguments={},
                    cancel_on_interruption=False,
                ),
                UserStartedSpeakingFrame(),
                SleepFrame(),
                FunctionCallResultFrame(
                    function_name="get_weather",
                    tool_call_id="1",
                    arguments={},
                    result={"conditions": "Sunny"},
                ),
                SleepFrame(),
                CancelFrame(),
            ],
            send_end_frame=False,
            expected_up_frames=[],
        )
        self.assertFalse(aggregator._push_context_on_user_stopped_speaking)

        # A response starting meanwhile settles the deferred push.
        aggregator = LLMAssistantAggregator(LLMContext())
        await run_test(
            aggregator,
            frames_to_send=[
                FunctionCallInProgressFrame(
                    function_name="get_weather",
                    tool_call_id="1",
                    arguments={},
                    cancel_on_interruption=False,
                ),
                UserStartedSpeakingFrame(),
                SleepFrame(),
                FunctionCallResultFrame(
                    function_name="get_weather",
                    tool_call_id="1",
                    arguments={},
                    result={"conditions": "Sunny"},
                ),
                SleepFrame(),
                LLMFullResponseStartFrame(),
                LLMFullResponseEndFrame(),
                SleepFrame(),
                UserStoppedSpeakingFrame(),
                SleepFrame(),
            ],
            expected_down_frames=[UserStartedSpeakingFrame, UserStoppedSpeakingFrame],
            expected_up_frames=[],
        )

    async def test_function_call_result_while_user_speaking_waits_for_pending_tool_calls(self):
        """UserStoppedSpeakingFrame does not push while another tool call is still pending."""
        # Grouped calls: sibling in the same group is still running.
        aggregator = LLMAssistantAggregator(LLMContext())
        await run_test(
            aggregator,
            frames_to_send=[
                FunctionCallInProgressFrame(
                    function_name="get_weather",
                    tool_call_id="1",
                    arguments={},
                    cancel_on_interruption=False,
                    group_id="group-1",
                ),
                FunctionCallInProgressFrame(
                    function_name="get_restaurant",
                    tool_call_id="2",
                    arguments={},
                    cancel_on_interruption=False,
                    group_id="group-1",
                ),
                UserStartedSpeakingFrame(),
                SleepFrame(),
                FunctionCallResultFrame(
                    function_name="get_weather",
                    tool_call_id="1",
                    arguments={},
                    result={"conditions": "Sunny"},
                ),
                SleepFrame(),
                UserStoppedSpeakingFrame(),
                SleepFrame(),
            ],
            expected_down_frames=[UserStartedSpeakingFrame, UserStoppedSpeakingFrame],
            expected_up_frames=[],
        )
        self.assertTrue(aggregator.has_function_calls_in_progress)

        # Ungrouped synchronous calls: call 2 is still synchronous and in progress.
        aggregator = LLMAssistantAggregator(LLMContext())
        await run_test(
            aggregator,
            frames_to_send=[
                FunctionCallInProgressFrame(
                    function_name="get_weather",
                    tool_call_id="1",
                    arguments={},
                    cancel_on_interruption=True,
                ),
                FunctionCallInProgressFrame(
                    function_name="get_restaurant",
                    tool_call_id="2",
                    arguments={},
                    cancel_on_interruption=True,
                ),
                UserStartedSpeakingFrame(),
                SleepFrame(),
                FunctionCallResultFrame(
                    function_name="get_weather",
                    tool_call_id="1",
                    arguments={},
                    result={"conditions": "Sunny"},
                ),
                SleepFrame(),
                UserStoppedSpeakingFrame(),
                SleepFrame(),
            ],
            expected_down_frames=[UserStartedSpeakingFrame, UserStoppedSpeakingFrame],
            expected_up_frames=[],
        )
        self.assertTrue(aggregator.has_synchronous_function_calls_in_progress)

        # Once the remaining synchronous call settles, inference runs once for both.
        aggregator = LLMAssistantAggregator(LLMContext())
        await run_test(
            aggregator,
            frames_to_send=[
                FunctionCallInProgressFrame(
                    function_name="get_weather",
                    tool_call_id="1",
                    arguments={},
                    cancel_on_interruption=True,
                ),
                FunctionCallInProgressFrame(
                    function_name="get_restaurant",
                    tool_call_id="2",
                    arguments={},
                    cancel_on_interruption=True,
                ),
                UserStartedSpeakingFrame(),
                SleepFrame(),
                FunctionCallResultFrame(
                    function_name="get_weather",
                    tool_call_id="1",
                    arguments={},
                    result={"conditions": "Sunny"},
                ),
                SleepFrame(),
                UserStoppedSpeakingFrame(),
                SleepFrame(),
                FunctionCallResultFrame(
                    function_name="get_restaurant",
                    tool_call_id="2",
                    arguments={},
                    result={"name": "Pasta Place"},
                    properties=FunctionCallResultProperties(run_llm=False),
                ),
                SleepFrame(),
            ],
            expected_down_frames=[UserStartedSpeakingFrame, UserStoppedSpeakingFrame],
            expected_up_frames=[LLMContextFrame],
        )

    async def test_function_call_result_while_user_and_bot_speaking(self):
        """A tool result arriving while both user and bot speak waits for both to stop."""

        class _OrderRecorder(FrameProcessor):
            def __init__(self):
                super().__init__()
                self.events: list[str] = []

            async def process_frame(self, frame: Frame, direction: FrameDirection):
                await super().process_frame(frame, direction)
                if isinstance(frame, UserStoppedSpeakingFrame):
                    self.events.append("user_stopped")
                elif isinstance(frame, BotStoppedSpeakingFrame):
                    self.events.append("bot_stopped")
                elif isinstance(frame, LLMContextFrame) and direction == FrameDirection.UPSTREAM:
                    self.events.append("context_up")
                await self.push_frame(frame, direction)

        # Case 1: Both speaking -> user stops first, then bot stops.
        recorder = _OrderRecorder()
        aggregator = LLMAssistantAggregator(LLMContext())
        await run_test(
            Pipeline([recorder, aggregator]),
            frames_to_send=[
                FunctionCallInProgressFrame(
                    function_name="get_weather",
                    tool_call_id="1",
                    arguments={},
                    cancel_on_interruption=False,
                ),
                BotStartedSpeakingFrame(),
                UserStartedSpeakingFrame(),
                SleepFrame(),
                FunctionCallResultFrame(
                    function_name="get_weather",
                    tool_call_id="1",
                    arguments={},
                    result={"conditions": "Sunny"},
                ),
                SleepFrame(),
                UserStoppedSpeakingFrame(),
                SleepFrame(),
                BotStoppedSpeakingFrame(),
                SleepFrame(),
            ],
            expected_up_frames=[LLMContextFrame],
        )
        self.assertEqual(recorder.events, ["user_stopped", "bot_stopped", "context_up"])

        # Case 2: Both speaking -> bot stops first, then user stops.
        recorder = _OrderRecorder()
        aggregator = LLMAssistantAggregator(LLMContext())
        await run_test(
            Pipeline([recorder, aggregator]),
            frames_to_send=[
                FunctionCallInProgressFrame(
                    function_name="get_weather",
                    tool_call_id="1",
                    arguments={},
                    cancel_on_interruption=False,
                ),
                BotStartedSpeakingFrame(),
                UserStartedSpeakingFrame(),
                SleepFrame(),
                FunctionCallResultFrame(
                    function_name="get_weather",
                    tool_call_id="1",
                    arguments={},
                    result={"conditions": "Sunny"},
                ),
                SleepFrame(),
                BotStoppedSpeakingFrame(),
                SleepFrame(),
                UserStoppedSpeakingFrame(),
                SleepFrame(),
            ],
            expected_up_frames=[LLMContextFrame],
        )
        self.assertEqual(recorder.events, ["bot_stopped", "user_stopped", "context_up"])

        # Case 3: Result while bot speaks -> paired empty user turn starts (non-interrupting)
        # -> bot stops -> user stops -> deferred push fires once both stop.
        context = LLMContext()
        user, assistant = LLMContextAggregatorPair(
            context,
            user_params=LLMUserAggregatorParams(
                user_turn_strategies=UserTurnStrategies(
                    start=[VADUserTurnStartStrategy(enable_interruptions=False)],
                    stop=[
                        SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=TRANSCRIPTION_TIMEOUT)
                    ],
                ),
                user_turn_stop_timeout=USER_TURN_STOP_TIMEOUT,
            ),
        )
        recorder = _OrderRecorder()
        await run_test(
            Pipeline([user, recorder, assistant]),
            frames_to_send=[
                FunctionCallInProgressFrame(
                    function_name="get_weather",
                    tool_call_id="1",
                    arguments={},
                    cancel_on_interruption=False,
                ),
                BotStartedSpeakingFrame(),
                SleepFrame(),
                FunctionCallResultFrame(
                    function_name="get_weather",
                    tool_call_id="1",
                    arguments={},
                    result={"conditions": "Sunny"},
                ),
                SleepFrame(),
                VADUserStartedSpeakingFrame(),
                SleepFrame(),
                BotStoppedSpeakingFrame(),
                SleepFrame(),
                VADUserStoppedSpeakingFrame(),
                SleepFrame(sleep=USER_TURN_STOP_TIMEOUT + 0.2),
            ],
        )
        self.assertEqual(recorder.events, ["bot_stopped", "user_stopped", "context_up"])

        # Case 4: Same sequence, but the paired user speaks -> user turn settles the push.
        context = LLMContext()
        user, assistant = LLMContextAggregatorPair(
            context,
            user_params=LLMUserAggregatorParams(
                user_turn_strategies=UserTurnStrategies(
                    start=[VADUserTurnStartStrategy(enable_interruptions=False)],
                    stop=[
                        SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=TRANSCRIPTION_TIMEOUT)
                    ],
                ),
            ),
        )
        context_recorder = ContextFrameRecorder()
        await run_test(
            Pipeline([user, context_recorder, assistant]),
            frames_to_send=[
                FunctionCallInProgressFrame(
                    function_name="get_weather",
                    tool_call_id="1",
                    arguments={},
                    cancel_on_interruption=False,
                ),
                BotStartedSpeakingFrame(),
                SleepFrame(),
                FunctionCallResultFrame(
                    function_name="get_weather",
                    tool_call_id="1",
                    arguments={},
                    result={"conditions": "Sunny"},
                ),
                SleepFrame(),
                VADUserStartedSpeakingFrame(),
                SleepFrame(),
                TranscriptionFrame(text="Thanks!", user_id="", timestamp="now"),
                BotStoppedSpeakingFrame(),
                SleepFrame(),
                VADUserStoppedSpeakingFrame(),
                SleepFrame(sleep=TRANSCRIPTION_TIMEOUT + 0.15),
            ],
        )
        self.assertEqual(len(context_recorder.downstream_contexts), 1)
        self.assertEqual(len(context_recorder.upstream_contexts), 0)

    async def test_function_call_cancel_run_llm_waits_for_group(self):
        """Inference runs once, on whichever call in the group settles last."""
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)
        frames_to_send = [
            FunctionCallInProgressFrame(
                function_name="get_weather",
                tool_call_id="1",
                arguments={"location": "Los Angeles"},
                cancel_on_interruption=False,
                group_id="group-1",
            ),
            FunctionCallInProgressFrame(
                function_name="get_restaurant",
                tool_call_id="2",
                arguments={"location": "Los Angeles"},
                cancel_on_interruption=True,
                group_id="group-1",
            ),
            SleepFrame(),
            # The first call times out while its sibling is still running, so
            # it settles in the context without triggering inference.
            FunctionCallCancelFrame(function_name="get_weather", tool_call_id="1", run_llm=True),
            SleepFrame(),
            FunctionCallResultFrame(
                function_name="get_restaurant",
                tool_call_id="2",
                arguments={"location": "Los Angeles"},
                result={"name": "Pasta Place"},
            ),
        ]
        await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=[],
            expected_up_frames=[LLMContextFrame],
        )
        assert not aggregator.has_function_calls_in_progress

    async def test_function_call_result_waits_for_announced_sibling(self):
        """Issue #4908: a sibling announced but not yet in progress holds inference.

        A handler that answers without yielding delivers its result before its
        sibling's in-progress frame. The sibling is already known from
        FunctionCallsStartedFrame, so inference runs once, after both results.
        """
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)
        frames_to_send = [
            FunctionCallsStartedFrame(
                function_calls=[
                    FunctionCallFromLLM(
                        function_name="get_weather", tool_call_id="1", arguments={}, context=None
                    ),
                    FunctionCallFromLLM(
                        function_name="get_restaurant", tool_call_id="2", arguments={}, context=None
                    ),
                ],
                group_id="group-1",
            ),
            FunctionCallInProgressFrame(
                function_name="get_weather",
                tool_call_id="1",
                arguments={},
                cancel_on_interruption=True,
                group_id="group-1",
            ),
            FunctionCallResultFrame(
                function_name="get_weather",
                tool_call_id="1",
                arguments={},
                result={"conditions": "Sunny"},
            ),
            SleepFrame(),
            FunctionCallInProgressFrame(
                function_name="get_restaurant",
                tool_call_id="2",
                arguments={},
                cancel_on_interruption=True,
                group_id="group-1",
            ),
            FunctionCallResultFrame(
                function_name="get_restaurant",
                tool_call_id="2",
                arguments={},
                result={"name": "Pasta Place"},
            ),
        ]
        (_, up_frames) = await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=[],
            expected_up_frames=[LLMContextFrame],
        )
        tool_results = [m["content"] for m in up_frames[0].context.messages if m["role"] == "tool"]
        self.assertNotIn("IN_PROGRESS", tool_results)
        assert not aggregator.has_function_calls_in_progress

    async def test_function_call_cancel_waits_for_announced_sibling(self):
        """A cancelled call doesn't run inference while a sibling is only announced."""
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)
        frames_to_send = [
            FunctionCallsStartedFrame(
                function_calls=[
                    FunctionCallFromLLM(
                        function_name="get_weather", tool_call_id="1", arguments={}, context=None
                    ),
                    FunctionCallFromLLM(
                        function_name="get_restaurant", tool_call_id="2", arguments={}, context=None
                    ),
                ],
                group_id="group-1",
            ),
            FunctionCallInProgressFrame(
                function_name="get_weather",
                tool_call_id="1",
                arguments={},
                cancel_on_interruption=True,
                group_id="group-1",
            ),
            # FunctionCallCancelFrame is a SystemFrame: let the in-progress frame land first.
            SleepFrame(),
            FunctionCallCancelFrame(function_name="get_weather", tool_call_id="1", run_llm=True),
            SleepFrame(),
            FunctionCallInProgressFrame(
                function_name="get_restaurant",
                tool_call_id="2",
                arguments={},
                cancel_on_interruption=True,
                group_id="group-1",
            ),
            FunctionCallResultFrame(
                function_name="get_restaurant",
                tool_call_id="2",
                arguments={},
                result={"name": "Pasta Place"},
            ),
        ]
        await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=[],
            expected_up_frames=[LLMContextFrame],
        )
        assert not aggregator.has_function_calls_in_progress

    async def test_function_call_cancel_overtaking_in_progress_settles_when_it_lands(self):
        """A cancel that overtakes its in-progress frame settles the call when it lands."""
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)
        frames_to_send = [
            FunctionCallsStartedFrame(
                function_calls=[
                    FunctionCallFromLLM(
                        function_name="get_weather", tool_call_id="1", arguments={}, context=None
                    ),
                    FunctionCallFromLLM(
                        function_name="get_restaurant", tool_call_id="2", arguments={}, context=None
                    ),
                ],
                group_id="group-1",
            ),
            # Call 1 is interrupted, and its cancel overtakes its in-progress frame.
            FunctionCallCancelFrame(function_name="get_weather", tool_call_id="1"),
            SleepFrame(),
            FunctionCallInProgressFrame(
                function_name="get_weather",
                tool_call_id="1",
                arguments={},
                cancel_on_interruption=True,
                group_id="group-1",
            ),
            FunctionCallInProgressFrame(
                function_name="get_restaurant",
                tool_call_id="2",
                arguments={},
                cancel_on_interruption=True,
                group_id="group-1",
            ),
            FunctionCallResultFrame(
                function_name="get_restaurant",
                tool_call_id="2",
                arguments={},
                result={"name": "Pasta Place"},
            ),
        ]
        await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=[],
            expected_up_frames=[LLMContextFrame],
        )
        assert not aggregator.has_function_calls_in_progress
        tool_results = {
            m["tool_call_id"]: m["content"] for m in context.messages if m.get("role") == "tool"
        }
        self.assertEqual(tool_results, {"1": "CANCELLED", "2": '{"name": "Pasta Place"}'})

    async def test_cancel_overtaking_in_progress_holds_the_group_until_it_lands(self):
        """A cancelled call whose in-progress frame hasn't landed still holds its group."""
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)
        frames_to_send = [
            FunctionCallsStartedFrame(
                function_calls=[
                    FunctionCallFromLLM(
                        function_name="get_weather", tool_call_id="1", arguments={}, context=None
                    ),
                    FunctionCallFromLLM(
                        function_name="get_restaurant", tool_call_id="2", arguments={}, context=None
                    ),
                ],
                group_id="group-1",
            ),
            FunctionCallInProgressFrame(
                function_name="get_weather",
                tool_call_id="1",
                arguments={},
                cancel_on_interruption=True,
                group_id="group-1",
            ),
            FunctionCallResultFrame(
                function_name="get_weather",
                tool_call_id="1",
                arguments={},
                result={"conditions": "sunny"},
            ),
            # FunctionCallCancelFrame is a SystemFrame: let the result land first.
            SleepFrame(),
            # Call 2 times out, and its in-progress frame is still on its way.
            FunctionCallCancelFrame(function_name="get_restaurant", tool_call_id="2", run_llm=True),
            SleepFrame(),
        ]
        await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=[],
            expected_up_frames=[],
        )
        assert aggregator.has_function_calls_in_progress

    async def test_last_sibling_cancelled_before_in_progress_runs_inference(self):
        """A timeout cancel that overtakes its in-progress frame settles the call.

        Once that frame lands the call is recorded as cancelled and, being the
        group's last word, runs inference.
        """
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)
        frames_to_send = [
            FunctionCallsStartedFrame(
                function_calls=[
                    FunctionCallFromLLM(
                        function_name="get_weather", tool_call_id="1", arguments={}, context=None
                    ),
                    FunctionCallFromLLM(
                        function_name="get_restaurant", tool_call_id="2", arguments={}, context=None
                    ),
                ],
                group_id="group-1",
            ),
            FunctionCallInProgressFrame(
                function_name="get_weather",
                tool_call_id="1",
                arguments={},
                cancel_on_interruption=True,
                group_id="group-1",
            ),
            FunctionCallResultFrame(
                function_name="get_weather",
                tool_call_id="1",
                arguments={},
                result={"conditions": "sunny"},
            ),
            # FunctionCallCancelFrame is a SystemFrame: let the result land first.
            SleepFrame(),
            # Call 2 times out, and its cancel overtakes its in-progress frame.
            FunctionCallCancelFrame(function_name="get_restaurant", tool_call_id="2", run_llm=True),
            SleepFrame(),
            FunctionCallInProgressFrame(
                function_name="get_restaurant",
                tool_call_id="2",
                arguments={},
                cancel_on_interruption=True,
                group_id="group-1",
            ),
            SleepFrame(),
        ]
        await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=[],
            expected_up_frames=[LLMContextFrame],
        )
        assert not aggregator.has_function_calls_in_progress
        tool_results = {
            m["tool_call_id"]: m["content"] for m in context.messages if m.get("role") == "tool"
        }
        self.assertEqual(tool_results, {"1": '{"conditions": "sunny"}', "2": "CANCELLED"})

    async def test_ungrouped_function_call_results_run_inference_each(self):
        """Without a group, each result runs inference even if others are announced."""
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)
        frames_to_send = [
            FunctionCallsStartedFrame(
                function_calls=[
                    FunctionCallFromLLM(
                        function_name="get_weather", tool_call_id="1", arguments={}, context=None
                    ),
                    FunctionCallFromLLM(
                        function_name="get_restaurant", tool_call_id="2", arguments={}, context=None
                    ),
                ],
            ),
            FunctionCallInProgressFrame(
                function_name="get_weather",
                tool_call_id="1",
                arguments={},
                cancel_on_interruption=True,
            ),
            FunctionCallResultFrame(
                function_name="get_weather",
                tool_call_id="1",
                arguments={},
                result={"conditions": "Sunny"},
            ),
            SleepFrame(),
            FunctionCallInProgressFrame(
                function_name="get_restaurant",
                tool_call_id="2",
                arguments={},
                cancel_on_interruption=True,
            ),
            FunctionCallResultFrame(
                function_name="get_restaurant",
                tool_call_id="2",
                arguments={},
                result={"name": "Pasta Place"},
            ),
        ]
        await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=[],
            expected_up_frames=[LLMContextFrame, LLMContextFrame],
        )

    async def test_function_call_on_context_updated(self):
        context_updated = False

        async def on_context_updated():
            nonlocal context_updated
            context_updated = True

        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)
        frames_to_send = [
            FunctionCallInProgressFrame(
                function_name="get_weather",
                tool_call_id="1",
                arguments={"location": "Los Angeles"},
                cancel_on_interruption=True,
            ),
            SleepFrame(),
            FunctionCallResultFrame(
                function_name="get_weather",
                tool_call_id="1",
                arguments={"location": "Los Angeles"},
                result={"conditions": "Sunny"},
                properties=FunctionCallResultProperties(on_context_updated=on_context_updated),
            ),
            SleepFrame(),
        ]
        expected_down_frames = []
        await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
        )
        assert json.loads(context.messages[-1]["content"]) == {"conditions": "Sunny"}
        assert context_updated

    async def test_thought(self):
        context = LLMContext()

        aggregator = LLMAssistantAggregator(context)

        thought_message = None

        @aggregator.event_handler("on_assistant_thought")
        async def on_assistant_thought(aggregator, message: AssistantThoughtMessage):
            nonlocal thought_message
            thought_message = message

        frames_to_send = [
            LLMFullResponseStartFrame(),
            LLMThoughtStartFrame(),
            LLMThoughtTextFrame(text="I'm thinking!"),
            LLMThoughtEndFrame(),
            LLMFullResponseEndFrame(),
        ]
        await run_test(aggregator, frames_to_send=frames_to_send)
        self.assertEqual(thought_message.content, "I'm thinking!")

    async def test_backchannel(self):
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)
        messages = []

        @aggregator.event_handler("on_assistant_backchannel")
        async def on_assistant_backchannel(aggregator, message: AssistantBackchannelMessage):
            messages.append(message)

        # The frames a TTS service pushes for a BotBackchannelFrame, and then
        # for a sentence of a reply.
        backchannel = AggregatedTextFrame("Mm-hmm.", TextType.BACKCHANNEL)
        backchannel.will_be_spoken = True
        backchannel.append_to_context = False
        spoken = TTSTextFrame("Mm-hmm.", TextType.BACKCHANNEL, segment_id=backchannel.id)
        spoken.append_to_context = False
        sentence = AggregatedTextFrame("Sounds fun.", TextType.SENTENCE)
        sentence.will_be_spoken = True
        sentence.append_to_context = False
        await run_test(aggregator, frames_to_send=[backchannel, spoken, sentence])

        self.assertEqual([m.content for m in messages], ["Mm-hmm."])
        self.assertEqual(context.messages, [])

    async def test_pending_text_emitted_on_end_frame(self):
        """Pending assistant text should be emitted when EndFrame arrives."""
        context = LLMContext()

        aggregator = LLMAssistantAggregator(context)

        stop_messages = []

        @aggregator.event_handler("on_assistant_turn_stopped")
        async def on_assistant_turn_stopped(aggregator, message: AssistantTurnStoppedMessage):
            stop_messages.append(message)

        # Start response and send text, but don't send LLMFullResponseEndFrame
        frames_to_send = [
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hello from Pipecat!"),
            # No LLMFullResponseEndFrame - response doesn't end normally
            # EndFrame will be sent by run_test, triggering emission
        ]
        await run_test(aggregator, frames_to_send=frames_to_send)

        # The pending text should be emitted on EndFrame
        self.assertEqual(len(stop_messages), 1)
        self.assertEqual(stop_messages[0].content, "Hello from Pipecat!")

    async def test_tts_speak_fires_turn_started_and_stopped(self):
        """A TTSSpeakFrame(append_to_context=True) utterance must fire both turn events.

        Mirrors the TTSSpeakFrame greeting flow with a word-timestamp TTS service:
        a TTSStartedFrame opens the turn (no surrounding LLMFullResponseStartFrame),
        word-level TTSTextFrames accumulate, then the TTS service emits
        LLMAssistantPushAggregationFrame to commit them and stop the turn.
        """
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)

        start_count = 0
        stop_messages = []

        @aggregator.event_handler("on_assistant_turn_started")
        async def on_assistant_turn_started(aggregator):
            nonlocal start_count
            start_count += 1

        @aggregator.event_handler("on_assistant_turn_stopped")
        async def on_assistant_turn_stopped(aggregator, message: AssistantTurnStoppedMessage):
            stop_messages.append(message)

        frames_to_send = [
            TTSStartedFrame(append_to_context=True),
            TTSTextFrame("Hello,", text_type=TextType.WORD),
            TTSTextFrame("how", text_type=TextType.WORD),
            TTSTextFrame("can I help?", text_type=TextType.WORD),
            LLMAssistantPushAggregationFrame(),
        ]
        expected_down_frames = [
            TTSStartedFrame,
            LLMContextFrame,
            LLMContextAssistantTimestampFrame,
            LLMContextAssistantTurnFrame,
        ]
        await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
        )
        self.assertEqual(start_count, 1)
        self.assertEqual(len(stop_messages), 1)
        self.assertFalse(stop_messages[0].interrupted)
        self.assertEqual(stop_messages[0].content, "Hello, how can I help?")
        self.assertEqual(
            context.messages[-1],
            {"role": "assistant", "content": "Hello, how can I help?"},
        )

    async def test_tts_speak_interruption_records_partial_text(self):
        """Interrupting a TTSSpeakFrame utterance records the partially-spoken text.

        The TTSStartedFrame opens the turn, so a mid-utterance interruption finds an
        open turn: the words spoken so far are written to context and
        on_assistant_turn_stopped fires with interrupted=True. (No
        LLMAssistantPushAggregationFrame arrives — the interruption cancels the
        utterance before the TTS service commits it.)
        """
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)

        start_count = 0
        stop_messages = []

        @aggregator.event_handler("on_assistant_turn_started")
        async def on_assistant_turn_started(aggregator):
            nonlocal start_count
            start_count += 1

        @aggregator.event_handler("on_assistant_turn_stopped")
        async def on_assistant_turn_stopped(aggregator, message: AssistantTurnStoppedMessage):
            stop_messages.append(message)

        frames_to_send = [
            TTSStartedFrame(append_to_context=True),
            TTSTextFrame("Let me", text_type=TextType.WORD),
            TTSTextFrame("check on", text_type=TextType.WORD),
            SleepFrame(),
            InterruptionFrame(),
        ]
        expected_down_frames = [
            TTSStartedFrame,
            InterruptionFrame,
            LLMContextFrame,
            LLMContextAssistantTimestampFrame,
            LLMContextAssistantTurnFrame,
        ]
        await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
        )
        self.assertEqual(start_count, 1)
        self.assertEqual(len(stop_messages), 1)
        self.assertTrue(stop_messages[0].interrupted)
        self.assertEqual(stop_messages[0].content, "Let me check on")
        self.assertEqual(
            context.messages[-1],
            {"role": "assistant", "content": "Let me check on"},
        )

    async def test_tts_started_append_to_context_false_does_not_open_turn(self):
        """A TTSStartedFrame(append_to_context=False) utterance must not open a turn.

        When the spoken text won't be written to context, neither
        on_assistant_turn_started nor on_assistant_turn_stopped should fire, and a
        following interruption must find no open turn.
        """
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)

        start_count = 0
        stop_count = 0

        @aggregator.event_handler("on_assistant_turn_started")
        async def on_assistant_turn_started(aggregator):
            nonlocal start_count
            start_count += 1

        @aggregator.event_handler("on_assistant_turn_stopped")
        async def on_assistant_turn_stopped(aggregator, message: AssistantTurnStoppedMessage):
            nonlocal stop_count
            stop_count += 1

        frames_to_send = [
            TTSStartedFrame(append_to_context=False),
            TTSTextFrame("off the record", text_type=TextType.WORD),
            SleepFrame(),
            InterruptionFrame(),
        ]
        expected_down_frames = [TTSStartedFrame, InterruptionFrame]
        await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
        )
        self.assertEqual(start_count, 0)
        self.assertEqual(stop_count, 0)
        self.assertEqual(len(context.messages), 0)

    async def test_tts_started_does_not_double_open_during_llm_response(self):
        """A TTSStartedFrame during an LLM response must not re-open the turn.

        LLMFullResponseStartFrame is the earlier signal and already opened the turn,
        so the response's TTSStartedFrame is a no-op: on_assistant_turn_started fires
        exactly once.
        """
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)

        start_count = 0
        stop_messages = []

        @aggregator.event_handler("on_assistant_turn_started")
        async def on_assistant_turn_started(aggregator):
            nonlocal start_count
            start_count += 1

        @aggregator.event_handler("on_assistant_turn_stopped")
        async def on_assistant_turn_stopped(aggregator, message: AssistantTurnStoppedMessage):
            stop_messages.append(message)

        frames_to_send = [
            LLMFullResponseStartFrame(),
            TTSStartedFrame(append_to_context=True),
            TTSTextFrame("Hello!", text_type=TextType.WORD),
            LLMFullResponseEndFrame(),
        ]
        await run_test(aggregator, frames_to_send=frames_to_send)
        self.assertEqual(start_count, 1)
        self.assertEqual(len(stop_messages), 1)
        self.assertEqual(stop_messages[0].content, "Hello!")

    async def test_push_aggregation_does_not_double_fire_in_llm_response(self):
        """LLMAssistantPushAggregationFrame mid-response must not double-fire turn events.

        Inside an LLMFullResponseStart/End cycle, a stray LLMAssistantPushAggregationFrame
        should flush whatever is buffered and consume the active turn (firing exactly
        one stopped event). The closing LLMFullResponseEndFrame then has no pending
        turn to stop.
        """
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)

        start_count = 0
        stop_messages = []

        @aggregator.event_handler("on_assistant_turn_started")
        async def on_assistant_turn_started(aggregator):
            nonlocal start_count
            start_count += 1

        @aggregator.event_handler("on_assistant_turn_stopped")
        async def on_assistant_turn_stopped(aggregator, message: AssistantTurnStoppedMessage):
            stop_messages.append(message)

        frames_to_send = [
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hello!"),
            LLMAssistantPushAggregationFrame(),
            LLMFullResponseEndFrame(),
        ]
        await run_test(aggregator, frames_to_send=frames_to_send)
        self.assertEqual(start_count, 1)
        self.assertEqual(len(stop_messages), 1)
        self.assertEqual(stop_messages[0].content, "Hello!")

    async def test_a_silent_reply_records_nothing(self):
        """The service's silent report discards the turn marker it pushed before reading the mark."""
        from pipecat.turns.user_turn_completion import USER_TURN_COMPLETE_MARKER

        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)

        frames_to_send = [
            LLMFullResponseStartFrame(),
            LLMMarkerFrame(USER_TURN_COMPLETE_MARKER, append_to_context_immediately=False),
            LLMMarkerResponseFrame(
                raw=f"{USER_TURN_COMPLETE_MARKER} ∅", marker="∅", kind="silent", markers=["∅"]
            ),
            LLMFullResponseEndFrame(),
        ]
        await run_test(aggregator, frames_to_send=frames_to_send)

        self.assertEqual(context.messages, [])

    async def test_turn_completion_markers_stripped_from_transcript(self):
        """Turn completion markers should be stripped from assistant transcript."""
        from pipecat.turns.user_turn_completion import (
            USER_TURN_COMPLETE_MARKER,
            USER_TURN_INCOMPLETE_SHORT_MARKER,
        )

        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)

        stop_messages = []

        @aggregator.event_handler("on_assistant_turn_stopped")
        async def on_assistant_turn_stopped(aggregator, message: AssistantTurnStoppedMessage):
            stop_messages.append(message)

        # The turn completion mixin delivers markers as LLMMarkerFrames
        frames_to_send = [
            LLMFullResponseStartFrame(),
            LLMMarkerFrame(USER_TURN_COMPLETE_MARKER, append_to_context_immediately=False),
            LLMTextFrame("Hello from Pipecat!"),
            LLMFullResponseEndFrame(),
        ]
        await run_test(aggregator, frames_to_send=frames_to_send)

        # The marker should be stripped from the transcript
        self.assertEqual(len(stop_messages), 1)
        self.assertEqual(stop_messages[0].content, "Hello from Pipecat!")

        # Test incomplete markers stay out of the transcript
        stop_messages.clear()
        context2 = LLMContext()
        aggregator2 = LLMAssistantAggregator(context2)

        @aggregator2.event_handler("on_assistant_turn_stopped")
        async def on_assistant_turn_stopped2(aggregator, message: AssistantTurnStoppedMessage):
            stop_messages.append(message)

        frames_to_send = [
            LLMFullResponseStartFrame(),
            LLMMarkerFrame(USER_TURN_INCOMPLETE_SHORT_MARKER, append_to_context_immediately=True),
            LLMFullResponseEndFrame(),
        ]
        await run_test(aggregator2, frames_to_send=frames_to_send)

        # The incomplete marker is its own context message, not part of the transcript
        self.assertEqual(len(stop_messages), 1)
        self.assertEqual(stop_messages[0].content, "")
        self.assertEqual(context2.messages[-1]["content"], USER_TURN_INCOMPLETE_SHORT_MARKER)

    async def test_marker_characters_kept_without_marker_frames(self):
        """Marker characters in plain LLM text are content, not turn markers."""
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)

        stop_messages = []

        @aggregator.event_handler("on_assistant_turn_stopped")
        async def on_assistant_turn_stopped(aggregator, message: AssistantTurnStoppedMessage):
            stop_messages.append(message)

        frames_to_send = [
            LLMFullResponseStartFrame(),
            LLMTextFrame("○ Option A ● Option B"),
            LLMFullResponseEndFrame(),
        ]
        await run_test(aggregator, frames_to_send=frames_to_send)

        self.assertEqual(len(stop_messages), 1)
        self.assertEqual(stop_messages[0].content, "○ Option A ● Option B")
        self.assertEqual(context.messages[-1]["content"], stop_messages[0].content)

    async def test_llm_run(self):
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)

        expected_up_frames = [LLMContextFrame]
        await run_test(
            aggregator,
            frames_to_send=[LLMRunFrame()],
            frames_to_send_direction=FrameDirection.UPSTREAM,
            expected_up_frames=expected_up_frames,
        )

    async def test_llm_messages_append(self):
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)

        await run_test(
            aggregator,
            frames_to_send=[
                LLMMessagesAppendFrame(
                    messages=[
                        {
                            "role": "user",
                            "content": "Hi there!",
                        }
                    ]
                )
            ],
            frames_to_send_direction=FrameDirection.UPSTREAM,
            expected_up_frames=[],  # no LLMContextFrame expected, run_llm defaults to False
        )
        assert context.messages[0]["content"] == "Hi there!"

    async def test_llm_messages_append_run(self):
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)

        expected_up_frames = [LLMContextFrame]
        await run_test(
            aggregator,
            frames_to_send=[
                LLMMessagesAppendFrame(
                    messages=[
                        {
                            "role": "user",
                            "content": "Hi there!",
                        }
                    ],
                    run_llm=True,
                )
            ],
            frames_to_send_direction=FrameDirection.UPSTREAM,
            expected_up_frames=expected_up_frames,
        )
        assert context.messages[0]["content"] == "Hi there!"

    async def test_user_file_frame_run_llm_false_does_not_run(self):
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)

        await run_test(
            aggregator,
            frames_to_send=[
                UserFileRawFrame(
                    file="data:application/pdf;base64,abc123",
                    type="bytes",
                    filename="doc.pdf",
                    format="application/pdf",
                    append_to_context=True,
                    run_llm=False,
                )
            ],
            frames_to_send_direction=FrameDirection.UPSTREAM,
            expected_up_frames=[],  # no LLMContextFrame expected, run_llm=False
        )
        assert len(context.messages) == 1

    async def test_user_file_frame_run_llm_default_runs(self):
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)

        expected_up_frames = [LLMContextFrame]
        await run_test(
            aggregator,
            frames_to_send=[
                UserFileRawFrame(
                    file="data:application/pdf;base64,abc123",
                    type="bytes",
                    filename="doc.pdf",
                    format="application/pdf",
                    append_to_context=True,
                )
            ],
            frames_to_send_direction=FrameDirection.UPSTREAM,
            expected_up_frames=expected_up_frames,
        )
        assert len(context.messages) == 1

    async def test_user_file_frame_lands_after_in_progress_assistant_text(self):
        """A file arriving mid-reply commits the partial assistant text first.

        The order matters beyond chronology: remove_invalid_file_message()
        only considers messages after the last assistant message, so a file
        written before a later-committed assistant message could never be
        cleaned up if the provider rejects it.
        """
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)

        await run_test(
            aggregator,
            frames_to_send=[
                LLMFullResponseStartFrame(),
                LLMTextFrame("I was saying..."),
                # The file frame is a SystemFrame and would jump the priority
                # queue; the sleep lets the text land first, as it would have
                # in a real mid-reply arrival.
                SleepFrame(),
                UserFileRawFrame(
                    file="data:application/pdf;base64,abc123",
                    type="bytes",
                    filename="doc.pdf",
                    format="application/pdf",
                    append_to_context=True,
                    run_llm=False,
                ),
            ],
        )

        roles = [m["role"] for m in context.messages]
        assert roles == ["assistant", "user"]
        assert context.messages[0]["content"] == "I was saying..."
        assert context.messages[1]["content"][0]["type"] == "file_base64"

    async def test_mid_turn_flush_pushes_no_frames(self):
        """Committing held text ahead of a file message is context-only: the
        turn's context and timestamp frames belong to its real end, not to
        the flush."""
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)

        received_down, _ = await run_test(
            aggregator,
            frames_to_send=[
                LLMFullResponseStartFrame(),
                LLMTextFrame("I was saying..."),
                SleepFrame(),
                UserFileRawFrame(
                    file="data:application/pdf;base64,abc123",
                    type="bytes",
                    filename="doc.pdf",
                    format="application/pdf",
                    append_to_context=True,
                    run_llm=False,
                ),
            ],
        )

        assert not any(
            isinstance(f, (LLMContextFrame, LLMContextAssistantTimestampFrame))
            for f in received_down
        )

    async def test_user_image_frame_run_llm_false_does_not_run(self):
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)

        await run_test(
            aggregator,
            frames_to_send=[
                UserImageRawFrame(
                    image=b"\x00" * 3,
                    size=(1, 1),
                    format="RGB",
                    append_to_context=True,
                    run_llm=False,
                )
            ],
            frames_to_send_direction=FrameDirection.UPSTREAM,
            expected_up_frames=[],  # no LLMContextFrame expected, run_llm=False
        )
        assert len(context.messages) == 1

    async def test_user_image_frame_run_llm_default_runs(self):
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)

        expected_up_frames = [LLMContextFrame]
        await run_test(
            aggregator,
            frames_to_send=[
                UserImageRawFrame(
                    image=b"\x00" * 3,
                    size=(1, 1),
                    format="RGB",
                    append_to_context=True,
                )
            ],
            frames_to_send_direction=FrameDirection.UPSTREAM,
            expected_up_frames=expected_up_frames,
        )
        assert len(context.messages) == 1

    async def test_llm_messages_update(self):
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)

        await run_test(
            aggregator,
            frames_to_send=[
                LLMMessagesUpdateFrame(
                    messages=[
                        {
                            "role": "user",
                            "content": "Hi there!",
                        }
                    ]
                )
            ],
            frames_to_send_direction=FrameDirection.UPSTREAM,
            expected_up_frames=[],  # no LLMContextFrame expected, run_llm defaults to False
        )
        assert context.messages[0]["content"] == "Hi there!"

    async def test_llm_messages_update_run(self):
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)

        await run_test(
            aggregator,
            frames_to_send=[
                LLMMessagesUpdateFrame(
                    messages=[
                        {
                            "role": "user",
                            "content": "Hi there!",
                        }
                    ],
                    run_llm=True,
                )
            ],
            frames_to_send_direction=FrameDirection.UPSTREAM,
        )
        assert context.messages[0]["content"] == "Hi there!"

    async def test_llm_messages_transform(self):
        context = LLMContext()
        context.set_messages(
            [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there!"},
                {"role": "user", "content": "How are you?"},
            ]
        )

        aggregator = LLMAssistantAggregator(context)

        # Transform that keeps only user messages
        def keep_user_messages(messages):
            return [m for m in messages if m["role"] == "user"]

        await run_test(
            aggregator,
            frames_to_send=[LLMMessagesTransformFrame(transform=keep_user_messages)],
            frames_to_send_direction=FrameDirection.UPSTREAM,
            expected_up_frames=[],  # no LLMContextFrame expected, run_llm defaults to False
        )
        assert len(context.messages) == 2
        assert context.messages[0]["content"] == "Hello"
        assert context.messages[1]["content"] == "How are you?"

    async def test_llm_messages_transform_run(self):
        context = LLMContext()
        context.set_messages([{"role": "user", "content": "Hello"}])

        aggregator = LLMAssistantAggregator(context)

        # Transform that modifies the content
        def uppercase_content(messages):
            return [{"role": m["role"], "content": m["content"].upper()} for m in messages]

        expected_up_frames = [LLMContextFrame]
        await run_test(
            aggregator,
            frames_to_send=[LLMMessagesTransformFrame(transform=uppercase_content, run_llm=True)],
            frames_to_send_direction=FrameDirection.UPSTREAM,
            expected_up_frames=expected_up_frames,
        )
        assert context.messages[0]["content"] == "HELLO"

    async def _run_proposals_through_assistant(self, assistant):
        received_down, _ = await run_test(
            Pipeline([assistant]),
            frames_to_send=[
                ProposedUserStartedSpeakingFrame(),
                ProposedUserStoppedSpeakingFrame(),
                SleepFrame(sleep=0.2),
            ],
            expected_down_frames=None,
        )
        return [type(f).__name__ for f in received_down]

    async def test_proposed_frames_are_consumed_when_the_user_half_resolves_them(self):
        """A service between the halves broadcasts a copy this way; it stops here."""
        pair = LLMContextAggregatorPair(
            LLMContext(),
            user_params=LLMUserAggregatorParams(user_turn_strategies=ExternalUserTurnStrategies()),
        )

        names = await self._run_proposals_through_assistant(pair.assistant())
        self.assertNotIn("ProposedUserStartedSpeakingFrame", names)
        self.assertNotIn("ProposedUserStoppedSpeakingFrame", names)

    async def test_proposed_frames_pass_through_when_the_user_half_ignores_them(self):
        """Nothing resolved the proposal, so a resolver further along still can."""
        pair = LLMContextAggregatorPair(
            LLMContext(),
            user_params=LLMUserAggregatorParams(
                user_turn_strategies=UserTurnStrategies(
                    start=[VADUserTurnStartStrategy()],
                    stop=[
                        SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=TRANSCRIPTION_TIMEOUT)
                    ],
                )
            ),
        )

        names = await self._run_proposals_through_assistant(pair.assistant())
        self.assertIn("ProposedUserStartedSpeakingFrame", names)
        self.assertIn("ProposedUserStoppedSpeakingFrame", names)

    async def test_proposed_frames_pass_through_without_a_paired_user_half(self):
        """With no user half to have resolved them, the proposals travel on."""
        names = await self._run_proposals_through_assistant(LLMAssistantAggregator(LLMContext()))
        self.assertIn("ProposedUserStartedSpeakingFrame", names)
        self.assertIn("ProposedUserStoppedSpeakingFrame", names)


def _function_schema(name: str) -> FunctionSchema:
    return FunctionSchema(name=name, description="", properties={}, required=[])


def _tools(*names: str) -> ToolsSchema:
    return ToolsSchema(standard_tools=[_function_schema(n) for n in names])


def _developer_messages(context: LLMContext) -> list[str]:
    return [
        m["content"]
        for m in context.messages
        if isinstance(m, dict) and m.get("role") == "developer"
    ]


class TestToolChangeMessages(unittest.IsolatedAsyncioTestCase):
    """Coverage for the opt-in ``add_tool_change_messages`` feature.

    The feature appends a developer-role message to the context whenever
    ``LLMSetToolsFrame`` changes the set of advertised standard tools.
    """

    async def _send_set_tools_to_user_aggregator(self, aggregator, tools):
        # User aggregator forwards LLMSetToolsFrame downstream, so we expect
        # the SpeechControlParamsFrame (emitted on StartFrame) and the
        # forwarded LLMSetToolsFrame.
        await run_test(
            aggregator,
            frames_to_send=[LLMSetToolsFrame(tools=tools)],
            expected_down_frames=[
                SpeechControlParamsFrame,
                SpeechControlParamsFrame,
                LLMSetToolsFrame,
            ],
        )

    async def test_default_off_adds_no_message(self):
        context = LLMContext(tools=_tools("a"))
        aggregator = LLMUserAggregator(context)
        await self._send_set_tools_to_user_aggregator(aggregator, _tools("a", "b"))
        self.assertEqual(_developer_messages(context), [])

    async def test_user_aggregator_announces_additions(self):
        context = LLMContext(tools=_tools("a"))
        aggregator = LLMUserAggregator(
            context, params=LLMUserAggregatorParams(add_tool_change_messages=True)
        )
        await self._send_set_tools_to_user_aggregator(aggregator, _tools("a", "b", "c"))
        msgs = _developer_messages(context)
        self.assertEqual(len(msgs), 1)
        self.assertIn("just been added", msgs[0])
        self.assertIn("`b`", msgs[0])
        self.assertIn("`c`", msgs[0])
        self.assertNotIn("removed", msgs[0])
        # Sorted, stable order
        self.assertLess(msgs[0].index("`b`"), msgs[0].index("`c`"))

    async def test_user_aggregator_announces_removals(self):
        context = LLMContext(tools=_tools("a", "b", "c"))
        aggregator = LLMUserAggregator(
            context, params=LLMUserAggregatorParams(add_tool_change_messages=True)
        )
        await self._send_set_tools_to_user_aggregator(aggregator, _tools("a"))
        msgs = _developer_messages(context)
        self.assertEqual(len(msgs), 1)
        self.assertIn("just been removed", msgs[0])
        self.assertIn("`b`", msgs[0])
        self.assertIn("`c`", msgs[0])
        self.assertNotIn("just been added", msgs[0])

    async def test_user_aggregator_combined_add_and_remove(self):
        context = LLMContext(tools=_tools("a", "b"))
        aggregator = LLMUserAggregator(
            context, params=LLMUserAggregatorParams(add_tool_change_messages=True)
        )
        await self._send_set_tools_to_user_aggregator(aggregator, _tools("b", "c"))
        msgs = _developer_messages(context)
        self.assertEqual(len(msgs), 1)
        self.assertIn("just been added", msgs[0])
        self.assertIn("`c`", msgs[0])
        self.assertIn("just been removed", msgs[0])
        self.assertIn("`a`", msgs[0])
        # Activation phrase appears before deactivation phrase.
        self.assertLess(msgs[0].index("just been added"), msgs[0].index("just been removed"))

    async def test_no_message_when_diff_is_empty(self):
        context = LLMContext(tools=_tools("a", "b"))
        aggregator = LLMUserAggregator(
            context, params=LLMUserAggregatorParams(add_tool_change_messages=True)
        )
        await self._send_set_tools_to_user_aggregator(aggregator, _tools("a", "b"))
        self.assertEqual(_developer_messages(context), [])

    async def test_set_tools_to_not_given_lists_all_as_removed(self):
        from pipecat.processors.aggregators.llm_context import NOT_GIVEN

        context = LLMContext(tools=_tools("a", "b"))
        aggregator = LLMUserAggregator(
            context, params=LLMUserAggregatorParams(add_tool_change_messages=True)
        )
        await self._send_set_tools_to_user_aggregator(aggregator, NOT_GIVEN)
        msgs = _developer_messages(context)
        self.assertEqual(len(msgs), 1)
        self.assertIn("just been removed", msgs[0])
        self.assertIn("`a`", msgs[0])
        self.assertIn("`b`", msgs[0])

    async def test_set_tools_from_not_given_lists_all_as_added(self):
        context = LLMContext()  # tools default to NOT_GIVEN
        aggregator = LLMUserAggregator(
            context, params=LLMUserAggregatorParams(add_tool_change_messages=True)
        )
        await self._send_set_tools_to_user_aggregator(aggregator, _tools("x", "y"))
        msgs = _developer_messages(context)
        self.assertEqual(len(msgs), 1)
        self.assertIn("just been added", msgs[0])
        self.assertIn("`x`", msgs[0])
        self.assertIn("`y`", msgs[0])

    async def test_set_tools_accepts_plain_list(self):
        # Regression: a bare list (e.g. direct functions / FunctionSchema objects,
        # not wrapped in a ToolsSchema) must be normalized rather than raise
        # "'list' object has no attribute 'standard_tools'". Mirrors re-adding a
        # tool via LLMSetToolsFrame(tools=[...]) after it was removed.
        context = LLMContext()  # tools default to NOT_GIVEN
        aggregator = LLMUserAggregator(
            context, params=LLMUserAggregatorParams(add_tool_change_messages=True)
        )
        await self._send_set_tools_to_user_aggregator(aggregator, [_function_schema("b")])
        msgs = _developer_messages(context)
        self.assertEqual(len(msgs), 1)
        self.assertIn("just been added", msgs[0])
        self.assertIn("`b`", msgs[0])
        # The bare list was normalized into a ToolsSchema in the context.
        self.assertEqual({s.name for s in context.tools.standard_tools}, {"b"})

    async def test_custom_tools_only_change_no_message(self):
        # Standard tools identical; only custom tools differ → no announcement.
        context = LLMContext(
            tools=ToolsSchema(
                standard_tools=[_function_schema("a")],
                custom_tools={AdapterType.OPENAI: [{"type": "web_search"}]},
            )
        )
        aggregator = LLMUserAggregator(
            context, params=LLMUserAggregatorParams(add_tool_change_messages=True)
        )
        new_tools = ToolsSchema(
            standard_tools=[_function_schema("a")],
            custom_tools={AdapterType.OPENAI: [{"type": "file_search"}]},
        )
        await self._send_set_tools_to_user_aggregator(aggregator, new_tools)
        self.assertEqual(_developer_messages(context), [])

    async def test_pipeline_with_both_aggregators_announces_once(self):
        """User agg runs first; assistant agg sees no diff and stays silent."""
        context = LLMContext(tools=_tools("a"))
        user, assistant = LLMContextAggregatorPair(context, add_tool_change_messages=True)
        pipeline = Pipeline([user, assistant])
        # The user aggregator forwards LLMSetToolsFrame downstream; the
        # assistant aggregator consumes it (does not forward).
        await run_test(
            pipeline,
            frames_to_send=[LLMSetToolsFrame(tools=_tools("a", "b"))],
            expected_down_frames=[SpeechControlParamsFrame, SpeechControlParamsFrame],
        )
        msgs = _developer_messages(context)
        self.assertEqual(len(msgs), 1, f"expected exactly one announcement, got {msgs}")
        self.assertIn("`b`", msgs[0])

    async def test_assistant_aggregator_announces_when_handled_first(self):
        """Order-independence: an upstream LLMSetToolsFrame hits the assistant
        aggregator first (before being consumed). It should announce, and the
        user aggregator (which never sees it) shouldn't matter for correctness.
        """
        context = LLMContext(tools=_tools("a"))
        assistant = LLMAssistantAggregator(
            context,
            params=LLMAssistantAggregatorParams(add_tool_change_messages=True),
        )
        # Send the frame upstream so the assistant aggregator processes it.
        await run_test(
            assistant,
            frames_to_send=[LLMSetToolsFrame(tools=_tools("a", "b"))],
            frames_to_send_direction=FrameDirection.UPSTREAM,
            expected_up_frames=[],
        )
        msgs = _developer_messages(context)
        self.assertEqual(len(msgs), 1)
        self.assertIn("`b`", msgs[0])

    async def _announces(self, aggregator, tools, direction=FrameDirection.DOWNSTREAM) -> bool:
        """Whether the aggregator adds a tool change message for an LLMSetToolsFrame."""
        before = len(_developer_messages(aggregator.context))
        await run_test(
            aggregator,
            frames_to_send=[LLMSetToolsFrame(tools=tools)],
            frames_to_send_direction=direction,
        )
        return len(_developer_messages(aggregator.context)) > before

    async def _pair_announces(self, pair: LLMContextAggregatorPair) -> tuple[bool, bool]:
        """Whether each half of the pair announces a tool change."""
        user = await self._announces(pair.user(), _tools("a"))
        assistant = await self._announces(
            pair.assistant(), _tools("a", "b"), FrameDirection.UPSTREAM
        )
        return user, assistant

    async def test_pair_propagates_flag_to_both(self):
        context = LLMContext()
        pair = LLMContextAggregatorPair(context, add_tool_change_messages=True)
        self.assertEqual(await self._pair_announces(pair), (True, True))

    async def test_pair_arg_overrides_per_params_settings(self):
        context = LLMContext()
        pair = LLMContextAggregatorPair(
            context,
            user_params=LLMUserAggregatorParams(add_tool_change_messages=False),
            assistant_params=LLMAssistantAggregatorParams(add_tool_change_messages=False),
            add_tool_change_messages=True,
        )
        self.assertEqual(await self._pair_announces(pair), (True, True))

    async def test_pair_default_respects_per_params(self):
        context = LLMContext()
        pair = LLMContextAggregatorPair(
            context,
            user_params=LLMUserAggregatorParams(add_tool_change_messages=True),
            assistant_params=LLMAssistantAggregatorParams(add_tool_change_messages=False),
        )
        self.assertEqual(await self._pair_announces(pair), (True, False))


class TestRealtimeServiceModeAggregator(unittest.IsolatedAsyncioTestCase):
    """End-to-end tests for the trailing-write realtime mode."""

    def _build_pair(
        self,
        *,
        realtime_service_mode: bool | None = None,
        user_params: LLMUserAggregatorParams | None = None,
    ) -> tuple[LLMContext, LLMContextAggregatorPair]:
        context = LLMContext()
        pair = LLMContextAggregatorPair(
            context,
            user_params=user_params,
            realtime_service_mode=realtime_service_mode,
        )
        return context, pair

    def _trailing_write_frames(self) -> list[Frame]:
        """A transcript, then an assistant response, with no user turn frames."""
        return [
            _transcription("Hello!"),
            SleepFrame(),
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hi!"),
            LLMFullResponseEndFrame(),
        ]

    async def test_pair_propagates_realtime_mode_to_halves(self):
        context, pair = self._build_pair(realtime_service_mode=True)
        started, _ = await _run_user_turns(
            pair.user(),
            self._trailing_write_frames(),
            pipeline=Pipeline([pair.user(), pair.assistant()]),
        )
        # In realtime mode the user half doesn't start a turn on a transcript, and the
        # assistant half writes the user message when its response starts.
        self.assertEqual(started, [])
        roles_contents = [(m["role"], m["content"]) for m in context.get_messages()]
        self.assertEqual(roles_contents, [("user", "Hello!"), ("assistant", "Hi!")])

    async def test_pair_defaults_to_auto_mode(self):
        # Default: realtime_service_mode is auto-configured, so until a realtime
        # service announces itself the pair behaves as in cascade mode.
        _, pair = self._build_pair()
        started, _ = await _run_user_turns(
            pair.user(), [_transcription()], pipeline=Pipeline([pair.user(), pair.assistant()])
        )
        self.assertEqual([type(s) for s in started], [TranscriptionUserTurnStartStrategy])

    async def test_realtime_strategy_mutations_with_defaults(self):
        # With realtime_service_mode explicitly enabled, the init-time
        # mutations drop the transcription start strategy. No metadata frame has
        # arrived, so no service-recommended external strategies are installed.
        _, pair = self._build_pair(realtime_service_mode=True)
        started, _ = await _run_user_turns(
            pair.user(),
            [
                _transcription(),
                UserStartedSpeakingFrame(),
                SleepFrame(),
                VADUserStartedSpeakingFrame(),
            ],
            pipeline=Pipeline([pair.user(), pair.assistant()]),
        )
        # Only the default VAD start strategy starts the turn.
        self.assertEqual([type(s) for s in started], [VADUserTurnStartStrategy])

    async def test_realtime_metadata_applies_recommended_external_strategies(self):
        # A realtime service recommending ExternalUserTurnStrategies (and no
        # custom user strategies) installs them, then realtime mode mutates
        # them (wait_for_transcript=False).
        _, pair = self._build_pair(realtime_service_mode=True)
        recommended = ExternalUserTurnStrategies()
        started, _ = await _run_user_turns(
            pair.user(),
            [
                LLMServiceMetadataFrame(
                    service_name="FakeRealtimeLLM",
                    kind=LLMServiceKind.REALTIME,
                    user_turn_strategies=recommended,
                ),
                _transcription(),
                VADUserStartedSpeakingFrame(),
                SleepFrame(),
                UserStartedSpeakingFrame(),
            ],
            pipeline=Pipeline([pair.user(), pair.assistant()]),
        )
        # Only the recommended start strategy starts the turn.
        self.assertEqual(started, recommended.start)
        # Realtime-mode mutation is applied to the recommended stop strategy.
        self.assertFalse(recommended.stop[0].wait_for_transcript)

    async def test_realtime_metadata_keeps_defaults_when_service_recommends_nothing(self):
        # A realtime service that recommends no strategies (e.g. one that
        # doesn't emit its own turn frames) keeps the default strategies so
        # locally-driven turns (e.g. local VAD) can fire on_user_turn_* events.
        _, pair = self._build_pair(realtime_service_mode=True)
        started, _ = await _run_user_turns(
            pair.user(),
            [
                LLMServiceMetadataFrame(
                    service_name="FakeRealtimeLLM", kind=LLMServiceKind.REALTIME
                ),
                UserStartedSpeakingFrame(),
                SleepFrame(),
                VADUserStartedSpeakingFrame(),
            ],
            pipeline=Pipeline([pair.user(), pair.assistant()]),
        )
        self.assertEqual([type(s) for s in started], [VADUserTurnStartStrategy])

    async def test_realtime_metadata_keeps_custom_strategies(self):
        # Custom user_turn_strategies opts out of the recommendation — explicit
        # user choice wins, regardless of what the service recommends.
        custom = UserTurnStrategies(
            start=[VADUserTurnStartStrategy()],
            stop=[SpeechTimeoutUserTurnStopStrategy()],
        )
        _, pair = self._build_pair(
            realtime_service_mode=True,
            user_params=LLMUserAggregatorParams(user_turn_strategies=custom),
        )
        started, _ = await _run_user_turns(
            pair.user(),
            [
                LLMServiceMetadataFrame(
                    service_name="FakeRealtimeLLM",
                    kind=LLMServiceKind.REALTIME,
                    user_turn_strategies=ExternalUserTurnStrategies(),
                ),
                UserStartedSpeakingFrame(),
                SleepFrame(),
                VADUserStartedSpeakingFrame(),
            ],
            pipeline=Pipeline([pair.user(), pair.assistant()]),
        )
        self.assertEqual(started, custom.start)

    async def test_trailing_write_user_then_assistant_then_user(self):
        _, pair = self._build_pair(realtime_service_mode=True)
        user, assistant = pair

        user_msg_added: list[UserTurnMessageAddedMessage] = []
        assistant_msg_stopped: list[AssistantTurnStoppedMessage] = []

        @user.event_handler("on_user_turn_message_added")
        async def _on_um(_a, msg):
            user_msg_added.append(msg)

        @assistant.event_handler("on_assistant_turn_stopped")
        async def _on_ats(_a, msg):
            assistant_msg_stopped.append(msg)

        context = user.context

        # Sequence: user transcript, assistant response starts (flushes
        # user), assistant response ends (writes assistant), new user
        # transcript, EndFrame flushes the new user message.
        frames_to_send = [
            TranscriptionFrame(text="Hello!", user_id="", timestamp="now"),
            SleepFrame(),
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hi "),
            LLMTextFrame("there!"),
            LLMFullResponseEndFrame(),
            SleepFrame(),
            TranscriptionFrame(text="How are you?", user_id="", timestamp="now"),
            SleepFrame(),
        ]
        await run_test(
            Pipeline([user, assistant]),
            frames_to_send=frames_to_send,
        )

        # Context should contain: user("Hello!"), assistant("Hi there!"),
        # user("How are you?").
        messages = context.get_messages()
        roles_contents = [(m["role"], m["content"]) for m in messages]
        self.assertEqual(
            roles_contents,
            [
                ("user", "Hello!"),
                ("assistant", "Hi there!"),
                ("user", "How are you?"),
            ],
        )
        self.assertEqual([m.content for m in user_msg_added], ["Hello!", "How are you?"])
        self.assertEqual([m.content for m in assistant_msg_stopped], ["Hi there!"])
        for msg in assistant_msg_stopped:
            self.assertFalse(msg.interrupted)

    async def test_an_appended_message_goes_on_to_the_service(self):
        context, pair = self._build_pair(realtime_service_mode=True)
        message = {"role": "user", "content": "What's the capital of France?"}

        down_frames, _ = await run_test(
            Pipeline([pair.user()]),
            frames_to_send=[LLMMessagesAppendFrame(messages=[message], run_llm=True)],
        )

        appends = [f for f in down_frames if isinstance(f, LLMMessagesAppendFrame)]
        self.assertEqual([f.messages for f in appends], [[message]])
        self.assertFalse(any(isinstance(f, LLMContextFrame) for f in down_frames))
        self.assertEqual(context.get_messages(), [])

    async def test_an_appended_message_is_added_once_and_the_assistant_asks_to_run(self):
        context, pair = self._build_pair(realtime_service_mode=True)
        message = {"role": "user", "content": "What's the capital of France?"}

        _, up_frames = await run_test(
            Pipeline([pair.user(), pair.assistant()]),
            frames_to_send=[LLMMessagesAppendFrame(messages=[message], run_llm=True)],
        )

        self.assertEqual(context.get_messages(), [message])
        self.assertTrue(any(isinstance(f, LLMContextFrame) for f in up_frames))

    async def test_an_update_and_a_transform_go_on_to_the_service(self):
        context, pair = self._build_pair(realtime_service_mode=True)
        context.add_message({"role": "user", "content": "Hello."})

        down_frames, _ = await run_test(
            Pipeline([pair.user()]),
            frames_to_send=[
                LLMMessagesUpdateFrame(messages=[], run_llm=True),
                LLMMessagesTransformFrame(transform=lambda messages: [], run_llm=True),
            ],
        )

        edits = (LLMMessagesUpdateFrame, LLMMessagesTransformFrame)
        self.assertEqual([type(f) for f in down_frames if isinstance(f, edits)], list(edits))
        self.assertFalse(any(isinstance(f, LLMContextFrame) for f in down_frames))
        self.assertEqual(context.get_messages(), [{"role": "user", "content": "Hello."}])

    async def test_an_edit_on_its_way_to_the_assistant_aggregator_survives_an_interruption(self):
        """An edit waiting in a processor's queue, as behind the bot's speech, isn't dropped."""
        fresh = {"role": "developer", "content": "Start over."}
        for edit in (
            LLMMessagesAppendFrame(messages=[fresh]),
            LLMMessagesUpdateFrame(messages=[fresh]),
            LLMMessagesTransformFrame(transform=lambda messages: [fresh]),
        ):
            with self.subTest(edit=type(edit).__name__):
                context, pair = self._build_pair(realtime_service_mode=True)
                busy = _ParkingProcessor()

                await run_test(
                    Pipeline([pair.user(), busy, pair.assistant()]),
                    frames_to_send=[
                        _ParkFrame(),
                        WaitUntilFrame(condition=busy.parked.is_set),
                        edit,
                        WaitUntilFrame(
                            condition=functools.partial(busy.has_queued_frame, type(edit))
                        ),
                        InterruptionFrame(),
                        SleepFrame(),
                    ],
                )

                self.assertEqual(context.get_messages(), [fresh])

    async def test_the_assistant_applies_the_patch_a_frame_carries(self):
        """The patch keeps a reply the context gained after the service handled the update."""
        context, pair = self._build_pair(realtime_service_mode=True)
        question = {"role": "user", "content": "What's the weather?"}
        context.add_message(question)
        fresh = {"role": "developer", "content": "Start over."}
        update = LLMMessagesUpdateFrame(messages=[fresh])
        update.realtime_patch = LLMContextRealtimePatch.from_diff(
            context.get_messages(), update.messages
        )
        note = {"role": "developer", "content": "The order has shipped."}
        append = LLMMessagesAppendFrame(messages=[note])
        append.realtime_patch = LLMContextRealtimePatch(appends=append.messages)
        reply = {"role": "assistant", "content": "It's sunny."}
        context.add_message(reply)

        await run_test(pair.assistant(), frames_to_send=[update, append])

        self.assertEqual(context.get_messages(), [fresh, reply, note])
        self.assertTrue(context.has_applied_realtime_patch(update.realtime_patch))
        self.assertTrue(context.has_applied_realtime_patch(append.realtime_patch))

    async def test_the_assistant_warns_about_an_edit_a_realtime_service_never_handled(self):
        """An edit with no patch from the service is made in the context, with a warning."""
        context, pair = self._build_pair(realtime_service_mode=True)
        warnings = self._capture_context_only_warnings()
        note = {"role": "developer", "content": "The order has shipped."}

        await run_test(pair.assistant(), frames_to_send=[LLMMessagesAppendFrame(messages=[note])])

        self.assertEqual(context.get_messages(), [note])
        (warning,) = warnings
        self.assertIn("LLMMessagesAppendFrame", warning)
        self.assertIn("carries no patch from the realtime LLM service", warning)
        self.assertIn("RealtimeContextSync", warning)

    async def test_the_assistant_warns_for_a_kind_that_keeps_its_own_conversation(self):
        """The warning follows the kind the service announces in its metadata."""
        note = {"role": "developer", "content": "The order has shipped."}
        for kind, warnings_expected in (
            (LLMServiceKind.REALTIME, 1),
            (LLMServiceKind.AUDIO_INPUT, 0),
        ):
            with self.subTest(kind=kind):
                context, pair = self._build_pair()
                warnings = self._capture_context_only_warnings()

                await run_test(
                    pair.assistant(),
                    frames_to_send=[
                        LLMServiceMetadataFrame(service_name="FakeLLM", kind=kind),
                        LLMMessagesAppendFrame(messages=[note]),
                    ],
                )

                self.assertEqual(context.get_messages(), [note])
                self.assertEqual(len(warnings), warnings_expected)

    async def test_the_assistant_applies_an_edit_with_no_patch_quietly_with_a_cascade_llm(self):
        context, pair = self._build_pair()
        warnings = self._capture_context_only_warnings()
        note = {"role": "developer", "content": "The order has shipped."}

        await run_test(pair.assistant(), frames_to_send=[LLMMessagesAppendFrame(messages=[note])])

        self.assertEqual(context.get_messages(), [note])
        self.assertEqual(warnings, [])

    def _capture_context_only_warnings(self) -> list[str]:
        warnings: list[str] = []
        handler_id = logger.add(
            warnings.append,
            level="WARNING",
            format="{message}",
            filter=lambda record: "changes the context only" in record["message"],
        )
        self.addCleanup(logger.remove, handler_id)
        return warnings

    async def _run_spoken_exchange(self, *, provider_item_ids: bool):
        """Run a user turn and a bot reply as a realtime service reports them.

        Returns the context and the frames that left the pair in each direction.
        """
        context, pair = self._build_pair(realtime_service_mode=True)

        def stamped(frame, item_id):
            if provider_item_ids:
                frame.llm_provider_item_id = item_id
            return frame

        reply = TTSTextFrame("It's sunny.", text_type=TextType.SENTENCE)
        down_frames, up_frames = await run_test(
            Pipeline([pair.user(), pair.assistant()]),
            frames_to_send=[
                stamped(TranscriptionFrame("What's the", "", "now"), "item_A"),
                stamped(TranscriptionFrame("weather?", "", "now"), "item_B"),
                LLMFullResponseStartFrame(),
                stamped(reply, "item_C"),
                LLMFullResponseEndFrame(),
            ],
        )
        return context, down_frames, up_frames

    async def test_each_half_tells_a_realtime_service_the_provider_items_of_a_message_it_writes(
        self,
    ):
        context, down_frames, up_frames = await self._run_spoken_exchange(provider_item_ids=True)

        user_message, assistant_message = context.get_messages()
        (from_user,) = [
            f for f in down_frames if isinstance(f, LLMContextRealtimeMessageWrittenFrame)
        ]
        self.assertIs(from_user.message, user_message)
        self.assertEqual(from_user.provider_item_ids, ["item_A", "item_B"])
        (from_assistant,) = [
            f for f in up_frames if isinstance(f, LLMContextRealtimeMessageWrittenFrame)
        ]
        self.assertIs(from_assistant.message, assistant_message)
        self.assertEqual(from_assistant.provider_item_ids, ["item_C"])

    async def test_a_message_written_from_text_with_no_provider_item_is_not_reported(self):
        context, down_frames, up_frames = await self._run_spoken_exchange(provider_item_ids=False)

        self.assertEqual(len(context.get_messages()), 2)
        self.assertFalse(
            any(
                isinstance(f, LLMContextRealtimeMessageWrittenFrame)
                for f in [*down_frames, *up_frames]
            )
        )

    async def test_a_realtime_service_is_sent_the_context_each_time_it_announces_itself(self):
        announcement = LLMServiceMetadataFrame(
            service_name="FakeRealtimeLLM", kind=LLMServiceKind.REALTIME
        )
        for realtime_service_mode in (None, True):
            with self.subTest(realtime_service_mode=realtime_service_mode):
                context, pair = self._build_pair(realtime_service_mode=realtime_service_mode)

                down_frames, _ = await run_test(
                    Pipeline([pair.user()]),
                    frames_to_send=[announcement, announcement],
                )

                attach_frames = [
                    f for f in down_frames if isinstance(f, LLMContextRealtimeAttachFrame)
                ]
                self.assertEqual(len(attach_frames), 2)
                for attach_frame in attach_frames:
                    self.assertIs(attach_frame.context, context)
                self.assertFalse(any(isinstance(f, LLMContextFrame) for f in down_frames))

    async def test_only_a_service_that_keeps_its_own_conversation_is_sent_the_context(self):
        cases = {
            "an audio-input service": (
                None,
                LLMServiceMetadataFrame(
                    service_name="FakeAudioInputLLM", kind=LLMServiceKind.AUDIO_INPUT
                ),
            ),
            "a cascade LLM": (None, LLMServiceMetadataFrame(service_name="FakeLLM")),
            "a realtime service with realtime mode off": (
                False,
                LLMServiceMetadataFrame(
                    service_name="FakeRealtimeLLM", kind=LLMServiceKind.REALTIME
                ),
            ),
        }
        for case, (realtime_service_mode, announcement) in cases.items():
            with self.subTest(case):
                _, pair = self._build_pair(realtime_service_mode=realtime_service_mode)

                down_frames, _ = await run_test(
                    Pipeline([pair.user()]), frames_to_send=[announcement]
                )

                self.assertFalse(
                    any(isinstance(f, LLMContextRealtimeAttachFrame) for f in down_frames)
                )

    async def test_audio_input_metadata_turns_on_late_transcript_handling_alone(self):
        context, pair = self._build_pair()
        recommended = ExternalUserTurnStrategies()
        note = {"role": "developer", "content": "The order has shipped."}

        started, _ = await _run_user_turns(
            pair.user(),
            [
                LLMServiceMetadataFrame(
                    service_name="FakeAudioInputLLM",
                    kind=LLMServiceKind.AUDIO_INPUT,
                    user_turn_strategies=recommended,
                ),
                _transcription(),
                LLMMessagesAppendFrame(messages=[note]),
            ],
            pipeline=Pipeline([pair.user(), pair.assistant()]),
        )

        # The service hears the user's audio, so a transcript arrives late: it starts no
        # user turn, and the stop strategy doesn't wait for one.
        self.assertEqual(started, [])
        self.assertFalse(recommended.stop[0].wait_for_transcript)
        # The service reads the context on each run, so the user aggregator applies a
        # context edit itself.
        self.assertIn(note, context.get_messages())

    async def test_an_audio_input_service_gets_the_user_message_when_its_response_starts(self):
        context, pair = self._build_pair()

        await run_test(
            Pipeline([pair.user(), pair.assistant()]),
            frames_to_send=[
                LLMServiceMetadataFrame(
                    service_name="FakeAudioInputLLM", kind=LLMServiceKind.AUDIO_INPUT
                ),
                TranscriptionFrame(text="Hello!", user_id="", timestamp="now"),
                SleepFrame(),
                LLMFullResponseStartFrame(),
                LLMTextFrame("Hi there!"),
                LLMFullResponseEndFrame(),
                SleepFrame(),
            ],
        )

        self.assertEqual(
            [(m["role"], m["content"]) for m in context.get_messages()],
            [("user", "Hello!"), ("assistant", "Hi there!")],
        )

    async def test_an_audio_input_service_has_its_context_edits_applied_at_once(self):
        context, pair = self._build_pair()
        context.add_message({"role": "user", "content": "Hello."})
        fresh = {"role": "developer", "content": "Start over."}
        note = {"role": "developer", "content": "The order has shipped."}

        down_frames, _ = await run_test(
            Pipeline([pair.user()]),
            frames_to_send=[
                LLMServiceMetadataFrame(
                    service_name="FakeAudioInputLLM", kind=LLMServiceKind.AUDIO_INPUT
                ),
                LLMMessagesUpdateFrame(messages=[fresh]),
                LLMMessagesTransformFrame(transform=lambda messages: [*messages, note]),
                LLMMessagesAppendFrame(messages=[{"role": "user", "content": "Hi."}], run_llm=True),
            ],
        )

        edits = (LLMMessagesAppendFrame, LLMMessagesUpdateFrame, LLMMessagesTransformFrame)
        self.assertFalse(any(isinstance(f, edits) for f in down_frames))
        self.assertEqual(len([f for f in down_frames if isinstance(f, LLMContextFrame)]), 1)
        self.assertEqual(context.get_messages(), [fresh, note, {"role": "user", "content": "Hi."}])

    async def test_interruption_writes_assistant_immediately(self):
        _, pair = self._build_pair(realtime_service_mode=True)
        user, assistant = pair

        assistant_messages: list[AssistantTurnStoppedMessage] = []

        @assistant.event_handler("on_assistant_turn_stopped")
        async def _on_ats(_a, msg):
            assistant_messages.append(msg)

        context = user.context

        frames_to_send = [
            TranscriptionFrame(text="Hi!", user_id="", timestamp="now"),
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hello "),
            SleepFrame(),
            InterruptionFrame(),
        ]
        await run_test(
            Pipeline([user, assistant]),
            frames_to_send=frames_to_send,
        )

        roles_contents = [(m["role"], m["content"]) for m in context.get_messages()]
        # User message written when assistant started; assistant message
        # written immediately on interruption with interrupted=True.
        self.assertEqual(roles_contents, [("user", "Hi!"), ("assistant", "Hello")])
        self.assertEqual(len(assistant_messages), 1)
        self.assertTrue(assistant_messages[0].interrupted)

    async def test_user_turn_stopped_in_realtime_mode_has_none_content(self):
        # When VAD turn frames fire in realtime mode, the user-turn-stop
        # message carries content=None — the message isn't finalized yet.
        _, pair = self._build_pair(
            realtime_service_mode=True,
            user_params=LLMUserAggregatorParams(
                user_turn_strategies=UserTurnStrategies(
                    stop=[
                        SpeechTimeoutUserTurnStopStrategy(
                            user_speech_timeout=TRANSCRIPTION_TIMEOUT,
                        )
                    ],
                ),
                user_turn_stop_timeout=USER_TURN_STOP_TIMEOUT,
            ),
        )
        user, assistant = pair

        stop_messages: list[UserTurnStoppedMessage] = []
        turn_stopped = asyncio.Event()

        @user.event_handler("on_user_turn_stopped")
        async def _on_stop(_a, _s, msg):
            stop_messages.append(msg)
            turn_stopped.set()

        frames_to_send = [
            VADUserStartedSpeakingFrame(),
            TranscriptionFrame(text="hey", user_id="", timestamp="now"),
            VADUserStoppedSpeakingFrame(),
        ]
        await run_test(
            Pipeline([EndAfterTurnStop(turn_stopped), user, assistant]),
            frames_to_send=frames_to_send,
        )
        self.assertEqual(len(stop_messages), 1)
        self.assertIsNone(stop_messages[0].content)

    async def test_realtime_metadata_auto_enables_mode_when_unset(self):
        # Default (auto) pair: a realtime service announcing itself flips both
        # halves into realtime mode with no manual opt-in, and mutates the
        # default strategies for realtime use.
        context, pair = self._build_pair()
        started, _ = await _run_user_turns(
            pair.user(),
            [
                LLMServiceMetadataFrame(
                    service_name="FakeRealtimeLLM", kind=LLMServiceKind.REALTIME
                ),
                *self._trailing_write_frames(),
            ],
            pipeline=Pipeline([pair.user(), pair.assistant()]),
        )
        # In realtime mode the transcript doesn't start a user turn, and the assistant half
        # writes the user message when its response starts.
        self.assertEqual(started, [])
        roles_contents = [(m["role"], m["content"]) for m in context.get_messages()]
        self.assertEqual(roles_contents, [("user", "Hello!"), ("assistant", "Hi!")])

    async def test_external_recommendation_applies_with_realtime_mode_disabled(self):
        # The external-strategy recommendation is decoupled from
        # realtime_service_mode: a service recommending ExternalUserTurnStrategies
        # gets them applied even when realtime mode is explicitly disabled. They
        # are NOT realtime-mutated (wait_for_transcript keeps its default), since
        # realtime mode is off.
        _, pair = self._build_pair(realtime_service_mode=False)
        recommended = ExternalUserTurnStrategies()
        started, _ = await _run_user_turns(
            pair.user(),
            [
                LLMServiceMetadataFrame(
                    service_name="FakeRealtimeLLM",
                    kind=LLMServiceKind.REALTIME,
                    user_turn_strategies=recommended,
                ),
                UserStartedSpeakingFrame(),
            ],
            pipeline=Pipeline([pair.user(), pair.assistant()]),
        )
        self.assertEqual(started, recommended.start)
        # Not realtime-mutated: wait_for_transcript keeps its default (True).
        self.assertTrue(recommended.stop[0].wait_for_transcript)

    async def test_realtime_metadata_reapplies_mutation_on_rebroadcast(self):
        # Regression: a second metadata broadcast (e.g. a ServiceSwitcher switch)
        # re-adopts a fresh recommendation, so the realtime mutation must re-run.
        # The one-shot guard governs only auto-enable/logging, not strategy install.
        # (No-double-registration is covered at the controller level in
        # test_user_turn_controller.py, since handlers are torn down at session end.)
        _, pair = self._build_pair(realtime_service_mode=True)
        first = ExternalUserTurnStrategies()
        second = ExternalUserTurnStrategies()
        started, _ = await _run_user_turns(
            pair.user(),
            [
                LLMServiceMetadataFrame(
                    service_name="FakeRealtimeLLM",
                    kind=LLMServiceKind.REALTIME,
                    user_turn_strategies=first,
                ),
                LLMServiceMetadataFrame(
                    service_name="FakeRealtimeLLM",
                    kind=LLMServiceKind.REALTIME,
                    user_turn_strategies=second,
                ),
                UserStartedSpeakingFrame(),
            ],
            pipeline=Pipeline([pair.user(), pair.assistant()]),
        )
        self.assertEqual(started, second.start)
        # Mutation re-applied after the second broadcast (not skipped by the guard).
        self.assertFalse(second.stop[0].wait_for_transcript)

    async def test_realtime_mode_requires_paired_user_aggregator(self):
        # Realtime mode needs the assistant's back-reference to the user half to
        # flush user messages. Constructing the assistant directly (bypassing the
        # pair) leaves it unpaired, so a realtime service announcing itself is an
        # error.
        assistant = LLMAssistantAggregator(LLMContext())
        _, up_frames = await run_test(
            assistant,
            frames_to_send=[
                LLMServiceMetadataFrame(
                    service_name="FakeRealtimeLLM", kind=LLMServiceKind.REALTIME
                )
            ],
        )
        errors = [f for f in up_frames if isinstance(f, ErrorFrame)]
        self.assertEqual(len(errors), 1)
        self.assertIn("no paired user aggregator", errors[0].error)


if __name__ == "__main__":
    unittest.main()


@dataclass
class _ParkFrame(DataFrame):
    """Parks a `_ParkableAssistantAggregator` when it is processed."""


class _ParkingProcessor(FrameProcessor):
    """Stops at a `_ParkFrame` until an interruption, so frames sent meanwhile wait in its queue."""

    def __init__(self):
        super().__init__()
        self.parked = asyncio.Event()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, _ParkFrame):
            self.parked.set()
            await asyncio.Event().wait()
        await self.push_frame(frame, direction)


class _ParkableAssistantAggregator(LLMAssistantAggregator):
    """Stops processing queued frames at a `_ParkFrame`, until a test resumes it.

    Frames sent meanwhile wait in its queue, and system frames are still
    handled, so a test can have a system frame overtake a queued frame.
    """

    def __init__(self, context: LLMContext):
        super().__init__(context)
        self.parked = asyncio.Event()
        self.cancellation_handled = asyncio.Event()
        self._resumed = asyncio.Event()

    def resume(self) -> bool:
        self._resumed.set()
        return True

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        if isinstance(frame, _ParkFrame):
            self.parked.set()
            await self._resumed.wait()
        await super().process_frame(frame, direction)
        if isinstance(frame, FunctionCallCancelFrame):
            self.cancellation_handled.set()


class _QueueCapturingAssistantAggregator(LLMAssistantAggregator):
    """Keeps the frames it queues to itself, so a test decides when they arrive."""

    def __init__(self, context: LLMContext):
        super().__init__(context)
        self.queued: list[Frame] = []

    async def queue_frame(self, frame: Frame, direction=FrameDirection.DOWNSTREAM, callback=None):
        self.queued.append(frame)


class TestLLMAssistantAggregatorDeferredClose(unittest.IsolatedAsyncioTestCase):
    """Every way an interrupted turn can close, one frame at a time.

    The frame-driven tests leave it to scheduling which frame reaches the
    aggregator first after an interruption; these pin each path by handing the
    aggregator its frames directly, including the closing frame it queues to
    itself on an interruption.
    """

    async def asyncSetUp(self):
        self.context = LLMContext()
        self.aggregator = _QueueCapturingAssistantAggregator(self.context)
        await self.aggregator.setup(frame_processor_setup(TaskManager()))
        self.stop_messages: list[AssistantTurnStoppedMessage] = []

        @self.aggregator.event_handler("on_assistant_turn_stopped")
        async def on_assistant_turn_stopped(aggregator, message: AssistantTurnStoppedMessage):
            self.stop_messages.append(message)

    async def asyncTearDown(self):
        await self.aggregator.cleanup()

    async def _process(self, *frames: Frame):
        for frame in frames:
            await self.aggregator.process_frame(frame, FrameDirection.DOWNSTREAM)

    async def _settle(self):
        """Run the event handlers the frames so far have started.

        Each handler runs in a task started while its frame was processed, and
        the test's handler waits on nothing, so one pass of the event loop
        finishes them all.
        """
        await asyncio.sleep(0)

    def _closing_frame(self) -> Frame:
        """The frame the aggregator queued to itself on the last interruption."""
        return self.aggregator.queued[-1]

    def _contents(self) -> list[str]:
        return [m["content"] for m in self.context.messages]

    async def _speak_and_get_interrupted(self):
        """Open a turn, speak, get interrupted, then receive the word the
        interruption overtook."""
        await self._process(
            LLMFullResponseStartFrame(),
            TTSTextFrame("Hello", text_type=TextType.WORD),
            InterruptionFrame(),
            TTSTextFrame("there", text_type=TextType.WORD),
        )

    async def test_closing_frame_closes_the_interrupted_turn(self):
        await self._speak_and_get_interrupted()
        closing = self._closing_frame()

        await self._process(closing)
        await self._settle()

        self.assertEqual(self._contents(), ["Hello there"])
        self.assertEqual([m.interrupted for m in self.stop_messages], [True])
        self.assertEqual(self.stop_messages[0].content, "Hello there")

        # The turn is closed, so the response's end has nothing left to close.
        await self._process(LLMFullResponseEndFrame())
        await self._settle()
        self.assertEqual(len(self.stop_messages), 1)

    async def test_closing_frame_after_the_turn_ended_leaves_the_next_one_open(self):
        await self._speak_and_get_interrupted()
        stale = self._closing_frame()
        # The interruption overtook the turn's own end, which closes it first.
        await self._process(
            LLMFullResponseEndFrame(),
            LLMFullResponseStartFrame(),
            TTSTextFrame("Next", text_type=TextType.WORD),
        )

        await self._process(stale)
        await self._settle()

        self.assertEqual(self._contents(), ["Hello there"])
        self.assertEqual(len(self.stop_messages), 1)

        # The next turn is still open, and its end closes it.
        await self._process(LLMFullResponseEndFrame())
        await self._settle()
        self.assertEqual([m.content for m in self.stop_messages], ["Hello there", "Next"])

    async def test_end_frame_closes_the_interrupted_turn_as_interrupted(self):
        await self._speak_and_get_interrupted()
        closing = self._closing_frame()

        await self._process(EndFrame())
        await self._settle()

        self.assertEqual(self._contents(), ["Hello there"])
        self.assertEqual([m.interrupted for m in self.stop_messages], [True])

        # The closing frame, arriving later, finds nothing left to close.
        await self._process(closing)
        await self._settle()
        self.assertEqual(len(self.stop_messages), 1)

    async def test_two_interruptions_close_the_turn_once(self):
        await self._speak_and_get_interrupted()
        first = self._closing_frame()
        await self._process(InterruptionFrame())
        second = self._closing_frame()

        await self._process(first, second)
        await self._settle()

        self.assertEqual(self._contents(), ["Hello there"])
        self.assertEqual([m.interrupted for m in self.stop_messages], [True])

    async def test_interruption_with_no_open_turn_arms_no_close(self):
        await self._process(InterruptionFrame())

        self.assertEqual(self.aggregator.queued, [])

        # The next turn is an ordinary one.
        await self._process(
            LLMFullResponseStartFrame(),
            TTSTextFrame("Hello", text_type=TextType.WORD),
            LLMFullResponseEndFrame(),
        )
        await self._settle()

        self.assertEqual(self._contents(), ["Hello"])
        self.assertEqual([m.interrupted for m in self.stop_messages], [False])
