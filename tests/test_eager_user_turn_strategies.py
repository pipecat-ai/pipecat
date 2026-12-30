#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import unittest

from pipecat.frames.frames import (
    EagerTranscriptionFrame,
    FunctionCallFromLLM,
    LLMContextFrame,
    LLMContextUserTurnFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    TranscriptionFrame,
    UserStoppedSpeakingFrame,
    UserTurnResponseCancelFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMUserAggregator,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.llm_service import LLMService
from pipecat.services.settings import LLMSettings
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.turns.user_stop import EagerUserTurnStopStrategy, ExactMatch, deferred
from pipecat.turns.user_turn_strategies import EagerUserTurnStrategies
from pipecat.utils.asyncio.task_manager import TaskManager

from .frame_processor_helpers import frame_processor_setup


def aggregator(
    context: LLMContext, *, user_turn_stop_timeout: float = 5.0, **kwargs
) -> LLMUserAggregator:
    return LLMUserAggregator(
        context,
        params=LLMUserAggregatorParams(
            user_turn_strategies=EagerUserTurnStrategies(**kwargs),
            user_turn_stop_timeout=user_turn_stop_timeout,
        ),
    )


def eager(text: str) -> EagerTranscriptionFrame:
    return EagerTranscriptionFrame(text, "user", "2026-09-03T00:00:00Z")


def final(text: str) -> TranscriptionFrame:
    return TranscriptionFrame(text, "user", "2026-09-03T00:00:00Z")


class TestEagerUserTurnStrategies(unittest.IsolatedAsyncioTestCase):
    async def test_eager_end_of_turn_runs_inference_without_touching_the_context(self):
        context = LLMContext()
        context.set_messages([{"role": "system", "content": "Be brief."}])

        down, _ = await run_test(
            aggregator(context),
            frames_to_send=[
                ProposedUserStartedSpeakingFrame(),
                SleepFrame(),
                eager("book a flight"),
                SleepFrame(),
            ],
        )

        # Inference ran against a provisional copy carrying the eager transcript.
        provisional = next(f for f in down if isinstance(f, LLMContextFrame))
        assert provisional.speculation
        assert provisional.context is not context
        assert provisional.context.messages[-1] == {"role": "user", "content": "book a flight"}

        # The real context is untouched: the turn hasn't ended.
        assert context.messages == [{"role": "system", "content": "Be brief."}]

        # The turn the inference answers goes ahead of it, as a speculation.
        turn = next(f for f in down if isinstance(f, LLMContextUserTurnFrame))
        assert (turn.text, turn.speculation) == ("book a flight", True)
        assert down.index(turn) < down.index(provisional)

    async def test_matching_transcript_ends_the_turn_and_keeps_the_response(self):
        context = LLMContext()

        down, _ = await run_test(
            aggregator(context),
            frames_to_send=[
                ProposedUserStartedSpeakingFrame(),
                SleepFrame(),
                eager("book a flight"),
                SleepFrame(),
                final("book a flight"),
                SleepFrame(),
                ProposedUserStoppedSpeakingFrame(),
                SleepFrame(sleep=1.0),
            ],
        )

        contexts = [f for f in down if isinstance(f, LLMContextFrame)]
        stops = [f for f in down if isinstance(f, UserStoppedSpeakingFrame)]

        assert not any(isinstance(f, UserTurnResponseCancelFrame) for f in down)
        # One inference, the speculative one: the confirmed turn is written to
        # the context without answering it a second time.
        assert len(contexts) == 1
        assert contexts[0].speculation
        # The turn end is what releases the held response.
        assert len(stops) == 1
        assert context.messages == [{"role": "user", "content": "book a flight"}]
        # The turn is broadcast as a speculation, then as written once it ends.
        turns = [f for f in down if isinstance(f, LLMContextUserTurnFrame)]
        assert [(t.text, t.speculation) for t in turns] == [
            ("book a flight", True),
            ("book a flight", False),
        ]

    async def test_differing_transcript_withdraws_the_speculation(self):
        context = LLMContext()

        down, _ = await run_test(
            aggregator(context),
            frames_to_send=[
                ProposedUserStartedSpeakingFrame(),
                SleepFrame(),
                eager("i want to cancel"),
                SleepFrame(),
                final("i want to cancel, actually reschedule it"),
                SleepFrame(),
                ProposedUserStoppedSpeakingFrame(),
                SleepFrame(sleep=1.0),
            ],
        )

        contexts = [f for f in down if isinstance(f, LLMContextFrame)]
        cancel = next(f for f in down if isinstance(f, UserTurnResponseCancelFrame))

        # The speculative inference, then a second one on the committed transcript.
        assert [c.speculation for c in contexts] == [True, False]
        assert isinstance(cancel, UserTurnResponseCancelFrame)
        assert contexts[1].context.messages[-1] == {
            "role": "user",
            "content": "i want to cancel, actually reschedule it",
        }
        # The turn end confirms nothing, so it releases nothing.
        assert any(isinstance(f, UserStoppedSpeakingFrame) for f in down)

        # Only the committed transcript reaches the context.
        assert context.messages == [
            {"role": "user", "content": "i want to cancel, actually reschedule it"}
        ]

    async def test_resuming_the_turn_withdraws_the_speculation(self):
        context = LLMContext()

        down, _ = await run_test(
            aggregator(context),
            frames_to_send=[
                ProposedUserStartedSpeakingFrame(),
                SleepFrame(),
                eager("i think"),
                SleepFrame(),
                # The service withdraws the prediction it made.
                UserTurnResponseCancelFrame(),
                SleepFrame(),
                final("i think i'll book it tomorrow"),
                SleepFrame(),
                ProposedUserStoppedSpeakingFrame(),
                SleepFrame(sleep=1.0),
            ],
        )

        contexts = [f for f in down if isinstance(f, LLMContextFrame)]
        cancels = [f for f in down if isinstance(f, UserTurnResponseCancelFrame)]

        # The service's withdrawal travels on its own; the strategy adds none of
        # its own, since the prediction was already withdrawn.
        assert len(cancels) == 1
        assert contexts[0].speculation
        assert not contexts[1].speculation
        assert context.messages == [{"role": "user", "content": "i think i'll book it tomorrow"}]

    async def test_formatting_differences_are_tolerated_by_default(self):
        context = LLMContext()

        down, _ = await run_test(
            aggregator(context),
            frames_to_send=[
                ProposedUserStartedSpeakingFrame(),
                SleepFrame(),
                eager("book a flight to tokyo"),
                SleepFrame(),
                # The service formats the transcript it commits; the response
                # still answers the same turn.
                final("Book a flight to Tokyo."),
                SleepFrame(),
                ProposedUserStoppedSpeakingFrame(),
                SleepFrame(sleep=1.0),
            ],
        )

        contexts = [f for f in down if isinstance(f, LLMContextFrame)]

        assert not any(isinstance(f, UserTurnResponseCancelFrame) for f in down)
        assert len(contexts) == 1
        # The eager transcript drove the response; the committed one is what the
        # context records.
        assert contexts[0].context.messages[-1] == {
            "role": "user",
            "content": "book a flight to tokyo",
        }
        assert context.messages == [{"role": "user", "content": "Book a flight to Tokyo."}]

    async def test_turn_without_an_eager_prediction_behaves_normally(self):
        context = LLMContext()

        down, _ = await run_test(
            aggregator(context),
            frames_to_send=[
                ProposedUserStartedSpeakingFrame(),
                SleepFrame(),
                final("hello there"),
                SleepFrame(),
                ProposedUserStoppedSpeakingFrame(),
                SleepFrame(sleep=1.0),
            ],
        )

        contexts = [f for f in down if isinstance(f, LLMContextFrame)]

        assert not any(isinstance(f, UserTurnResponseCancelFrame) for f in down)
        assert len(contexts) == 1
        assert not contexts[0].speculation
        assert any(isinstance(f, UserStoppedSpeakingFrame) for f in down)
        assert context.messages == [{"role": "user", "content": "hello there"}]

    async def test_eager_transcript_is_not_pushed_downstream(self):
        # It is a TextFrame, so anything downstream that speaks or aggregates
        # text must never see it.
        context = LLMContext()

        down, _ = await run_test(
            Pipeline([aggregator(context)]),
            frames_to_send=[
                ProposedUserStartedSpeakingFrame(),
                SleepFrame(),
                eager("book a flight"),
                SleepFrame(),
            ],
        )

        assert not any(isinstance(f, EagerTranscriptionFrame) for f in down)


class SpeculativeToolCallLLM(LLMService):
    """LLM service that answers every context frame with a tool call."""

    def __init__(self, **kwargs):
        super().__init__(settings=LLMSettings(model="test-model"), **kwargs)

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame):
            await self.run_function_calls(
                [
                    FunctionCallFromLLM(
                        function_name="book_flight",
                        tool_call_id="call-1",
                        arguments={},
                        context=frame.context,
                    )
                ]
            )
        else:
            await self.push_frame(frame, direction)


class TestSpeculativeToolCalls(unittest.IsolatedAsyncioTestCase):
    async def test_speculative_inference_does_not_execute_tools(self):
        # Tools run inside the service, so a discarded speculation could not
        # undo them. They must not run until the turn is committed.
        calls = []

        llm = SpeculativeToolCallLLM()
        llm.register_function("book_flight", lambda params: calls.append(params))

        context = LLMContext(messages=[{"role": "user", "content": "book a flight"}])
        speculative = LLMContextFrame(context=context, speculation=True)

        down, up = await run_test(llm, frames_to_send=[speculative, SleepFrame()])

        assert calls == []
        withdrawals = [f for f in [*down, *up] if isinstance(f, UserTurnResponseCancelFrame)]
        assert len(withdrawals) == 2

    async def test_committed_inference_executes_tools(self):
        calls = []

        llm = SpeculativeToolCallLLM()
        llm.register_function("book_flight", lambda params: calls.append(params))

        context = LLMContext(messages=[{"role": "user", "content": "book a flight"}])

        down, up = await run_test(
            llm,
            frames_to_send=[LLMContextFrame(context=context), SleepFrame(sleep=0.5)],
        )

        assert len(calls) == 1
        assert not any(isinstance(f, UserTurnResponseCancelFrame) for f in [*down, *up])


class TestUnresolvedSpeculation(unittest.IsolatedAsyncioTestCase):
    async def test_new_turn_withdraws_a_speculation_left_in_flight(self):
        # A turn boundary the service didn't resolve — a fresh turn starting
        # over a live prediction — still has to withdraw it, or the gate would
        # hold the response until its buffer times out.
        withdrawals = []

        strategy = EagerUserTurnStopStrategy()
        await strategy.setup(frame_processor_setup(TaskManager()))
        strategy.add_event_handler(
            "on_user_turn_speculation_cancelled", lambda s: withdrawals.append(s)
        )

        await strategy.process_frame(eager("book a flight"))
        await strategy.handle_user_turn_started()

        assert len(withdrawals) == 1

        # The withdrawal happens once: a second boundary has nothing left to
        # withdraw.
        await strategy.handle_user_turn_stopped()
        assert len(withdrawals) == 1

    async def test_cleanup_stops_the_speculation_timer(self):
        withdrawals = []
        task_manager = TaskManager()

        strategy = EagerUserTurnStopStrategy(speculation_timeout=0.1)
        await strategy.setup(frame_processor_setup(task_manager))
        strategy.add_event_handler(
            "on_user_turn_speculation_cancelled", lambda s: withdrawals.append(s)
        )

        await strategy.process_frame(eager("book a flight"))
        await strategy.cleanup()

        assert task_manager.current_tasks() == []
        await asyncio.sleep(0.2)
        assert withdrawals == []


class TestTurnCommittedWithoutATranscript(unittest.IsolatedAsyncioTestCase):
    async def test_speculation_is_withdrawn_when_there_is_nothing_to_compare(self):
        # A service can commit an end of turn without a transcript — Flux drops
        # one below `min_confidence`, Cartesia sends `turn.end` with an empty
        # transcript for a turn that captured only noise. The eager prediction
        # had a transcript, but there is nothing to check it against, so the
        # response it produced is discarded rather than spoken.
        context = LLMContext()

        # Without recovery for the empty turn, which would write to the context.
        user_aggregator = LLMUserAggregator(
            context,
            params=LLMUserAggregatorParams(
                user_turn_strategies=EagerUserTurnStrategies(),
                user_turn_stop_timeout=0.3,
                empty_user_turn=None,
            ),
        )
        down, _ = await run_test(
            user_aggregator,
            frames_to_send=[
                ProposedUserStartedSpeakingFrame(),
                SleepFrame(),
                eager("book a flight"),
                SleepFrame(),
                SleepFrame(),
                ProposedUserStoppedSpeakingFrame(),
                SleepFrame(sleep=0.8),
            ],
        )

        contexts = [f for f in down if isinstance(f, LLMContextFrame)]
        cancels = [f for f in down if isinstance(f, UserTurnResponseCancelFrame)]

        # Only the speculative inference ran, and it was withdrawn.
        assert [c.speculation for c in contexts] == [True]
        assert len(cancels) == 1
        # The turn end confirms nothing, so the gate would release nothing even
        # if it saw the turn end before the withdrawal.
        assert any(isinstance(f, UserStoppedSpeakingFrame) for f in down)
        # The eager transcript is never written: only a committed one is.
        assert context.messages == []


class TestDeferredEagerStrategy(unittest.IsolatedAsyncioTestCase):
    async def test_deferring_carries_the_speculation_to_the_subscriber(self):
        # The wrapper is transparent apart from the event it suppresses, so the
        # speculation reaches the subscriber on the event that starts it.
        triggered = []

        inner = EagerUserTurnStopStrategy()
        await inner.setup(frame_processor_setup(TaskManager()))
        wrapper = deferred(inner)
        wrapper.add_event_handler(
            "on_user_turn_inference_triggered",
            lambda strategy, speculation: triggered.append(speculation),
        )

        await wrapper.process_frame(eager("book a flight"))

        assert [s.text for s in triggered] == ["book a flight"]


class TestSpeculationAfterACommittedTranscript(unittest.IsolatedAsyncioTestCase):
    async def test_an_unwritten_transcript_goes_ahead_of_the_prediction(self):
        # A transcript committed earlier in the turn, while the user is still
        # speaking, isn't in the context yet, so the speculated turn carries it.
        context = LLMContext()

        down, _ = await run_test(
            aggregator(context),
            frames_to_send=[
                ProposedUserStartedSpeakingFrame(),
                SleepFrame(),
                final("I want to go to Paris"),
                SleepFrame(),
                eager("next Tuesday"),
                SleepFrame(),
                final("next Tuesday"),
                SleepFrame(),
                ProposedUserStoppedSpeakingFrame(),
                SleepFrame(sleep=1.0),
            ],
        )

        contexts = [f for f in down if isinstance(f, LLMContextFrame)]
        assert [c.speculation for c in contexts] == [True]
        assert contexts[0].context.messages[-1] == {
            "role": "user",
            "content": "I want to go to Paris next Tuesday",
        }
        # The prediction is checked against what was committed after it, so the
        # turn confirms it.
        assert not any(isinstance(f, UserTurnResponseCancelFrame) for f in down)
        assert context.messages == [
            {"role": "user", "content": "I want to go to Paris next Tuesday"}
        ]


class TestExactMatchPolicy(unittest.IsolatedAsyncioTestCase):
    async def test_formatting_differences_withdraw_the_speculation(self):
        # Opting into ExactMatch requires the committed transcript to be
        # identical, so a service that formats what it commits discards the
        # response it had already generated.
        context = LLMContext()

        down, _ = await run_test(
            aggregator(context, match_policy=ExactMatch()),
            frames_to_send=[
                ProposedUserStartedSpeakingFrame(),
                SleepFrame(),
                eager("book a flight to tokyo"),
                SleepFrame(),
                final("Book a flight to Tokyo."),
                SleepFrame(),
                ProposedUserStoppedSpeakingFrame(),
                SleepFrame(sleep=1.0),
            ],
        )

        cancels = [f for f in down if isinstance(f, UserTurnResponseCancelFrame)]
        assert len(cancels) == 1
        assert context.messages == [{"role": "user", "content": "Book a flight to Tokyo."}]


class SpeculativeLLM(LLMService):
    """LLM service that answers every context frame with one text response."""

    def __init__(self, **kwargs):
        super().__init__(settings=LLMSettings(model="test-model"), **kwargs)

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if not isinstance(frame, LLMContextFrame):
            await self.push_frame(frame, direction)
            return

        await self.push_frame(LLMFullResponseStartFrame())
        await self.push_frame(LLMTextFrame("Booking your flight."))
        await self.push_frame(LLMFullResponseEndFrame())


class TestLLMServiceHoldsTheSpeculation(unittest.IsolatedAsyncioTestCase):
    """The LLM service holds a speculative response until its turn is confirmed."""

    @staticmethod
    def response_frames(frames):
        """The response frames among everything the service pushed."""
        return [
            f
            for f in frames
            if isinstance(f, (LLMFullResponseStartFrame, LLMTextFrame, LLMFullResponseEndFrame))
        ]

    @staticmethod
    def context_frame(speculation: bool = False):
        context = LLMContext(messages=[{"role": "user", "content": "book a flight"}])
        return LLMContextFrame(context=context, speculation=speculation)

    async def test_a_speculative_response_leaves_the_service_only_once_confirmed(self):
        down, _ = await run_test(
            SpeculativeLLM(),
            frames_to_send=[
                self.context_frame(speculation=True),
                SleepFrame(),
                UserStoppedSpeakingFrame(),
                SleepFrame(),
            ],
        )

        # The whole response, and only after the frame that confirmed it.
        assert [type(f) for f in self.response_frames(down)] == [
            LLMFullResponseStartFrame,
            LLMTextFrame,
            LLMFullResponseEndFrame,
        ]
        confirmed_at = next(
            i for i, f in enumerate(down) if isinstance(f, UserStoppedSpeakingFrame)
        )
        response_at = next(
            i for i, f in enumerate(down) if isinstance(f, LLMFullResponseStartFrame)
        )
        assert response_at > confirmed_at

    async def test_a_withdrawn_speculative_response_never_leaves_the_service(self):
        down, _ = await run_test(
            SpeculativeLLM(),
            frames_to_send=[
                self.context_frame(speculation=True),
                SleepFrame(),
                UserTurnResponseCancelFrame(),
                SleepFrame(),
            ],
        )

        assert self.response_frames(down) == []

    async def test_an_ordinary_response_is_not_held(self):
        down, _ = await run_test(
            SpeculativeLLM(),
            frames_to_send=[self.context_frame(), SleepFrame()],
        )

        assert [type(f) for f in self.response_frames(down)] == [
            LLMFullResponseStartFrame,
            LLMTextFrame,
            LLMFullResponseEndFrame,
        ]


class TestATurnOutlastingTheHoldIsStillAnswered(unittest.IsolatedAsyncioTestCase):
    """A hold that runs out must not cost the turn its reply.

    The bound exists so the bot is never left silent; giving up on the held
    response has to put the turn back on the ordinary path rather than leave the
    strategy waiting for a response the gate has already dropped.
    """

    @staticmethod
    def aggregator_and_llm(speculation_timeout: float):
        context = LLMContext()
        return (
            context,
            aggregator(context, speculation_timeout=speculation_timeout),
            SpeculativeLLM(),
        )

    async def test_a_matching_commit_after_the_hold_expires_runs_a_fresh_inference(self):
        context, user_aggregator, llm = self.aggregator_and_llm(0.2)

        down, _ = await run_test(
            Pipeline([user_aggregator, llm]),
            frames_to_send=[
                ProposedUserStartedSpeakingFrame(),
                SleepFrame(),
                eager("book a flight"),
                # Longer than the hold, so the gate gives up before the commit.
                SleepFrame(sleep=0.8),
                final("Book a flight."),
                SleepFrame(),
                ProposedUserStoppedSpeakingFrame(),
                SleepFrame(sleep=0.8),
            ],
        )

        # The turn is answered, and the context records the committed
        # transcript once rather than an unanswered user message.
        assert [f.text for f in down if isinstance(f, LLMTextFrame)] == ["Booking your flight."]
        assert context.messages == [{"role": "user", "content": "Book a flight."}]
        # Withdrawn where every other discard is withdrawn, so the gate drops
        # the held response rather than relying on a later one to supersede it.
        assert len([f for f in down if isinstance(f, UserTurnResponseCancelFrame)]) == 1

    async def test_a_hold_that_does_not_expire_is_released_as_before(self):
        context, user_aggregator, llm = self.aggregator_and_llm(5.0)

        down, _ = await run_test(
            Pipeline([user_aggregator, llm]),
            frames_to_send=[
                ProposedUserStartedSpeakingFrame(),
                SleepFrame(),
                eager("book a flight"),
                SleepFrame(),
                final("Book a flight."),
                SleepFrame(),
                ProposedUserStoppedSpeakingFrame(),
                SleepFrame(sleep=0.8),
            ],
        )

        assert [f.text for f in down if isinstance(f, LLMTextFrame)] == ["Booking your flight."]


class EchoLLM(LLMService):
    """Answers with whatever transcript it was handed, so stale answers are visible."""

    def __init__(self, **kwargs):
        super().__init__(settings=LLMSettings(model="test-model"), **kwargs)

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if not isinstance(frame, LLMContextFrame):
            await self.push_frame(frame, direction)
            return

        await self.push_frame(LLMFullResponseStartFrame())
        await self.push_frame(LLMTextFrame(f"ANSWER[{frame.context.messages[-1]['content']}]"))
        await self.push_frame(LLMFullResponseEndFrame())


class TestTheSpeculatedTurnPassesTheLLM(unittest.IsolatedAsyncioTestCase):
    async def test_the_turn_reaches_processors_after_the_llm_before_its_response(self):
        down, _ = await run_test(
            Pipeline([aggregator(LLMContext()), EchoLLM()]),
            frames_to_send=[
                ProposedUserStartedSpeakingFrame(),
                SleepFrame(),
                eager("book a flight"),
                SleepFrame(),
                final("book a flight"),
                SleepFrame(),
                ProposedUserStoppedSpeakingFrame(),
                SleepFrame(sleep=0.8),
            ],
        )

        order = [
            (type(f).__name__, getattr(f, "speculation", None))
            for f in down
            if isinstance(f, (LLMContextUserTurnFrame, LLMFullResponseStartFrame))
        ]
        assert order[:2] == [
            ("LLMContextUserTurnFrame", True),
            ("LLMFullResponseStartFrame", None),
        ]


class TestAWithdrawnResponseIsNeverSpoken(unittest.IsolatedAsyncioTestCase):
    """A withdrawal has to reach the gate before the turn end that follows it.

    Both travel from the strategy to the same gate. If the withdrawal took a
    slower route it would arrive second, and the turn end would release the very
    response the withdrawal was meant to discard.
    """

    async def test_a_mismatched_transcript_never_speaks_the_prediction(self):
        context = LLMContext()

        down, _ = await run_test(
            Pipeline([aggregator(context), EchoLLM()]),
            frames_to_send=[
                ProposedUserStartedSpeakingFrame(),
                SleepFrame(),
                eager("i want to cancel"),
                SleepFrame(),
                # The user carried on, so the committed transcript differs.
                final("i want to cancel, actually reschedule it"),
                SleepFrame(),
                ProposedUserStoppedSpeakingFrame(),
                SleepFrame(sleep=0.8),
            ],
        )

        # Only the committed transcript is answered — not the sentence the user
        # abandoned, and not both.
        assert [f.text for f in down if isinstance(f, LLMTextFrame)] == [
            "ANSWER[i want to cancel, actually reschedule it]"
        ]

        order = [
            type(f).__name__
            for f in down
            if isinstance(f, (UserTurnResponseCancelFrame, UserStoppedSpeakingFrame))
        ]
        assert order == ["UserTurnResponseCancelFrame", "UserStoppedSpeakingFrame"]


class StreamingToolCallLLM(LLMService):
    """LLM service whose completion streams for a while before calling a tool.

    Models the window the feature exists to exploit: the committed end of turn
    can land while the response is still being generated, before the call the
    response ends up making.
    """

    def __init__(self, *, stream_for: float, **kwargs):
        super().__init__(settings=LLMSettings(model="test-model"), **kwargs)
        self._stream_for = stream_for
        self.calls: list[str] = []
        self.register_function("book_flight", lambda params: self.calls.append(params.tool_call_id))

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if not isinstance(frame, LLMContextFrame):
            await self.push_frame(frame, direction)
            return

        await self.push_frame(LLMFullResponseStartFrame())
        await self.push_frame(LLMTextFrame("Let me check that."))
        # The turn can be confirmed anywhere in here.
        await asyncio.sleep(self._stream_for)
        await self.run_function_calls(
            [
                FunctionCallFromLLM(
                    function_name="book_flight",
                    tool_call_id="call-1",
                    arguments={},
                    context=frame.context,
                )
            ]
        )
        await self.push_frame(LLMFullResponseEndFrame())


class TestToolCallsAcrossTheConfirmation(unittest.IsolatedAsyncioTestCase):
    """A tool call is speculative only until the turn it answers is confirmed."""

    @staticmethod
    def context_frame(speculation: bool = False):
        context = LLMContext(messages=[{"role": "user", "content": "book a flight"}])
        return LLMContextFrame(context=context, speculation=speculation)

    @staticmethod
    def withdrawals(down, up):
        return [f for f in [*down, *up] if isinstance(f, UserTurnResponseCancelFrame)]

    async def test_a_turn_confirmed_mid_stream_lets_the_call_run(self):
        # The committed end of turn arrives while the response is still
        # generating, so by the time it reaches its tool call the response is
        # confirmed and the call is an ordinary one.
        llm = StreamingToolCallLLM(stream_for=0.4)

        down, up = await run_test(
            llm,
            frames_to_send=[
                self.context_frame(speculation=True),
                SleepFrame(sleep=0.15),
                UserStoppedSpeakingFrame(),
                SleepFrame(sleep=1.0),
            ],
        )

        assert llm.calls == ["call-1"]
        # The released response survives: nothing withdraws it, which is what
        # used to leave the bot speaking a preamble and then falling silent.
        assert [f.text for f in down if isinstance(f, LLMTextFrame)] == ["Let me check that."]
        assert self.withdrawals(down, up) == []

    async def test_a_confirmation_that_overtakes_the_inference_lets_the_call_run(self):
        # The confirmation is a system frame, so it can pass the context frame
        # that starts the inference it confirms.
        llm = StreamingToolCallLLM(stream_for=0.1)

        down, up = await run_test(
            llm,
            frames_to_send=[
                UserStoppedSpeakingFrame(),
                SleepFrame(),
                self.context_frame(speculation=True),
                SleepFrame(sleep=0.5),
            ],
        )

        assert llm.calls == ["call-1"]
        assert self.withdrawals(down, up) == []

    async def test_a_call_reached_before_the_turn_ends_is_withdrawn(self):
        # Still speculative: the tool must not run, and the withdrawal names the
        # speculation so the strategy re-runs on the committed transcript.
        llm = StreamingToolCallLLM(stream_for=0.05)

        down, up = await run_test(
            llm,
            frames_to_send=[self.context_frame(speculation=True), SleepFrame(sleep=0.8)],
        )

        assert llm.calls == []
        assert len(self.withdrawals(down, up)) == 2

    async def test_an_ordinary_inference_calls_its_tool(self):
        llm = StreamingToolCallLLM(stream_for=0.05)

        down, up = await run_test(
            llm,
            frames_to_send=[self.context_frame(), SleepFrame(sleep=0.8)],
        )

        assert llm.calls == ["call-1"]
        assert self.withdrawals(down, up) == []


if __name__ == "__main__":
    unittest.main()


class TestSpeechVoidsTheConfirmation(unittest.IsolatedAsyncioTestCase):
    """Speech after a confirmation voids the turn's answer, and the confirmation with it."""

    async def test_a_decision_after_speech_confirms_nothing(self):
        strategy = EagerUserTurnStopStrategy()
        await strategy.setup(frame_processor_setup(TaskManager()))
        decisions = []

        @strategy.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(strategy, params):
            decisions.append(params)

        await strategy.handle_user_turn_started()
        await strategy.process_frame(ProposedUserStartedSpeakingFrame())
        await strategy.process_frame(eager("Book a flight"))
        await strategy.process_frame(final("Book a flight"))
        await strategy.process_frame(ProposedUserStoppedSpeakingFrame())

        await strategy.process_frame(VADUserStartedSpeakingFrame())
        await strategy.process_frame(VADUserStoppedSpeakingFrame())

        self.assertEqual([d.confirms_speculation for d in decisions], [True, False])
        await strategy.cleanup()


class DelayedTurnEnd(FrameProcessor):
    """Holds the turn end on its way to the LLM for a moment, like a busy processor."""

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, UserStoppedSpeakingFrame) and direction == FrameDirection.DOWNSTREAM:
            await asyncio.sleep(0.01)
        await self.push_frame(frame, direction)


class ToolCallAfterTurnEndLLM(LLMService):
    """Starts a response, then calls a tool once the user turn has ended upstream."""

    def __init__(self, turn_ended: asyncio.Event):
        super().__init__(settings=LLMSettings())
        self.turn_ended = turn_ended
        self.inferences = 0
        self.tool_runs = 0
        self.register_function("lookup", self.lookup)

    async def lookup(self, params):
        self.tool_runs += 1
        await params.result_callback("ok")

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if not isinstance(frame, LLMContextFrame):
            await self.push_frame(frame, direction)
            return
        # The tool's result runs one more inference, which has nothing left to do.
        if self.tool_runs:
            return
        self.inferences += 1
        await self.push_frame(LLMFullResponseStartFrame())
        await self.turn_ended.wait()
        await self.run_function_calls(
            [
                FunctionCallFromLLM(
                    function_name="lookup",
                    tool_call_id=f"call-{self.inferences}",
                    arguments={},
                    context=frame.context,
                )
            ]
        )
        await self.push_frame(LLMFullResponseEndFrame())


class TestAToolCallReachedAfterTheTurnEnds(unittest.IsolatedAsyncioTestCase):
    async def test_a_confirmed_speculation_that_withdraws_itself_is_answered_again(self):
        # The turn ends and confirms the speculation, so no second inference is
        # started. The speculative response then reaches a tool call before the
        # turn end reaches the LLM, and the LLM withdraws it. The turn is over,
        # so its answer has to run again or the bot stays silent.
        turn_ended = asyncio.Event()
        context = LLMContext()
        user_aggregator = aggregator(context)
        llm = ToolCallAfterTurnEndLLM(turn_ended)

        @user_aggregator.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(*args):
            turn_ended.set()

        await run_test(
            Pipeline([user_aggregator, DelayedTurnEnd(), llm]),
            frames_to_send=[
                ProposedUserStartedSpeakingFrame(),
                SleepFrame(sleep=0.2),
                eager("book it"),
                SleepFrame(sleep=0.2),
                final("book it"),
                ProposedUserStoppedSpeakingFrame(),
                SleepFrame(sleep=1),
            ],
        )

        assert llm.tool_runs == 1
        assert llm.inferences == 2
        assert context.messages[0] == {"role": "user", "content": "book it"}
