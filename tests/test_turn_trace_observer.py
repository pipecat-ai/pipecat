#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import threading
import unittest

try:
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult

    HAS_OPENTELEMETRY = True
except ImportError:
    HAS_OPENTELEMETRY = False

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import FramePushed
from pipecat.observers.turn_tracking_observer import TurnTrackingObserver
from pipecat.observers.user_bot_latency_observer import (
    LatencyBreakdown,
    TextAggregationBreakdownMetrics,
    UserBotLatencyObserver,
)
from pipecat.processors.filters.identity_filter import IdentityFilter
from pipecat.processors.frame_processor import FrameDirection
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.utils.tracing.tracing_context import TracingContext
from pipecat.utils.tracing.turn_trace_observer import TurnTraceObserver

if HAS_OPENTELEMETRY:

    class _InMemorySpanExporter(SpanExporter):
        """Simple in-memory span exporter for testing."""

        def __init__(self):
            """Initialize the exporter."""
            self._spans = []
            self._lock = threading.Lock()

        def export(self, spans):
            """Export spans to memory."""
            with self._lock:
                self._spans.extend(spans)
            return SpanExportResult.SUCCESS

        def get_finished_spans(self):
            """Return collected spans."""
            with self._lock:
                return list(self._spans)

        def clear(self):
            """Clear collected spans."""
            with self._lock:
                self._spans.clear()

    _exporter: "_InMemorySpanExporter | None" = None

    def _install_exporter() -> "_InMemorySpanExporter":
        """Export the spans of the global tracer provider to memory."""
        global _exporter
        if _exporter is not None:
            return _exporter
        _exporter = _InMemorySpanExporter()
        processor = SimpleSpanProcessor(_exporter)
        existing = trace.get_tracer_provider()
        if isinstance(existing, TracerProvider):
            existing.add_span_processor(processor)
        else:
            provider = TracerProvider()
            provider.add_span_processor(processor)
            trace.set_tracer_provider(provider)
        return _exporter


@unittest.skipUnless(HAS_OPENTELEMETRY, "opentelemetry not installed")
class TestTurnTraceObserver(unittest.IsolatedAsyncioTestCase):
    """Tests for TurnTraceObserver."""

    def setUp(self):
        """Collect the spans this test finishes."""
        self._exporter = _install_exporter()
        self._exporter.clear()

    def _create_observers(self, conversation_id=None, tracing_context=None):
        """Create a standard set of turn/trace observers.

        Args:
            conversation_id: Optional conversation ID.
            tracing_context: Optional TracingContext instance.

        Returns:
            Tuple of (trace_observer, observers), where observers are all the
            observers run_test needs.
        """
        tracing_context = tracing_context or TracingContext()
        turn_tracker = TurnTrackingObserver(turn_end_timeout_secs=0.2)
        latency_tracker = UserBotLatencyObserver()
        trace_observer = TurnTraceObserver(
            turn_tracker,
            latency_tracker=latency_tracker,
            conversation_id=conversation_id,
            tracing_context=tracing_context,
        )
        return trace_observer, [turn_tracker, latency_tracker, trace_observer]

    def _get_spans_by_name(self, name):
        """Return finished spans with the given name."""
        return [s for s in self._exporter.get_finished_spans() if s.name == name]

    async def test_conversation_span_created_on_start_frame(self):
        """Test that a conversation span is created when StartFrame is observed."""
        trace_observer, observers = self._create_observers(conversation_id="test-conv")
        processor = IdentityFilter()

        frames_to_send = [
            UserStartedSpeakingFrame(),
            UserStoppedSpeakingFrame(),
            BotStartedSpeakingFrame(),
            BotStoppedSpeakingFrame(),
            SleepFrame(sleep=0.4),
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
            observers=observers,
        )

        # End conversation to flush the conversation span (normally done by PipelineWorker._cleanup)
        trace_observer.end_conversation_tracing()

        conv_spans = self._get_spans_by_name("conversation")
        self.assertEqual(len(conv_spans), 1)
        self.assertEqual(conv_spans[0].attributes["conversation.id"], "test-conv")
        self.assertEqual(conv_spans[0].attributes["conversation.type"], "voice")

    async def test_turn_spans_created_for_each_turn(self):
        """Test that a turn span is created for each conversation turn."""
        trace_observer, observers = self._create_observers()
        processor = IdentityFilter()

        frames_to_send = [
            # Turn 1
            UserStartedSpeakingFrame(),
            UserStoppedSpeakingFrame(),
            BotStartedSpeakingFrame(),
            BotStoppedSpeakingFrame(),
            SleepFrame(sleep=0.05),
            # Turn 2
            UserStartedSpeakingFrame(),
            UserStoppedSpeakingFrame(),
            BotStartedSpeakingFrame(),
            BotStoppedSpeakingFrame(),
            SleepFrame(sleep=0.4),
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
            observers=observers,
        )

        turn_spans = self._get_spans_by_name("turn")
        self.assertEqual(len(turn_spans), 2)
        turn_numbers = {s.attributes["turn.number"] for s in turn_spans}
        self.assertEqual(turn_numbers, {1, 2})

    async def test_turn_spans_are_children_of_conversation(self):
        """Test that turn spans are parented under the conversation span."""
        trace_observer, observers = self._create_observers()
        processor = IdentityFilter()

        frames_to_send = [
            UserStartedSpeakingFrame(),
            UserStoppedSpeakingFrame(),
            BotStartedSpeakingFrame(),
            BotStoppedSpeakingFrame(),
            SleepFrame(sleep=0.4),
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
            observers=observers,
        )

        # End conversation to flush the conversation span
        trace_observer.end_conversation_tracing()

        conv_spans = self._get_spans_by_name("conversation")
        turn_spans = self._get_spans_by_name("turn")
        self.assertEqual(len(conv_spans), 1)
        self.assertEqual(len(turn_spans), 1)

        # Turn span's parent should be the conversation span
        conv_span_id = conv_spans[0].context.span_id
        turn_parent_id = turn_spans[0].parent.span_id
        self.assertEqual(turn_parent_id, conv_span_id)

    async def test_interrupted_turn_marked(self):
        """Test that an interrupted turn span has was_interrupted=True."""
        trace_observer, observers = self._create_observers()
        processor = IdentityFilter()

        frames_to_send = [
            UserStartedSpeakingFrame(),
            UserStoppedSpeakingFrame(),
            BotStartedSpeakingFrame(),
            # User interrupts
            UserStartedSpeakingFrame(),
            SleepFrame(sleep=0.4),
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
            observers=observers,
        )

        # End conversation to flush remaining spans
        trace_observer.end_conversation_tracing()

        turn_spans = self._get_spans_by_name("turn")
        self.assertGreaterEqual(len(turn_spans), 1)
        # First turn should be interrupted
        interrupted_turns = [s for s in turn_spans if s.attributes.get("turn.was_interrupted")]
        self.assertGreaterEqual(len(interrupted_turns), 1)

    async def test_tracing_context_updated_during_turn(self):
        """Test that TracingContext is populated during a turn and cleared after."""
        tracing_ctx = TracingContext()
        trace_observer, observers = self._create_observers(tracing_context=tracing_ctx)
        processor = IdentityFilter()

        frames_to_send = [
            UserStartedSpeakingFrame(),
            UserStoppedSpeakingFrame(),
            BotStartedSpeakingFrame(),
            BotStoppedSpeakingFrame(),
            SleepFrame(sleep=0.4),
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
            observers=observers,
        )

        # After the turn ends, turn context should be cleared
        self.assertIsNone(tracing_ctx.get_turn_context())

    async def test_tracing_context_cleared_after_conversation_end(self):
        """Test that TracingContext is cleared when conversation tracing ends."""
        tracing_ctx = TracingContext()
        trace_observer, observers = self._create_observers(tracing_context=tracing_ctx)
        processor = IdentityFilter()

        frames_to_send = [
            UserStartedSpeakingFrame(),
            UserStoppedSpeakingFrame(),
            BotStartedSpeakingFrame(),
            BotStoppedSpeakingFrame(),
            SleepFrame(sleep=0.4),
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
            observers=observers,
        )

        # Manually end conversation tracing (as PipelineWorker._cleanup does)
        trace_observer.end_conversation_tracing()

        self.assertIsNone(tracing_ctx.get_conversation_context())
        self.assertIsNone(tracing_ctx.get_turn_context())
        self.assertIsNone(tracing_ctx.conversation_id)

    async def test_additional_span_attributes(self):
        """Test that additional span attributes are added to the conversation span."""
        extra_attrs = {"deployment.id": "abc-123", "customer.tier": "premium"}
        tracing_ctx = TracingContext()
        turn_tracker = TurnTrackingObserver(turn_end_timeout_secs=0.2)
        latency_tracker = UserBotLatencyObserver()
        trace_observer = TurnTraceObserver(
            turn_tracker,
            latency_tracker=latency_tracker,
            additional_span_attributes=extra_attrs,
            tracing_context=tracing_ctx,
        )
        processor = IdentityFilter()

        frames_to_send = [
            UserStartedSpeakingFrame(),
            UserStoppedSpeakingFrame(),
            BotStartedSpeakingFrame(),
            BotStoppedSpeakingFrame(),
            SleepFrame(sleep=0.4),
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
            observers=[turn_tracker, latency_tracker, trace_observer],
        )

        # End conversation to flush the conversation span
        trace_observer.end_conversation_tracing()

        conv_spans = self._get_spans_by_name("conversation")
        self.assertEqual(len(conv_spans), 1)
        self.assertEqual(conv_spans[0].attributes["deployment.id"], "abc-123")
        self.assertEqual(conv_spans[0].attributes["customer.tier"], "premium")

    async def test_concurrent_pipelines_are_isolated(self):
        """Test that two pipelines with separate TracingContexts don't interfere."""
        tracing_ctx_a = TracingContext()
        tracing_ctx_b = TracingContext()

        trace_observer_a, observers_a = self._create_observers(
            conversation_id="conv-a", tracing_context=tracing_ctx_a
        )
        trace_observer_b, observers_b = self._create_observers(
            conversation_id="conv-b", tracing_context=tracing_ctx_b
        )

        processor_a = IdentityFilter()
        processor_b = IdentityFilter()

        frames = [
            UserStartedSpeakingFrame(),
            UserStoppedSpeakingFrame(),
            BotStartedSpeakingFrame(),
            BotStoppedSpeakingFrame(),
            SleepFrame(sleep=0.4),
        ]

        expected = [
            UserStartedSpeakingFrame,
            UserStoppedSpeakingFrame,
            BotStartedSpeakingFrame,
            BotStoppedSpeakingFrame,
        ]

        # Run both pipelines concurrently
        await asyncio.gather(
            run_test(
                processor_a,
                frames_to_send=frames,
                expected_down_frames=expected,
                observers=observers_a,
            ),
            run_test(
                processor_b,
                frames_to_send=frames,
                expected_down_frames=expected,
                observers=observers_b,
            ),
        )

        # End both conversations to flush spans
        trace_observer_a.end_conversation_tracing()
        trace_observer_b.end_conversation_tracing()

        # Each TracingContext should have its own conversation ID
        conv_spans = self._get_spans_by_name("conversation")
        conv_ids = {s.attributes["conversation.id"] for s in conv_spans}
        self.assertEqual(conv_ids, {"conv-a", "conv-b"})

        # Turn spans should be children of their own conversation span, not cross-linked
        turn_spans = self._get_spans_by_name("turn")
        conv_span_map = {s.context.span_id: s.attributes["conversation.id"] for s in conv_spans}
        for turn_span in turn_spans:
            parent_id = turn_span.parent.span_id
            turn_conv_id = turn_span.attributes["conversation.id"]
            parent_conv_id = conv_span_map[parent_id]
            self.assertEqual(
                turn_conv_id,
                parent_conv_id,
                f"Turn span for {turn_conv_id} parented under {parent_conv_id}",
            )

    async def test_end_conversation_closes_active_turn(self):
        """Test that end_conversation_tracing closes any active turn span."""
        tracing_ctx = TracingContext()
        trace_observer, (turn_tracker, _, _) = self._create_observers(tracing_context=tracing_ctx)
        processor = IdentityFilter()

        # Start the conversation and a turn the user never finishes.
        trace_observer.start_conversation_tracing("conv-end-test")
        await turn_tracker.on_push_frame(
            FramePushed(
                source=processor,
                destination=processor,
                frame=UserStartedSpeakingFrame(),
                direction=FrameDirection.DOWNSTREAM,
                timestamp=0,
            )
        )
        await asyncio.sleep(0.05)

        self.assertIsNotNone(trace_observer.get_current_turn_context())
        self.assertIsNotNone(tracing_ctx.get_conversation_context())

        # End conversation — should close both turn and conversation
        trace_observer.end_conversation_tracing()

        self.assertIsNone(trace_observer.get_current_turn_context())
        self.assertIsNone(tracing_ctx.get_conversation_context())

        # Check span attributes
        turn_spans = self._get_spans_by_name("turn")
        self.assertEqual(len(turn_spans), 1)
        self.assertTrue(turn_spans[0].attributes["turn.was_interrupted"])
        self.assertTrue(turn_spans[0].attributes["turn.ended_by_conversation_end"])
        self.assertEqual(len(self._get_spans_by_name("conversation")), 1)

    async def test_conversation_id_auto_generated(self):
        """Test that a conversation ID is auto-generated when none is provided."""
        trace_observer, observers = self._create_observers(conversation_id=None)
        processor = IdentityFilter()

        frames_to_send = [
            UserStartedSpeakingFrame(),
            UserStoppedSpeakingFrame(),
            BotStartedSpeakingFrame(),
            BotStoppedSpeakingFrame(),
            SleepFrame(sleep=0.4),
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
            observers=observers,
        )

        # End conversation to flush the conversation span
        trace_observer.end_conversation_tracing()

        conv_spans = self._get_spans_by_name("conversation")
        self.assertEqual(len(conv_spans), 1)
        # Should have an auto-generated UUID as conversation.id
        conv_id = conv_spans[0].attributes["conversation.id"]
        self.assertIsNotNone(conv_id)
        self.assertGreater(len(conv_id), 0)

    async def test_text_aggregation_on_turn_span(self):
        """Test that text aggregation is added to the turn span."""
        _, _, trace_observer, _ = self._create_observers()

        trace_observer.start_conversation_tracing("test-conv")
        await trace_observer._handle_turn_started(1)

        breakdown = LatencyBreakdown(
            text_aggregation=TextAggregationBreakdownMetrics(
                processor="CartesiaTTSService#0",
                start_time=1000.0,
                duration_secs=0.119,
            )
        )
        await trace_observer._handle_latency_breakdown(breakdown)
        await trace_observer._handle_turn_ended(1, duration=2.0, was_interrupted=False)

        trace_observer.end_conversation_tracing()

        turn_spans = self._get_spans_by_name("turn")
        self.assertEqual(len(turn_spans), 1)
        self.assertIn("turn.text_aggregation_seconds", turn_spans[0].attributes)
        self.assertAlmostEqual(
            turn_spans[0].attributes["turn.text_aggregation_seconds"], 0.119, places=3
        )

    async def test_no_text_aggregation_when_absent(self):
        """Test that text aggregation is omitted when not in the breakdown."""
        _, _, trace_observer, _ = self._create_observers()

        trace_observer.start_conversation_tracing("test-conv")
        await trace_observer._handle_turn_started(1)

        breakdown = LatencyBreakdown()
        await trace_observer._handle_latency_breakdown(breakdown)
        await trace_observer._handle_turn_ended(1, duration=1.0, was_interrupted=False)

        trace_observer.end_conversation_tracing()

        turn_spans = self._get_spans_by_name("turn")
        self.assertEqual(len(turn_spans), 1)
        self.assertNotIn("turn.text_aggregation_seconds", turn_spans[0].attributes)

    async def test_user_turn_seconds_on_turn_span(self):
        """Test that user turn duration is added to the turn span."""
        _, _, trace_observer, _ = self._create_observers()

        trace_observer.start_conversation_tracing("test-conv")
        await trace_observer._handle_turn_started(1)

        breakdown = LatencyBreakdown(user_turn_secs=0.321)
        await trace_observer._handle_latency_breakdown(breakdown)
        await trace_observer._handle_turn_ended(1, duration=2.0, was_interrupted=False)

        trace_observer.end_conversation_tracing()

        turn_spans = self._get_spans_by_name("turn")
        self.assertEqual(len(turn_spans), 1)
        self.assertIn("turn.user_turn_seconds", turn_spans[0].attributes)
        self.assertAlmostEqual(turn_spans[0].attributes["turn.user_turn_seconds"], 0.321, places=3)

    async def test_no_user_turn_seconds_when_absent(self):
        """Test that user turn duration is omitted when not in the breakdown."""
        _, _, trace_observer, _ = self._create_observers()

        trace_observer.start_conversation_tracing("test-conv")
        await trace_observer._handle_turn_started(1)

        breakdown = LatencyBreakdown()
        await trace_observer._handle_latency_breakdown(breakdown)
        await trace_observer._handle_turn_ended(1, duration=1.0, was_interrupted=False)

        trace_observer.end_conversation_tracing()

        turn_spans = self._get_spans_by_name("turn")
        self.assertEqual(len(turn_spans), 1)
        self.assertNotIn("turn.user_turn_seconds", turn_spans[0].attributes)


if __name__ == "__main__":
    unittest.main()
