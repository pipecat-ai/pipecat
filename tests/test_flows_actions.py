#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Test suite for ActionManager functionality.

This module tests the ActionManager class which handles execution of actions
during conversation flows. Tests cover:
- Built-in actions (TTS, end conversation)
- Custom action registration and execution
- Error handling and validation
- Action sequencing
- TTS service integration
- Frame queueing

The tests use unittest.IsolatedAsyncioTestCase for async support and include
mocked dependencies for PipelineTask.
"""

import asyncio
import unittest
import warnings
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from pipecat.flows.actions import ActionManager
from pipecat.flows.exceptions import ActionError, FlowError
from pipecat.flows.manager import FlowManager
from pipecat.frames.frames import Frame, InterruptionFrame, TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker, WorkerParams
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.flows_test_helpers import (
    assert_end_frame_queued,
    assert_tts_speak_frames_queued,
    get_queued_tts_speak_frames,
    make_mock_worker,
)


class TestActionManager(unittest.IsolatedAsyncioTestCase):
    """Test suite for ActionManager class.

    Tests functionality of ActionManager including:
    - Built-in action handlers:
        - TTS speech synthesis
        - Conversation ending
    - Custom action registration
    - Action execution sequencing
    - Error handling:
        - Missing TTS service
        - Invalid actions
        - Failed handlers
    - Multiple action execution
    - Frame queueing validation

    Each test uses mocked dependencies to verify:
    - Correct frame generation
    - Proper service calls
    - Error handling behavior
    - Action sequencing
    """

    def setUp(self):
        """Set up test fixtures before each test.

        Creates:
        - Mock PipelineTask for frame queueing
        - ActionManager instance with mocked dependencies
        """
        self.mock_worker = make_mock_worker()
        self.mock_flow_manager = AsyncMock()
        self.action_manager = ActionManager(self.mock_worker, self.mock_flow_manager)

    async def run_custom_actions(self, handlers: dict[str, Any], actions: list[dict]):
        """Register handlers on a FlowManager and run actions as a node's pre-actions.

        Returns the FlowManager, which the handlers receive.
        """
        flow_manager = FlowManager(
            worker=self.mock_worker, llm=MagicMock(), context_aggregator=MagicMock()
        )
        for action_type, handler in handlers.items():
            flow_manager.register_action(action_type, handler)
        await flow_manager.initialize()
        await flow_manager.set_node_from_config({"task_messages": [], "pre_actions": actions})
        return flow_manager

    async def test_ongoing_actions_finished_event_set_at_init(self):
        """The ``_ongoing_actions_finished_event`` must be SET at init.

        Invariant: the event indicates "no ongoing actions still running".
        Right after ``__init__`` there are zero ongoing actions
        (``_ongoing_actions_count == 0``), so the event must be set.
        Otherwise ``await event.wait()`` before the first ``_enqueue_action``
        call would block indefinitely.
        """
        self.assertEqual(self.action_manager._ongoing_actions_count, 0)
        self.assertTrue(
            self.action_manager._ongoing_actions_finished_event.is_set(),
            "_ongoing_actions_finished_event must be SET when count == 0, "
            "including at construction time — the invariant is "
            "'count == 0 ↔ event set'.",
        )

    async def test_tts_action(self):
        """Test basic TTS action execution."""
        action = {"type": "tts_say", "text": "Hello"}
        await self.action_manager.execute_actions([action])
        assert_tts_speak_frames_queued(self.mock_worker, ["Hello"])

    async def test_end_conversation_action(self):
        """Test basic end conversation action."""
        action = {"type": "end_conversation"}
        await self.action_manager.execute_actions([action])

        # Verify EndFrame was queued
        assert_end_frame_queued(self.mock_worker)

    async def test_end_conversation_with_goodbye(self):
        """Test end conversation action with goodbye message."""
        action = {"type": "end_conversation", "text": "Goodbye!"}
        await self.action_manager.execute_actions([action])

        # Verify TTSSpeakFrame
        assert_tts_speak_frames_queued(self.mock_worker, ["Goodbye!"])

        # Verify EndFrame
        assert_end_frame_queued(self.mock_worker)

    async def test_tts_action_append_text_to_context(self):
        """Test that tts_say maps append_text_to_context onto the TTSSpeakFrame."""
        # Explicitly True
        await self.action_manager.execute_actions(
            [{"type": "tts_say", "text": "Hello", "append_text_to_context": True}]
        )
        frames = get_queued_tts_speak_frames(self.mock_worker)
        self.assertEqual(len(frames), 1)
        self.assertIs(frames[0].append_to_context, True)

        # Explicitly False
        self.mock_worker.queue_frame.reset_mock()
        await self.action_manager.execute_actions(
            [{"type": "tts_say", "text": "Hello", "append_text_to_context": False}]
        )
        frames = get_queued_tts_speak_frames(self.mock_worker)
        self.assertEqual(len(frames), 1)
        self.assertIs(frames[0].append_to_context, False)

        # Omitted: Flows applies its own default of True (and never passes None,
        # so no append_to_context deprecation warning fires).
        self.mock_worker.queue_frame.reset_mock()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            await self.action_manager.execute_actions([{"type": "tts_say", "text": "Hello"}])
        frames = get_queued_tts_speak_frames(self.mock_worker)
        self.assertEqual(len(frames), 1)
        self.assertIs(frames[0].append_to_context, True)
        self.assertEqual(
            [w for w in caught if "append_to_context" in str(w.message)],
            [],
            "Flows must not pass None to TTSSpeakFrame",
        )

    async def test_end_conversation_append_text_to_context(self):
        """Test that end_conversation maps append_text_to_context onto its goodbye frame."""
        # Explicitly False
        await self.action_manager.execute_actions(
            [{"type": "end_conversation", "text": "Goodbye!", "append_text_to_context": False}]
        )
        frames = get_queued_tts_speak_frames(self.mock_worker)
        self.assertEqual(len(frames), 1)
        self.assertIs(frames[0].append_to_context, False)
        assert_end_frame_queued(self.mock_worker)

        # Explicitly True
        self.mock_worker.queue_frame.reset_mock()
        await self.action_manager.execute_actions(
            [{"type": "end_conversation", "text": "Goodbye!", "append_text_to_context": True}]
        )
        frames = get_queued_tts_speak_frames(self.mock_worker)
        self.assertEqual(len(frames), 1)
        self.assertIs(frames[0].append_to_context, True)

        # Omitted: Flows applies its own default of True (and never passes None,
        # so no append_to_context deprecation warning fires).
        self.mock_worker.queue_frame.reset_mock()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            await self.action_manager.execute_actions(
                [{"type": "end_conversation", "text": "Goodbye!"}]
            )
        frames = get_queued_tts_speak_frames(self.mock_worker)
        self.assertEqual(len(frames), 1)
        self.assertIs(frames[0].append_to_context, True)
        self.assertEqual(
            [w for w in caught if "append_to_context" in str(w.message)],
            [],
            "Flows must not pass None to TTSSpeakFrame",
        )

    async def test_function_actions(self):
        """Test executing function actions."""
        results = []

        async def first_function(action, flow_manager):
            results.append("first_start")
            await asyncio.sleep(0.25)
            results.append("first_end")

        async def second_function(action, flow_manager):
            results.append("second_start")
            results.append("second_end")

        actions = [
            {"type": "function", "handler": first_function},
            {"type": "function", "handler": second_function},
        ]

        await self.action_manager.execute_actions(actions)

        # Validate the order
        self.assertEqual(
            results,
            ["first_start", "first_end", "second_start", "second_end"],
        )

    async def test_action_handler_signatures(self):
        """Test both legacy and modern action handler signatures."""

        calls = []

        # Legacy single-parameter handler
        async def legacy_handler(action: dict):
            calls.append(("legacy", action["data"], None))

        # Modern two-parameter handler
        async def modern_handler(action: dict, flow_manager: Any):
            calls.append(("modern", action["data"], flow_manager))

        flow_manager = await self.run_custom_actions(
            {"legacy": legacy_handler, "modern": modern_handler},
            [{"type": "legacy", "data": "legacy"}, {"type": "modern", "data": "modern"}],
        )

        self.assertEqual(calls, [("legacy", "legacy", None), ("modern", "modern", flow_manager)])

    async def test_builtin_actions_emit_no_deprecation_warning(self):
        """Test that the built-in actions raise no deprecation warning."""

        async def handler(action: dict, flow_manager: Any):
            pass

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            await self.action_manager.execute_actions(
                [
                    {"type": "tts_say", "text": "Hello"},
                    {"type": "function", "handler": handler},
                    {"type": "end_conversation"},
                ]
            )
        self.assertEqual(
            [str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)], []
        )

    async def test_callable_instance_handler_is_awaited(self):
        """An object with an async __call__ runs, instead of its coroutine being dropped."""
        calls = []

        class Handler:
            async def __call__(self, action: dict, flow_manager: Any) -> None:
                calls.append(action)

        await self.run_custom_actions(
            {"instance": Handler()}, [{"type": "instance", "data": "instance"}]
        )

        self.assertEqual(calls, [{"type": "instance", "data": "instance"}])

    async def test_sync_wrapper_returning_coroutine_is_awaited(self):
        """A sync wrapper that returns a coroutine runs, instead of returning it unawaited."""
        calls = []

        async def handler(action: dict, flow_manager: Any) -> None:
            calls.append(action)

        def wrapper(*args: Any, **kwargs: Any):
            return handler(*args, **kwargs)

        await self.run_custom_actions(
            {"wrapped": wrapper}, [{"type": "wrapped", "data": "wrapped"}]
        )

        self.assertEqual(calls, [{"type": "wrapped", "data": "wrapped"}])

    async def test_invalid_action(self):
        """Test handling invalid actions."""
        # Test missing type
        with self.assertRaises(ActionError) as context:
            await self.action_manager.execute_actions([{}])
        self.assertIn("missing required 'type' field", str(context.exception))

        # Test unknown action type
        with self.assertRaises(ActionError) as context:
            await self.action_manager.execute_actions([{"type": "invalid"}])
        self.assertIn("No handler registered", str(context.exception))

    async def test_multiple_actions(self):
        """Test executing multiple actions in sequence."""
        actions = [
            {"type": "tts_say", "text": "First"},
            {"type": "tts_say", "text": "Second"},
        ]
        await self.action_manager.execute_actions(actions)

        # Verify TTS was called twice in correct order
        assert_tts_speak_frames_queued(self.mock_worker, ["First", "Second"])

    def test_register_invalid_handler(self):
        """Test registering invalid action handlers."""
        flow_manager = FlowManager(
            worker=self.mock_worker, llm=MagicMock(), context_aggregator=MagicMock()
        )

        # Test non-callable handler
        with self.assertRaises(ValueError) as context:
            flow_manager.register_action("invalid", "not_callable")
        self.assertIn("must be callable", str(context.exception))

        # Test None handler
        with self.assertRaises(ValueError) as context:
            flow_manager.register_action("invalid", None)
        self.assertIn("must be callable", str(context.exception))

    async def test_none_or_empty_actions(self):
        """Test handling None or empty action lists."""
        # Test None actions
        await self.action_manager.execute_actions(None)
        self.mock_worker.queue_frame.assert_not_called()

        # Test empty list
        await self.action_manager.execute_actions([])
        self.mock_worker.queue_frame.assert_not_called()

    @patch("loguru.logger.error")
    async def test_action_error_handling(self, mock_logger):
        """Test error handling during action execution."""
        # Configure worker mock to raise an error
        self.mock_worker.queue_frame = AsyncMock(side_effect=Exception("Frame error"))

        action = {"type": "tts_say", "text": "Hello"}
        await self.action_manager.execute_actions([action])

        # Verify error was logged
        mock_logger.assert_called_with("TTS error: Frame error")

    async def test_action_execution_error_handling(self):
        """Test error handling during action execution."""
        action_manager = ActionManager(self.mock_worker, self.mock_flow_manager)

        # Test action with missing handler
        with self.assertRaises(ActionError):
            await action_manager.execute_actions([{"type": "nonexistent_action"}])

        # Test action handler that raises an exception
        async def failing_handler(action):
            raise Exception("Handler error")

        with self.assertRaises(FlowError) as context:
            await self.run_custom_actions(
                {"failing_action": failing_handler}, [{"type": "failing_action"}]
            )
        self.assertIsInstance(context.exception.__cause__, ActionError)


class HoldingSpeaker(FrameProcessor):
    """Holds each TTSSpeakFrame, as a TTS service does while synthesizing it."""

    def __init__(self):
        super().__init__()
        self.speaking = asyncio.Event()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TTSSpeakFrame):
            self.speaking.set()
            await asyncio.sleep(10)
        await self.push_frame(frame, direction)


class TestActionManagerInterruptions(unittest.IsolatedAsyncioTestCase):
    """ActionManager on a running pipeline, where an interruption flushes queued frames."""

    async def asyncSetUp(self):
        self.speaker = HoldingSpeaker()
        self.worker = PipelineWorker(Pipeline([self.speaker]), cancel_on_idle_timeout=False)
        self.action_manager = ActionManager(self.worker, AsyncMock())
        self.worker_task = asyncio.create_task(
            self.worker.run(WorkerParams(task_manager=TaskManager()))
        )

    async def asyncTearDown(self):
        await self.worker.cancel()
        await asyncio.wait_for(self.worker_task, timeout=5.0)

    async def _interrupt_while_speaking(self):
        await asyncio.wait_for(self.speaker.speaking.wait(), timeout=1.0)
        await self.worker.queue_frame(InterruptionFrame())

    async def test_tts_action_finishes_when_interrupted(self):
        """An interrupted tts_say still ends, so execute_actions() returns."""
        actions = asyncio.create_task(
            self.action_manager.execute_actions([{"type": "tts_say", "text": "Hello"}])
        )
        await self._interrupt_while_speaking()

        await asyncio.wait_for(actions, timeout=1.0)

    async def test_function_action_runs_when_interrupted(self):
        """A function action queued behind interrupted speech still runs and ends."""
        ran = asyncio.Event()

        async def handler(action, flow_manager):
            ran.set()

        actions = asyncio.create_task(
            self.action_manager.execute_actions(
                [
                    {"type": "tts_say", "text": "Hello"},
                    {"type": "function", "handler": handler},
                ]
            )
        )
        await self._interrupt_while_speaking()

        await asyncio.wait_for(actions, timeout=1.0)
        self.assertTrue(ran.is_set())

    async def test_function_action_finishes_when_handler_raises(self):
        """A function action whose handler raises still ends."""

        async def handler(action, flow_manager):
            raise RuntimeError("handler failed")

        await asyncio.wait_for(
            self.action_manager.execute_actions([{"type": "function", "handler": handler}]),
            timeout=1.0,
        )
