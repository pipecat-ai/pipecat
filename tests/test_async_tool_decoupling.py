#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Offline tests for decoupling background tool execution from cancel_on_interruption."""

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, PropertyMock, patch

from pipecat.adapters.llm.schemas.direct_function import tool_options
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.flows.manager import FlowManager, NodeConfig
from pipecat.flows.types import (
    FlowArgs,
    FlowsDirectFunctionWrapper,
    FlowsFunctionSchema,
    flows_tool_options,
)
from pipecat.frames.frames import (
    BackgroundWorkFinishedFrame,
    BackgroundWorkStartedFrame,
    Frame,
    FunctionCallCancelFrame,
    FunctionCallFromLLM,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallResultProperties,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
)
from pipecat.observers.base_observer import FramePushed
from pipecat.observers.function_call_observer import FunctionCallEventKind, FunctionCallObserver
from pipecat.pipeline.llm_switcher import LLMSwitcher
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators import async_tool_messages
from pipecat.processors.aggregators.async_tool_messages import ASYNC_TOOL_INSTRUCTIONS
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
)
from pipecat.processors.filters.identity_filter import IdentityFilter
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.base_llm_extension import LLMExtensionTool
from pipecat.services.llm_service import (
    FunctionCallParams,
    FunctionCallRegistryItem,
    LLMService,
)
from pipecat.services.settings import LLMSettings
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.utils.async_tool_cancellation import cancel_tool_name
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.workers.llm.llm_worker import LLMWorker
from pipecat.workers.llm.tool_decorator import tool
from tests.flows_test_helpers import get_advertised_tools, make_mock_worker
from tests.frame_processor_helpers import frame_processor_setup


class _StubLLMService(LLMService):
    """Minimal offline LLMService for testing function-call option resolution and execution."""

    def __init__(self, *, system_instruction: str | None = None, **kwargs):
        settings = LLMSettings(
            model="test-model",
            system_instruction=system_instruction,
            temperature=None,
            max_tokens=None,
            top_p=None,
            top_k=None,
            frequency_penalty=None,
            presence_penalty=None,
            seed=None,
            filter_incomplete_user_turns=None,
            user_turn_completion_config=None,
        )
        super().__init__(settings=settings, **kwargs)
        self._setup = frame_processor_setup(
            pipeline_worker=SimpleNamespace(app_resources=None, worker_runner=None)
        )


class _ScriptedToolLLMService(LLMService):
    """Offline LLMService that invokes a scripted batch of tool calls on the first context frame."""

    def __init__(
        self,
        calls: list[tuple[str, str, dict]],
        *,
        run_in_parallel: bool = True,
        **kwargs,
    ):
        settings = LLMSettings(
            model="test-model",
            system_instruction=kwargs.pop("system_instruction", None),
            temperature=None,
            max_tokens=None,
            top_p=None,
            top_k=None,
            frequency_penalty=None,
            presence_penalty=None,
            seed=None,
            filter_incomplete_user_turns=None,
            user_turn_completion_config=None,
        )
        super().__init__(settings=settings, run_in_parallel=run_in_parallel, **kwargs)
        self._scripted_calls = calls
        self._invoked = False
        self.inference_contexts: list[list] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame):
            self.inference_contexts.append(list(frame.context.get_messages()))
            await self.push_frame(LLMFullResponseStartFrame())
            if not self._invoked and self._scripted_calls:
                self._invoked = True
                await self.run_function_calls(
                    [
                        FunctionCallFromLLM(
                            function_name=name,
                            tool_call_id=call_id,
                            arguments=args,
                            context=frame.context,
                        )
                        for name, call_id, args in self._scripted_calls
                    ]
                )
            await self.push_frame(LLMFullResponseEndFrame())
        else:
            await self.push_frame(frame, direction)


class TestOptionResolutionAndBackwardCompatibility(unittest.IsolatedAsyncioTestCase):
    """Verify defaults, precedence, and backward compatibility of run_in_background."""

    def test_in_progress_frame_derives_run_in_background_from_cancel_on_interruption(self):
        default_frame = FunctionCallInProgressFrame(
            function_name="fn", tool_call_id="1", arguments={}
        )
        self.assertFalse(default_frame.cancel_on_interruption)
        self.assertTrue(default_frame.run_in_background)

        sync_frame = FunctionCallInProgressFrame(
            function_name="fn",
            tool_call_id="2",
            arguments={},
            cancel_on_interruption=True,
        )
        self.assertFalse(sync_frame.run_in_background)

        protected_sync_frame = FunctionCallInProgressFrame(
            function_name="fn",
            tool_call_id="3",
            arguments={},
            cancel_on_interruption=False,
            run_in_background=False,
        )
        self.assertFalse(protected_sync_frame.cancel_on_interruption)
        self.assertFalse(protected_sync_frame.run_in_background)

        interruptible_bg_frame = FunctionCallInProgressFrame(
            function_name="fn",
            tool_call_id="4",
            arguments={},
            cancel_on_interruption=True,
            run_in_background=True,
        )
        self.assertTrue(interruptible_bg_frame.cancel_on_interruption)
        self.assertTrue(interruptible_bg_frame.run_in_background)

    def test_registry_item_and_extension_tool_default_normalization(self):
        async def handler(params: FunctionCallParams):
            await params.result_callback({"ok": True})

        item_sync = FunctionCallRegistryItem(
            function_name="sync", handler=handler, cancel_on_interruption=True
        )
        self.assertFalse(item_sync.run_in_background)

        item_bg = FunctionCallRegistryItem(
            function_name="bg", handler=handler, cancel_on_interruption=False
        )
        self.assertTrue(item_bg.run_in_background)

        item_protected_sync = FunctionCallRegistryItem(
            function_name="protected",
            handler=handler,
            cancel_on_interruption=False,
            run_in_background=False,
        )
        self.assertFalse(item_protected_sync.cancel_on_interruption)
        self.assertFalse(item_protected_sync.run_in_background)

        schema = FunctionSchema(
            name="ext_tool",
            description="Extension tool",
            properties={},
            required=[],
            handler=handler,
        )
        ext_default = LLMExtensionTool(schema=schema, cancel_on_interruption=False)
        self.assertTrue(ext_default.run_in_background)

        ext_protected_sync = LLMExtensionTool(
            schema=schema, cancel_on_interruption=False, run_in_background=False
        )
        self.assertFalse(ext_protected_sync.cancel_on_interruption)
        self.assertFalse(ext_protected_sync.run_in_background)

    def test_register_function_option_precedence_and_fallback(self):
        service = _StubLLMService()

        @tool_options(cancel_on_interruption=False)
        async def legacy_async_handler(params: FunctionCallParams):
            await params.result_callback({"ok": True})

        @tool_options(cancel_on_interruption=False, run_in_background=False)
        async def protected_sync_handler(params: FunctionCallParams):
            await params.result_callback({"ok": True})

        # Unspecified run_in_background follows resolved cancel_on_interruption.
        service.register_function("legacy_default", legacy_async_handler)
        self.assertFalse(service._functions["legacy_default"].cancel_on_interruption)
        self.assertTrue(service._functions["legacy_default"].run_in_background)
        self.assertTrue(service._function_is_async("legacy_default"))

        # Explicit cancel_on_interruption=True overrides decorator; run_in_background
        # was not explicitly set on decorator, so it follows resolved cancel_on_interruption.
        service.register_function(
            "legacy_overridden", legacy_async_handler, cancel_on_interruption=True
        )
        self.assertTrue(service._functions["legacy_overridden"].cancel_on_interruption)
        self.assertFalse(service._functions["legacy_overridden"].run_in_background)
        self.assertFalse(service._function_is_async("legacy_overridden"))

        # Decorator sets run_in_background=False alongside cancel_on_interruption=False.
        service.register_function("protected_sync", protected_sync_handler)
        self.assertFalse(service._functions["protected_sync"].cancel_on_interruption)
        self.assertFalse(service._functions["protected_sync"].run_in_background)
        self.assertFalse(service._function_is_async("protected_sync"))

        # Explicit run_in_background=True overrides decorator's run_in_background=False.
        service.register_function(
            "explicit_bg_override", protected_sync_handler, run_in_background=True
        )
        self.assertFalse(service._functions["explicit_bg_override"].cancel_on_interruption)
        self.assertTrue(service._functions["explicit_bg_override"].run_in_background)
        self.assertTrue(service._function_is_async("explicit_bg_override"))

        # Catch-all handler with cancel_on_interruption=False, run_in_background=False.
        service.register_function(
            None, protected_sync_handler, cancel_on_interruption=False, run_in_background=False
        )
        self.assertFalse(service._function_is_async("unknown_tool"))

    def test_auto_registered_direct_function_and_schema_handler_preserve_run_in_background(self):
        service = _StubLLMService()

        @tool_options(cancel_on_interruption=False, run_in_background=False)
        async def save_preference(params: FunctionCallParams, key: str):
            """Save a preference."""
            await params.result_callback({"saved": key})

        @tool_options(cancel_on_interruption=True, run_in_background=True)
        async def fetch_report(params: FunctionCallParams):
            await params.result_callback({"report": "ready"})

        schema = FunctionSchema(
            name="fetch_report",
            description="Fetch a report in the background.",
            properties={},
            required=[],
            handler=fetch_report,
        )
        context = LLMContext(tools=ToolsSchema(standard_tools=[save_preference, schema]))
        service._sync_registered_tool_handlers(context.tools)

        save_item = service._functions["save_preference"]
        self.assertFalse(save_item.cancel_on_interruption)
        self.assertFalse(save_item.run_in_background)
        self.assertFalse(service._function_is_async("save_preference"))

        fetch_item = service._functions["fetch_report"]
        self.assertTrue(fetch_item.cancel_on_interruption)
        self.assertTrue(fetch_item.run_in_background)
        self.assertTrue(service._function_is_async("fetch_report"))

    def test_async_tool_instructions_gated_by_run_in_background(self):
        async def handler(params: FunctionCallParams):
            await params.result_callback({"ok": True})

        # Quadrant 3 (cancel_on_interruption=False, run_in_background=False):
        # must NOT inject ASYNC_TOOL_INSTRUCTIONS into the system prompt.
        sync_service = _StubLLMService(system_instruction="Base prompt.")
        sync_service.register_function(
            "instant_save",
            handler,
            cancel_on_interruption=False,
            run_in_background=False,
        )
        sync_service._sync_registered_tool_handlers(None)
        composed_sync = sync_service._settings.system_instruction or ""
        self.assertNotIn(ASYNC_TOOL_INSTRUCTIONS, composed_sync)
        self.assertEqual(composed_sync, "Base prompt.")

        # Quadrant 4 (cancel_on_interruption=True, run_in_background=True):
        # MUST inject ASYNC_TOOL_INSTRUCTIONS into the system prompt.
        bg_service = _StubLLMService(system_instruction="Base prompt.")
        bg_service.register_function(
            "slow_lookup",
            handler,
            cancel_on_interruption=True,
            run_in_background=True,
        )
        bg_service._sync_registered_tool_handlers(None)
        composed_bg = bg_service._settings.system_instruction or ""
        self.assertIn(ASYNC_TOOL_INSTRUCTIONS, composed_bg)

    def test_cancellable_by_llm_gated_by_run_in_background(self):
        async def handler(params: FunctionCallParams):
            await params.result_callback({"ok": True})

        service = _StubLLMService()
        with patch("pipecat.services.llm_service.logger") as mock_logger:
            service.register_function(
                "protected_sync",
                handler,
                cancel_on_interruption=False,
                run_in_background=False,
                cancellable_by_llm=True,
            )
            mock_logger.warning.assert_called_once()
        self.assertFalse(service._functions["protected_sync"].cancellable_by_llm)

        service.register_function(
            "interruptible_bg",
            handler,
            cancel_on_interruption=True,
            run_in_background=True,
            cancellable_by_llm=True,
        )
        self.assertTrue(service._functions["interruptible_bg"].cancellable_by_llm)

        service._sync_registered_tool_handlers(None)
        self.assertNotIn(cancel_tool_name("protected_sync"), service._adapter.builtin_tools)
        self.assertIn(cancel_tool_name("interruptible_bg"), service._adapter.builtin_tools)

    def test_deprecated_enable_async_tool_cancellation_respects_run_in_background(self):
        async def handler(params: FunctionCallParams):
            await params.result_callback({"ok": True})

        with self.assertWarns(DeprecationWarning):
            service = _StubLLMService(enable_async_tool_cancellation=True)
        service.register_function(
            "protected_sync",
            handler,
            cancel_on_interruption=False,
            run_in_background=False,
        )
        service.register_function(
            "interruptible_bg",
            handler,
            cancel_on_interruption=True,
            run_in_background=True,
        )
        self.assertFalse(service._functions["protected_sync"].cancellable_by_llm)
        self.assertTrue(service._functions["interruptible_bg"].cancellable_by_llm)

    def test_llm_switcher_forwards_run_in_background_to_all_llms(self):
        llm1 = _StubLLMService()
        llm2 = _StubLLMService()
        switcher = LLMSwitcher(llms=[llm1, llm2])

        async def handler(params: FunctionCallParams):
            await params.result_callback({"ok": True})

        switcher.register_function(
            "state_write",
            handler,
            cancel_on_interruption=False,
            run_in_background=False,
        )
        for llm in (llm1, llm2):
            item = llm._functions["state_write"]
            self.assertFalse(item.cancel_on_interruption)
            self.assertFalse(item.run_in_background)

    def test_llm_worker_tool_decorator_forwards_run_in_background(self):
        class SampleWorker(LLMWorker):
            @tool(cancel_on_interruption=False, run_in_background=False)
            async def save_record(self, params: FunctionCallParams, value: str):
                """Save a record synchronously without cancelling on interruption."""
                await params.result_callback({"saved": value})

            @tool(cancel_on_interruption=True, run_in_background=True)
            async def background_search(self, params: FunctionCallParams, query: str):
                """Run a background search that cancels on interruption."""
                await params.result_callback({"query": query})

        llm = _StubLLMService()
        worker = SampleWorker(name="sample", llm=llm)
        worker._register_tools(llm)

        save_item = llm._functions["save_record"]
        self.assertFalse(save_item.cancel_on_interruption)
        self.assertFalse(save_item.run_in_background)

        search_item = llm._functions["background_search"]
        self.assertTrue(search_item.cancel_on_interruption)
        self.assertTrue(search_item.run_in_background)

    async def test_flows_propagates_run_in_background_to_llm_service(self):
        @flows_tool_options(cancel_on_interruption=False, run_in_background=False)
        async def instant_transition(flow_manager: FlowManager):
            """Move to the next step immediately without async context noise."""
            return {"moved": True}, None

        async def legacy_transition(flow_manager: FlowManager):
            """Default Flows direct function keeps legacy background behavior."""
            return {"moved": True}, None

        wrapper_instant = FlowsDirectFunctionWrapper(instant_transition)
        self.assertFalse(wrapper_instant.cancel_on_interruption)
        self.assertFalse(wrapper_instant.run_in_background)

        wrapper_legacy = FlowsDirectFunctionWrapper(legacy_transition)
        self.assertFalse(wrapper_legacy.cancel_on_interruption)
        self.assertIsNone(wrapper_legacy.run_in_background)

        async def schema_handler(args: FlowArgs, flow_manager: FlowManager):
            return {"saved": True}, None

        schema_tool = FlowsFunctionSchema(
            name="save_step",
            description="Save step data.",
            properties={},
            required=[],
            handler=schema_handler,
            cancel_on_interruption=False,
            run_in_background=False,
        )

        mock_worker = make_mock_worker()
        llm = _StubLLMService(system_instruction="Flow prompt.")
        mock_assistant = MagicMock()
        type(mock_assistant).has_function_calls_in_progress = PropertyMock(return_value=False)
        mock_agg = MagicMock()
        mock_agg.assistant = MagicMock(return_value=mock_assistant)

        flow_manager = FlowManager(
            worker=mock_worker,
            llm=llm,
            context_aggregator=mock_agg,
        )
        node: NodeConfig = {
            "name": "start",
            "task_messages": [{"role": "developer", "content": "Begin."}],
            "functions": [instant_transition, schema_tool],
        }
        await flow_manager.initialize(node)

        advertised = get_advertised_tools(mock_worker)
        llm._sync_registered_tool_handlers(advertised)

        for name in ("instant_transition", "save_step"):
            item = llm._functions[name]
            self.assertFalse(item.cancel_on_interruption)
            self.assertFalse(item.run_in_background)
            self.assertFalse(llm._function_is_async(name))

        # No background tools are registered, so ASYNC_TOOL_INSTRUCTIONS is not injected.
        self.assertNotIn(ASYNC_TOOL_INSTRUCTIONS, llm._settings.system_instruction or "")


class TestFourQuadrantExecutionLifecycle(unittest.IsolatedAsyncioTestCase):
    """End-to-end offline pipeline tests across all four (cancel_on_interruption, run_in_background) quadrants."""

    @staticmethod
    def _record_broadcasts(llm: LLMService) -> list[Frame]:
        recorded: list[Frame] = []
        orig_broadcast = llm.broadcast_frame

        async def spy(frame_cls, **kwargs):
            recorded.append(frame_cls(**kwargs))
            await orig_broadcast(frame_cls, **kwargs)

        llm.broadcast_frame = spy  # type: ignore[method-assign]
        return recorded

    async def test_quadrant1_default_sync_tool_cancels_on_interruption_in_place(self):
        """cancel_on_interruption=True, run_in_background=False (default):

        Cancels on interruption and settles in place with plain "CANCELLED".
        """
        started = asyncio.Event()
        was_cancelled = False

        context = LLMContext()
        aggregators = LLMContextAggregatorPair(context)
        llm = _ScriptedToolLLMService(calls=[("sync_lookup", "call_q1", {})])

        async def sync_lookup(params: FunctionCallParams):
            nonlocal was_cancelled
            started.set()
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                was_cancelled = True
                raise

        llm.register_function("sync_lookup", sync_lookup)
        pipeline = Pipeline([aggregators.user(), llm, aggregators.assistant()])

        async def driver():
            await started.wait()
            await asyncio.sleep(0.05)
            await aggregators.user().broadcast_interruption()

        driver_task = asyncio.create_task(driver())
        await run_test(
            pipeline,
            frames_to_send=[
                LLMMessagesAppendFrame(
                    messages=[{"role": "user", "content": "Look up."}],
                    run_llm=True,
                ),
                SleepFrame(sleep=0.25),
            ],
        )
        await driver_task

        self.assertTrue(was_cancelled)
        messages = [m for m in context.get_messages() if isinstance(m, dict)]
        self.assertEqual(
            [m for m in messages if async_tool_messages.parse_message(m) is not None], []
        )
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        self.assertEqual(len(tool_msgs), 1)
        self.assertEqual(tool_msgs[0]["content"], "CANCELLED")

    async def test_quadrant2_legacy_async_tool_survives_interruption_and_defers_result(self):
        """cancel_on_interruption=False (run_in_background omitted -> True):

        Preserves existing async-tool behavior: survives interruption and delivers
        its final result as a developer-role async_tool message when the conversation
        has moved on.
        """
        started = asyncio.Event()
        release = asyncio.Event()
        was_cancelled = False

        context = LLMContext()
        aggregators = LLMContextAggregatorPair(context)
        llm = _ScriptedToolLLMService(calls=[("bg_job", "call_q2", {})])

        async def bg_job(params: FunctionCallParams):
            nonlocal was_cancelled
            started.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                was_cancelled = True
                raise
            await params.result_callback(
                {"done": True},
                properties=FunctionCallResultProperties(run_llm=False),
            )

        llm.register_function("bg_job", bg_job, cancel_on_interruption=False)
        pipeline = Pipeline([aggregators.user(), llm, aggregators.assistant()])

        async def driver():
            await started.wait()
            await asyncio.sleep(0.05)
            await aggregators.user().broadcast_interruption()
            context.add_message({"role": "user", "content": "Meanwhile, tell me a joke."})
            await asyncio.sleep(0.05)
            release.set()

        driver_task = asyncio.create_task(driver())
        await run_test(
            pipeline,
            frames_to_send=[
                LLMMessagesAppendFrame(
                    messages=[{"role": "user", "content": "Start job."}],
                    run_llm=True,
                ),
                SleepFrame(sleep=0.3),
            ],
        )
        await driver_task

        self.assertFalse(was_cancelled)
        messages = [m for m in context.get_messages() if isinstance(m, dict)]
        envelopes = [p for m in messages if (p := async_tool_messages.parse_message(m)) is not None]
        self.assertEqual([p.kind for p in envelopes], ["started", "final"])
        self.assertEqual(json.loads(envelopes[1].result or ""), {"done": True})

    async def test_quadrant3_non_cancellable_sync_tool_survives_interruption_and_settles_in_place(
        self,
    ):
        """cancel_on_interruption=False, run_in_background=False:

        - Writes plain IN_PROGRESS slot (no async_tool JSON envelope)
        - Emits no BackgroundWorkStartedFrame / BackgroundWorkFinishedFrame
        - Reports has_synchronous_function_calls_in_progress=True while running
        - Survives InterruptionFrame without cancelling the handler task
        - Settles in place even if a user message arrived after the interruption
        - Never writes a developer-role async_tool message
        """
        started = asyncio.Event()
        release = asyncio.Event()
        was_cancelled = False
        sync_in_progress_during_call = None

        context = LLMContext()
        aggregators = LLMContextAggregatorPair(context)
        llm = _ScriptedToolLLMService(
            calls=[("transition_node", "call_q3", {"step": "confirm"})],
        )

        async def transition_node(params: FunctionCallParams):
            nonlocal was_cancelled, sync_in_progress_during_call
            sync_in_progress_during_call = (
                aggregators.assistant().has_synchronous_function_calls_in_progress
            )
            started.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                was_cancelled = True
                raise
            await params.result_callback(
                {"node": "confirm"},
                properties=FunctionCallResultProperties(run_llm=False),
            )

        llm.register_function(
            "transition_node",
            transition_node,
            cancel_on_interruption=False,
            run_in_background=False,
        )

        recorded = self._record_broadcasts(llm)
        pipeline = Pipeline([aggregators.user(), llm, aggregators.assistant()])

        in_progress_snapshot = None

        async def driver():
            nonlocal in_progress_snapshot
            await started.wait()
            # Wait a brief tick for LLMAssistantAggregator to process FunctionCallInProgressFrame.
            await asyncio.sleep(0.05)
            in_progress_snapshot = [dict(m) for m in context.get_messages() if isinstance(m, dict)]
            # User interrupts and speaks while the non-cancellable sync tool is running.
            await aggregators.user().broadcast_interruption()
            context.add_message({"role": "user", "content": "uh-huh"})
            await asyncio.sleep(0.05)
            release.set()

        driver_task = asyncio.create_task(driver())
        await run_test(
            pipeline,
            frames_to_send=[
                LLMMessagesAppendFrame(
                    messages=[{"role": "user", "content": "Go ahead."}],
                    run_llm=True,
                ),
                SleepFrame(sleep=0.3),
            ],
        )
        await driver_task

        observed_in_progress = [f for f in recorded if isinstance(f, FunctionCallInProgressFrame)]
        observed_bg_frames = [
            f
            for f in recorded
            if isinstance(f, (BackgroundWorkStartedFrame, BackgroundWorkFinishedFrame))
        ]
        observed_cancel_frames = [f for f in recorded if isinstance(f, FunctionCallCancelFrame)]

        self.assertFalse(was_cancelled)
        self.assertEqual(observed_bg_frames, [])
        self.assertEqual(observed_cancel_frames, [])
        self.assertEqual(len(observed_in_progress), 1)
        self.assertFalse(observed_in_progress[0].cancel_on_interruption)
        self.assertFalse(observed_in_progress[0].run_in_background)
        self.assertTrue(sync_in_progress_during_call)

        # While running, the placeholder must be plain IN_PROGRESS (no async_tool envelope).
        assert in_progress_snapshot is not None
        tool_msgs_while_running = [m for m in in_progress_snapshot if m.get("role") == "tool"]
        self.assertEqual(len(tool_msgs_while_running), 1)
        self.assertEqual(tool_msgs_while_running[0]["content"], "IN_PROGRESS")
        self.assertIsNone(async_tool_messages.parse_message(tool_msgs_while_running[0]))

        # After settling, result overwrote the tool message in place with no developer envelope.
        final_messages = [m for m in context.get_messages() if isinstance(m, dict)]
        developer_async = [
            m for m in final_messages if async_tool_messages.parse_message(m) is not None
        ]
        self.assertEqual(developer_async, [])

        final_tool_msgs = [m for m in final_messages if m.get("role") == "tool"]
        self.assertEqual(len(final_tool_msgs), 1)
        self.assertEqual(json.loads(final_tool_msgs[0]["content"]), {"node": "confirm"})

    async def test_quadrant3_rejects_intermediate_updates_and_settles_timeout_in_place(self):
        """A non-cancellable sync tool rejects is_final=False and settles timeout in place."""
        context = LLMContext()
        aggregators = LLMContextAggregatorPair(context)
        llm = _ScriptedToolLLMService(
            calls=[("slow_sync", "call_q3_timeout", {})],
        )

        async def slow_sync(params: FunctionCallParams):
            await params.result_callback(
                {"progress": 50},
                properties=FunctionCallResultProperties(is_final=False),
            )
            await asyncio.sleep(5.0)

        llm.register_function(
            "slow_sync",
            slow_sync,
            cancel_on_interruption=False,
            run_in_background=False,
            timeout_secs=0.08,
        )

        recorded = self._record_broadcasts(llm)
        pipeline = Pipeline([aggregators.user(), llm, aggregators.assistant()])

        with patch("pipecat.services.llm_service.logger") as mock_logger:
            await run_test(
                pipeline,
                frames_to_send=[
                    LLMMessagesAppendFrame(
                        messages=[{"role": "user", "content": "Run slow sync."}],
                        run_llm=True,
                    ),
                    SleepFrame(sleep=0.25),
                ],
            )
            warning_msgs = " ".join(
                str(call.args[0]) for call in mock_logger.warning.call_args_list
            )
            self.assertIn("is_final=False", warning_msgs)
            self.assertIn("run_in_background=True", warning_msgs)

        bg_frames = [
            f
            for f in recorded
            if isinstance(f, (BackgroundWorkStartedFrame, BackgroundWorkFinishedFrame))
        ]
        self.assertEqual(bg_frames, [])
        messages = [m for m in context.get_messages() if isinstance(m, dict)]
        # No intermediate or cancelled async_tool developer messages were emitted.
        self.assertEqual(
            [m for m in messages if async_tool_messages.parse_message(m) is not None],
            [],
        )
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        self.assertEqual(len(tool_msgs), 1)
        self.assertEqual(tool_msgs[0]["content"], "CANCELLED")

    async def test_quadrant4_interruptible_background_tool_supports_progress_and_cancels_on_interruption(
        self,
    ):
        """cancel_on_interruption=True, run_in_background=True:

        - Writes async_tool started placeholder and emits BackgroundWorkStartedFrame
        - Reports has_synchronous_function_calls_in_progress=False while running
        - Allows intermediate updates (is_final=False)
        - Cancels the handler on InterruptionFrame, emitting BackgroundWorkFinishedFrame
          and settling with an async_tool cancelled developer message
        """
        progress_sent = asyncio.Event()
        was_cancelled = False
        sync_in_progress_during_call = None

        context = LLMContext()
        aggregators = LLMContextAggregatorPair(context)
        llm = _ScriptedToolLLMService(
            calls=[("bg_search", "call_q4", {"q": "hotels"})],
        )

        async def bg_search(params: FunctionCallParams):
            nonlocal was_cancelled, sync_in_progress_during_call
            await asyncio.sleep(0.03)
            sync_in_progress_during_call = (
                aggregators.assistant().has_synchronous_function_calls_in_progress
            )
            await params.result_callback(
                {"found": 3},
                properties=FunctionCallResultProperties(is_final=False, run_llm=False),
            )
            progress_sent.set()
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                was_cancelled = True
                raise

        llm.register_function(
            "bg_search",
            bg_search,
            cancel_on_interruption=True,
            run_in_background=True,
        )

        recorded = self._record_broadcasts(llm)
        pipeline = Pipeline([aggregators.user(), llm, aggregators.assistant()])

        async def driver():
            await progress_sent.wait()
            await asyncio.sleep(0.05)
            await aggregators.user().broadcast_interruption()

        driver_task = asyncio.create_task(driver())
        await run_test(
            pipeline,
            frames_to_send=[
                LLMMessagesAppendFrame(
                    messages=[{"role": "user", "content": "Find hotels."}],
                    run_llm=True,
                ),
                SleepFrame(sleep=0.3),
            ],
        )
        await driver_task

        bg_frames = [
            f
            for f in recorded
            if isinstance(f, (BackgroundWorkStartedFrame, BackgroundWorkFinishedFrame))
        ]
        self.assertTrue(was_cancelled)
        self.assertFalse(sync_in_progress_during_call)
        self.assertEqual(
            [type(f) for f in bg_frames],
            [BackgroundWorkStartedFrame, BackgroundWorkFinishedFrame],
        )
        self.assertEqual(bg_frames[0].work_id, "call_q4")
        self.assertEqual(bg_frames[1].work_id, "call_q4")

        messages = [m for m in context.get_messages() if isinstance(m, dict)]
        parsed = [
            payload
            for m in messages
            if (payload := async_tool_messages.parse_message(m)) is not None
        ]
        # Started -> intermediate -> cancelled (final) async_tool envelopes.
        self.assertEqual([p.kind for p in parsed], ["started", "intermediate", "final"])
        self.assertEqual(json.loads(parsed[1].result or ""), {"found": 3})
        self.assertIn("CANCELLED", parsed[2].result or "")

    async def test_mixed_parallel_batch_protected_sync_and_background_coexist(self):
        """A parallel batch mixing Quadrant 3 (protected sync) and Quadrant 2 (background) settles cleanly."""
        sync_done = asyncio.Event()
        release_bg = asyncio.Event()

        context = LLMContext()
        aggregators = LLMContextAggregatorPair(context)
        llm = _ScriptedToolLLMService(
            calls=[
                ("fast_write", "call_sync", {"k": "v"}),
                ("slow_fetch", "call_bg", {"id": 42}),
            ],
            run_in_parallel=True,
        )

        async def fast_write(params: FunctionCallParams):
            await params.result_callback(
                {"written": True},
                properties=FunctionCallResultProperties(run_llm=False),
            )
            sync_done.set()

        async def slow_fetch(params: FunctionCallParams):
            await release_bg.wait()
            await params.result_callback(
                {"fetched": 42},
                properties=FunctionCallResultProperties(run_llm=False),
            )

        llm.register_function(
            "fast_write",
            fast_write,
            cancel_on_interruption=False,
            run_in_background=False,
        )
        llm.register_function(
            "slow_fetch",
            slow_fetch,
            cancel_on_interruption=False,
            run_in_background=True,
        )

        recorded = self._record_broadcasts(llm)
        pipeline = Pipeline([aggregators.user(), llm, aggregators.assistant()])

        async def driver():
            await sync_done.wait()
            await asyncio.sleep(0.05)
            # Conversation moves on while slow_fetch is still running.
            context.add_message({"role": "user", "content": "Thanks, what else?"})
            release_bg.set()

        driver_task = asyncio.create_task(driver())
        await run_test(
            pipeline,
            frames_to_send=[
                LLMMessagesAppendFrame(
                    messages=[{"role": "user", "content": "Save and fetch."}],
                    run_llm=True,
                ),
                SleepFrame(sleep=0.3),
            ],
        )
        await driver_task

        # Only the background tool emits BackgroundWork lifecycle frames.
        bg_work_ids = [
            (
                "started" if isinstance(f, BackgroundWorkStartedFrame) else "finished",
                f.work_id,
            )
            for f in recorded
            if isinstance(f, (BackgroundWorkStartedFrame, BackgroundWorkFinishedFrame))
        ]
        self.assertEqual(bg_work_ids, [("started", "call_bg"), ("finished", "call_bg")])

        messages = [m for m in context.get_messages() if isinstance(m, dict)]
        sync_tool_msg = next(
            m for m in messages if m.get("role") == "tool" and m.get("tool_call_id") == "call_sync"
        )
        self.assertEqual(json.loads(sync_tool_msg["content"]), {"written": True})
        self.assertIsNone(async_tool_messages.parse_message(sync_tool_msg))

        bg_envelopes = [
            payload
            for m in messages
            if (payload := async_tool_messages.parse_message(m)) is not None
            and payload.tool_call_id == "call_bg"
        ]
        self.assertEqual([p.kind for p in bg_envelopes], ["started", "final"])
        self.assertEqual(json.loads(bg_envelopes[1].result or ""), {"fetched": 42})


class TestObserverAndRealtimeIntegration(unittest.IsolatedAsyncioTestCase):
    """Verify FunctionCallObserver and realtime LLM services honor run_in_background."""

    async def test_function_call_observer_blocking_flag_follows_run_in_background(self):
        observer = FunctionCallObserver(time_source=lambda: 100.0)
        await observer.setup(TaskManager())
        events = []

        @observer.event_handler("on_function_call_event")
        async def on_event(obs, event):
            events.append(event)

        async def push(frame: Frame):
            await observer.on_push_frame(
                FramePushed(
                    source=IdentityFilter(name="src"),
                    destination=IdentityFilter(name="dst"),
                    frame=frame,
                    direction=FrameDirection.DOWNSTREAM,
                    timestamp=0,
                )
            )
            await asyncio.sleep(0.01)

        # Quadrant 3: cancel_on_interruption=False, run_in_background=False -> blocking=True
        await push(
            FunctionCallInProgressFrame(
                function_name="protected_sync",
                tool_call_id="c1",
                arguments={},
                cancel_on_interruption=False,
                run_in_background=False,
            )
        )
        # Quadrant 4: cancel_on_interruption=True, run_in_background=True -> blocking=False
        await push(
            FunctionCallInProgressFrame(
                function_name="interruptible_bg",
                tool_call_id="c2",
                arguments={},
                cancel_on_interruption=True,
                run_in_background=True,
            )
        )
        # Backward compat: cancel_on_interruption=False with omitted run_in_background -> blocking=False
        await push(
            FunctionCallInProgressFrame(
                function_name="legacy_async",
                tool_call_id="c3",
                arguments={},
                cancel_on_interruption=False,
            )
        )

        self.assertEqual(len(events), 3)
        self.assertEqual(events[0].kind, FunctionCallEventKind.IN_PROGRESS)
        self.assertTrue(events[0].blocking)
        self.assertFalse(events[1].blocking)
        self.assertFalse(events[2].blocking)

    def test_gemini_live_tool_behavior_tagging_follows_run_in_background(self):
        from pipecat.services.google.gemini_live.llm import GeminiLiveLLMService

        service = GeminiLiveLLMService(api_key="test-key")

        async def handler(params: FunctionCallParams):
            await params.result_callback({"ok": True})

        service.register_function(
            "protected_sync",
            handler,
            cancel_on_interruption=False,
            run_in_background=False,
        )
        service.register_function(
            "interruptible_bg",
            handler,
            cancel_on_interruption=True,
            run_in_background=True,
        )
        service.register_function(
            "legacy_async",
            handler,
            cancel_on_interruption=False,
        )

        tools = [
            {
                "function_declarations": [
                    {"name": "protected_sync"},
                    {"name": "interruptible_bg"},
                    {"name": "legacy_async"},
                ]
            }
        ]
        service._tag_tool_behaviors(tools)
        by_name = {d["name"]: d for d in tools[0]["function_declarations"]}

        self.assertNotEqual(by_name["protected_sync"].get("behavior"), "NON_BLOCKING")
        self.assertEqual(by_name["interruptible_bg"].get("behavior"), "NON_BLOCKING")
        self.assertEqual(by_name["legacy_async"].get("behavior"), "NON_BLOCKING")

    def test_rime_realtime_late_result_check_follows_run_in_background(self):
        try:
            from pipecat.services.rime.realtime.llm import RimeRealtimeLLMService
        except (ImportError, Exception) as exc:
            self.skipTest(f"Optional Rime SDK not installed: {exc}")

        service = RimeRealtimeLLMService.__new__(RimeRealtimeLLMService)
        service._functions = {}
        service._responses = {}

        async def handler(params: FunctionCallParams):
            await params.result_callback({"ok": True})

        service._functions["protected_sync"] = FunctionCallRegistryItem(
            function_name="protected_sync",
            handler=handler,
            cancel_on_interruption=False,
            run_in_background=False,
        )
        service._functions["interruptible_bg"] = FunctionCallRegistryItem(
            function_name="interruptible_bg",
            handler=handler,
            cancel_on_interruption=True,
            run_in_background=True,
        )

        sync_tool = SimpleNamespace(
            event=SimpleNamespace(
                name="protected_sync", call=SimpleNamespace(response_id="resp_1")
            ),
            superseded=True,
        )
        bg_tool = SimpleNamespace(
            event=SimpleNamespace(
                name="interruptible_bg", call=SimpleNamespace(response_id="resp_1")
            ),
            superseded=True,
        )
        result_frame = FunctionCallResultFrame(
            function_name="protected_sync",
            tool_call_id="c1",
            arguments={},
            result={"ok": True},
        )

        self.assertFalse(service._reports_late_result(sync_tool, result_frame))
        self.assertTrue(service._reports_late_result(bg_tool, result_frame))


if __name__ == "__main__":
    unittest.main()
