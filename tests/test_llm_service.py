#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import unittest
import warnings
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
from loguru import logger

from pipecat.adapters.llm.base_llm_adapter import BaseLLMAdapter
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.adapters.llm.services.open_ai_adapter import OpenAILLMAdapter
from pipecat.frames.frames import (
    BackgroundWorkFinishedFrame,
    BackgroundWorkStartedFrame,
    EndFrame,
    FunctionCallCancelFrame,
    FunctionCallFromLLM,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallResultProperties,
    FunctionCallsStartedFrame,
    InterruptionFrame,
    LLMCancelFunctionCallsFrame,
    LLMContextFrame,
    LLMSetToolsFrame,
    LLMUpdateSettingsFrame,
    StartFrame,
)
from pipecat.processors.aggregators.llm_context import NOT_GIVEN, LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import (
    FunctionCallParams,
    LLMService,
)
from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService
from pipecat.services.settings import LLMSettings
from pipecat.turns.user_mute.function_call_user_mute_strategy import FunctionCallUserMuteStrategy
from pipecat.turns.user_stop.llm_turn_completion.llm_extension import LLMTurnCompletionLLMExtension
from pipecat.turns.user_turn_completion import UserTurnCompletionConfig
from pipecat.utils.async_tool_cancellation import cancel_tool_name
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.utils.errors import ErrorCategory
from tests.frame_processor_helpers import frame_processor_setup


def _expected_missing_tool_message(name: str) -> str:
    return LLMService.MISSING_FUNCTION_CALL_MESSAGE_TEMPLATE.format(function_name=name)


class MockLLMService(LLMService):
    """Minimal LLM service for testing function call execution."""

    def __init__(self, **kwargs):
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
            filter_incomplete_user_turns=kwargs.pop("filter_incomplete_user_turns", None),
            user_turn_completion_config=kwargs.pop("user_turn_completion_config", None),
        )
        super().__init__(settings=settings, **kwargs)
        # Stub the pipeline worker so FunctionCallParams can be constructed.
        self._setup = frame_processor_setup(
            pipeline_worker=SimpleNamespace(app_resources=None, worker_runner=None)
        )


async def _wait_until(predicate, timeout: float = 5):
    """Wait for ``predicate`` to hold, failing if it doesn't in time."""
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(0.005)


async def _set_up(service: LLMService):
    """Set the service up outside a pipeline, so it runs its function calls in tasks."""
    await service.setup(
        frame_processor_setup(
            TaskManager(),
            pipeline_worker=SimpleNamespace(app_resources=None, worker_runner=None),
        )
    )


async def _finish_function_calls(service: LLMService):
    """Wait until the service has no function call in flight."""
    while service.running_function_calls():
        await asyncio.sleep(0.01)


async def _sync_tools(service: LLMService, context: LLMContext | None = None):
    """Have the service sync its tools, as it does on every inference."""
    await service.process_frame(LLMContextFrame(context or LLMContext()), FrameDirection.DOWNSTREAM)


async def _update_settings(service: LLMService, delta: LLMSettings):
    await service.process_frame(LLMUpdateSettingsFrame(delta=delta), FrameDirection.DOWNSTREAM)


class TestUnparameterizedSubclass(unittest.TestCase):
    """Backward-compat coverage: third-party providers subclass LLMService
    without specifying a generic adapter parameter. That should keep working
    after LLMService became `Generic[TAdapter]`.
    """

    def test_unparameterized_subclass_instantiates(self):
        # MockLLMService is declared as `class MockLLMService(LLMService):`
        # — no generic bracket. The TypeVar's `bound=BaseLLMAdapter` should
        # resolve TAdapter to BaseLLMAdapter for callers that don't opt in.
        service = MockLLMService()
        adapter = service.get_llm_adapter()

        # Default adapter_class is OpenAILLMAdapter; the runtime instance
        # should reflect that, regardless of how generics are erased.
        self.assertIsInstance(adapter, OpenAILLMAdapter)
        self.assertIsInstance(adapter, BaseLLMAdapter)


class TestLLMService(unittest.IsolatedAsyncioTestCase):
    async def test_missing_function_call_emits_terminal_result(self):
        service = MockLLMService()
        await _set_up(service)

        recorded_frames = []

        async def mock_broadcast_frame(frame_cls, **kwargs):
            recorded_frames.append(frame_cls(**kwargs))

        service.broadcast_frame = mock_broadcast_frame

        with patch("pipecat.services.llm_service.logger") as mock_logger:
            await service.run_function_calls(
                [
                    FunctionCallFromLLM(
                        function_name="missing_tool",
                        tool_call_id="call_1",
                        arguments={"query": "weather"},
                        context=LLMContext(),
                    )
                ]
            )
            await _finish_function_calls(service)

        self.assertEqual(
            [type(frame) for frame in recorded_frames],
            [
                FunctionCallsStartedFrame,
                FunctionCallInProgressFrame,
                FunctionCallResultFrame,
            ],
        )
        self.assertEqual(recorded_frames[1].function_name, "missing_tool")
        self.assertEqual(
            recorded_frames[2].result,
            _expected_missing_tool_message("missing_tool"),
        )

        # The tool was not advertised, so this is treated as a hallucination
        # (warning at queue time). The execution-time "just unregistered"
        # warning must not double-log.
        warnings = [c.args[0] for c in mock_logger.warning.call_args_list]
        self.assertTrue(any("not in the currently advertised tool set" in w for w in warnings))
        self.assertFalse(any("just unregistered" in w for w in warnings))

    async def test_handler_that_raises_settles_the_call_with_the_failure(self):
        """The LLM reads a stand-in message; the frame says what went wrong."""
        service = MockLLMService()
        await _set_up(service)

        async def explode(params):
            raise RuntimeError("the API is down")

        service.register_function("weather", explode)

        recorded_frames = []

        async def mock_broadcast_frame(frame_cls, **kwargs):
            recorded_frames.append(frame_cls(**kwargs))

        service.broadcast_frame = mock_broadcast_frame
        service.push_error = AsyncMock()

        await service.run_function_calls(
            [
                FunctionCallFromLLM(
                    function_name="weather",
                    tool_call_id="call_1",
                    arguments={},
                    context=LLMContext(),
                )
            ]
        )
        await _finish_function_calls(service)

        result = recorded_frames[-1]
        self.assertIsInstance(result, FunctionCallResultFrame)
        self.assertEqual(result.error, "RuntimeError: the API is down")
        self.assertEqual(
            result.result,
            LLMService.FUNCTION_CALL_ERROR_MESSAGE_TEMPLATE.format(function_name="weather"),
        )

    async def test_a_call_that_returns_carries_no_error(self):
        service = MockLLMService()
        await _set_up(service)

        async def handler(params):
            await params.result_callback({"temperature": 12})

        service.register_function("weather", handler)

        recorded_frames = []

        async def mock_broadcast_frame(frame_cls, **kwargs):
            recorded_frames.append(frame_cls(**kwargs))

        service.broadcast_frame = mock_broadcast_frame

        await service.run_function_calls(
            [
                FunctionCallFromLLM(
                    function_name="weather",
                    tool_call_id="call_1",
                    arguments={},
                    context=LLMContext(),
                )
            ]
        )
        await _finish_function_calls(service)

        result = recorded_frames[-1]
        self.assertEqual(result.result, {"temperature": 12})
        self.assertIsNone(result.error)

    async def test_function_unregistered_between_queue_and_execute(self):
        """Function unregistered between queuing and execution still terminates."""
        service = MockLLMService()

        async def real_handler(params):
            await params.result_callback("should not be called")

        service.register_function("doomed_tool", real_handler)

        recorded_frames = []

        async def mock_broadcast_frame(frame_cls, **kwargs):
            recorded_frames.append(frame_cls(**kwargs))

        service.broadcast_frame = mock_broadcast_frame
        await _set_up(service)

        await service.run_function_calls(
            [
                FunctionCallFromLLM(
                    function_name="doomed_tool",
                    tool_call_id="call_1",
                    arguments={},
                    context=LLMContext(),
                )
            ]
        )
        # The call is queued, and its task hasn't taken its first step yet.
        service.unregister_function("doomed_tool")
        await _finish_function_calls(service)

        self.assertEqual(
            [type(frame) for frame in recorded_frames],
            [
                FunctionCallsStartedFrame,
                FunctionCallInProgressFrame,
                FunctionCallResultFrame,
            ],
        )
        self.assertEqual(
            recorded_frames[2].result,
            _expected_missing_tool_message("doomed_tool"),
        )

    async def _record_started_and_in_progress(self, service: MockLLMService):
        recorded_frames = []

        async def mock_broadcast_frame(frame_cls, **kwargs):
            recorded_frames.append(frame_cls(**kwargs))

        service.broadcast_frame = mock_broadcast_frame

        async def handler(params):
            await params.result_callback({})

        service.register_function("tool_a", handler)
        service.register_function("tool_b", handler)
        await service.run_function_calls(
            [
                FunctionCallFromLLM(
                    function_name=name,
                    tool_call_id=f"call_{name}",
                    arguments={},
                    context=LLMContext(),
                )
                for name in ("tool_a", "tool_b")
            ]
        )
        await _finish_function_calls(service)
        started = [f for f in recorded_frames if isinstance(f, FunctionCallsStartedFrame)]
        in_progress = [f for f in recorded_frames if isinstance(f, FunctionCallInProgressFrame)]
        return started, in_progress

    async def test_function_calls_started_frame_carries_the_group_id(self):
        """The aggregator learns each call's group before its in-progress frame (#4908)."""
        service = MockLLMService()
        await _set_up(service)

        started, in_progress = await self._record_started_and_in_progress(service)

        self.assertEqual(len(started), 1)
        self.assertIsNotNone(started[0].group_id)
        self.assertEqual([f.group_id for f in in_progress], [started[0].group_id] * 2)

    async def test_function_calls_started_frame_has_no_group_when_not_grouping(self):
        service = MockLLMService(group_parallel_tools=False)
        await _set_up(service)

        started, in_progress = await self._record_started_and_in_progress(service)

        self.assertIsNone(started[0].group_id)
        self.assertEqual([f.group_id for f in in_progress], [None, None])

    async def test_missing_function_call_dev_error_logged_as_error(self):
        """Tool advertised to the LLM but missing a handler → logger.error."""
        service = MockLLMService()
        await _set_up(service)
        service.broadcast_frame = AsyncMock()

        context = LLMContext(
            tools=ToolsSchema(
                standard_tools=[
                    FunctionSchema(
                        name="advertised_but_unhandled",
                        description="",
                        properties={},
                        required=[],
                    )
                ]
            )
        )

        with patch("pipecat.services.llm_service.logger") as mock_logger:
            await service.run_function_calls(
                [
                    FunctionCallFromLLM(
                        function_name="advertised_but_unhandled",
                        tool_call_id="call_1",
                        arguments={},
                        context=context,
                    )
                ]
            )
            await _finish_function_calls(service)

        errors = [c.args[0] for c in mock_logger.error.call_args_list]
        warnings = [c.args[0] for c in mock_logger.warning.call_args_list]
        self.assertTrue(
            any(
                "advertised" in e and "register_function" in e and "advertised_but_unhandled" in e
                for e in errors
            ),
            f"expected dev-error log; got errors={errors}, warnings={warnings}",
        )
        self.assertFalse(any("not in the currently advertised tool set" in w for w in warnings))

    async def test_missing_function_call_hallucination_logged_as_warning(self):
        """Tool not advertised to the LLM → logger.warning (hallucination)."""
        service = MockLLMService()
        await _set_up(service)
        service.broadcast_frame = AsyncMock()

        context = LLMContext(
            tools=ToolsSchema(
                standard_tools=[
                    FunctionSchema(
                        name="something_else",
                        description="",
                        properties={},
                        required=[],
                    )
                ]
            )
        )

        with patch("pipecat.services.llm_service.logger") as mock_logger:
            await service.run_function_calls(
                [
                    FunctionCallFromLLM(
                        function_name="never_advertised",
                        tool_call_id="call_1",
                        arguments={},
                        context=context,
                    )
                ]
            )
            await _finish_function_calls(service)

        warnings = [c.args[0] for c in mock_logger.warning.call_args_list]
        errors = [c.args[0] for c in mock_logger.error.call_args_list]
        self.assertTrue(
            any(
                "not in the currently advertised tool set" in w and "never_advertised" in w
                for w in warnings
            ),
            f"expected hallucination warning; got warnings={warnings}, errors={errors}",
        )
        self.assertFalse(any("advertised" in e and "register_function" in e for e in errors))

    async def test_catch_all_handler_suppresses_missing_warnings(self):
        """register_function(None, ...) suppresses both dev-error and hallucination logs."""
        service = MockLLMService()
        await _set_up(service)
        service.broadcast_frame = AsyncMock()

        async def catch_all(params):
            await params.result_callback("handled")

        service.register_function(None, catch_all)

        with patch("pipecat.services.llm_service.logger") as mock_logger:
            await service.run_function_calls(
                [
                    FunctionCallFromLLM(
                        function_name="anything",
                        tool_call_id="call_1",
                        arguments={},
                        context=LLMContext(),
                    )
                ]
            )
            await _finish_function_calls(service)

        errors = [c.args[0] for c in mock_logger.error.call_args_list]
        warnings = [c.args[0] for c in mock_logger.warning.call_args_list]
        self.assertFalse(any("register_function" in e for e in errors))
        self.assertFalse(any("not in the currently advertised tool set" in w for w in warnings))

    async def test_missing_function_call_allows_user_mute_cleanup(self):
        service = MockLLMService()
        await _set_up(service)

        recorded_frames = []

        async def mock_broadcast_frame(frame_cls, **kwargs):
            recorded_frames.append(frame_cls(**kwargs))

        service.broadcast_frame = mock_broadcast_frame

        await service.run_function_calls(
            [
                FunctionCallFromLLM(
                    function_name="missing_tool",
                    tool_call_id="call_1",
                    arguments={},
                    context=LLMContext(),
                )
            ]
        )
        await _finish_function_calls(service)

        strategy = FunctionCallUserMuteStrategy()
        muted = False
        for frame in recorded_frames:
            muted = await strategy.process_frame(frame)

        self.assertFalse(muted)

    async def test_builtin_cancel_tool_allows_user_mute_cleanup(self):
        """The built-in cancel tool is excluded from FunctionCallsStartedFrame,
        so the mute strategy sees a result frame for a tool call id it is not
        tracking.
        """
        service = MockLLMService()
        await _set_up(service)

        async def async_tool(params: FunctionCallParams):
            await params.result_callback("done")

        service.register_function(
            "async_tool", async_tool, cancel_on_interruption=False, cancellable_by_llm=True
        )
        await _sync_tools(service)

        recorded_frames = []

        async def mock_broadcast_frame(frame_cls, **kwargs):
            recorded_frames.append(frame_cls(**kwargs))

        service.broadcast_frame = mock_broadcast_frame

        await service.run_function_calls(
            [
                FunctionCallFromLLM(
                    function_name=cancel_tool_name("async_tool"),
                    tool_call_id="cancel_1",
                    arguments={"tool_call_id": "call_1"},
                    context=LLMContext(),
                )
            ]
        )
        await _finish_function_calls(service)

        self.assertNotIn(FunctionCallsStartedFrame, [type(frame) for frame in recorded_frames])

        strategy = FunctionCallUserMuteStrategy()
        muted = False
        for frame in recorded_frames:
            muted = await strategy.process_frame(frame)

        self.assertFalse(muted)

    async def test_intermediate_results_allow_user_mute_cleanup(self):
        """An async tool reporting intermediate updates emits a result frame per
        update, so the mute strategy sees the same tool call id finish twice.
        """
        service = MockLLMService()
        await _set_up(service)

        async def async_tool(params: FunctionCallParams):
            await params.result_callback(
                "working", properties=FunctionCallResultProperties(is_final=False)
            )
            await params.result_callback("done")

        service.register_function(
            "async_tool", async_tool, cancel_on_interruption=False, cancellable_by_llm=True
        )
        await _sync_tools(service)

        recorded_frames = []

        async def mock_broadcast_frame(frame_cls, **kwargs):
            recorded_frames.append(frame_cls(**kwargs))

        service.broadcast_frame = mock_broadcast_frame

        await service.run_function_calls(
            [
                FunctionCallFromLLM(
                    function_name="async_tool",
                    tool_call_id="call_1",
                    arguments={},
                    context=LLMContext(),
                )
            ]
        )
        await _finish_function_calls(service)

        self.assertEqual(
            len([f for f in recorded_frames if isinstance(f, FunctionCallResultFrame)]), 2
        )

        strategy = FunctionCallUserMuteStrategy()
        muted = False
        for frame in recorded_frames:
            muted = await strategy.process_frame(frame)

        self.assertFalse(muted)


class TestBackgroundWorkFrames(unittest.IsolatedAsyncioTestCase):
    """An async call is work the conversation waits on; a synchronous one holds it."""

    async def _frames_for(self, service: MockLLMService, function_name: str) -> list:
        await _set_up(service)

        frames = []

        async def mock_broadcast_frame(frame_cls, **kwargs):
            frames.append(frame_cls(**kwargs))

        service.broadcast_frame = mock_broadcast_frame
        await service.run_function_calls(
            [
                FunctionCallFromLLM(
                    function_name=function_name,
                    tool_call_id="call_1",
                    arguments={},
                    context=LLMContext(),
                )
            ]
        )
        await _finish_function_calls(service)
        return frames

    async def test_an_async_call_is_bracketed_by_the_work_frames(self):
        service = MockLLMService()

        async def async_tool(params: FunctionCallParams):
            await params.result_callback(
                "working", properties=FunctionCallResultProperties(is_final=False)
            )
            await params.result_callback("done")

        service.register_function("async_tool", async_tool, cancel_on_interruption=False)

        frames = await self._frames_for(service, "async_tool")

        self.assertEqual(
            [type(frame) for frame in frames],
            [
                FunctionCallsStartedFrame,
                FunctionCallInProgressFrame,
                BackgroundWorkStartedFrame,
                FunctionCallResultFrame,
                FunctionCallResultFrame,
                BackgroundWorkFinishedFrame,
            ],
        )
        self.assertEqual(frames[2].work_id, "call_1")
        self.assertEqual(frames[-1].work_id, "call_1")

    async def test_a_synchronous_call_broadcasts_no_work_frames(self):
        service = MockLLMService()

        async def sync_tool(params: FunctionCallParams):
            await params.result_callback("done")

        service.register_function("sync_tool", sync_tool)

        frames = await self._frames_for(service, "sync_tool")

        self.assertEqual(
            [type(frame) for frame in frames],
            [FunctionCallsStartedFrame, FunctionCallInProgressFrame, FunctionCallResultFrame],
        )


class TestFunctionCallTimeout(unittest.IsolatedAsyncioTestCase):
    """A function call that runs past its deadline is cancelled, not abandoned."""

    # Deadlines and handler durations are kept small so the suite stays quick;
    # the gap between them is what each test actually depends on.
    TIMEOUT = 0.1
    HANDLER_DURATION = 0.4
    SETTLE = 0.6

    async def _service(self, **kwargs) -> tuple[MockLLMService, list]:
        service = MockLLMService(**kwargs)
        await _set_up(service)
        # The sequential runner starts with the service.
        await service.process_frame(StartFrame(), FrameDirection.DOWNSTREAM)
        self.addAsyncCleanup(service.cleanup)

        broadcast_frames = []

        async def mock_broadcast_frame(frame_cls, **frame_kwargs):
            broadcast_frames.append(frame_cls(**frame_kwargs))

        service.broadcast_frame = mock_broadcast_frame
        return service, broadcast_frames

    async def _run_call(self, service: MockLLMService, function_name: str, tool_call_id="call_1"):
        await service.run_function_calls(
            [
                FunctionCallFromLLM(
                    function_name=function_name,
                    tool_call_id=tool_call_id,
                    arguments={},
                    context=LLMContext(),
                )
            ]
        )

    async def _assert_timeout_cancels_handler(self, run_in_parallel: bool):
        service, frames = await self._service(
            function_call_timeout_secs=self.TIMEOUT, run_in_parallel=run_in_parallel
        )
        side_effects = []
        rolled_back = []

        async def slow(params: FunctionCallParams):
            try:
                await asyncio.sleep(self.HANDLER_DURATION)
                side_effects.append(params.tool_call_id)
                await params.result_callback({"ok": True})
            except asyncio.CancelledError:
                rolled_back.append(params.tool_call_id)
                raise

        service.register_function("slow", slow)
        await self._run_call(service, "slow")
        await asyncio.sleep(self.SETTLE)

        self.assertEqual(side_effects, [])
        self.assertEqual(rolled_back, ["call_1"])
        self.assertEqual(
            [type(frame) for frame in frames],
            [
                FunctionCallsStartedFrame,
                FunctionCallInProgressFrame,
                FunctionCallCancelFrame,
            ],
        )

    async def test_timeout_cancels_handler_before_its_side_effect(self):
        await self._assert_timeout_cancels_handler(run_in_parallel=True)

    async def test_timeout_cancels_handler_before_its_side_effect_sequentially(self):
        await self._assert_timeout_cancels_handler(run_in_parallel=False)

    async def test_timeout_notifies_application_code(self):
        service, _ = await self._service(function_call_timeout_secs=self.TIMEOUT)
        cancelled = []

        @service.event_handler("on_function_calls_cancelled")
        async def on_cancelled(service, function_calls):
            cancelled.extend(f.tool_call_id for f in function_calls)

        async def slow(params: FunctionCallParams):
            await asyncio.sleep(self.HANDLER_DURATION)

        service.register_function("slow", slow)
        await self._run_call(service, "slow")
        await asyncio.sleep(self.SETTLE)

        self.assertEqual(cancelled, ["call_1"])

    async def test_timeout_asks_for_inference(self):
        """Nothing else follows up on a deadline, so it has to run the LLM."""
        service, frames = await self._service(function_call_timeout_secs=self.TIMEOUT)

        async def slow(params: FunctionCallParams):
            await asyncio.sleep(self.HANDLER_DURATION)

        service.register_function("slow", slow)
        await self._run_call(service, "slow")
        await asyncio.sleep(self.SETTLE)

        self.assertIsInstance(frames[-1], FunctionCallCancelFrame)
        self.assertTrue(frames[-1].run_llm)

    async def test_interruption_does_not_ask_for_inference(self):
        """The user is talking; a cancelled call must not answer over them."""
        service, frames = await self._service()

        async def slow(params: FunctionCallParams):
            await asyncio.sleep(self.HANDLER_DURATION)

        service.register_function("slow", slow)
        await self._run_call(service, "slow")
        await asyncio.sleep(self.TIMEOUT)
        await service.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        await asyncio.sleep(self.SETTLE)

        self.assertIsInstance(frames[-1], FunctionCallCancelFrame)
        self.assertFalse(frames[-1].run_llm)

    async def test_llm_requested_cancellation_does_not_ask_for_inference(self):
        """The cancelling tool's own result runs the LLM; a second run would double up."""
        service, frames = await self._service()

        async def slow(params: FunctionCallParams):
            await asyncio.sleep(self.HANDLER_DURATION)

        service.register_function("slow", slow, cancel_on_interruption=False)
        await self._run_call(service, "slow")
        await asyncio.sleep(self.TIMEOUT)
        await service.cancel_function_call("call_1")
        await asyncio.sleep(self.SETTLE)

        self.assertIsInstance(frames[-2], FunctionCallCancelFrame)
        self.assertFalse(frames[-2].run_llm)
        self.assertIsInstance(frames[-1], BackgroundWorkFinishedFrame)

    async def test_cancel_frame_cancels_the_listed_calls(self):
        """Each listed call is cancelled, sync or async, and ids not running are ignored."""
        service, frames = await self._service()
        cancelled = []
        rolled_back = []

        @service.event_handler("on_function_calls_cancelled")
        async def on_cancelled(service, function_calls):
            cancelled.extend(f.tool_call_id for f in function_calls)

        async def slow(params: FunctionCallParams):
            try:
                await asyncio.sleep(self.HANDLER_DURATION)
            except asyncio.CancelledError:
                rolled_back.append(params.tool_call_id)
                raise

        service.register_function("slow", slow, cancel_on_interruption=False)
        await self._run_call(service, "slow")
        await asyncio.sleep(self.TIMEOUT)
        await service.process_frame(
            LLMCancelFunctionCallsFrame(tool_call_ids=["call_1", "unknown"]),
            FrameDirection.DOWNSTREAM,
        )
        await asyncio.sleep(self.SETTLE)

        self.assertEqual(rolled_back, ["call_1"])
        self.assertEqual(cancelled, ["call_1"])
        cancel_frames = [f for f in frames if isinstance(f, FunctionCallCancelFrame)]
        self.assertEqual([f.tool_call_id for f in cancel_frames], ["call_1"])
        self.assertFalse(cancel_frames[0].run_llm)

    async def test_sequential_runner_survives_a_timeout(self):
        """A cancelled call must not take the sequential runner down with it."""
        service, frames = await self._service(
            function_call_timeout_secs=self.TIMEOUT, run_in_parallel=False
        )

        completed = []

        async def slow(params: FunctionCallParams):
            await asyncio.sleep(self.HANDLER_DURATION)

        async def quick(params: FunctionCallParams):
            completed.append(params.tool_call_id)
            await params.result_callback({"ok": True})

        service.register_function("slow", slow)
        service.register_function("quick", quick)

        await self._run_call(service, "slow", tool_call_id="call_1")
        await asyncio.sleep(self.SETTLE)
        await self._run_call(service, "quick", tool_call_id="call_2")
        await asyncio.sleep(self.SETTLE)

        self.assertEqual(completed, ["call_2"])

    @staticmethod
    def _reporting_handler(report: dict | None):
        """A handler that, when cancelled, reports how far it got."""

        async def handler(params: FunctionCallParams):
            try:
                await asyncio.sleep(TestFunctionCallTimeout.HANDLER_DURATION)
            except asyncio.CancelledError:
                await params.result_callback(report)
                raise

        return handler

    def _assert_settled_by_cancellation_with(self, frames: list, report: dict | str | None):
        # The report doesn't reopen the call as a result: it travels with the
        # cancellation that settles it.
        self.assertFalse(any(isinstance(frame, FunctionCallResultFrame) for frame in frames))
        self.assertIsInstance(frames[-1], FunctionCallCancelFrame)
        self.assertEqual(frames[-1].result, report)

    async def test_a_handler_cancelled_by_a_timeout_reports_how_far_it_got(self):
        service, frames = await self._service(function_call_timeout_secs=self.TIMEOUT)
        service.register_function("refund", self._reporting_handler({"status": "submitted"}))

        await self._run_call(service, "refund")
        await asyncio.sleep(self.SETTLE)

        self._assert_settled_by_cancellation_with(frames, {"status": "submitted"})

    async def test_a_handler_cancelled_by_an_interruption_reports_how_far_it_got(self):
        service, frames = await self._service()
        service.register_function("refund", self._reporting_handler({"status": "not_sent"}))

        await self._run_call(service, "refund")
        await asyncio.sleep(self.TIMEOUT)
        await service.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        await asyncio.sleep(self.SETTLE)

        self._assert_settled_by_cancellation_with(frames, {"status": "not_sent"})

    async def test_a_handler_that_fails_after_reporting_keeps_its_report(self):
        """An error while cleaning up after the report doesn't replace it."""
        service, frames = await self._service(function_call_timeout_secs=self.TIMEOUT)

        async def refund(params: FunctionCallParams):
            try:
                await asyncio.sleep(self.HANDLER_DURATION)
            except asyncio.CancelledError:
                await params.result_callback({"status": "submitted"})
                raise RuntimeError("cleanup failed")

        service.register_function("refund", refund)
        await self._run_call(service, "refund")
        await asyncio.sleep(self.SETTLE)

        self._assert_settled_by_cancellation_with(frames, {"status": "submitted"})

    async def test_a_handler_that_fails_while_cancelled_leaves_the_outcome_unknown(self):
        """A cancelled call whose handler raises is not reported as having failed."""
        service, frames = await self._service(function_call_timeout_secs=self.TIMEOUT)

        async def refund(params: FunctionCallParams):
            try:
                await asyncio.sleep(self.HANDLER_DURATION)
            except asyncio.CancelledError:
                raise RuntimeError("cleanup failed")

        service.register_function("refund", refund)
        await self._run_call(service, "refund")
        await asyncio.sleep(self.SETTLE)

        self._assert_settled_by_cancellation_with(frames, None)

    async def test_a_handler_that_reports_none_while_cancelled_settles_as_completed(self):
        service, frames = await self._service(function_call_timeout_secs=self.TIMEOUT)
        service.register_function("refund", self._reporting_handler(None))

        await self._run_call(service, "refund")
        await asyncio.sleep(self.SETTLE)

        self._assert_settled_by_cancellation_with(frames, "COMPLETED")

    async def test_a_handler_still_unwinding_after_the_cancel_timeout_is_cancelled_again(self):
        """A slow lookup after the cancellation can't hold the call open."""
        service, frames = await self._service(function_call_timeout_secs=self.TIMEOUT)
        service.FUNCTION_CALL_CANCEL_TIMEOUT_SECS = self.TIMEOUT
        lookup_cut_short = asyncio.Event()

        async def refund(params: FunctionCallParams):
            try:
                await asyncio.sleep(self.HANDLER_DURATION)
            except asyncio.CancelledError:
                try:
                    await asyncio.sleep(self.HANDLER_DURATION)
                except asyncio.CancelledError:
                    lookup_cut_short.set()
                    raise
                await params.result_callback({"status": "submitted"})
                raise

        service.register_function("refund", refund)
        await self._run_call(service, "refund")
        await asyncio.wait_for(lookup_cut_short.wait(), timeout=5)
        await asyncio.sleep(self.SETTLE)

        self._assert_settled_by_cancellation_with(frames, None)

    async def test_a_handler_that_ignores_its_cancellation_cant_hold_the_call(self):
        """A handler that won't stop is left behind, and its late report rejected."""
        service, frames = await self._service(function_call_timeout_secs=self.TIMEOUT)
        service.FUNCTION_CALL_CANCEL_TIMEOUT_SECS = self.TIMEOUT
        reported = asyncio.Event()
        settled_before_the_report = []

        async def refund(params: FunctionCallParams):
            try:
                await asyncio.sleep(self.HANDLER_DURATION)
            except asyncio.CancelledError:
                for _ in range(2):
                    try:
                        await asyncio.sleep(self.TIMEOUT * 3)
                    except asyncio.CancelledError:
                        pass
                settled_before_the_report.append(
                    any(isinstance(frame, FunctionCallCancelFrame) for frame in frames)
                )
                await params.result_callback({"status": "submitted"})
                reported.set()
                raise

        service.register_function("refund", refund)
        await self._run_call(service, "refund")
        await asyncio.wait_for(reported.wait(), timeout=5)
        await asyncio.sleep(self.SETTLE)

        self.assertEqual(settled_before_the_report, [True])
        self._assert_settled_by_cancellation_with(frames, None)

    async def test_a_report_after_an_abandoned_cancellation_is_rejected(self):
        """A cancellation cut short doesn't leave the call taking reports silently."""
        service, frames = await self._service()
        callbacks = []
        unwinding = asyncio.Event()
        warnings_logged = []
        sink = logger.add(lambda m: warnings_logged.append(m.record["message"]), level="WARNING")
        self.addCleanup(logger.remove, sink)

        async def refund(params: FunctionCallParams):
            callbacks.append(params.result_callback)
            try:
                await asyncio.sleep(self.HANDLER_DURATION)
            except asyncio.CancelledError:
                unwinding.set()
                await asyncio.sleep(self.HANDLER_DURATION)
                raise

        service.register_function("refund", refund)
        await self._run_call(service, "refund")
        await asyncio.sleep(self.TIMEOUT)
        cancelling = asyncio.create_task(
            service.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        )
        await asyncio.wait_for(unwinding.wait(), timeout=5)
        cancelling.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await cancelling
        await callbacks[0]({"too": "late"})

        self.assertFalse(any(isinstance(frame, FunctionCallCancelFrame) for frame in frames))
        self.assertTrue(any("Ignoring result" in message for message in warnings_logged))

    async def test_a_cancelled_handler_that_reports_nothing_leaves_the_outcome_unknown(self):
        service, frames = await self._service()

        async def silent(params: FunctionCallParams):
            await asyncio.sleep(self.HANDLER_DURATION)

        service.register_function("refund", silent)
        await self._run_call(service, "refund")
        await asyncio.sleep(self.TIMEOUT)
        await service.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        await asyncio.sleep(self.SETTLE)

        self._assert_settled_by_cancellation_with(frames, None)

    async def test_a_report_after_the_cancellation_is_settled_is_rejected(self):
        """A handler that outlives its call can't settle it again later."""
        service, frames = await self._service()
        callbacks = []

        async def leaky(params: FunctionCallParams):
            callbacks.append(params.result_callback)
            await asyncio.sleep(self.HANDLER_DURATION)

        service.register_function("refund", leaky)
        await self._run_call(service, "refund")
        await asyncio.sleep(self.TIMEOUT)
        await service.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        await asyncio.sleep(self.SETTLE)
        await callbacks[0]({"too": "late"})

        self._assert_settled_by_cancellation_with(frames, None)

    async def test_handler_finishing_within_the_deadline_is_untouched(self):
        service, frames = await self._service(function_call_timeout_secs=self.HANDLER_DURATION)

        async def quick(params: FunctionCallParams):
            await asyncio.sleep(self.TIMEOUT)
            await params.result_callback({"ok": True})

        service.register_function("quick", quick)
        await self._run_call(service, "quick")
        await asyncio.sleep(self.SETTLE)

        self.assertEqual(
            [type(frame) for frame in frames],
            [FunctionCallsStartedFrame, FunctionCallInProgressFrame, FunctionCallResultFrame],
        )
        self.assertEqual(frames[-1].result, {"ok": True})

    async def test_deferred_result_after_the_handler_returns_is_delivered(self):
        """The deadline covers the handler; a call it deferred still settles."""
        service, frames = await self._service(function_call_timeout_secs=self.TIMEOUT)
        deferred = {}

        async def defer(params: FunctionCallParams):
            deferred["result_callback"] = params.result_callback

        service.register_function("defer", defer, cancel_on_interruption=False)
        await self._run_call(service, "defer")
        await asyncio.sleep(self.SETTLE)

        await deferred["result_callback"]({"ok": True})

        self.assertEqual(
            [type(frame) for frame in frames],
            [
                FunctionCallsStartedFrame,
                FunctionCallInProgressFrame,
                BackgroundWorkStartedFrame,
                FunctionCallResultFrame,
                BackgroundWorkFinishedFrame,
            ],
        )
        self.assertEqual(frames[-2].result, {"ok": True})

    async def test_timeout_settles_a_call_with_no_task_left_to_cancel(self):
        """The handler can finish while the deadline is being processed.

        Its task is gone by the time the cancellation lands, but the deadline
        has already settled the call and rejected its result, so the pipeline
        still has to be told the call is over.
        """
        service, frames = await self._service(function_call_timeout_secs=self.TIMEOUT)
        cancelled = []
        entered = asyncio.Event()
        timed_out = asyncio.Event()
        create_task = service.create_task
        held_back = []

        @service.event_handler("on_function_calls_cancelled")
        async def on_cancelled(service, function_calls):
            cancelled.extend(f.tool_call_id for f in function_calls)

        async def finish(params: FunctionCallParams):
            entered.set()
            await timed_out.wait()
            await params.result_callback({"ok": True})

        def hold_back_cancellation(coroutine, *args, **kwargs):
            """Run the deadline's cancellation only once the handler has finished."""
            if held_back:
                return create_task(coroutine, *args, **kwargs)

            async def once_the_handler_is_gone():
                await _wait_until(lambda: service.running_function_calls() == [])
                await coroutine

            held_back.append(coroutine)
            timed_out.set()
            return create_task(once_the_handler_is_gone(), *args, **kwargs)

        service.register_function("finish", finish)
        await self._run_call(service, "finish")
        await asyncio.wait_for(entered.wait(), timeout=5)
        # The deadline is armed before the handler starts, so the next task the
        # service creates is the one cancelling the call.
        with patch.object(service, "create_task", side_effect=hold_back_cancellation):
            await _wait_until(lambda: cancelled == ["call_1"])

        self.assertEqual(
            [type(frame) for frame in frames],
            [FunctionCallsStartedFrame, FunctionCallInProgressFrame, FunctionCallCancelFrame],
        )
        self.assertEqual(frames[-1].tool_call_id, "call_1")
        self.assertTrue(frames[-1].run_llm)

    async def test_cancelling_the_sequential_runner_cancels_its_call(self):
        """A runner going away takes the call it was running with it."""
        service, frames = await self._service(run_in_parallel=False)

        rolled_back = []

        async def slow(params: FunctionCallParams):
            try:
                await asyncio.sleep(self.HANDLER_DURATION)
                await params.result_callback({"ok": True})
            except asyncio.CancelledError:
                rolled_back.append(params.tool_call_id)
                raise

        service.register_function("slow", slow)
        await self._run_call(service, "slow")
        await asyncio.sleep(self.TIMEOUT)

        # Stopping the service takes its sequential runner away.
        await service.process_frame(EndFrame(), FrameDirection.DOWNSTREAM)
        await asyncio.sleep(self.SETTLE)

        self.assertEqual(rolled_back, ["call_1"])
        self.assertFalse(any(isinstance(frame, FunctionCallResultFrame) for frame in frames))

    async def test_a_call_cancelled_before_it_starts_still_sends_its_in_progress_frame(self):
        """The aggregator settles a cancel against the call's in-progress frame."""
        service, frames = await self._service()
        ran = []

        async def tool(params: FunctionCallParams):
            ran.append(params.tool_call_id)

        service.register_function("tool", tool)
        await self._run_call(service, "tool")
        # Cancel before the call's task gets its first step.
        await service.cancel_function_calls()
        await asyncio.sleep(self.TIMEOUT)

        self.assertEqual(ran, [])
        self.assertEqual(
            [type(frame) for frame in frames],
            [FunctionCallsStartedFrame, FunctionCallInProgressFrame, FunctionCallCancelFrame],
        )

    async def test_a_call_that_reported_its_result_is_not_cancelled(self):
        """A handler still running after its final result keeps that result."""
        service, frames = await self._service()
        cancelled = []
        cleaned_up = []

        @service.event_handler("on_function_calls_cancelled")
        async def on_cancelled(service, function_calls):
            cancelled.extend(f.tool_call_id for f in function_calls)

        async def tool(params: FunctionCallParams):
            await params.result_callback({"answer": 42})
            await asyncio.sleep(self.TIMEOUT)
            cleaned_up.append(params.tool_call_id)

        service.register_function("tool", tool)
        await self._run_call(service, "tool")
        await asyncio.sleep(self.TIMEOUT / 2)

        self.assertEqual(await service.cancel_function_calls(), [])
        await asyncio.sleep(self.SETTLE)

        self.assertEqual(cleaned_up, ["call_1"])
        self.assertEqual(cancelled, [])
        self.assertFalse(any(isinstance(frame, FunctionCallCancelFrame) for frame in frames))
        self.assertEqual(frames[-1].result, {"answer": 42})

    async def test_per_tool_timeout_overrides_the_global_one(self):
        service, frames = await self._service(function_call_timeout_secs=10.0)

        async def slow(params: FunctionCallParams):
            await asyncio.sleep(self.HANDLER_DURATION)
            await params.result_callback({"ok": True})

        service.register_function("slow", slow, timeout_secs=self.TIMEOUT)
        await self._run_call(service, "slow")
        await asyncio.sleep(self.SETTLE)

        self.assertIsInstance(frames[-1], FunctionCallCancelFrame)

    async def test_no_timeout_configured_leaves_the_call_running(self):
        service, frames = await self._service()

        async def slow(params: FunctionCallParams):
            await asyncio.sleep(self.HANDLER_DURATION)
            await params.result_callback({"ok": True})

        service.register_function("slow", slow)
        await self._run_call(service, "slow")
        await asyncio.sleep(self.SETTLE)

        self.assertIsInstance(frames[-1], FunctionCallResultFrame)
        self.assertEqual(frames[-1].result, {"ok": True})

    async def test_intermediate_result_does_not_disarm_the_deadline(self):
        """An update isn't a result, so it can't buy the handler more time."""
        service, frames = await self._service()
        side_effects = []
        rolled_back = []

        async def progress_then_hang(params: FunctionCallParams):
            try:
                await params.result_callback(
                    "working", properties=FunctionCallResultProperties(is_final=False)
                )
                await asyncio.sleep(self.HANDLER_DURATION)
                side_effects.append(params.tool_call_id)
                await params.result_callback({"ok": True})
            except asyncio.CancelledError:
                rolled_back.append(params.tool_call_id)
                raise

        service.register_function(
            "progress",
            progress_then_hang,
            cancel_on_interruption=False,
            timeout_secs=self.TIMEOUT,
        )
        await self._run_call(service, "progress")
        await asyncio.sleep(self.SETTLE)

        self.assertEqual(side_effects, [])
        self.assertEqual(rolled_back, ["call_1"])
        self.assertEqual(
            [type(frame) for frame in frames],
            [
                FunctionCallsStartedFrame,
                FunctionCallInProgressFrame,
                BackgroundWorkStartedFrame,
                FunctionCallResultFrame,
                FunctionCallCancelFrame,
                BackgroundWorkFinishedFrame,
            ],
        )
        self.assertFalse(frames[3].properties.is_final)
        self.assertTrue(frames[-2].run_llm)

    async def test_a_hanging_async_tool_times_out_without_any_update(self):
        """Control for the test above, differing only in the missing update."""
        service, frames = await self._service()
        rolled_back = []

        async def hang(params: FunctionCallParams):
            try:
                await asyncio.sleep(self.HANDLER_DURATION)
                await params.result_callback({"ok": True})
            except asyncio.CancelledError:
                rolled_back.append(params.tool_call_id)
                raise

        service.register_function(
            "hang",
            hang,
            cancel_on_interruption=False,
            timeout_secs=self.TIMEOUT,
        )
        await self._run_call(service, "hang")
        await asyncio.sleep(self.SETTLE)

        self.assertEqual(rolled_back, ["call_1"])
        self.assertEqual(
            [type(frame) for frame in frames],
            [
                FunctionCallsStartedFrame,
                FunctionCallInProgressFrame,
                BackgroundWorkStartedFrame,
                FunctionCallCancelFrame,
                BackgroundWorkFinishedFrame,
            ],
        )
        self.assertTrue(frames[-2].run_llm)


class TestFunctionCallError(unittest.IsolatedAsyncioTestCase):
    """A handler that raises settles its call instead of holding it open."""

    TIMEOUT = 0.1
    SETTLE = 0.6

    async def _service(self, **kwargs) -> tuple[MockLLMService, list, list]:
        service = MockLLMService(**kwargs)
        await _set_up(service)
        # The sequential runner starts with the service.
        await service.process_frame(StartFrame(), FrameDirection.DOWNSTREAM)
        self.addAsyncCleanup(service.cleanup)

        broadcast_frames = []
        errors = []

        async def mock_broadcast_frame(frame_cls, **frame_kwargs):
            broadcast_frames.append(frame_cls(**frame_kwargs))

        async def mock_push_error(**kwargs):
            errors.append(kwargs)

        service.broadcast_frame = mock_broadcast_frame
        service.push_error = mock_push_error
        return service, broadcast_frames, errors

    async def _run_call(self, service: MockLLMService, function_name: str, tool_call_id="call_1"):
        await service.run_function_calls(
            [
                FunctionCallFromLLM(
                    function_name=function_name,
                    tool_call_id=tool_call_id,
                    arguments={},
                    context=LLMContext(),
                )
            ]
        )

    async def test_a_raising_handler_settles_its_call(self):
        service, frames, errors = await self._service()

        async def boom(params: FunctionCallParams):
            raise RuntimeError("kaboom")

        service.register_function("boom", boom)
        await self._run_call(service, "boom")
        await asyncio.sleep(self.SETTLE)

        self.assertEqual(
            [type(frame) for frame in frames],
            [FunctionCallsStartedFrame, FunctionCallInProgressFrame, FunctionCallResultFrame],
        )
        self.assertEqual(frames[-1].result, "The function `boom` failed and returned no result.")

    async def test_a_raising_handler_still_reports_the_error_upstream(self):
        service, _, errors = await self._service()

        async def boom(params: FunctionCallParams):
            raise RuntimeError("kaboom")

        service.register_function("boom", boom)
        await self._run_call(service, "boom")
        await asyncio.sleep(self.SETTLE)

        self.assertEqual(len(errors), 1)
        self.assertIn("kaboom", errors[0]["error_msg"])
        self.assertIsInstance(errors[0]["exception"], RuntimeError)

    async def test_the_exception_is_kept_out_of_the_llm_context(self):
        """Exception text reaches the user through the LLM; the ErrorFrame carries it instead."""
        service, frames, _ = await self._service()

        async def boom(params: FunctionCallParams):
            raise RuntimeError("connection refused: token=sk-secret")

        service.register_function("boom", boom)
        await self._run_call(service, "boom")
        await asyncio.sleep(self.SETTLE)

        self.assertNotIn("sk-secret", frames[-1].result)
        self.assertNotIn("connection refused", frames[-1].result)

    async def test_a_handler_that_reports_then_raises_keeps_its_result(self):
        service, frames, _ = await self._service()

        async def report_then_boom(params: FunctionCallParams):
            await params.result_callback({"ok": True})
            raise RuntimeError("kaboom")

        service.register_function("report_then_boom", report_then_boom)
        await self._run_call(service, "report_then_boom")
        await asyncio.sleep(self.SETTLE)

        results = [f for f in frames if isinstance(f, FunctionCallResultFrame)]
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].result, {"ok": True})

    async def test_a_raising_handler_does_not_also_time_out(self):
        """The deadline is cancelled on the way out, so the call settles once."""
        service, frames, _ = await self._service(function_call_timeout_secs=self.TIMEOUT)

        async def boom(params: FunctionCallParams):
            raise RuntimeError("kaboom")

        service.register_function("boom", boom)
        await self._run_call(service, "boom")
        await asyncio.sleep(self.SETTLE)

        self.assertFalse(any(isinstance(f, FunctionCallCancelFrame) for f in frames))

    async def test_the_sequential_runner_survives_a_raising_handler(self):
        service, frames, _ = await self._service(run_in_parallel=False)

        async def boom(params: FunctionCallParams):
            raise RuntimeError("kaboom")

        async def fine(params: FunctionCallParams):
            await params.result_callback({"ok": True})

        service.register_function("boom", boom)
        service.register_function("fine", fine)
        await self._run_call(service, "boom")
        await self._run_call(service, "fine", tool_call_id="call_2")
        await asyncio.sleep(self.SETTLE)

        results = [f for f in frames if isinstance(f, FunctionCallResultFrame)]
        self.assertEqual([f.tool_call_id for f in results], ["call_1", "call_2"])
        self.assertEqual(results[-1].result, {"ok": True})


class TestSetSystemInstruction(unittest.IsolatedAsyncioTestCase):
    """Coverage for `LLMService.set_system_instruction`."""

    def test_replaces_the_prompt_and_keeps_appended_text(self):
        service = MockLLMService(system_instruction="APP")
        service.append_system_instruction("GUIDE")
        service.set_system_instruction("AGENT")
        self.assertEqual(service.settings.system_instruction, "AGENT\n\nGUIDE")

    async def test_a_settings_frame_replaces_it(self):
        service = MockLLMService()
        service.set_system_instruction("AGENT")
        await _update_settings(service, LLMSettings(system_instruction="NEW"))
        self.assertEqual(service.settings.system_instruction, "NEW")

    def test_reaches_the_session_properties_of_a_realtime_service(self):
        for instruction in ("AGENT", None):
            with self.subTest(instruction=instruction):
                service = OpenAIRealtimeLLMService(
                    api_key="test",
                    settings=OpenAIRealtimeLLMService.Settings(system_instruction="APP"),
                )
                service.set_system_instruction(instruction)
                self.assertEqual(service.settings.system_instruction, instruction)
                self.assertEqual(service.settings.session_properties.instructions, instruction)


class TestAppendSystemInstruction(unittest.IsolatedAsyncioTestCase):
    """Coverage for `LLMService.append_system_instruction`."""

    def _service(self, system_instruction: str | None = None) -> MockLLMService:
        # Construct with the prompt so the base snapshot happens the real way
        # (in __init__), rather than poking _base_system_instruction directly.
        return MockLLMService(system_instruction=system_instruction)

    def test_append_preserves_existing_prompt(self):
        service = self._service("APP")
        service.append_system_instruction("GUIDE")
        self.assertEqual(service.settings.system_instruction, "APP\n\nGUIDE")

    def test_append_with_no_base_uses_text_alone(self):
        service = self._service(None)
        service.append_system_instruction("GUIDE")
        self.assertEqual(service.settings.system_instruction, "GUIDE")

    def test_multiple_appends_join_in_order(self):
        service = self._service("APP")
        service.append_system_instruction("G1")
        service.append_system_instruction("G2")
        self.assertEqual(service.settings.system_instruction, "APP\n\nG1\n\nG2")

    async def test_composition_is_logged_only_when_it_changes(self):
        service = self._service("APP")
        logged: list[str] = []
        handler_id = logger.add(
            lambda message: logged.append(str(message)), level="DEBUG", format="{message}"
        )
        try:
            service.append_system_instruction("GUIDE")
            # Every tool sync recomposes; an unchanged instruction stays quiet.
            await _sync_tools(service)
            await _sync_tools(service)
            service.append_system_instruction("MORE")
        finally:
            logger.remove(handler_id)
        composed = [line for line in logged if "System instruction composed" in line]
        self.assertEqual(len(composed), 2)
        self.assertIn("APP\n\nGUIDE\n", composed[0])
        self.assertIn("MORE", composed[1])

    async def test_appended_guide_survives_turn_completion_toggle(self):
        service = self._service("APP")
        service.append_system_instruction("GUIDE")

        # Enabling turn completion composes after the appended guide, once.
        await _update_settings(service, LLMSettings(extensions=[LLMTurnCompletionLLMExtension]))
        composed = service.settings.system_instruction
        self.assertTrue(composed.startswith("APP\n\nGUIDE\n\n"))
        self.assertEqual(composed.count("GUIDE"), 1)

        # Disabling restores base + guide (without the turn instructions).
        with self.assertWarns(DeprecationWarning):
            await _update_settings(service, LLMSettings(filter_incomplete_user_turns=False))
        self.assertEqual(service.settings.system_instruction, "APP\n\nGUIDE")

    async def test_runtime_system_instruction_update_preserves_appended(self):
        service = self._service("APP")
        service.append_system_instruction("GUIDE")

        # A runtime system_instruction change replaces the base but keeps the
        # appended guide composed onto the end.
        await _update_settings(service, LLMSettings(system_instruction="NEW"))
        self.assertEqual(service.settings.system_instruction, "NEW\n\nGUIDE")

    async def test_base_set_after_append_composes(self):
        # No base at construction; the guide is appended first, then the user
        # sets a system_instruction at runtime. The guide is retained.
        service = self._service(None)
        service.append_system_instruction("GUIDE")
        self.assertEqual(service.settings.system_instruction, "GUIDE")

        await _update_settings(service, LLMSettings(system_instruction="APP"))
        self.assertEqual(service.settings.system_instruction, "APP\n\nGUIDE")

    async def test_appended_guide_survives_async_tool_cancellation(self):
        async def handler(params):
            pass

        service = self._service("APP")
        service.append_system_instruction("GUIDE")

        # A cancellable tool composes its instructions after the appended guide,
        # without duplicating it.
        service.register_function(
            "write_report", handler, cancel_on_interruption=False, cancellable_by_llm=True
        )
        await _sync_tools(service)
        composed = service.settings.system_instruction
        self.assertTrue(composed.startswith("APP\n\nGUIDE\n\n"))
        self.assertEqual(composed.count("GUIDE"), 1)
        self.assertNotEqual(composed, "APP\n\nGUIDE")


class TestCancellationToolBehaviour(unittest.IsolatedAsyncioTestCase):
    """What the built-in tools report and refuse."""

    @staticmethod
    async def _handler(params):
        # Runs until it is cancelled.
        await asyncio.Event().wait()

    async def _service(self, **kwargs) -> tuple[MockLLMService, list]:
        """A set-up service, and the frames it broadcasts."""
        service = MockLLMService(**kwargs)
        frames = []

        async def record_broadcast(frame_cls, **frame_kwargs):
            frames.append(frame_cls(**frame_kwargs))

        service.broadcast_frame = record_broadcast
        service.register_function(
            "write_report", self._handler, cancel_on_interruption=False, cancellable_by_llm=True
        )
        service.register_function(
            "get_current_weather", self._handler, cancel_on_interruption=False
        )
        await _set_up(service)
        self.addAsyncCleanup(service.cleanup)
        return service, frames

    async def _service_with_running_calls(self) -> tuple[MockLLMService, list]:
        """A service running two calls, one cancellable and one not."""
        service, frames = await self._service()
        await self._start_calls(
            service, ("write_report", "call-1"), ("get_current_weather", "call-2")
        )
        return service, frames

    async def _start_calls(self, service: MockLLMService, *calls: tuple[str, str]):
        await service.run_function_calls(
            [
                FunctionCallFromLLM(
                    function_name=name, tool_call_id=call_id, arguments={}, context=LLMContext()
                )
                for name, call_id in calls
            ]
        )

    async def _invoke(self, service, frames: list, name: str, arguments: dict):
        await service.run_function_calls(
            [
                FunctionCallFromLLM(
                    function_name=name,
                    tool_call_id="builtin-call",
                    arguments=arguments,
                    context=LLMContext(),
                )
            ]
        )
        while not (
            results := [
                f
                for f in frames
                if isinstance(f, FunctionCallResultFrame) and f.tool_call_id == "builtin-call"
            ]
        ):
            await asyncio.sleep(0.01)
        return results[0].result

    async def test_cancelling_falls_back_to_the_only_running_call(self):
        # Omitting tool_call_id with one call running means that call, which is
        # why the schema doesn't ask for it.
        service, frames = await self._service_with_running_calls()
        result = await self._invoke(service, frames, cancel_tool_name("write_report"), {})
        self.assertEqual(result["cancelled"], "call-1")
        self.assertEqual(
            [f.tool_call_id for f in frames if isinstance(f, FunctionCallCancelFrame)], ["call-1"]
        )

    async def test_cancelling_by_tool_call_id(self):
        service, frames = await self._service_with_running_calls()
        result = await self._invoke(
            service, frames, cancel_tool_name("write_report"), {"tool_call_id": "call-1"}
        )
        self.assertEqual(result["cancelled"], "call-1")

    async def test_refused_when_no_such_call_is_running(self):
        service, frames = await self._service()
        result = await self._invoke(service, frames, cancel_tool_name("write_report"), {})
        self.assertIsNone(result["cancelled"])

    async def test_ambiguous_call_asks_for_a_tool_call_id(self):
        service, frames = await self._service_with_running_calls()
        # A second call of the same tool: the tool name no longer picks one out.
        await self._start_calls(service, ("write_report", "call-3"))
        result = await self._invoke(service, frames, cancel_tool_name("write_report"), {})
        self.assertIsNone(result["cancelled"])
        self.assertEqual({r["tool_call_id"] for r in result["running"]}, {"call-1", "call-3"})

    async def test_a_call_covered_only_by_the_deprecated_flag_is_cancelled(self):
        # The flag advertises a cancel tool for every async tool, so the same
        # calls it advertises against have to be the ones it can stop.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            service = MockLLMService(enable_async_tool_cancellation=True)
        frames = []

        async def record_broadcast(frame_cls, **frame_kwargs):
            frames.append(frame_cls(**frame_kwargs))

        service.broadcast_frame = record_broadcast
        service.register_function("write_report", self._handler, cancel_on_interruption=False)
        await _set_up(service)
        self.addAsyncCleanup(service.cleanup)
        await self._start_calls(service, ("write_report", "call-1"))

        result = await self._invoke(service, frames, cancel_tool_name("write_report"), {})

        self.assertEqual(result["cancelled"], "call-1")


class TestAsyncToolCancellationExposure(unittest.IsolatedAsyncioTestCase):
    """A cancellable tool brings its own cancel tool, named for it."""

    @staticmethod
    async def _handler(params):
        pass

    async def _sync(self, service):
        await _sync_tools(service)

    def _advertised(self, service) -> set:
        return set(service.get_llm_adapter().builtin_tools)

    async def test_a_cancellable_tool_gets_its_own_cancel_tool(self):
        service = MockLLMService()
        service.register_function(
            "write_report", self._handler, cancel_on_interruption=False, cancellable_by_llm=True
        )
        await self._sync(service)
        self.assertEqual(self._advertised(service), {cancel_tool_name("write_report")})
        self.assertTrue(service.has_function(cancel_tool_name("write_report")))

    async def test_built_in_tools_are_sent_alone_when_there_are_no_others(self):
        service = MockLLMService()
        service.register_function(
            "write_report", self._handler, cancel_on_interruption=False, cancellable_by_llm=True
        )
        await self._sync(service)
        converted = service.get_llm_adapter().from_standard_tools(NOT_GIVEN)
        self.assertEqual(
            [t["function"]["name"] for t in converted], [cancel_tool_name("write_report")]
        )

    async def test_the_cancel_tool_does_not_ask_for_a_tool_call_id(self):
        # Requiring it would make every cancellation go looking for an id first,
        # including the common case of one call running.
        service = MockLLMService()
        service.register_function(
            "write_report", self._handler, cancel_on_interruption=False, cancellable_by_llm=True
        )
        await self._sync(service)
        schema = service.get_llm_adapter().builtin_tools[cancel_tool_name("write_report")]
        self.assertEqual(schema.required, [])
        self.assertIn("tool_call_id", schema.properties)

    async def test_a_tool_that_did_not_opt_in_gets_none(self):
        service = MockLLMService()
        service.register_function(
            "write_report", self._handler, cancel_on_interruption=False, cancellable_by_llm=True
        )
        service.register_function(
            "get_current_weather", self._handler, cancel_on_interruption=False
        )
        await self._sync(service)
        # The weather tool has no cancel tool, so there is nothing to call against it.
        self.assertNotIn(cancel_tool_name("get_current_weather"), self._advertised(service))

    async def test_nothing_advertised_without_a_cancellable_tool(self):
        service = MockLLMService()
        service.register_function(
            "get_current_weather", self._handler, cancel_on_interruption=False
        )
        await self._sync(service)
        self.assertEqual(self._advertised(service), set())

    async def test_withdrawn_when_the_cancellable_tool_goes(self):
        service = MockLLMService()
        service.register_function(
            "write_report", self._handler, cancel_on_interruption=False, cancellable_by_llm=True
        )
        await self._sync(service)
        service.unregister_function("write_report")
        await self._sync(service)
        self.assertEqual(self._advertised(service), set())

    async def test_cancellable_by_llm_ignored_on_a_synchronous_tool(self):
        # There is no moment at which the LLM could cancel a call it is waiting on.
        service = MockLLMService()
        service.register_function("lookup", self._handler, cancellable_by_llm=True)
        await self._sync(service)
        self.assertEqual(self._advertised(service), set())

    async def test_deprecated_flag_covers_every_async_tool(self):
        with self.assertWarns(DeprecationWarning):
            service = MockLLMService(enable_async_tool_cancellation=True)
        service.register_function(
            "get_current_weather", self._handler, cancel_on_interruption=False
        )
        await self._sync(service)
        self.assertIn(cancel_tool_name("get_current_weather"), self._advertised(service))

    async def test_deprecated_flag_needs_an_async_tool(self):
        with self.assertWarns(DeprecationWarning):
            service = MockLLMService(enable_async_tool_cancellation=True)
        await self._sync(service)
        self.assertEqual(self._advertised(service), set())


class TestAsyncToolInstructions(unittest.IsolatedAsyncioTestCase):
    """The async-tool guidance follows the registry, however a tool got there."""

    @staticmethod
    async def _handler(params):
        pass

    def _composed(self, service) -> str:
        return service.settings.system_instruction or ""

    async def test_manual_async_registration(self):
        service = MockLLMService(system_instruction="BASE")
        service.register_function("weather", self._handler, cancel_on_interruption=False)
        # A manual registration never goes through the advertised-tool path, and a
        # context can advertise nothing at all; the sync still settles the registry.
        await _sync_tools(service)
        self.assertIn("ASYNC TOOLS:", self._composed(service))

    async def test_advertised_async_tool(self):
        service = MockLLMService(system_instruction="BASE")
        service.register_function("weather", self._handler, cancel_on_interruption=False)
        await _sync_tools(service, LLMContext(tools=NOT_GIVEN))
        self.assertIn("ASYNC TOOLS:", self._composed(service))

    async def test_absent_without_async_tools(self):
        service = MockLLMService(system_instruction="BASE")
        service.register_function("weather", self._handler)
        await _sync_tools(service)
        self.assertNotIn("ASYNC TOOLS:", self._composed(service))
        self.assertEqual(self._composed(service), "BASE")

    async def test_absent_for_a_cancel_tool_alone(self):
        # A cancel tool registers as synchronous, so it never brings the async
        # guidance in on its own.
        service = MockLLMService(system_instruction="BASE")
        service.register_function(
            "write_report", self._handler, cancel_on_interruption=False, cancellable_by_llm=True
        )
        await _sync_tools(service)
        service.unregister_function("write_report")
        await _sync_tools(service)
        self.assertNotIn("ASYNC TOOLS:", self._composed(service))


async def get_current_weather(params: FunctionCallParams, location: str):
    """Get the current weather.

    Args:
        location: The city and state, e.g. "San Francisco, CA".
    """
    await params.result_callback({"conditions": "sunny"})


class TestProcessFrameToolWiring(unittest.IsolatedAsyncioTestCase):
    """process_frame syncs handlers from the context frame's advertised tools."""

    async def test_context_frame_syncs_registered_direct_functions(self):
        service = MockLLMService()
        ctx = LLMContext(tools=[get_current_weather])
        await service.process_frame(LLMContextFrame(context=ctx), FrameDirection.DOWNSTREAM)
        self.assertTrue(service.has_function("get_current_weather"))

    async def test_base_service_does_not_handle_set_tools_frame(self):
        # The base service syncs handlers only from the context frame. An
        # LLMSetToolsFrame is a pure aggregator concern here; only realtime
        # services that run continuously handle it for handler sync.
        service = MockLLMService()
        tools = LLMContext(tools=[get_current_weather]).tools
        await service.process_frame(LLMSetToolsFrame(tools=tools), FrameDirection.DOWNSTREAM)
        self.assertFalse(service.has_function("get_current_weather"))


class TestTurnCompletionSettingsDeprecation(unittest.IsolatedAsyncioTestCase):
    """The turn-completion settings belong to the user turn strategy.

    ``LLMTurnCompletionUserTurnStopStrategy`` enables them over an
    ``LLMUpdateSettingsFrame`` and is also what finalizes the user turn from the
    resulting verdict, so an application that sets them on the service directly
    gets the marker protocol with nothing waiting on it.
    """

    def test_filter_incomplete_user_turns_at_construction_warns(self):
        with self.assertWarns(DeprecationWarning) as ctx:
            MockLLMService(filter_incomplete_user_turns=True)
        self.assertIn("FilterIncompleteUserTurnStrategies", str(ctx.warning))

    def test_user_turn_completion_config_at_construction_warns(self):
        with self.assertWarns(DeprecationWarning) as ctx:
            MockLLMService(user_turn_completion_config=UserTurnCompletionConfig())
        self.assertIn("FilterIncompleteUserTurnStrategies(config=...)", str(ctx.warning))

    def test_construction_without_the_settings_is_silent(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            MockLLMService()
            # Spelling the fields out with their off values, the way concrete
            # services build their defaults, must not warn either.
            MockLLMService(filter_incomplete_user_turns=False, user_turn_completion_config=None)

    async def test_strategy_settings_update_is_silent(self):
        """The strategy's own update, which installs the extension, is how it is meant to arrive."""
        service = MockLLMService()
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            await service.process_frame(
                LLMUpdateSettingsFrame(
                    delta=LLMSettings(extensions=[LLMTurnCompletionLLMExtension])
                ),
                FrameDirection.DOWNSTREAM,
            )
        self.assertIsNotNone(service.get_extension(LLMTurnCompletionLLMExtension))

    async def test_the_flag_in_a_settings_update_warns_and_installs_the_extension(self):
        service = MockLLMService()
        with self.assertWarns(DeprecationWarning):
            await service.process_frame(
                LLMUpdateSettingsFrame(delta=LLMSettings(filter_incomplete_user_turns=True)),
                FrameDirection.DOWNSTREAM,
            )
        self.assertIsNotNone(service.get_extension(LLMTurnCompletionLLMExtension))


class TestToolHandlerErrorClassification(unittest.IsolatedAsyncioTestCase):
    """A tool handler's own failures say nothing about the LLM service."""

    async def _run_failing_tool(self, exception: Exception) -> list:
        service = MockLLMService()
        service.broadcast_frame = AsyncMock()

        async def failing_handler(params):
            raise exception

        service.register_function("call_some_api", failing_handler)

        errors = []

        async def capture_error(error):
            errors.append(error)

        service.push_error_frame = capture_error
        await _set_up(service)

        await service.run_function_calls(
            [
                FunctionCallFromLLM(
                    function_name="call_some_api",
                    tool_call_id="call_1",
                    arguments={},
                    context=LLMContext(),
                )
            ]
        )
        await _finish_function_calls(service)

        return service, errors

    async def test_http_error_from_a_tool_does_not_misconfigure_the_service(self):
        # A tool calls an unrelated API that answers 404. The LLM's own
        # credentials are fine, so it must stay usable.
        request = httpx.Request("GET", "https://weather.example.com/forecast")
        tool_error = httpx.HTTPStatusError(
            "Not Found", request=request, response=httpx.Response(404, request=request)
        )

        service, errors = await self._run_failing_tool(tool_error)

        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0].category, ErrorCategory.APPLICATION)
        self.assertTrue(service.is_usable)

    async def test_rejected_credentials_from_a_tool_leave_the_service_usable(self):
        # The same holds for a 401 from whatever the tool called.
        request = httpx.Request("GET", "https://weather.example.com/forecast")
        tool_error = httpx.HTTPStatusError(
            "Unauthorized", request=request, response=httpx.Response(401, request=request)
        )

        service, errors = await self._run_failing_tool(tool_error)

        self.assertEqual(errors[0].category, ErrorCategory.APPLICATION)
        self.assertTrue(service.is_usable)

    async def test_plain_tool_failures_are_still_reported(self):
        service, errors = await self._run_failing_tool(ValueError("bad arguments"))

        self.assertEqual(len(errors), 1)
        self.assertIn("call_some_api", errors[0].error)
        self.assertEqual(errors[0].category, ErrorCategory.APPLICATION)
