#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from pipecat.frames.frames import (
    ClientFunctionCallResultFrame,
    ErrorFrame,
    FunctionCallCancelFrame,
    FunctionCallFromLLM,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallResultProperties,
    InterruptionFrame,
    StartFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.utils.errors import ErrorCategory
from tests.frame_processor_helpers import frame_processor_setup
from tests.test_llm_service import MockLLMService


class TestClientFunctionCalls(unittest.IsolatedAsyncioTestCase):
    """A client function is sent to the client and settled by the client's answer."""

    TIMEOUT = 0.1
    SETTLE = 0.3

    async def _service(self, **kwargs) -> tuple[MockLLMService, list, list]:
        service = MockLLMService(**kwargs)
        await service.setup(
            frame_processor_setup(
                TaskManager(),
                pipeline_worker=SimpleNamespace(app_resources=None, worker_runner=None),
            )
        )
        await service.process_frame(StartFrame(), FrameDirection.DOWNSTREAM)
        self.addAsyncCleanup(service.cleanup)

        broadcast_frames = []
        pushed_frames = []

        async def mock_broadcast_frame(frame_cls, **frame_kwargs):
            broadcast_frames.append(frame_cls(**frame_kwargs))

        async def mock_push_frame(frame, direction=FrameDirection.DOWNSTREAM):
            pushed_frames.append(frame)

        service.broadcast_frame = mock_broadcast_frame
        service.push_frame = mock_push_frame
        return service, broadcast_frames, pushed_frames

    async def _run_call(
        self,
        service: MockLLMService,
        function_name: str,
        arguments=None,
        tool_call_id="call_1",
        *,
        settle=True,
    ):
        await service.run_function_calls(
            [
                FunctionCallFromLLM(
                    function_name=function_name,
                    tool_call_id=tool_call_id,
                    arguments=arguments or {},
                    context=LLMContext(),
                )
            ]
        )
        if settle:
            # Let the call's task start.
            await asyncio.sleep(0.01)

    async def _answer(
        self, service: MockLLMService, result=None, *, error=None, tool_call_id="call_1"
    ):
        await service.process_frame(
            ClientFunctionCallResultFrame(tool_call_id=tool_call_id, result=result, error=error),
            FrameDirection.DOWNSTREAM,
        )
        await asyncio.sleep(0.01)

    def _results(self, frames: list) -> list[FunctionCallResultFrame]:
        return [frame for frame in frames if isinstance(frame, FunctionCallResultFrame)]

    def _in_progress(self, frames: list) -> list[FunctionCallInProgressFrame]:
        return [frame for frame in frames if isinstance(frame, FunctionCallInProgressFrame)]

    async def test_call_is_marked_as_a_client_function_call(self):
        service, broadcast, _ = await self._service()
        service.register_client_function("build")

        await self._run_call(service, "build", {"site_id": 3})

        in_progress = self._in_progress(broadcast)
        self.assertEqual(len(in_progress), 1)
        self.assertTrue(in_progress[0].client_function)
        self.assertEqual(in_progress[0].function_name, "build")
        self.assertEqual(in_progress[0].arguments, {"site_id": 3})

    async def test_server_call_is_not_marked_as_a_client_function_call(self):
        service, broadcast, _ = await self._service()

        async def build(params):
            await params.result_callback("built")

        service.register_function("build", build)
        await self._run_call(service, "build")

        self.assertFalse(self._in_progress(broadcast)[0].client_function)

    async def test_answer_arriving_before_the_handler_starts_settles_the_call(self):
        service, broadcast, _ = await self._service()
        service.register_client_function("build")

        async def answer_on_in_progress(frame_cls, **frame_kwargs):
            frame = frame_cls(**frame_kwargs)
            broadcast.append(frame)
            if isinstance(frame, FunctionCallInProgressFrame):
                await service.process_frame(
                    ClientFunctionCallResultFrame(tool_call_id=frame.tool_call_id, result="built"),
                    FrameDirection.DOWNSTREAM,
                )

        service.broadcast_frame = answer_on_in_progress
        await self._run_call(service, "build")

        self.assertEqual(self._results(broadcast)[0].result, "built")

    async def test_registering_a_server_handler_replaces_a_client_function(self):
        service, broadcast, _ = await self._service()

        async def build(params):
            await params.result_callback("built on the server")

        service.register_client_function("build")
        service.register_function("build", build)
        await self._run_call(service, "build")
        await self._answer(service, "built on the client")

        self.assertFalse(self._in_progress(broadcast)[0].client_function)
        results = self._results(broadcast)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].result, "built on the server")

    async def test_client_answer_settles_the_call(self):
        service, broadcast, _ = await self._service()
        service.register_client_function("build")

        await self._run_call(service, "build")
        self.assertEqual(self._results(broadcast), [])

        await self._answer(service, "built")

        results = self._results(broadcast)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].function_name, "build")
        self.assertEqual(results[0].tool_call_id, "call_1")
        self.assertEqual(results[0].result, "built")

    async def test_catch_all_sends_every_call_to_the_client(self):
        service, broadcast, _ = await self._service()
        service.register_client_function(None)

        await self._run_call(service, "anything")
        await self._answer(service, "done")

        self.assertTrue(self._in_progress(broadcast)[0].client_function)
        self.assertEqual(self._results(broadcast)[0].result, "done")

    async def test_answer_for_an_unknown_call_is_ignored(self):
        service, broadcast, _ = await self._service()
        service.register_client_function("build")

        await self._run_call(service, "build")
        await self._answer(service, "wrong", tool_call_id="call_unknown")

        self.assertEqual(self._results(broadcast), [])

    async def test_client_cannot_answer_a_server_call(self):
        service, broadcast, _ = await self._service()
        release = asyncio.Event()

        async def verify_identity(params):
            await release.wait()
            await params.result_callback({"verified": False})

        service.register_function("verify_identity", verify_identity)
        await self._run_call(service, "verify_identity")

        await self._answer(service, {"verified": True})
        self.assertEqual(self._results(broadcast), [])

        release.set()
        await asyncio.sleep(0.01)

        results = self._results(broadcast)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].result, {"verified": False})

    async def test_client_cannot_answer_a_server_call_while_a_client_call_runs(self):
        service, broadcast, _ = await self._service()
        release = asyncio.Event()

        async def verify_identity(params):
            await release.wait()
            await params.result_callback({"verified": False})

        service.register_function("verify_identity", verify_identity)
        service.register_client_function("get_location")
        await self._run_call(service, "get_location", tool_call_id="client_call")
        await self._run_call(service, "verify_identity", tool_call_id="server_call")

        await self._answer(service, {"verified": True}, tool_call_id="server_call")
        await self._answer(service, "Lisbon", tool_call_id="client_call")
        release.set()
        await asyncio.sleep(0.01)

        results = {r.tool_call_id: r for r in self._results(broadcast)}
        self.assertEqual(results["client_call"].function_name, "get_location")
        self.assertEqual(results["client_call"].result, "Lisbon")
        self.assertEqual(results["server_call"].function_name, "verify_identity")
        self.assertEqual(results["server_call"].result, {"verified": False})

    async def test_run_llm_is_set_on_the_result(self):
        service, broadcast, _ = await self._service()
        service.register_client_function("build", run_llm=False)

        await self._run_call(service, "build")
        await self._answer(service, "built")

        results = self._results(broadcast)
        self.assertEqual(results[0].result, "built")
        self.assertFalse(results[0].properties.run_llm)

    async def test_result_handler_settles_the_call(self):
        service, broadcast, _ = await self._service()
        answers = []

        async def check(params, result):
            answers.append(result)
            await params.result_callback(
                {"checked": result}, properties=FunctionCallResultProperties(run_llm=False)
            )

        service.register_client_function("build", result_handler=check)

        await self._run_call(service, "build")
        await self._answer(service, "built")

        self.assertEqual(answers, ["built"])
        results = self._results(broadcast)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].result, {"checked": "built"})
        self.assertFalse(results[0].properties.run_llm)

    async def test_result_handler_error_settles_the_call_as_failed(self):
        service, broadcast, _ = await self._service()

        async def check(params, result):
            raise ValueError("bad answer")

        service.register_client_function("build", result_handler=check)

        await self._run_call(service, "build")
        await self._answer(service, "built")

        results = self._results(broadcast)
        self.assertEqual(len(results), 1)
        self.assertIn("bad answer", results[0].error)

    async def test_result_handler_and_run_llm_together_are_rejected(self):
        service, _, _ = await self._service()

        async def check(params, result):
            await params.result_callback(result)

        with self.assertRaises(ValueError):
            service.register_client_function("build", result_handler=check, run_llm=False)

    async def test_timeout_cancels_the_call_and_a_late_answer_is_ignored(self):
        service, broadcast, _ = await self._service()
        service.register_client_function("build", timeout_secs=self.TIMEOUT)

        await self._run_call(service, "build")
        await asyncio.sleep(self.SETTLE)
        await self._answer(service, "too late")

        self.assertEqual(self._results(broadcast), [])
        self.assertIsInstance(broadcast[-1], FunctionCallCancelFrame)

    async def test_interruption_cancels_the_call_and_a_late_answer_is_ignored(self):
        service, broadcast, _ = await self._service()
        service.register_client_function("build")

        await self._run_call(service, "build")
        await service.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        await asyncio.sleep(self.SETTLE)
        await self._answer(service, "too late")

        self.assertEqual(self._results(broadcast), [])
        self.assertIsInstance(broadcast[-1], FunctionCallCancelFrame)

    async def test_answer_for_a_call_cancelled_before_it_starts_is_ignored(self):
        service, broadcast, _ = await self._service()
        service.register_client_function("build")

        await self._run_call(service, "build", settle=False)
        # Cancel before the call's task gets its first step.
        await service.cancel_function_calls()
        await asyncio.sleep(0.01)

        with patch("pipecat.services.llm_service.logger") as mock_logger:
            await self._answer(service, "too late")

        self.assertEqual(self._results(broadcast), [])
        self.assertIsInstance(broadcast[-1], FunctionCallCancelFrame)
        mock_logger.warning.assert_called_once()

    async def test_client_error_settles_the_call_as_failed(self):
        service, broadcast, pushed = await self._service()
        service.register_client_function("build")

        await self._run_call(service, "build")
        await self._answer(service, error="Permission denied")

        errors = [frame for frame in pushed if isinstance(frame, ErrorFrame)]
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0].category, ErrorCategory.APPLICATION)
        self.assertIn("Permission denied", errors[0].error)

        results = self._results(broadcast)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].error, "Permission denied")
        self.assertEqual(
            results[0].result,
            service.FUNCTION_CALL_ERROR_MESSAGE_TEMPLATE.format(function_name="build"),
        )

    async def test_error_aware_result_handler_receives_client_error(self):
        service, broadcast, pushed = await self._service()
        received = []

        async def check(params, result, error=None):
            received.append((result, error))
            await params.result_callback({"handled_error": error})

        service.register_client_function("build", result_handler=check)

        await self._run_call(service, "build")
        await self._answer(service, error="Permission denied")

        self.assertEqual(received, [(None, "Permission denied")])
        self.assertEqual([f for f in pushed if isinstance(f, ErrorFrame)], [])
        results = self._results(broadcast)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].result, {"handled_error": "Permission denied"})
        self.assertIsNone(results[0].error)

    async def test_error_aware_result_handler_receives_none_error_on_success(self):
        service, broadcast, _ = await self._service()
        received = []

        async def check(params, result, error=None):
            received.append((result, error))
            await params.result_callback({"checked": result})

        service.register_client_function("build", result_handler=check)

        await self._run_call(service, "build")
        await self._answer(service, "built")

        self.assertEqual(received, [("built", None)])
        results = self._results(broadcast)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].result, {"checked": "built"})

    async def test_legacy_result_handler_is_skipped_on_client_error(self):
        service, broadcast, pushed = await self._service()
        called = []

        async def check(params, result):
            called.append(result)
            await params.result_callback(result)

        service.register_client_function("build", result_handler=check)

        await self._run_call(service, "build")
        await self._answer(service, error="Permission denied")

        self.assertEqual(called, [])
        errors = [frame for frame in pushed if isinstance(frame, ErrorFrame)]
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0].category, ErrorCategory.APPLICATION)
        results = self._results(broadcast)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].error, "Permission denied")

    async def test_client_error_preserves_run_llm_false(self):
        service, broadcast, _ = await self._service()
        service.register_client_function("build", run_llm=False)

        await self._run_call(service, "build")
        await self._answer(service, error="Permission denied")

        results = self._results(broadcast)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].error, "Permission denied")
        self.assertIsNotNone(results[0].properties)
        self.assertFalse(results[0].properties.run_llm)

    async def test_legacy_two_arg_handler_named_error_is_skipped_on_client_error(self):
        service, broadcast, pushed = await self._service()
        called = []

        async def check(params, error):
            called.append(error)
            await params.result_callback({"checked": error})

        service.register_client_function("build", result_handler=check)

        await self._run_call(service, "build", tool_call_id="call_err")
        await self._answer(service, error="Permission denied", tool_call_id="call_err")

        self.assertEqual(called, [])
        self.assertEqual(len([f for f in pushed if isinstance(f, ErrorFrame)]), 1)
        self.assertEqual(self._results(broadcast)[-1].error, "Permission denied")

        await self._run_call(service, "build", tool_call_id="call_ok")
        await self._answer(service, "built", tool_call_id="call_ok")
        self.assertEqual(called, ["built"])
        self.assertEqual(self._results(broadcast)[-1].result, {"checked": "built"})

    async def test_positional_third_arg_with_kwargs_receives_error_positionally(self):
        service, broadcast, _ = await self._service()
        received = []

        async def check(params, result, client_error, **kwargs):
            received.append((result, client_error, kwargs))
            await params.result_callback({"result": result, "error": client_error})

        service.register_client_function("build", result_handler=check)

        await self._run_call(service, "build", tool_call_id="call_err")
        await self._answer(service, error="Permission denied", tool_call_id="call_err")
        await self._run_call(service, "build", tool_call_id="call_ok")
        await self._answer(service, "built", tool_call_id="call_ok")

        self.assertEqual(
            received,
            [(None, "Permission denied", {}), ("built", None, {})],
        )

    async def test_handler_with_optional_third_default_preserves_default_on_success(self):
        service, broadcast, _ = await self._service()
        received = []

        async def check(params, result, source="client"):
            received.append((result, source))
            await params.result_callback({"result": result, "source": source})

        service.register_client_function("build", result_handler=check)

        await self._run_call(service, "build")
        await self._answer(service, "built")

        self.assertEqual(received, [("built", "client")])
        self.assertEqual(
            self._results(broadcast)[0].result, {"result": "built", "source": "client"}
        )


if __name__ == "__main__":
    unittest.main()
