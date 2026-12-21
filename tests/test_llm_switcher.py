#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for LLMSwitcher."""

import asyncio
import unittest

from pipecat.adapters.llm.schemas.direct_function import tool_options
from pipecat.frames.frames import (
    ClientFunctionCallResultFrame,
    Frame,
    FunctionCallCancelFrame,
    FunctionCallResultFrame,
    InterruptionFrame,
    LLMCancelFunctionCallsFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    LLMUpdateSettingsFrame,
    ManuallySwitchServiceFrame,
    TextFrame,
)
from pipecat.pipeline.llm_switcher import LLMSwitcher
from pipecat.pipeline.service_switcher import ServiceSwitcherStrategyFailover
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import (
    FunctionCallFromLLM,
    FunctionCallParams,
    FunctionCallRegistryItem,
    LLMService,
)
from pipecat.services.settings import LLMSettings
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.turns.user_stop.llm_turn_completion.llm_extension import LLMTurnCompletionLLMExtension
from pipecat.turns.user_turn_completion import UserTurnCompletionConfig
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup


class _MockLLMService(LLMService):
    """Minimal LLM service for testing tool registration."""

    def __init__(self, **kwargs):
        settings = LLMSettings(
            model="test-model",
            system_instruction=None,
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

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process a frame, pushing everything onward like a concrete service does."""
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)

    async def registration(self, function_name: str) -> FunctionCallRegistryItem:
        """The registry item a call to ``function_name`` runs with.

        Starts the call, reads it from the calls in flight and cancels it
        before its handler runs.
        """
        await self.run_function_calls(
            [
                FunctionCallFromLLM(
                    function_name=function_name,
                    tool_call_id="probe",
                    arguments={},
                    context=LLMContext(),
                )
            ]
        )
        [call] = self.running_function_calls()
        await self.cancel_function_calls()
        return call.registry_item


async def get_current_weather(params: FunctionCallParams, location: str):
    """Get the current weather.

    Args:
        location: The city and state, e.g. "San Francisco, CA".
    """
    await params.result_callback({"conditions": "nice"})


@tool_options(cancel_on_interruption=False, timeout_secs=60)
async def end_call_handler(params: FunctionCallParams):
    """A classic handler carrying @tool_options call options."""
    await params.result_callback({"status": "ending"})


@tool_options(cancel_on_interruption=False, timeout_secs=60)
async def end_call(params: FunctionCallParams, reason: str):
    """End the call.

    Args:
        reason: Why the call is ending.
    """
    await params.result_callback({"status": "ending"})


class TestLLMSwitcherDirectFunctions(unittest.IsolatedAsyncioTestCase):
    """An LLMSwitcher must register context direct functions on every member LLM."""

    async def test_context_frame_registers_handler(self):
        """A context frame advertising a direct function registers its handler."""
        llm = _MockLLMService()
        await run_test(
            llm,
            frames_to_send=[LLMContextFrame(context=LLMContext(tools=[get_current_weather]))],
        )
        self.assertTrue(llm.has_function("get_current_weather"))

    async def test_context_direct_functions_registered_on_all_member_llms(self):
        """A direct function advertised via the context registers on all members.

        Member LLMs sit behind per-branch filters, so at runtime only the active
        LLM receives the LLMContextFrame. The switcher must still register the
        direct-function handler on every member, active or not, so the tool
        keeps working after a service switch.
        """
        llm1 = _MockLLMService()
        llm2 = _MockLLMService()
        switcher = LLMSwitcher(llms=[llm1, llm2])

        await run_test(
            switcher,
            frames_to_send=[LLMContextFrame(context=LLMContext(tools=[get_current_weather]))],
        )

        for llm in (llm1, llm2):
            self.assertTrue(llm.has_function("get_current_weather"))

    async def test_register_direct_function_is_deprecated_but_fans_out(self):
        """The deprecated LLMSwitcher.register_direct_function still registers on all members."""
        llm1 = _MockLLMService()
        llm2 = _MockLLMService()
        switcher = LLMSwitcher(llms=[llm1, llm2])

        with self.assertWarns(DeprecationWarning):
            switcher.register_direct_function(get_current_weather)

        for llm in (llm1, llm2):
            self.assertTrue(llm.has_function("get_current_weather"))


class TestLLMSwitcherSettings(unittest.IsolatedAsyncioTestCase):
    """An LLMSwitcher must apply settings updates on every member LLM."""

    async def test_turn_completion_setting_applied_to_all_member_llms(self):
        """Installing the turn-completion extension reaches inactive members too.

        LLMTurnCompletionUserTurnStopStrategy installs it with a single frame on
        StartFrame, as a callable that builds one per member. A member LLM that
        missed it would emit none of the completion markers the strategy waits
        on, so user turns would stop being finalized as soon as it became the
        active LLM.
        """
        llm1 = _MockLLMService()
        llm2 = _MockLLMService()
        switcher = LLMSwitcher(llms=[llm1, llm2])

        await run_test(
            switcher,
            frames_to_send=[
                LLMUpdateSettingsFrame(
                    delta=LLMSettings(extensions=[LLMTurnCompletionLLMExtension]),
                    reach_inactive_services=True,
                )
            ],
        )

        for llm in (llm1, llm2):
            self.assertIsNotNone(llm.get_extension(LLMTurnCompletionLLMExtension))
            self.assertEqual(
                llm.settings.system_instruction,
                UserTurnCompletionConfig().completion_instructions,
            )


class TestLLMSwitcherRegisterFunctionOptionPrecedence(unittest.IsolatedAsyncioTestCase):
    """Explicit arg > @tool_options decorator > default, propagated to every member.

    The switcher forwards values to each member, which does the resolution; these
    check it forwards to all members, passing None when no explicit arg is given,
    so a member reads the decorator rather than a default that would clobber it.
    Covers both register_function and register_direct_function.
    """

    async def asyncSetUp(self):
        self.members = (_MockLLMService(), _MockLLMService())
        self.switcher = LLMSwitcher(llms=list(self.members))
        for llm in self.members:
            await llm.setup(frame_processor_setup(TaskManager()))

    async def asyncTearDown(self):
        for llm in self.members:
            await llm.cleanup()

    async def test_register_function_decorator_values_used_when_no_explicit_args(self):
        self.switcher.register_function("end_call", end_call_handler)  # decorated: False / 60
        for llm in self.members:
            item = await llm.registration("end_call")
            self.assertFalse(item.cancel_on_interruption)
            self.assertEqual(item.timeout_secs, 60)

    async def test_register_function_explicit_arg_overrides_decorator(self):
        self.switcher.register_function("end_call", end_call_handler, cancel_on_interruption=True)
        for llm in self.members:
            item = await llm.registration("end_call")
            self.assertTrue(item.cancel_on_interruption)  # explicit wins
            self.assertEqual(item.timeout_secs, 60)  # decorator still applies

    async def test_register_direct_function_decorator_values_used_when_no_explicit_args(self):
        # Regression: the switcher used to default cancel_on_interruption to True
        # and forward it as an explicit value, overriding the handler's @tool_options.
        with self.assertWarns(DeprecationWarning):
            self.switcher.register_direct_function(end_call)  # decorated: False / 60
        for llm in self.members:
            item = await llm.registration("end_call")
            self.assertFalse(item.cancel_on_interruption)
            self.assertEqual(item.timeout_secs, 60)

    async def test_register_direct_function_explicit_arg_overrides_decorator(self):
        with self.assertWarns(DeprecationWarning):
            self.switcher.register_direct_function(end_call, cancel_on_interruption=True)
        for llm in self.members:
            item = await llm.registration("end_call")
            self.assertTrue(item.cancel_on_interruption)  # explicit wins
            self.assertEqual(item.timeout_secs, 60)  # decorator still applies


class _AnsweringLLM(_MockLLMService):
    """An LLM that answers each context with its name, or fails on it.

    ``fail`` is how it fails: ``"before"`` the response, ``"after_text"`` once
    part of it is out, or ``None`` not at all. Like a real service, it ends its
    response even when it fails, ``end_delay`` seconds after the error. It
    passes other frames on ``pass_delay`` seconds after they arrive.
    """

    def __init__(
        self,
        name: str,
        fail: str | None = None,
        end_delay: float = 0,
        pass_delay: float = 0,
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        self._fail = fail
        self._end_delay = end_delay
        self._pass_delay = pass_delay
        self.contexts: list[LLMContext] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await LLMService.process_frame(self, frame, direction)
        if not isinstance(frame, LLMContextFrame):
            await asyncio.sleep(self._pass_delay)
            await self.push_frame(frame, direction)
            return
        self.contexts.append(frame.context)
        await self.push_frame(LLMFullResponseStartFrame())
        if self._fail == "after_text":
            await self.push_frame(LLMTextFrame(text="Hel"))
        if self._fail:
            await self.push_error("connection lost", force_treat_as_permanent=True)
            await asyncio.sleep(self._end_delay)
        else:
            await self.push_frame(LLMTextFrame(text=self.name))
        await self.push_frame(LLMFullResponseEndFrame())


class TestLLMSwitcherRetryOnFailover(unittest.IsolatedAsyncioTestCase):
    async def _run(self, primary, backup, retry_on_failover=True, frames=None):
        switcher = LLMSwitcher(
            llms=[primary, backup],
            strategy_type=ServiceSwitcherStrategyFailover,
            retry_on_failover=retry_on_failover,
        )
        context = LLMContext(messages=[{"role": "user", "content": "Hi"}])
        down, _ = await run_test(
            switcher,
            frames_to_send=frames or [LLMContextFrame(context=context), SleepFrame(sleep=0.1)],
        )
        return switcher, context, down

    async def test_the_backup_answers_the_request_that_failed(self):
        # The failed LLM ends its response a while after the error, so the
        # retry has to wait for it.
        primary = _AnsweringLLM("primary", fail="before", end_delay=0.1)
        backup = _AnsweringLLM("backup")
        context = LLMContext(messages=[{"role": "user", "content": "Hi"}])
        frames = [LLMContextFrame(context=context), SleepFrame(sleep=0.3)]
        switcher, _, down = await self._run(primary, backup, frames=frames)
        self.assertIs(switcher.active_llm, backup)
        self.assertEqual(backup.contexts, [context])
        texts = [f.text for f in down if isinstance(f, LLMTextFrame)]
        self.assertEqual(texts, ["backup"])
        # The failed response ends before the backup's starts.
        kinds = [
            type(f)
            for f in down
            if isinstance(f, (LLMFullResponseStartFrame, LLMFullResponseEndFrame))
        ]
        self.assertEqual(
            kinds,
            [
                LLMFullResponseStartFrame,
                LLMFullResponseEndFrame,
                LLMFullResponseStartFrame,
                LLMFullResponseEndFrame,
            ],
        )

    async def test_a_request_already_answered_is_not_sent_again(self):
        primary, backup = _AnsweringLLM("primary", fail="after_text"), _AnsweringLLM("backup")
        switcher, _, _ = await self._run(primary, backup)
        self.assertIs(switcher.active_llm, backup)
        self.assertEqual(backup.contexts, [])

    async def test_off_by_default(self):
        primary, backup = _AnsweringLLM("primary", fail="before"), _AnsweringLLM("backup")
        switcher, _, _ = await self._run(primary, backup, retry_on_failover=False)
        self.assertIs(switcher.active_llm, backup)
        self.assertEqual(backup.contexts, [])

    async def test_an_interruption_drops_the_retry(self):
        # The interruption arrives after the failure, while the failed LLM is
        # still finishing its response.
        primary = _AnsweringLLM("primary", fail="before", end_delay=0.1)
        backup = _AnsweringLLM("backup")
        context = LLMContext(messages=[{"role": "user", "content": "Hi"}])
        frames = [
            LLMContextFrame(context=context),
            SleepFrame(sleep=0.05),
            InterruptionFrame(),
            SleepFrame(sleep=0.2),
        ]
        switcher, _, _ = await self._run(primary, backup, frames=frames)
        self.assertIs(switcher.active_llm, backup)
        self.assertEqual(backup.contexts, [])

    async def test_a_switch_before_the_retry_drops_it(self):
        primary = _AnsweringLLM("primary", fail="before", end_delay=0.1)
        backup, third = _AnsweringLLM("backup"), _AnsweringLLM("third")
        switcher = LLMSwitcher(
            llms=[primary, backup, third],
            strategy_type=ServiceSwitcherStrategyFailover,
            retry_on_failover=True,
        )
        context = LLMContext(messages=[{"role": "user", "content": "Hi"}])
        await run_test(
            switcher,
            frames_to_send=[
                LLMContextFrame(context=context),
                SleepFrame(sleep=0.05),
                ManuallySwitchServiceFrame(service=third),
                SleepFrame(sleep=0.2),
            ],
        )
        self.assertIs(switcher.active_llm, third)
        self.assertEqual(backup.contexts, [])
        self.assertEqual(third.contexts, [])

    async def test_the_request_chains_on_when_the_backup_fails_too(self):
        primary = _AnsweringLLM("primary", fail="before")
        backup = _AnsweringLLM("backup", fail="before")
        third = _AnsweringLLM("third")
        switcher = LLMSwitcher(
            llms=[primary, backup, third],
            strategy_type=ServiceSwitcherStrategyFailover,
            retry_on_failover=True,
        )
        context = LLMContext(messages=[{"role": "user", "content": "Hi"}])
        # Two failovers in a row, each waiting for the failed response to end,
        # so a busy machine needs more time than a single failover.
        down, _ = await run_test(
            switcher, frames_to_send=[LLMContextFrame(context=context), SleepFrame(sleep=0.5)]
        )
        self.assertIs(switcher.active_llm, third)
        self.assertEqual(backup.contexts, [context])
        self.assertEqual(third.contexts, [context])
        self.assertEqual([f.text for f in down if isinstance(f, LLMTextFrame)], ["third"])

    async def test_text_the_llm_only_passed_along_does_not_stop_the_retry(self):
        # The text leaves the LLM after the switcher has started tracking the
        # request, and before the LLM fails it.
        primary = _AnsweringLLM("primary", fail="before", pass_delay=0.05)
        backup = _AnsweringLLM("backup")
        context = LLMContext(messages=[{"role": "user", "content": "Hi"}])
        frames = [TextFrame(text="hello"), LLMContextFrame(context=context), SleepFrame(sleep=0.2)]
        switcher, _, _ = await self._run(primary, backup, frames=frames)
        self.assertEqual(backup.contexts, [context])


class _ClientCallingLLM(_MockLLMService):
    """An LLM that answers each context with a call to the client function ``get_location``.

    With ``fail``, it fails once the call is made, while the call still waits
    for the client.
    """

    def __init__(self, name: str, fail: bool = False, **kwargs):
        super().__init__(name=name, **kwargs)
        self._fail = fail
        self.register_client_function("get_location")

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await LLMService.process_frame(self, frame, direction)
        if not isinstance(frame, LLMContextFrame):
            await self.push_frame(frame, direction)
            return
        await self.push_frame(LLMFullResponseStartFrame())
        await self.run_function_calls(
            [
                FunctionCallFromLLM(
                    function_name="get_location",
                    tool_call_id="call_1",
                    arguments={},
                    context=frame.context,
                )
            ]
        )
        await self.push_frame(LLMFullResponseEndFrame())
        if self._fail:
            await self.push_error("connection lost", force_treat_as_permanent=True)


class TestLLMSwitcherClientFunctions(unittest.IsolatedAsyncioTestCase):
    async def _answer(self, primary: LLMService, backup: LLMService):
        switcher = LLMSwitcher(
            llms=[primary, backup], strategy_type=ServiceSwitcherStrategyFailover
        )
        context = LLMContext(messages=[{"role": "user", "content": "Where am I?"}])
        down, _ = await run_test(
            switcher,
            frames_to_send=[
                LLMContextFrame(context=context),
                SleepFrame(sleep=0.1),
                ClientFunctionCallResultFrame(tool_call_id="call_1", result={"city": "Lisbon"}),
                SleepFrame(sleep=0.1),
            ],
        )
        results = [f.result for f in down if isinstance(f, FunctionCallResultFrame)]
        return switcher, results

    async def test_the_active_llm_settles_its_call_with_the_clients_answer(self):
        primary, backup = _ClientCallingLLM("primary"), _ClientCallingLLM("backup")
        switcher, results = await self._answer(primary, backup)
        self.assertIs(switcher.active_llm, primary)
        self.assertEqual(results, [{"city": "Lisbon"}])

    async def test_the_clients_answer_reaches_the_llm_that_failed_over_while_waiting(self):
        primary = _ClientCallingLLM("primary", fail=True)
        backup = _ClientCallingLLM("backup")
        switcher, results = await self._answer(primary, backup)
        self.assertIs(switcher.active_llm, backup)
        self.assertEqual(results, [{"city": "Lisbon"}])

    async def test_a_cancel_request_reaches_the_llm_that_failed_over(self):
        """A call is cancelled on the LLM running it, and the request travels on once."""
        primary = _ClientCallingLLM("primary", fail=True)
        backup = _ClientCallingLLM("backup")
        switcher = LLMSwitcher(
            llms=[primary, backup], strategy_type=ServiceSwitcherStrategyFailover
        )
        context = LLMContext(messages=[{"role": "user", "content": "Where am I?"}])
        down, _ = await run_test(
            switcher,
            frames_to_send=[
                LLMContextFrame(context=context),
                SleepFrame(sleep=0.1),
                LLMCancelFunctionCallsFrame(tool_call_ids=["call_1"]),
                SleepFrame(sleep=0.1),
            ],
        )
        self.assertIs(switcher.active_llm, backup)
        cancelled = [f.tool_call_id for f in down if isinstance(f, FunctionCallCancelFrame)]
        self.assertEqual(cancelled, ["call_1"])
        requests = [f for f in down if isinstance(f, LLMCancelFunctionCallsFrame)]
        self.assertEqual(len(requests), 1)


if __name__ == "__main__":
    unittest.main()
