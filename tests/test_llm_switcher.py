#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for LLMSwitcher."""

import unittest

from pipecat.adapters.llm.schemas.direct_function import tool_options
from pipecat.frames.frames import Frame, LLMContextFrame, LLMUpdateSettingsFrame
from pipecat.pipeline.llm_switcher import LLMSwitcher
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import (
    FunctionCallFromLLM,
    FunctionCallParams,
    FunctionCallRegistryItem,
    LLMService,
)
from pipecat.services.settings import LLMSettings
from pipecat.tests.utils import run_test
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


if __name__ == "__main__":
    unittest.main()
