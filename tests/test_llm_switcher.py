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
    Frame,
    InterruptionFrame,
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
from pipecat.services.llm_service import FunctionCallParams, LLMService
from pipecat.services.settings import LLMSettings
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.turns.user_stop.llm_turn_completion.llm_extension import LLMTurnCompletionLLMExtension
from pipecat.turns.user_turn_completion import UserTurnCompletionConfig


class _MockLLMService(LLMService):
    """Minimal LLM service for testing direct-function registration."""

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


class TestLLMSwitcherDirectFunctions(unittest.TestCase):
    """An LLMSwitcher must register context direct functions on every member LLM."""

    def test_sync_registered_tool_handlers_registers_handler(self):
        """LLMService._sync_registered_tool_handlers registers the handler."""
        llm = _MockLLMService()
        llm._sync_registered_tool_handlers(LLMContext(tools=[get_current_weather]).tools)
        self.assertIn("get_current_weather", llm._functions)

    def test_context_direct_functions_registered_on_all_member_llms(self):
        """A direct function advertised via the context registers on all members.

        Member LLMs sit behind per-branch filters, so at runtime only the active
        LLM receives the LLMContextFrame. The switcher must still register the
        direct-function handler on every member — active or not — so the tool
        keeps working after a service switch.
        """
        llm1 = _MockLLMService()
        llm2 = _MockLLMService()
        switcher = LLMSwitcher(llms=[llm1, llm2])

        switcher._sync_registered_tool_handlers(LLMContext(tools=[get_current_weather]).tools)

        for llm in (llm1, llm2):
            self.assertIn("get_current_weather", llm._functions)

    def test_register_direct_function_is_deprecated_but_fans_out(self):
        """The deprecated LLMSwitcher.register_direct_function still registers on all members."""
        llm1 = _MockLLMService()
        llm2 = _MockLLMService()
        switcher = LLMSwitcher(llms=[llm1, llm2])

        with self.assertWarns(DeprecationWarning):
            switcher.register_direct_function(get_current_weather)

        for llm in (llm1, llm2):
            self.assertIn("get_current_weather", llm._functions)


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
            self.assertIsInstance(llm._extensions[0], LLMTurnCompletionLLMExtension)
            self.assertEqual(
                llm._settings.system_instruction,
                UserTurnCompletionConfig().completion_instructions,
            )


class TestLLMSwitcherRegisterFunctionOptionPrecedence(unittest.TestCase):
    """Explicit arg > @tool_options decorator > default, propagated to every member.

    The switcher forwards values to each member, which does the resolution; these
    check it forwards to all members — passing None when no explicit arg is given,
    so a member reads the decorator rather than a default that would clobber it.
    Covers both register_function and register_direct_function.
    """

    def _switcher(self):
        members = (_MockLLMService(), _MockLLMService())
        return LLMSwitcher(llms=list(members)), members

    def test_register_function_decorator_values_used_when_no_explicit_args(self):
        switcher, members = self._switcher()
        switcher.register_function("end_call", end_call_handler)  # decorated: False / 60
        for llm in members:
            item = llm._functions["end_call"]
            self.assertFalse(item.cancel_on_interruption)
            self.assertEqual(item.timeout_secs, 60)

    def test_register_function_explicit_arg_overrides_decorator(self):
        switcher, members = self._switcher()
        switcher.register_function("end_call", end_call_handler, cancel_on_interruption=True)
        for llm in members:
            item = llm._functions["end_call"]
            self.assertTrue(item.cancel_on_interruption)  # explicit wins
            self.assertEqual(item.timeout_secs, 60)  # decorator still applies

    def test_register_direct_function_decorator_values_used_when_no_explicit_args(self):
        # Regression: the switcher used to default cancel_on_interruption to True
        # and forward it as an explicit value, overriding the handler's @tool_options.
        switcher, members = self._switcher()
        with self.assertWarns(DeprecationWarning):
            switcher.register_direct_function(end_call)  # decorated: False / 60
        for llm in members:
            item = llm._functions["end_call"]
            self.assertFalse(item.cancel_on_interruption)
            self.assertEqual(item.timeout_secs, 60)

    def test_register_direct_function_explicit_arg_overrides_decorator(self):
        switcher, members = self._switcher()
        with self.assertWarns(DeprecationWarning):
            switcher.register_direct_function(end_call, cancel_on_interruption=True)
        for llm in members:
            item = llm._functions["end_call"]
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


if __name__ == "__main__":
    unittest.main()
