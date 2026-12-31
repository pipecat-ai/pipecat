#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the function call fields RTVIObserver sends at a report level."""

import unittest
from unittest.mock import AsyncMock

from pipecat.frames.frames import (
    FunctionCallCancelFrame,
    FunctionCallFromLLM,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallsStartedFrame,
)
from pipecat.processors.filters.identity_filter import IdentityFilter
from pipecat.processors.frameworks.rtvi.observer import (
    RTVIFunctionCallReportLevel,
    RTVIObserver,
    RTVIObserverParams,
)
from pipecat.tests.utils import run_test


class TestRTVIObserverReportLevel(unittest.IsolatedAsyncioTestCase):
    async def test_arguments_level_reports_arguments_and_no_result(self):
        observer = RTVIObserver(
            params=RTVIObserverParams(
                function_call_report_level={"*": RTVIFunctionCallReportLevel.ARGUMENTS}
            )
        )
        sent = []
        observer.send_rtvi_message = AsyncMock(side_effect=lambda m: sent.append(m))
        arguments = {"query": "pricing"}

        await run_test(
            IdentityFilter(),
            frames_to_send=[
                FunctionCallsStartedFrame(
                    function_calls=[
                        FunctionCallFromLLM(
                            function_name="search",
                            tool_call_id="call_1",
                            arguments=arguments,
                            context=None,
                        )
                    ]
                ),
                FunctionCallInProgressFrame(
                    function_name="search", tool_call_id="call_1", arguments=arguments
                ),
                FunctionCallResultFrame(
                    function_name="search",
                    tool_call_id="call_1",
                    arguments=arguments,
                    result={"passages": ["Pro costs $20 a month."]},
                ),
                FunctionCallCancelFrame(function_name="search", tool_call_id="call_2"),
            ],
            observers=[observer],
        )

        # System frames can overtake the others, so the order of the messages is not fixed.
        self.assertCountEqual(
            [(m.type, m.data.model_dump(exclude_none=True)) for m in sent],
            [
                ("llm-function-call-started", {"function_name": "search"}),
                (
                    "llm-function-call-in-progress",
                    {"tool_call_id": "call_1", "function_name": "search", "arguments": arguments},
                ),
                (
                    "llm-function-call-stopped",
                    {"tool_call_id": "call_1", "cancelled": False, "function_name": "search"},
                ),
                (
                    "llm-function-call-stopped",
                    {"tool_call_id": "call_2", "cancelled": True, "function_name": "search"},
                ),
            ],
        )

    async def test_full_level_reports_a_falsy_result_as_returned(self):
        for result in [{}, [], 0, False, ""]:
            with self.subTest(result=result):
                observer = RTVIObserver(
                    params=RTVIObserverParams(
                        function_call_report_level={"*": RTVIFunctionCallReportLevel.FULL}
                    )
                )
                sent = []
                observer.send_rtvi_message = AsyncMock(side_effect=sent.append)

                await run_test(
                    IdentityFilter(),
                    frames_to_send=[
                        FunctionCallResultFrame(
                            function_name="search",
                            tool_call_id="call_1",
                            arguments={},
                            result=result,
                        ),
                    ],
                    observers=[observer],
                )

                self.assertEqual(len(sent), 1)
                self.assertEqual(sent[0].type, "llm-function-call-stopped")
                self.assertEqual(sent[0].data.result, result)
                self.assertIs(type(sent[0].data.result), type(result))

    async def _in_progress_messages(self, report_level, frames):
        observer = RTVIObserver(params=RTVIObserverParams(function_call_report_level=report_level))
        sent = []
        observer.send_rtvi_message = AsyncMock(side_effect=lambda m: sent.append(m))
        await run_test(IdentityFilter(), frames_to_send=frames, observers=[observer])
        return [
            m.data.model_dump(exclude_none=True)
            for m in sent
            if m.type == "llm-function-call-in-progress"
        ]

    async def test_client_function_call_is_sent_in_full_at_the_default_level(self):
        arguments = {"precise": True}
        messages = await self._in_progress_messages(
            {"*": RTVIFunctionCallReportLevel.NONE},
            [
                FunctionCallInProgressFrame(
                    function_name="get_location",
                    tool_call_id="client_call",
                    arguments=arguments,
                    client_function=True,
                ),
                FunctionCallInProgressFrame(
                    function_name="verify_identity",
                    tool_call_id="server_call",
                    arguments={"pin": "1234"},
                ),
            ],
        )
        self.assertCountEqual(
            messages,
            [
                {
                    "tool_call_id": "client_call",
                    "function_name": "get_location",
                    "arguments": arguments,
                    "client_function": True,
                },
                {"tool_call_id": "server_call"},
            ],
        )

    async def test_client_function_call_is_sent_even_when_reporting_is_disabled(self):
        messages = await self._in_progress_messages(
            {"*": RTVIFunctionCallReportLevel.DISABLED},
            [
                FunctionCallInProgressFrame(
                    function_name="get_location",
                    tool_call_id="client_call",
                    arguments={},
                    client_function=True,
                ),
            ],
        )
        self.assertEqual(
            messages,
            [
                {
                    "tool_call_id": "client_call",
                    "function_name": "get_location",
                    "arguments": {},
                    "client_function": True,
                }
            ],
        )

    async def test_client_function_call_at_full_level_reports_its_result(self):
        observer = RTVIObserver(
            params=RTVIObserverParams(
                function_call_report_level={"get_location": RTVIFunctionCallReportLevel.FULL}
            )
        )
        sent = []
        observer.send_rtvi_message = AsyncMock(side_effect=lambda m: sent.append(m))

        await run_test(
            IdentityFilter(),
            frames_to_send=[
                FunctionCallInProgressFrame(
                    function_name="get_location",
                    tool_call_id="client_call",
                    arguments={"precise": True},
                    client_function=True,
                ),
                FunctionCallResultFrame(
                    function_name="get_location",
                    tool_call_id="client_call",
                    arguments={"precise": True},
                    result={"city": "Lisbon"},
                ),
            ],
            observers=[observer],
        )

        self.assertCountEqual(
            [(m.type, m.data.model_dump(exclude_none=True)) for m in sent],
            [
                (
                    "llm-function-call-in-progress",
                    {
                        "tool_call_id": "client_call",
                        "function_name": "get_location",
                        "arguments": {"precise": True},
                        "client_function": True,
                    },
                ),
                (
                    "llm-function-call-stopped",
                    {
                        "tool_call_id": "client_call",
                        "cancelled": False,
                        "function_name": "get_location",
                        "result": {"city": "Lisbon"},
                    },
                ),
            ],
        )

    async def test_client_function_flag_gated_by_protocol_version(self):
        from types import SimpleNamespace

        for version, expected_flag in (([2, 5, 0], False), ([2, 6, 0], True)):
            with self.subTest(version=version):
                rtvi = SimpleNamespace(client_ready=True, client_version=version)
                observer = RTVIObserver(
                    rtvi=rtvi,
                    params=RTVIObserverParams(
                        function_call_report_level={"*": RTVIFunctionCallReportLevel.NONE}
                    ),
                )
                sent = []
                observer.send_rtvi_message = AsyncMock(side_effect=lambda m: sent.append(m))

                await run_test(
                    IdentityFilter(),
                    frames_to_send=[
                        FunctionCallInProgressFrame(
                            function_name="get_location",
                            tool_call_id="client_call",
                            arguments={"precise": True},
                            client_function=True,
                        ),
                    ],
                    observers=[observer],
                )

                payload = sent[0].data.model_dump(exclude_none=True)
                expected = {
                    "tool_call_id": "client_call",
                    "function_name": "get_location",
                    "arguments": {"precise": True},
                }
                if expected_flag:
                    expected["client_function"] = True
                self.assertEqual(payload, expected)


if __name__ == "__main__":
    unittest.main()
