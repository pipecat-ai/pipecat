#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Starting a FlowManager on a Flow."""

import asyncio
import unittest
from unittest.mock import MagicMock

from pydantic import ValidationError

from pipecat.flows import Flow, FlowConfig, FlowError, FlowInitializationError, FlowManager
from pipecat.services.openai.llm import OpenAILLMService
from tests.flows_test_helpers import FlowPipeline, make_mock_worker, make_node


async def where(flow_manager):
    """Say who answers."""
    return {"from": "flow"}


async def done(flow_manager):
    """Finish."""


async def where_in_python(flow_manager):
    """Say who answers."""
    return {"from": "manager"}, None


async def help_in_python(flow_manager):
    """Offer help."""
    return {"help": True}, None


# The manager's own global function, offered under the flow's global function's name.
where_in_python.__name__ = "where"


def make_flow(**fields) -> Flow:
    config = {
        "initial_node": "greet",
        "nodes": {
            "greet": {
                "task_messages": [{"role": "developer", "content": "Greet {{ caller }}."}],
                "functions": [{"name": "done"}],
            },
        },
        "global_functions": [{"name": "where"}],
        **fields,
    }
    return Flow(FlowConfig.model_validate(config), handlers={"where": where, "done": done})


class TestStart(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.worker = make_mock_worker()
        llm = OpenAILLMService(api_key="test-key")
        self.flow_manager = FlowManager(worker=self.worker, llm=llm, context_aggregator=MagicMock())

    async def initialize(self, node, **kwargs) -> None:
        async with asyncio.timeout(1):
            await self.flow_manager.initialize(node, **kwargs)

    def assert_not_started(self, state: dict) -> None:
        manager = self.flow_manager
        self.assertEqual((manager.initialized, manager.flow, manager.state), (False, None, state))

    async def test_a_manager_starts_on_the_first_flow_whose_first_node_it_enters(self):
        flow = make_flow(id="repairs", inputs=["caller", "shop"])
        self.flow_manager.state["shop"] = "Corner Cycles"
        # Missing inputs change nothing.
        missing = "flow 'repairs': state has no 'caller'$"
        with self.assertRaisesRegex(FlowInitializationError, missing):
            await self.initialize(flow, state={"other": 1})
        self.assert_not_started({"shop": "Corner Cycles"})
        self.worker.queue_frames.assert_not_called()
        # A first node that can't be entered, with no caller to greet, leaves no flow running.
        with self.assertRaises(FlowInitializationError):
            await self.initialize(make_flow())
        self.assert_not_started({"shop": "Corner Cycles"})

        await self.initialize(flow, state={"caller": "Ann"})
        self.assertEqual(self.flow_manager.current_node, "greet")
        with self.assertRaises(FlowInitializationError):
            await self.initialize(make_flow(), state={"caller": "Bo"})
        await self.initialize(make_node("other"), state={"caller": "Bo"})
        async with asyncio.timeout(1):
            await self.flow_manager.set_node_from_config(make_node("elsewhere"))

        self.assertIs(self.flow_manager.flow, flow)
        self.assertEqual(self.flow_manager.state, {"shop": "Corner Cycles", "caller": "Ann"})

    async def test_a_flow_runs_each_action_with_the_handler_it_gives(self):
        ran = []

        async def fail(action, flow_manager):
            raise RuntimeError("the line is down")

        def flow(flow_id: str, *more: dict) -> Flow:
            async def record(action, flow_manager):
                ran.append(flow_id)

            def node(*actions: dict) -> dict:
                content = [{"role": "developer", "content": flow_id}]
                return {"task_messages": content, "pre_actions": list(actions)}

            record_it = {"type": "record", "handler": "record"}
            nodes = {"start": node(record_it, *more), "bare": node({"type": "record"})}
            config = {"id": flow_id, "initial_node": "start", "nodes": nodes}
            return Flow(
                FlowConfig.model_validate(config), handlers={"record": record, "fail": fail}
            )

        # The first flow's start fails after its record action ran.
        with self.assertRaises(FlowInitializationError):
            await self.initialize(flow("first", {"type": "dial", "handler": "fail"}))
        second = flow("second")
        await self.initialize(second)
        # No node lends its handler to another's action of the same type.
        with self.assertRaisesRegex(FlowError, "'record' not registered"):
            async with asyncio.timeout(1):
                await self.flow_manager.set_node_from_config(second.node("bare"))
        # A handler registered in code runs every action of its type.
        self.flow_manager.register_action("record", lambda action, flow_manager: ran.append("code"))
        async with asyncio.timeout(1):
            await self.flow_manager.set_node_from_config(second.node("start"))

        self.assertEqual(ran, ["first", "second", "code"])

    async def test_a_flow_that_fails_to_start_lends_its_handlers_to_no_node(self):
        ran = []

        async def fail(action, flow_manager):
            raise RuntimeError("the line is down")

        actions = [{"type": "record", "handler": "record"}, {"type": "dial", "handler": "fail"}]
        start = {"task_messages": [{"role": "developer", "content": "Hi."}], "pre_actions": actions}
        config = FlowConfig.model_validate({"initial_node": "start", "nodes": {"start": start}})
        handlers = {"record": lambda action, flow_manager: ran.append("flow"), "fail": fail}
        with self.assertRaises(FlowInitializationError):
            await self.initialize(Flow(config, handlers=handlers))
        record = {"type": "record", "handler": lambda action, flow_manager: ran.append("node")}
        await self.initialize(make_node("plain", pre_actions=[record]))

        self.assertEqual(ran, ["flow", "node"])

    async def test_state_is_added_for_a_node_config_too(self):
        # Before the node is entered, or its prompt can't be filled in.
        prompt = [{"role": "developer", "content": "Hi {{ caller }}."}]
        await self.initialize(
            make_node("a", task_messages=prompt, render_placeholders=True), state={"caller": "Ann"}
        )
        self.assertEqual(self.flow_manager.state, {"caller": "Ann"})
        self.assertIsNone(self.flow_manager.flow)


class TestConfig(unittest.TestCase):
    def test_id_and_inputs(self):
        self.assertEqual((make_flow().config.id, make_flow().config.inputs), (None, []))
        with self.assertRaises(ValidationError):
            make_flow(id="")


class TestCall(unittest.IsolatedAsyncioTestCase):
    async def test_a_call_starts_on_a_flow(self):
        flow = make_flow(id="repairs", inputs=["caller"])
        pipeline = FlowPipeline(global_functions=[where_in_python, help_in_python])
        await pipeline.start()
        try:
            await asyncio.wait_for(
                pipeline.flow_manager.initialize(flow, state={"caller": "Ann"}), 2
            )
            await pipeline.until(lambda: len(pipeline.llm.runs) == 1)

            await pipeline.user_says("who's there?", ["where"])
            await pipeline.until(lambda: pipeline.result_of("where") is not None)
        finally:
            await pipeline.stop()

        # The flow's global function takes the place of the manager's of the same name.
        self.assertEqual(pipeline.llm.runs[0], ["where", "help_in_python", "done"])
        self.assertEqual(pipeline.result_of("where"), {"from": "flow"})
        self.assertIn("Greet Ann.", [m.get("content") for m in pipeline.context.get_messages()])


if __name__ == "__main__":
    unittest.main()
