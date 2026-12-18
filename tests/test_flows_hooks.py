#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A node's on_enter and on_leave hooks."""

import asyncio
import unittest
from unittest.mock import MagicMock

from jsonschema import Draft202012Validator
from loguru import logger
from pydantic import ValidationError

from pipecat.flows import (
    Flow,
    FlowConfig,
    FlowError,
    FlowManager,
    FlowNode,
    FlowReferenceError,
    NodeConfig,
    NodeData,
)
from pipecat.frames.frames import (
    Frame,
    LLMMessagesAppendFrame,
    LLMRunFrame,
    TTSSpeakFrame,
)
from pipecat.services.openai.llm import OpenAILLMService
from tests.flows_test_helpers import FlowPipeline, make_mock_worker, make_node


class Quote(NodeData):
    supplier: str


async def arrive(flow_manager, node: FlowNode):
    flow_manager.state.setdefault("log", []).append(f"enter {node.name}")


async def depart(flow_manager, node: FlowNode):
    flow_manager.state.setdefault("log", []).append(f"leave {node.name}")


async def go(flow_manager):
    """Go on."""


async def done(flow_manager):
    """Finish."""


async def needs_a_reason(flow_manager, reason: str):
    pass


def not_async(flow_manager):
    pass


async def reads_a_quote(flow_manager, quote: Quote):
    pass


HANDLERS = {
    f.__name__: f for f in (arrive, depart, go, done, needs_a_reason, not_async, reads_a_quote)
}


def flow_config(**nodes: dict) -> FlowConfig:
    return FlowConfig.model_validate(
        {
            "initial_node": next(iter(nodes)),
            "nodes": {
                name: {"task_messages": [{"role": "developer", "content": name}], **fields}
                for name, fields in nodes.items()
            },
        }
    )


class TestHooks(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.log: list[str] = []
        worker = make_mock_worker()
        reach_end = worker.queue_frame.side_effect

        async def queue_frame(frame: Frame):
            self.record(frame)
            await reach_end(frame)

        async def queue_frames(frames: list[Frame]):
            for frame in frames:
                self.record(frame)

        worker.queue_frame.side_effect = queue_frame
        worker.queue_frames.side_effect = queue_frames
        self.flow_manager = FlowManager(
            worker=worker, llm=OpenAILLMService(api_key="test-key"), context_aggregator=MagicMock()
        )

        @self.flow_manager.event_handler("on_node_entered")
        async def on_node_entered(flow_manager, entered):
            self.log.append(f"entered {entered.node}")

    def record(self, frame: Frame) -> None:
        if isinstance(frame, LLMMessagesAppendFrame):
            self.log.append(f"context {frame.messages[-1]['content']}")
        elif isinstance(frame, TTSSpeakFrame):
            self.log.append(f"say {frame.text}")
        elif isinstance(frame, LLMRunFrame):
            self.log.append("run")

    def hook(self, label: str):
        async def hook(flow_manager, node: FlowNode):
            self.log.append(f"{label} {node.name}")

        return hook

    async def set_node(self, node: NodeConfig) -> None:
        async with asyncio.timeout(1):
            if self.flow_manager.initialized:
                await self.flow_manager.set_node_from_config(node)
            else:
                await self.flow_manager.initialize(node)

    async def test_hooks_run_around_an_entry_that_can_be_made(self):
        async def broken(flow_manager):
            raise RuntimeError("boom")

        async def fails(action, flow_manager):
            raise RuntimeError("no")

        errors: list[str] = []
        sink = logger.add(lambda m: errors.append(m.record["message"]), level="ERROR")
        self.addCleanup(logger.remove, sink)
        await self.set_node(make_node("a", on_leave=[self.hook("leave")]))
        self.log.clear()
        with self.assertRaises(FlowError):
            await self.set_node(make_node("b", pre_actions=[{"type": "unregistered"}]))
        with self.assertRaisesRegex(FlowError, "'reason'"):
            await self.set_node(make_node("b", on_enter=[needs_a_reason]))
        self.assertEqual((self.flow_manager.current_node, self.log), ("a", []))
        # A failed entry leaves the flow at the node, which runs on_leave again as it does leave.
        with self.assertRaises(FlowError):
            await self.set_node(make_node("b", pre_actions=[{"type": "fails", "handler": fails}]))
        await self.set_node(
            make_node(
                "c",
                pre_actions=[{"type": "tts_say", "text": "hi"}],
                on_enter=[self.hook("enter"), broken, self.hook("again")],
            )
        )

        entering_c = ["leave a", "say hi", "context c", "enter c", "again c", "entered c", "run"]
        self.assertEqual(self.log, ["leave a", *entering_c])
        self.assertTrue(any("on_enter hook 'broken' failed: boom" in e for e in errors), errors)

    async def test_hooks_are_handed_their_node(self):
        seen: list = []

        async def arrive(flow_manager, node: FlowNode, quote: Quote, tries: int = 2):
            seen.append((node, node.parent, quote.supplier, tries, flow_manager.current_node))

        async def depart(flow_manager, node: FlowNode):
            seen.append((node, flow_manager.current_node))

        a = make_node(
            "a", data={"supplier": "acme"}, parent="p", on_enter=[arrive], on_leave=[depart]
        )
        await self.set_node(a)
        await self.set_node(a)

        entered, left, entered_again = seen
        self.assertEqual(entered[1:], ("p", "acme", 2, "a"))
        self.assertEqual(left, (entered[0], "a"))
        self.assertIsNot(entered_again[0], entered[0])


class TestFlow(unittest.TestCase):
    def test_hooks_that_cannot_run_are_reported(self):
        cfg = flow_config(
            a={"on_enter": ["missing", "needs_a_reason"], "on_leave": ["not_async"]},
            b={"on_enter": ["reads_a_quote"], "data": {"supplier": 1}},
        )
        with self.assertRaises(FlowReferenceError) as cm:
            Flow(cfg, handlers=HANDLERS)
        problems = [(p.code, p.node, p.function) for p in cm.exception.problems]
        self.assertEqual(
            problems,
            [
                ("missing_handler", "a", None),
                ("invalid_hook", "a", None),
                ("invalid_hook", "a", None),
                ("invalid_node_data", "b", None),
            ],
        )
        self.assertIn("on_enter references hook 'missing'", cm.exception.problems[0].message)
        self.assertIn("'reason'", cm.exception.problems[1].message)

    def test_a_node_that_runs_a_flow_takes_no_hooks(self):
        schema = FlowConfig.model_json_schema()
        sub = {"initial_node": "x", "nodes": {"x": {"task_messages": []}}}
        for key in ("on_enter", "on_leave"):
            data = {"initial_node": "a", "nodes": {"a": {"flow": "sub"}}, "flows": {"sub": sub}}
            data["nodes"]["a"][key] = ["arrive"]
            with self.assertRaisesRegex(ValidationError, "takes only 'flow'"):
                FlowConfig.model_validate(data)
            self.assertFalse(Draft202012Validator(schema).is_valid(data), key)


class TestCall(unittest.IsolatedAsyncioTestCase):
    async def test_a_node_an_on_enter_hook_moves_on_from_gets_no_llm_run(self):
        async def arrive_and_move_on(flow_manager, node: FlowNode):
            await arrive(flow_manager, node)
            await flow_manager.set_node_from_config(flow.node("c"))
            flow_manager.state["log"].append(f"asked at {flow_manager.current_node}")

        cfg = flow_config(
            a={"functions": [{"name": "go", "transition_to": "b"}], "on_leave": ["depart"]},
            b={"on_enter": ["arrive_and_move_on"], "on_leave": ["depart"]},
            c={"functions": [{"name": "done"}], "on_enter": ["arrive"]},
        )
        flow = Flow(cfg, handlers={**HANDLERS, "arrive_and_move_on": arrive_and_move_on})
        pipeline = FlowPipeline()
        await pipeline.start()
        try:
            await asyncio.wait_for(pipeline.flow_manager.initialize(flow.initial_node), 2.0)
            await pipeline.until(lambda: len(pipeline.llm.runs) == 1)

            await pipeline.user_says("go", ["go"])
            await pipeline.until(lambda: pipeline.entered == ["a", "b", "c"])
            await pipeline.until(lambda: len(pipeline.llm.runs) == 3)
            await pipeline.settle()
        finally:
            await pipeline.stop()

        # The LLM runs at a, on entry and for the user, then at c only.
        self.assertEqual(pipeline.llm.runs, [["go"], ["go"], ["done"]])
        self.assertNotIn("on_enter", flow.node("a"))
        self.assertEqual(
            pipeline.flow_manager.state["log"],
            ["leave a", "enter b", "asked at b", "leave b", "enter c"],
        )


if __name__ == "__main__":
    unittest.main()
