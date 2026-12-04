#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Exits a node's own code takes with FlowManager.take_exit()."""

import asyncio
import contextvars
import unittest
from unittest.mock import MagicMock, PropertyMock

from jsonschema import Draft202012Validator
from loguru import logger
from pydantic import ValidationError

from pipecat.flows import (
    Flow,
    FlowConfig,
    FlowError,
    FlowManager,
    FlowNode,
    FlowTransitionError,
    NodeConfig,
)
from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    Frame,
    LLMMessagesAppendFrame,
    LLMRunFrame,
)
from pipecat.processors.frameworks.rtvi.frames import RTVIFlowNodeEnteredFrame
from pipecat.services.openai.llm import OpenAILLMService
from tests.flows_test_helpers import FlowPipeline, make_function, make_mock_worker, make_node


class TestTakeExit(unittest.IsolatedAsyncioTestCase):
    """Exits on a mock worker that logs what is queued, in order."""

    async def asyncSetUp(self):
        self.log: list[str] = []
        self.handed: dict[str, list[FlowNode]] = {}
        self.dropped: list[tuple] = []
        self.warnings: list[str] = []
        sink = logger.add(lambda m: self.warnings.append(m.record["message"]), level="WARNING")
        self.addCleanup(logger.remove, sink)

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
        aggregators = MagicMock()
        self.in_progress = PropertyMock(return_value=False)
        type(aggregators.assistant.return_value).has_function_calls_in_progress = self.in_progress
        self.flow_manager = FlowManager(
            worker=worker, llm=OpenAILLMService(api_key="test-key"), context_aggregator=aggregators
        )

        @self.flow_manager.event_handler("on_exit_dropped")
        async def on_exit_dropped(flow_manager, node, name, result):
            self.dropped.append((node, name, result))

        async def remember(flow_manager, node: FlowNode):
            self.handed.setdefault(node.name, []).append(node)

        self.remember = remember

    def record(self, frame: Frame) -> None:
        if isinstance(frame, LLMMessagesAppendFrame):
            self.log.append(f"context {frame.messages[-1]['content']}")
        elif isinstance(frame, RTVIFlowNodeEnteredFrame):
            self.log.append(f"entered {frame.data.node}")
        elif isinstance(frame, LLMRunFrame):
            self.log.append("run")

    async def enter(self, node: NodeConfig) -> None:
        async with asyncio.timeout(1):
            if self.flow_manager.initialized:
                await self.flow_manager.set_node_from_config(node)
            else:
                await self.flow_manager.initialize(node)

    async def take(self, name: str, result=None, *, node: FlowNode | None = None) -> bool:
        async with asyncio.timeout(1):
            return await self.flow_manager.take_exit(name, result, node=node)

    async def test_on_enter_exit_is_taken_after_the_entry_in_place_of_its_llm_run(self):
        taken = []

        async def found(flow_manager, node: FlowNode):
            taken.append(await flow_manager.take_exit("found", {"order": 7, "n": 1}, node=node))

        report = make_node(
            "report",
            task_messages=[{"role": "developer", "content": "order {{ order }}"}],
            render_placeholders=True,
        )
        ways = {"found": {"transition_to": report, "save": ["order"]}}
        await self.enter(make_node("look_up", on_enter=[found], exits=ways))

        self.assertEqual(taken, [True])
        self.assertEqual(self.flow_manager.state, {"order": 7})
        self.assertEqual(
            self.log,
            ["context look_up", "entered look_up", "context order 7", "entered report", "run"],
        )

    async def test_unknown_exit_raises_and_one_that_leads_nowhere_does_nothing(self):
        with self.assertRaises(FlowTransitionError):
            await self.take("unwired")
        await self.flow_manager.initialize()
        with self.assertRaises(FlowTransitionError):
            await self.take("unwired")

        await self.enter(make_node("a", exits={"unwired": {"transition_to": None, "save": ["x"]}}))
        with self.assertRaisesRegex(FlowError, "Node 'a' has no exit 'missing'"):
            await self.take("missing")
        self.assertFalse(await self.take("unwired", {"x": 1}))

        self.assertEqual(self.flow_manager.state, {})
        self.assertEqual(self.flow_manager.current_node, "a")

    async def test_exit_is_taken_in_its_visit_or_if_later_from_a_node_of_the_same_parent(self):
        c = make_node("c", exits={"done": {"transition_to": make_node("next")}})
        ways = {"now": {"transition_to": c}, "later": {"transition_to": c, "later": True}}
        x = make_node("p.x", parent="p", on_enter=[self.remember], exits=ways)
        await self.enter(x)
        await self.enter(x)
        earlier, latest = self.handed["p.x"]

        self.assertFalse(await self.take("now", node=earlier))
        self.assertFalse(await self.take("now", node=FlowNode("elsewhere")))
        for name, parent in (("q.y", "q"), ("top", None)):
            await self.enter(make_node(name, parent=parent))
            self.assertFalse(await self.take("later", node=latest))
        await self.enter(make_node("p.z", parent="p"))
        self.assertFalse(await self.take("now", node=latest))
        self.assertTrue(await self.take("later", node=latest))
        self.assertEqual(self.flow_manager.current_node, "c")
        # A node made by hand stands for the node the flow is at.
        self.assertTrue(await self.take("done", node=FlowNode("c")))
        self.assertEqual(self.flow_manager.current_node, "next")

    async def test_on_leave_takes_the_exits_of_the_node_being_entered(self):
        results = []

        async def leaving(flow_manager, node: FlowNode):
            results.append(await flow_manager.take_exit("now", node=node))
            results.append(await flow_manager.take_exit("onward"))

        c = make_node("c")
        await self.enter(make_node("a", on_leave=[leaving], exits={"now": {"transition_to": c}}))
        self.log.clear()
        await self.enter(make_node("b", exits={"onward": {"transition_to": c}}))

        self.assertEqual(results, [False, True])
        self.assertEqual(self.log, ["context b", "entered b", "context c", "entered c", "run"])

    async def test_exit_made_at_once_is_checked_again_after_the_entry_in_progress(self):
        entering, release = asyncio.Event(), asyncio.Event()

        async def hold(action, flow_manager):
            entering.set()
            await release.wait()

        ways = {"done": {"transition_to": make_node("c"), "save": ["x"]}}
        await self.enter(make_node("a", on_enter=[self.remember], exits=ways))
        (a,) = self.handed["a"]
        b = make_node("b", pre_actions=[{"type": "hold", "handler": hold}])
        to_b = asyncio.create_task(self.enter(b))
        async with asyncio.timeout(1):
            await entering.wait()
        taking = asyncio.create_task(self.take("done", {"x": 1}, node=a))
        await asyncio.sleep(0)
        self.assertFalse(taking.done())
        release.set()

        async with asyncio.timeout(1):
            self.assertFalse(await taking)
            await to_b
        self.assertEqual(self.flow_manager.current_node, "b")
        self.assertEqual(self.flow_manager.state, {})

    async def test_kept_exit_is_dropped_if_its_node_fails_not_if_a_post_action_does(self):
        async def leave(flow_manager, node: FlowNode):
            await flow_manager.take_exit("done", "why", node=node)

        async def fail(action, flow_manager):
            raise RuntimeError("failed")

        broken = make_node("broken", role_message="Hello {{ caller }}", render_placeholders=True)
        await self.enter(make_node("start"))
        ways = {"done": {"transition_to": broken, "save_as": "reason"}}
        with self.assertRaises(FlowError):
            await self.enter(make_node("a", on_enter=[self.remember, leave], exits=ways))
        async with asyncio.timeout(1):
            while not self.dropped:
                await asyncio.sleep(0)

        self.assertEqual(self.dropped, [(self.handed["a"][0], "done", "why")])
        self.assertEqual(self.flow_manager.state, {"reason": "why"})
        self.assertEqual(self.flow_manager.current_node, "a")
        self.assertEqual(self.log[-2:], ["entered a", "run"])
        self.assertIn(
            "Exit 'done' of node 'a' is not taken: entering its node failed", self.warnings
        )

        self.warnings.clear()
        b = make_node("b", post_actions=[{"type": "fail", "handler": fail}])
        with self.assertRaisesRegex(FlowError, "Failed to set node b"):
            await self.enter(make_node("a", on_enter=[leave], exits={"done": {"transition_to": b}}))
        self.assertEqual(self.flow_manager.current_node, "b")
        self.assertEqual(self.log[-2:], ["entered b", "run"])
        self.assertFalse([w for w in self.warnings if "is not taken" in w])

        # Made at once, it raises only if its node fails to enter: not for a post-action, or
        # for a change kept during its entry.
        d = make_node("d", on_enter=[leave], exits={"done": {"transition_to": broken}})
        ways = {"bad": {"transition_to": broken}, "good": {"transition_to": b}}
        ways["via"] = {"transition_to": d}
        for name, at in [("bad", "c"), ("good", "b"), ("via", "d")]:
            await self.enter(make_node("c", on_enter=[self.remember], exits=ways))
            taking = self.take(name, node=self.handed["c"][-1])
            if at == "c":
                with self.assertRaises(FlowError):
                    await taking
            else:
                self.assertTrue(await taking)
            self.assertEqual(self.flow_manager.current_node, at)

    async def test_exit_waiting_for_function_calls_is_dropped_if_a_node_is_entered_first(self):
        ways = {"done": {"transition_to": make_node("b"), "save_as": "outcome"}}
        await self.enter(make_node("a", on_enter=[self.remember], exits=ways))
        (a,) = self.handed["a"]
        self.in_progress.return_value = True
        self.assertTrue(await self.take("done", {"v": 1}, node=a))
        self.assertEqual(self.flow_manager.current_node, "a")
        await self.enter(make_node("c"))
        async with asyncio.timeout(1):
            while not self.dropped:
                await asyncio.sleep(0)

        self.assertEqual(self.dropped, [(a, "done", {"v": 1})])
        self.assertEqual(self.flow_manager.state, {"outcome": {"v": 1}})
        self.assertEqual(self.flow_manager.current_node, "c")
        self.assertIn(
            "Exit 'done' of node 'a' is not taken: the flow entered node 'c' first", self.warnings
        )

    async def test_node_change_a_dropped_exit_handler_asks_for_waits_for_the_entry(self):
        async def take(flow_manager, node: FlowNode):
            await flow_manager.take_exit("done", node=node)

        @self.flow_manager.event_handler("on_node_entered")
        async def replace_the_exit(flow_manager, entered):
            if entered.node == "a":
                await flow_manager.set_node_from_config(make_node("y"))
                await asyncio.sleep(0)  # The dropped exit's handlers start.

        @self.flow_manager.event_handler("on_exit_dropped")
        async def move_on(flow_manager, node, name, result):
            await flow_manager.set_node_from_config(make_node("z"))

        ways = {"done": {"transition_to": make_node("b")}}
        await self.enter(make_node("a", on_enter=[take], exits=ways))
        async with asyncio.timeout(1):
            while self.log[-2:] != ["entered z", "run"]:
                await asyncio.sleep(0)

        self.assertEqual(
            [line for line in self.log if not line.startswith("context")],
            ["entered a", "entered y", "run", "entered z", "run"],
        )


async def note(args, flow_manager):
    return None, None


NEXT = ["note"]


class TestExitsOnAPipeline(unittest.IsolatedAsyncioTestCase):
    """Exits on a running pipeline, whose aggregator knows when function calls end."""

    async def asyncSetUp(self):
        self.pipeline = FlowPipeline()
        self.llm = self.pipeline.llm
        self.flow_manager = self.pipeline.flow_manager
        self.next = make_node("next", functions=[make_function("note", note)])
        self.dropped: list[tuple] = []

        @self.flow_manager.event_handler("on_exit_dropped")
        async def on_exit_dropped(flow_manager, node, name, result):
            self.dropped.append((node.name, name, result))

        # Hooks start tasks of the worker's, which it can create once started.
        started = asyncio.Event()

        @self.pipeline.worker.event_handler("on_pipeline_started")
        async def on_pipeline_started(worker, frame):
            started.set()

        await self.pipeline.start()
        await asyncio.wait_for(started.wait(), timeout=2.0)

    async def asyncTearDown(self):
        await self.pipeline.stop()

    def finish(self, taken: list, done: asyncio.Event | None = None):
        async def finish(args, flow_manager):
            taken.append(await flow_manager.take_exit("done", {"n": 1}))
            if done:
                done.set()
            return {"status": "finished"}, None

        return make_function("finish", finish)

    async def start(self, *functions, exits: dict | None = None, **fields) -> None:
        exits = {"done": {"transition_to": self.next, "save": ["n"]}, **(exits or {})}
        node = make_node("start", functions=list(functions), exits=exits, **fields)
        await asyncio.wait_for(self.flow_manager.initialize(node), timeout=2.0)

    async def test_settling_while_a_call_runs_and_an_exit_waits_for_it(self):
        release, seen, taken = asyncio.Event(), [], []

        async def lookup(args, flow_manager):
            seen.append(flow_manager.settling)
            await release.wait()
            return {"found": True}, None

        await self.start(self.finish(taken), make_function("lookup", lookup))
        await self.pipeline.until(lambda: len(self.llm.runs) == 1)
        self.assertFalse(self.flow_manager.settling)
        await self.pipeline.user_says("go", ["finish", "lookup"])
        await self.pipeline.until(lambda: taken == [True] and seen == [True])
        self.assertTrue(self.flow_manager.settling)

        release.set()
        await self.pipeline.until(lambda: self.llm.runs[-1:] == [NEXT])
        await self.pipeline.settle()
        self.assertFalse(self.flow_manager.settling)

    async def test_exit_taken_in_a_handler_waits_for_the_calls_to_end_cancelled_or_not(self):
        async def lookup(args, flow_manager):
            await asyncio.Event().wait()

        taken = []
        await self.start(self.finish(taken), make_function("lookup", lookup))
        await self.pipeline.until(lambda: len(self.llm.runs) == 1)
        await self.pipeline.user_says("go", ["finish", "lookup"])
        await self.pipeline.until(lambda: self.pipeline.result_of("finish") is not None)
        await self.pipeline.settle()
        self.assertEqual(taken, [True])
        self.assertEqual(self.pipeline.result_of("finish"), {"status": "finished"})
        self.assertEqual(self.flow_manager.state, {"n": 1})
        self.assertEqual(self.flow_manager.current_node, "start")

        await asyncio.wait_for(self.llm.cancel_function_calls(), timeout=2.0)
        await self.pipeline.until(lambda: self.llm.runs[-1:] == [NEXT])
        await self.pipeline.settle()

        self.assertEqual(self.pipeline.entered, ["start", "next"])
        self.assertEqual(len(self.llm.runs), 3)

    async def test_exit_a_function_action_takes_waits_for_the_action(self):
        asked, release, seen = asyncio.Event(), asyncio.Event(), []

        async def ask(action, flow_manager):
            seen.append(await flow_manager.take_exit("done"))
            seen.append(flow_manager.current_node)
            asked.set()
            await release.wait()

        await self.start(
            make_function("note", note),
            respond_immediately=False,
            post_actions=[{"type": "function", "handler": ask}],
        )
        await self.pipeline.worker.queue_frame(BotStoppedSpeakingFrame())
        async with asyncio.timeout(2):
            await asked.wait()
        # A call settling while the action runs leaves the exit waiting for it.
        await self.pipeline.user_says("note this", ["note"])
        await self.pipeline.until(lambda: self.pipeline.result_of("note") is not None)
        await self.pipeline.settle()
        self.assertEqual(self.flow_manager.current_node, "start")

        release.set()
        await self.pipeline.until(lambda: self.llm.runs[-1:] == [NEXT] and len(self.llm.runs) == 2)
        await self.pipeline.settle()

        self.assertEqual(seen, [True, "start"])
        self.assertEqual(self.pipeline.entered, ["start", "next"])
        self.assertEqual(self.llm.runs, [["note"], NEXT])

    async def test_exit_a_cancelled_function_action_took_is_made(self):
        asked, handlers = asyncio.Event(), []

        async def ask(action, flow_manager):
            await flow_manager.take_exit("done", 1)
            handlers.append(asyncio.current_task())
            asked.set()
            await asyncio.Event().wait()

        await self.start(
            respond_immediately=False, post_actions=[{"type": "function", "handler": ask}]
        )
        await self.pipeline.worker.queue_frame(BotStoppedSpeakingFrame())
        async with asyncio.timeout(2):
            await asked.wait()
            handlers[0].cancel()
            await asyncio.gather(*handlers, return_exceptions=True)
        await self.pipeline.until(lambda: self.llm.runs[-1:] == [NEXT])
        await self.pipeline.settle()

        self.assertEqual(self.dropped, [])
        self.assertEqual(self.pipeline.entered, ["start", "next"])

    async def test_exit_replaced_by_a_function_transition_is_dropped(self):
        other = make_node("other", functions=[make_function("note", note)])
        exit_taken = asyncio.Event()

        async def go(args, flow_manager):
            await exit_taken.wait()
            return None, other

        taken = []
        await self.start(self.finish(taken, exit_taken), make_function("go", go))
        await self.pipeline.until(lambda: len(self.llm.runs) == 1)
        await self.pipeline.user_says("go", ["finish", "go"])
        await self.pipeline.until(lambda: self.llm.runs[-1:] == [NEXT] and bool(self.dropped))
        await self.pipeline.settle()

        self.assertEqual(taken, [True])
        self.assertEqual(self.dropped, [("start", "done", {"n": 1})])
        self.assertEqual(self.flow_manager.state, {"n": 1})
        self.assertEqual(self.pipeline.entered, ["start", "other"])
        self.assertEqual(len(self.llm.runs), 3)

    async def test_task_in_a_fresh_context_takes_an_exit_after_the_entry(self):
        go_on, seen = asyncio.Event(), []

        async def watch(flow_manager, node):
            await go_on.wait()
            seen.append(await flow_manager.take_exit("done", node=node))
            seen.append(flow_manager.current_node)

        async def start_watching(flow_manager, node: FlowNode):
            flow_manager.worker.create_task(
                watch(flow_manager, node), context=contextvars.Context()
            )

        await self.start(on_enter=[start_watching])
        await self.pipeline.until(lambda: self.llm.runs == [[]])
        await self.pipeline.settle()

        go_on.set()
        await self.pipeline.until(lambda: len(seen) == 2 and self.llm.runs[-1:] == [NEXT])

        self.assertEqual(seen, [True, "next"])
        self.assertEqual(self.pipeline.entered, ["start", "next"])
        self.assertEqual(self.llm.runs, [[], NEXT])

    async def test_exit_taken_as_the_kept_change_is_made_is_dropped_once_its_node_is_left(self):
        last_post_action_ran, seen = asyncio.Event(), []

        async def take_the_other(flow_manager, node):
            # Asks just as the entry has ended, before the change it kept is made.
            async with asyncio.timeout(1):
                while not last_post_action_ran.is_set():
                    await asyncio.sleep(0)
            seen.append(await flow_manager.take_exit("done", node=node))

        async def take_one(flow_manager, node: FlowNode):
            flow_manager.worker.create_task(take_the_other(flow_manager, node))
            await flow_manager.take_exit("aside", node=node)

        async def mark(action, flow_manager):
            last_post_action_ran.set()

        await self.start(
            on_enter=[take_one],
            post_actions=[{"type": "mark", "handler": mark}],
            exits={"aside": {"transition_to": make_node("aside")}},
        )
        await self.pipeline.until(lambda: self.llm.runs == [[]])
        await self.pipeline.settle()

        self.assertEqual(seen, [True])
        self.assertEqual(self.dropped, [("start", "done", None)])
        self.assertEqual(self.pipeline.entered, ["start", "aside"])
        self.assertEqual(self.llm.runs, [[]])


def flow_data(**nodes: dict) -> dict:
    return {
        "initial_node": next(iter(nodes)),
        "nodes": {
            name: {"task_messages": [{"role": "developer", "content": name}], **fields}
            for name, fields in nodes.items()
        },
    }


class TestExitsInAConfig(unittest.TestCase):
    def test_flow_builds_exits_that_hold_the_nodes_they_lead_to(self):
        data = flow_data(
            a={"exits": {"done": {"transition_to": "check", "save": ["x"], "save_as": "all"}}},
            end={"exits": {"unwired": {}}},
        )
        data["nodes"]["check"] = {"flow": "verify", "return_to": "end"}
        ask = {"exits": {"ok": {"transition_to": "return", "later": True}}}
        data["flows"] = {"verify": flow_data(ask=ask)}
        flow = Flow(FlowConfig.model_validate(data), handlers={})

        done = flow.node("a")["exits"]["done"]
        self.assertIs(done["transition_to"], flow.node("check.ask"))
        self.assertEqual((done["later"], done["save"], done.get("save_as")), (False, ["x"], "all"))
        ok = flow.node("check.ask")["exits"]["ok"]
        self.assertIs(ok["transition_to"], flow.node("end"))
        self.assertTrue(ok["later"])
        self.assertIsNone(flow.node("end")["exits"]["unwired"]["transition_to"])

    def test_exits_that_cant_be_taken_are_refused(self):
        def leads_to(target: str) -> dict:
            return flow_data(a={"exits": {"done": {"transition_to": target}}})

        def runs_verify(ask: dict, **check) -> dict:
            data = flow_data(check={})
            data["nodes"]["check"] = {"flow": "verify", **check}
            data["flows"] = {"verify": flow_data(ask=ask)}
            return data

        refused = [
            (leads_to("nowhere"), "node 'a' exit 'done' leads to unknown node 'nowhere'"),
            (leads_to("return"), "node 'a' exit 'done' leads to unknown node 'return'"),
            (runs_verify({"exits": {"ok": {"transition_to": "return"}}}), "needs a 'return_to'"),
            (runs_verify({}, exits={"done": {}}), "takes only 'flow'"),
        ]
        for data, message in refused:
            with self.subTest(message), self.assertRaisesRegex(ValidationError, message):
                FlowConfig.model_validate(data)

        valid = Draft202012Validator(FlowConfig.model_json_schema()).is_valid
        self.assertFalse(valid(runs_verify({}, exits={"done": {}})))
        self.assertTrue(valid(runs_verify({})))


if __name__ == "__main__":
    unittest.main()
