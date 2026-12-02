#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""When FlowManager makes the transition an edge function returned, on a running pipeline."""

import asyncio
import unittest

from pipecat.flows.types import NodeConfig
from pipecat.frames.frames import InterruptionFrame
from tests.flows_test_helpers import FlowPipeline, make_function, make_node

START = ["finish", "lookup"]
NEXT = ["note"]


class TestTransitions(unittest.IsolatedAsyncioTestCase):
    """``finish`` moves from ``start`` to ``next`` while ``lookup`` may still be running."""

    async def asyncSetUp(self):
        self.pipeline = FlowPipeline()
        self.llm, self.flow_manager = self.pipeline.llm, self.pipeline.flow_manager
        self.release_lookup, self.release_entry = asyncio.Event(), asyncio.Event()
        self.entering, self.cancelled = asyncio.Event(), asyncio.Event()
        await self.pipeline.start()

    async def asyncTearDown(self):
        await self.pipeline.stop()

    async def start(self, *, next_fields: dict | None = None, **options):
        """Enter ``start``; ``lookup`` (with ``options``) returns once ``release_lookup`` is set."""

        async def finish(args, flow_manager):
            node = make_node("next", functions=[make_function("note", note)], **next_fields or {})
            return None, node

        async def lookup(args, flow_manager):
            await self.release_lookup.wait()
            return {"status": "found"}, None

        async def note(args, flow_manager):
            return {"status": "noted"}, None

        functions = [make_function("finish", finish), make_function("lookup", lookup, **options)]
        async with asyncio.timeout(2):
            await self.flow_manager.initialize(make_node("start", functions=functions))
        await self.pipeline.until(lambda: self.llm.runs == [START])

    async def hold(self, action, flow_manager):
        """A pre-action that holds its node's entry until ``release_entry`` is set."""
        self.entering.set()
        try:
            await self.release_entry.wait()
        except asyncio.CancelledError:
            self.cancelled.set()
            raise

    async def finish_at_start(self, *script: list[str]) -> None:
        """Say "go", whose runs call ``script``, and wait for ``finish`` to return at ``start``."""
        await self.pipeline.user_says("go", *script)
        await self.pipeline.until(lambda: self.pipeline.result_of("finish") is not None)
        await self.pipeline.settle()
        self.assertEqual(self.flow_manager.current_node, "start")

    async def finish_while_entering(self, node: NodeConfig) -> None:
        """Have ``finish`` return while ``node`` is being entered, then let the entry end."""
        node["pre_actions"] = [{"type": "hold", "handler": self.hold}]
        moving = asyncio.create_task(self.flow_manager.set_node_from_config(node))
        async with asyncio.timeout(2):
            await self.entering.wait()
        await self.finish_at_start(["finish"])
        self.release_entry.set()
        async with asyncio.timeout(2):
            await moving
        await self.pipeline.settle()

    async def moved_to_next(self) -> None:
        await self.pipeline.until(lambda: self.llm.runs[-1:] == [NEXT])
        await self.pipeline.settle()
        self.assertEqual(self.pipeline.entered, ["start", "next"])

    async def test_waits_for_a_call_still_running(self):
        await self.start()
        await self.finish_at_start(["finish", "lookup"])
        self.release_lookup.set()
        await self.moved_to_next()

        self.assertEqual(self.pipeline.result_of("lookup"), {"status": "found"})
        self.assertEqual(self.llm.runs, [START, START, NEXT])

    async def test_dropped_when_the_flow_is_back_at_its_node_on_a_later_visit(self):
        await self.start()

        async def back(flow_manager, entered):
            if entered.node == "middle":
                await flow_manager.set_node_from_config(make_node("start"))

        self.flow_manager.add_event_handler("on_node_entered", back)
        # ``finish`` returns at the first visit to ``start``, while ``middle`` is entered.
        await self.finish_while_entering(make_node("middle"))

        self.assertEqual(self.pipeline.entered, ["start", "middle", "start"])

    async def test_made_when_the_other_call_is_interrupted(self):
        await self.start(cancel_on_interruption=True)
        await self.finish_at_start(["finish", "lookup"])
        await self.pipeline.worker.queue_frame(InterruptionFrame())
        await self.moved_to_next()

        # Nothing is left waiting for a later call to make.
        await self.pipeline.user_says("note it", ["note"])
        await self.pipeline.until(lambda: len(self.llm.runs) == 5)
        await self.pipeline.settle()
        self.assertEqual(self.llm.runs, [START, START, NEXT, NEXT, NEXT])
        self.assertEqual(self.pipeline.entered, ["start", "next"])

    async def test_made_when_the_other_call_times_out(self):
        await self.start(timeout_secs=0.2)
        await self.finish_at_start(["finish", "lookup"])
        # The timeout asks for a run of its own, so only the last run is known.
        await self.moved_to_next()

    async def test_made_when_an_async_call_from_an_earlier_turn_ends(self):
        await self.start(cancel_on_interruption=False)
        await self.pipeline.user_says("look it up", ["lookup"])
        await self.pipeline.settle()
        await self.finish_at_start(["finish"])
        runs = len(self.llm.runs)

        self.release_lookup.set()
        await self.moved_to_next()

        self.assertEqual(self.llm.runs[runs:], [NEXT])

    async def test_dropped_when_the_flow_leaves_its_node_first(self):
        await self.start()
        await self.finish_while_entering(make_node("elsewhere"))
        await self.pipeline.until(lambda: self.llm.runs[-1:] == [[]])

        self.assertEqual(self.pipeline.entered, ["start", "elsewhere"])
        self.assertEqual(self.llm.runs, [START, START, []])

    async def test_entry_in_progress_ends_with_the_pipeline(self):
        hold = {"type": "hold", "handler": self.hold}
        await self.start(next_fields={"pre_actions": [hold]}, cancel_on_interruption=True)
        await self.finish_at_start(["finish", "lookup"])
        await self.pipeline.worker.queue_frame(InterruptionFrame())
        async with asyncio.timeout(2):
            await self.entering.wait()

        await self.pipeline.stop()

        self.assertTrue(self.cancelled.is_set())


if __name__ == "__main__":
    unittest.main()
