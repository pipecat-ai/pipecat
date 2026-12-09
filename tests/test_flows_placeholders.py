#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import unittest

from pipecat.flows import Flow, FlowConfig, FlowError, node_placeholders, placeholders
from tests.flows_test_helpers import FlowPipeline


class TestPlaceholders(unittest.TestCase):
    def test_names_each_key_once_in_order(self):
        self.assertEqual(
            placeholders("Hi {{ name }}: a {{order.size}} order for {{   name   }}."),
            ["name", "order.size"],
        )

    def test_reads_dotted_paths(self):
        self.assertEqual(placeholders("{{ quote.coverage.amount }}"), ["quote.coverage.amount"])

    def test_skips_escaped_placeholders(self):
        self.assertEqual(
            placeholders("Write \\{{ caller }} for {{ caller_name }}."), ["caller_name"]
        )

    def test_leaves_prose_braces_alone(self):
        self.assertEqual(
            placeholders("No {{ 1bad }}, {{ spaced name }}, {{}}, { name } or {{ name"), []
        )

    def test_names_nothing_in_plain_text(self):
        self.assertEqual(placeholders("Greet the caller."), [])


class TestNodePlaceholders(unittest.TestCase):
    def test_reads_what_the_manager_fills_on_entry(self):
        node = {
            "role_message": "You work for {{ restaurant_name }}.",
            "task_messages": [
                {"role": "developer", "content": "Greet {{caller}} at {{restaurant_name}}."},
                {"role": "user", "content": "I'd like the {{ order.size }} one."},
            ],
            "pre_actions": [{"type": "tts_say", "text": "One moment, {{ caller }}."}],
            "post_actions": [
                {"type": "tts_say", "text": "Bye from {{ farewell }}."},
                {"type": "function", "handler": "log", "text": "{{ not_rendered }}"},
            ],
            "functions": [{"name": "go", "description": "Go to {{ not_rendered_either }}."}],
        }
        self.assertEqual(
            node_placeholders(node),
            ["restaurant_name", "caller", "order.size", "farewell"],
        )

    def test_reads_a_dumped_config_node(self):
        config = FlowConfig.model_validate(
            {
                "initial_node": "a",
                "nodes": {
                    "a": {"task_messages": [{"role": "developer", "content": "Hi {{ name }}."}]}
                },
            }
        )
        self.assertEqual(node_placeholders(config.nodes["a"].model_dump()), ["name"])

    def test_takes_a_node_with_no_prompts(self):
        self.assertEqual(node_placeholders({}), [])
        self.assertEqual(node_placeholders({"role_message": None, "task_messages": []}), [])


def _flow() -> Flow:
    return Flow(
        FlowConfig.model_validate(
            {
                "initial_node": "greet",
                "nodes": {
                    "greet": {
                        "role_message": "You answer the phone for {{ shop }}.",
                        "task_messages": [
                            {
                                "role": "developer",
                                "content": "Ask about the {{ order.size }} order.",
                            }
                        ],
                    }
                },
            }
        ),
        handlers={},
    )


class TestPlaceholdersOnACall(unittest.IsolatedAsyncioTestCase):
    async def test_the_keys_named_are_the_ones_entering_the_node_fills(self):
        flow = _flow()
        self.assertEqual(node_placeholders(flow.initial_node), ["shop", "order.size"])

        pipeline = FlowPipeline()
        await pipeline.start()
        try:
            await asyncio.wait_for(
                pipeline.flow_manager.initialize(
                    flow, state={"shop": "Spoke & Chain", "order": {"size": "large"}}
                ),
                2.0,
            )
            await pipeline.until(lambda: len(pipeline.llm.runs) == 1)
            await pipeline.settle()
        finally:
            await pipeline.stop()

        said = [m.get("content") for m in pipeline.context.get_messages()]
        self.assertIn("Ask about the large order.", said)
        self.assertNotIn("Ask about the {{ order.size }} order.", said)

    async def test_entering_fails_on_a_key_it_names_that_isnt_set(self):
        flow = _flow()
        pipeline = FlowPipeline()
        await pipeline.start()
        try:
            with self.assertRaises(FlowError) as raised:
                await asyncio.wait_for(
                    pipeline.flow_manager.initialize(flow, state={"shop": "Spoke & Chain"}), 2.0
                )
        finally:
            await pipeline.stop()
        self.assertIn("{{ order.size }}", str(raised.exception))
        self.assertIn("order.size", node_placeholders(flow.initial_node))


if __name__ == "__main__":
    unittest.main()
