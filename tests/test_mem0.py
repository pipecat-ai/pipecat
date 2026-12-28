#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import unittest
from unittest.mock import patch

import pytest

# Mem0 is an optional dependency; skip the whole module if it isn't installed.
pytest.importorskip("mem0")

from pipecat.frames.frames import LLMContextFrame  # noqa: E402
from pipecat.processors.aggregators.llm_context import LLMContext  # noqa: E402
from pipecat.services.mem0.memory import Mem0MemoryService  # noqa: E402
from pipecat.tests.utils import run_test  # noqa: E402


class FakeMemoryClient:
    """Stand-in for a Mem0 cloud client that returns the 2.x {"results": [...]} shape."""

    results: list[dict] = []

    def __init__(self, api_key=None, host=None):
        self.searches = []
        self.added = []

    def search(self, **kwargs):
        self.searches.append(kwargs)
        return {"results": self.results}

    def add(self, **kwargs):
        self.added.append(kwargs)


def make_service(
    results: list[dict], params: Mem0MemoryService.InputParams | None = None
) -> Mem0MemoryService:
    """Build a Mem0MemoryService whose cloud client is a FakeMemoryClient."""
    with patch("pipecat.services.mem0.memory.MemoryClient", FakeMemoryClient):
        FakeMemoryClient.results = results
        return Mem0MemoryService(api_key="key", user_id="u1", params=params)


async def run_context(svc: Mem0MemoryService, messages: list[dict]) -> list:
    """Push one LLMContextFrame through the service and return the context's messages."""
    context = LLMContext(messages=messages)
    (down, _) = await run_test(
        svc,
        frames_to_send=[LLMContextFrame(context=context)],
        expected_down_frames=[LLMContextFrame],
    )
    assert down[0].context is context
    return context.get_messages()


class TestMem0EnhanceContext(unittest.IsolatedAsyncioTestCase):
    async def test_no_memories_injects_nothing(self):
        """With no relevant memories, no recall message is injected (see mem0 bug)."""
        svc = make_service([])

        messages = await run_context(svc, [{"role": "user", "content": "hello"}])

        self.assertEqual(messages, [{"role": "user", "content": "hello"}])

    async def test_memories_are_injected(self):
        """Relevant memories are formatted and inserted into the context."""
        svc = make_service([{"memory": "User likes coffee"}, {"memory": "User is in Lisbon"}])

        messages = await run_context(svc, [{"role": "user", "content": "hello"}])

        self.assertEqual(
            svc.memory_client.searches,
            [
                {
                    "query": "hello",
                    "filters": {"OR": [{"user_id": "u1"}]},
                    "top_k": 10,
                    "threshold": 0.1,
                }
            ],
        )
        injected = [m for m in messages if "I recall" in str(m.get("content", ""))]
        self.assertEqual(len(injected), 1)
        self.assertEqual(injected[0]["role"], "developer")
        self.assertIn("User likes coffee", injected[0]["content"])
        self.assertIn("User is in Lisbon", injected[0]["content"])


class TestMem0UserRoleMemories(unittest.IsolatedAsyncioTestCase):
    """Memories added with the "user" role are not taken for the user's words."""

    def setUp(self):
        self.svc = make_service(
            [{"memory": "User likes coffee"}],
            Mem0MemoryService.InputParams(add_as_system_message=False),
        )

    async def test_memories_are_not_stored_again(self):
        first_turn = await run_context(self.svc, [{"role": "user", "content": "hello"}])
        self.assertEqual([m["role"] for m in first_turn], ["user", "user"])

        reply = {"role": "assistant", "content": "Hi!"}
        question = {"role": "user", "content": "What do I like?"}
        await run_context(self.svc, [*first_turn, reply, question])

        # The service stores each turn in the background.
        async with asyncio.timeout(5):
            while len(self.svc.memory_client.added) < 2:
                await asyncio.sleep(0.01)

        self.assertEqual(
            self.svc.memory_client.added[-1]["messages"],
            [{"role": "user", "content": "hello"}, reply, question],
        )

    async def test_memories_are_not_used_as_the_query(self):
        first_run = await run_context(self.svc, [{"role": "user", "content": "hello"}])

        # The same turn runs again, as it does with the result of a function call.
        second_run = await run_context(self.svc, first_run)

        self.assertEqual([s["query"] for s in self.svc.memory_client.searches], ["hello"])
        self.assertEqual(second_run, first_run)


if __name__ == "__main__":
    unittest.main()
