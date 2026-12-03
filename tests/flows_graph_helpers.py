#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Toy node types, the TOY registry of them, and a manager to run them on."""

import asyncio
from typing import Any
from unittest.mock import MagicMock, PropertyMock

from pipecat.flows import FlowManager, FlowNode
from pipecat.flows.graph import (
    Node,
    NodeDisplay,
    NodeRegistry,
    NodeSettings,
    function,
    on_enter,
    on_leave,
    outcome,
    setting,
    transition,
)
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.openai.llm import OpenAILLMService
from tests.flows_test_helpers import get_advertised_tool_handlers, make_mock_worker


class Ask(Node):
    """Asks the caller about a topic."""

    type = "ask"
    display = NodeDisplay(title="Ask", category="Talk")
    task_messages = ["Ask the caller about {{ settings.topic }}."]
    start_over = transition("start_over", "The caller is done with {{ settings.topic }}.")
    lookup = function(edge=True)

    class Settings(NodeSettings):
        """What to ask about."""

        topic: str = setting("bikes", title="Topic", description="What to ask about.")
        tries: int = setting(2, title="Tries", min=1, max=5)

    @function(edge=True, label="answered", save=["answer"])
    async def answer(flow_manager: Any, settings: Settings, text: str):
        """Note the caller's answer.

        Args:
            text: What the caller said.
        """
        return {"answer": text, "topic": settings.topic}

    @function(field="sure", cases={True: "sure", False: "unsure"}, default="other")
    async def check(flow_manager: Any, sure: bool):
        """Note whether the caller is sure.

        Args:
            sure: Whether they are.
        """
        return {"sure": sure}


class Look(Node):
    """Looks the caller up as the call arrives."""

    type = "look"
    task_messages = ["Tell the caller what was found."]
    found = outcome("found", save_as="found")
    gone = outcome("gone", label="gone", later=True)

    @on_enter
    async def look(flow_manager: Any, node: FlowNode):
        await flow_manager.take_exit("found", {"name": "Ann"}, node=node)

    @on_leave
    async def leave(flow_manager: Any):
        flow_manager.state["left"] = True


class Marked(Node):
    """A base whose hook marks the state with the type it runs for."""

    task_messages = ["Carry on."]

    @on_enter
    @classmethod
    async def mark(cls, flow_manager: Any):
        flow_manager.state.setdefault("marks", []).append(cls.type)


class MarkA(Marked):
    """Marked as A."""

    type = "mark_a"


class MarkB(Marked):
    """Marked as B."""

    type = "mark_b"


@function(edge=True, label="found")
async def lookup(flow_manager: Any, query: str):
    """Look a record up.

    Args:
        query: What to look for.
    """
    return {"record": query}


async def help_me(flow_manager: Any):
    """Say what you can do."""
    return {"help": "anything"}


async def ring_bell(action: dict, flow_manager: Any) -> None:
    """Ring the shop's bell."""
    flow_manager.state["rung"] = action.get("times", 1)


TOY = NodeRegistry(
    node_types=[Ask, Look, MarkA, MarkB],
    functions=[lookup],
    actions=[ring_bell],
    global_functions=[help_me],
    inputs={"caller": "The caller's name."},
)


def make_manager(**kwargs: Any) -> FlowManager:
    """A FlowManager over a mock worker, with no function call ever in progress."""
    aggregators = MagicMock()
    type(aggregators.assistant.return_value).has_function_calls_in_progress = PropertyMock(
        return_value=False
    )
    return FlowManager(
        worker=make_mock_worker(),
        llm=OpenAILLMService(api_key="test-key"),
        context_aggregator=aggregators,
        **kwargs,
    )


async def call(flow_manager: FlowManager, name: str, **arguments: Any) -> Any:
    """Call a function the current node offers, as the LLM would, and return its result."""
    results = []

    async def result_callback(result, *, properties=None):
        results.append(result)
        if properties is not None and properties.on_context_updated is not None:
            await properties.on_context_updated()

    handler = get_advertised_tool_handlers(flow_manager.worker)[name]
    params = FunctionCallParams(
        function_name=name,
        tool_call_id="t1",
        arguments=arguments,
        llm=MagicMock(),
        pipeline_worker=flow_manager.worker,
        context=None,
        result_callback=result_callback,
    )
    async with asyncio.timeout(1):
        await handler(params)
    return results[0]


def prompts(flow_manager: FlowManager) -> list[str]:
    """The content of every message queued to the LLM's context, in order."""
    return [
        message["content"]
        for queued in flow_manager.worker.queue_frames.call_args_list
        for frame in queued.args[0]
        for message in getattr(frame, "messages", [])
    ]
