#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Toy node types, the TOY registry of them, and a manager to run them on."""

import asyncio
import copy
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


def graph(nodes: dict[str, Any], *wires: tuple[str, str, str], **fields: Any) -> dict[str, Any]:
    """A graph as a document writes it.

    ``nodes`` are each a type, or a type and settings, by id, and ``wires``
    each ``(source, exit, target)``.
    """
    typed = {id: (given, {}) if isinstance(given, str) else given for id, given in nodes.items()}
    return {
        **fields,
        "nodes": [{"id": id, "type": t, "settings": s} for id, (t, s) in typed.items()],
        "wires": [{"source": s, "exit": e, "target": t} for s, e, t in wires],
    }


HELLO = {
    "role": "You answer the phone for a bike shop.",
    "task": "Greet {{ caller }} and ask what they need.",
    "transitions": [
        {"name": "question", "description": "The caller has a question."},
        {"name": "repair", "description": "The caller asks after their repair."},
    ],
}

CHECK_ID = {
    "task_messages": [{"role": "developer", "content": "Ask for the caller's name."}],
    "functions": [
        {"name": "lookup"},
        {"name": "named", "transition_only": True, "description": "The caller gave their name."},
    ],
    "pre_actions": [{"type": "bell", "handler": "ring_bell", "model": "loud"}],
}


def sample() -> dict[str, Any]:
    """A document with every kind of node and wire TOY can draw, and fields only an editor reads."""
    flow = graph(
        {
            "start": "start",
            "hello": ("task", HELLO),
            "ask": ("ask", {"topic": "brakes"}),
            "verify_first": ("subflow", {"subflow": "verify"}),
            "verify_again": ("subflow", {"subflow": "verify"}),
            "look": "look",
            "bye": ("end", {"text": "Goodbye."}),
        },
        ("start", "next", "hello"),
        ("hello", "question", "ask"),
        ("hello", "repair", "verify_first"),
        ("ask", "start_over", "hello"),
        ("ask", "answer", "verify_again"),
        ("ask", "check:true", "bye"),
        ("ask", "check:default", "hello"),
        ("verify_first", "return", "look"),
        ("verify_again", "return", "bye"),
        ("look", "found", "ask"),
        id="front",
    )
    flow["nodes"][1]["position"] = {"x": 120, "y": 40}
    flow["wires"][0]["id"] = "w1"
    verify = graph(
        {"start": "start", "check_id": ("node", CHECK_ID), "back": "return"},
        ("start", "next", "check_id"),
        ("check_id", "lookup", "back"),
        ("check_id", "named", "back"),
        title="Check who is calling",
    )
    draft = graph(
        {"start": "start", "todo": ("end", {"text": "Not yet."})}, ("start", "next", "todo")
    )
    document = {"format": "1", "flow": flow, "subflows": {"verify": verify, "draft": draft}}
    return copy.deepcopy({**document, "by": "me"})
