#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Graphs run as Flows runs any flow, on its own FlowManager."""

import asyncio
from typing import Any

import pytest

from pipecat.flows import Flow, FlowManager
from pipecat.flows.graph import export_flow_config
from tests.flows_graph_helpers import TOY, call, graph, make_manager, prompts, sample
from tests.flows_test_helpers import get_advertised_tools


def flow(document: dict[str, Any]) -> Flow:
    return Flow(export_flow_config(document, TOY), handlers=TOY)


async def run(document: dict[str, Any], **kwargs: Any) -> FlowManager:
    flow_manager = make_manager(**kwargs)
    async with asyncio.timeout(1):
        await flow_manager.initialize(flow(document), state={"caller": "Ann"})
    return flow_manager


ASKING = {
    "flow": graph(
        {
            "start": "start",
            "ask": ("ask", {"topic": "brakes"}),
            "noted": ("task", {"task": "Thank {{ caller }} for saying {{ answer }}."}),
            "sure": ("task", {"task": "Carry on."}),
            "other": ("task", {"task": "Ask again."}),
        },
        ("start", "next", "ask"),
        ("ask", "start_over", "ask"),
        ("ask", "answer", "noted"),
        ("ask", "check:true", "sure"),
        ("ask", "check:default", "other"),
    )
}


@pytest.mark.asyncio
async def test_a_function_is_handed_hidden_settings_and_what_it_saves_fills_in_the_next_prompt():
    flow_manager = await run(ASKING)
    tools = get_advertised_tools(flow_manager.worker).standard_tools
    assert list(next(t for t in tools if t.name == "answer").properties) == ["text"]
    assert await call(flow_manager, "answer", text="yes") == {"answer": "yes", "topic": "brakes"}
    assert flow_manager.current_node == "noted"
    assert prompts(flow_manager)[-1] == "Thank Ann for saying yes."


@pytest.mark.parametrize("sure, reached", [(True, "sure"), (False, "other")])
@pytest.mark.asyncio
async def test_a_branch_leads_where_its_case_is_wired(sure, reached):
    flow_manager = await run(ASKING)
    await call(flow_manager, "check", sure=sure)
    assert flow_manager.current_node == reached


@pytest.mark.asyncio
async def test_a_hook_takes_an_outcome_as_the_call_arrives():
    looking = graph(
        {"start": "start", "look": "look", "told": ("task", {"task": "Greet {{ found.name }}."})},
        ("start", "next", "look"),
        ("look", "found", "told"),
    )
    flow_manager = await run({"flow": looking})
    assert flow_manager.current_node == "told"
    assert flow_manager.state["found"] == {"name": "Ann"} and flow_manager.state["left"]
    assert prompts(flow_manager)[-1] == "Greet Ann."


# The sample runs the verify subflow from two nodes, which it returns to different places.
@pytest.mark.parametrize(
    "calls, reached",
    [
        ([("record", {}), ("named", {})], ["verify_first.check_id", "ask"]),
        (
            [("question", {}), ("answer", {"text": "yes"}), ("named", {})],
            ["ask", "verify_again.check_id", "bye"],
        ),
    ],
)
@pytest.mark.asyncio
async def test_a_subflow_returns_to_where_the_node_running_it_says(calls, reached):
    flow_manager = await run(sample())
    entered = []
    for name, arguments in calls:
        await call(flow_manager, name, **arguments)
        entered.append(flow_manager.current_node)
    assert entered == reached


@pytest.mark.parametrize(
    "flow_id, reached", [("other", ("other", "hello")), ("nowhere", ("door", "sorry"))]
)
@pytest.mark.asyncio
async def test_go_to_flow_moves_the_call_or_leaves_by_unreachable(flow_id, reached):
    door = graph(
        {
            "start": "start",
            "go": ("go_to_flow", {"flow": flow_id}),
            "sorry": ("task", {"task": "x"}),
        },
        ("start", "next", "go"),
        ("go", "unreachable", "sorry"),
        id="door",
    )
    other = graph(
        {"start": "start", "hello": ("task", {"task": "Hello."})},
        ("start", "next", "hello"),
        id="other",
    )
    flow_manager = await run({"flow": door}, flows={"other": flow({"flow": other})})
    assert flow_manager.flow is not None
    assert (flow_manager.flow.config.id, flow_manager.current_node) == reached
