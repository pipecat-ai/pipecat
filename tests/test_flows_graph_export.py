#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Exporting a graph as a plain FlowConfig, and running it with no graph at all."""

import ast
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

import pipecat.flows.graph
from pipecat.flows import Flow, FlowConfig, NodeData
from pipecat.flows.graph import (
    GraphError,
    NodeRegistry,
    export_flow_config,
    function,
    validate_graph,
)
from tests.flows_graph_helpers import CHECK_ID, HELLO, TOY, Ask, Look, lookup, ring_bell, sample


def task(content: str) -> list[dict[str, str]]:
    return [{"role": "developer", "content": content}]


def named(name: str, description: str, to: str) -> dict[str, Any]:
    return {"name": name, "transition_only": True, "description": description, "transition_to": to}


EXPECTED = {
    "id": "front",
    "initial_node": "hello",
    "nodes": {
        "hello": {
            "task_messages": task("Greet {{ caller }} and ask what they need."),
            "role_message": "You answer the phone for a bike shop.",
            "functions": [
                named("question", "The caller has a question.", "ask"),
                named("repair", "The caller asks after their repair.", "verify_first"),
            ],
            "data": {"settings": HELLO},
        },
        "ask": {
            "task_messages": task("Ask the caller about brakes."),
            "functions": [
                named("start_over", "The caller is done with brakes.", "hello"),
                {"name": "lookup"},
                {"name": "answer", "save": ["answer"], "transition_to": "verify_again"},
                {
                    "name": "check",
                    "transition_to": {
                        "field": "sure",
                        "cases": {"true": "bye"},
                        "default": "hello",
                    },
                },
            ],
            "data": {
                "settings": {
                    "topic": "brakes",
                    "tries": 2,
                    "task_messages": task("Ask the caller about {{ settings.topic }}."),
                }
            },
        },
        "verify_first": {"flow": "verify", "return_to": "look"},
        "verify_again": {"flow": "verify", "return_to": "bye"},
        "look": {
            "task_messages": task("Tell the caller what was found."),
            "on_enter": ["look.look"],
            "on_leave": ["look.leave"],
            "exits": {
                "found": {"transition_to": "ask", "save_as": "found"},
                "gone": {"later": True},
            },
            "data": {"settings": {"task_messages": task("Tell the caller what was found.")}},
        },
        "bye": {
            "task_messages": task("Say this and nothing else: Goodbye."),
            "post_actions": [{"type": "end_conversation"}],
            "data": {"settings": {"text": "Goodbye."}},
        },
    },
    "flows": {
        "verify": {
            "initial_node": "check_id",
            "nodes": {
                "check_id": {
                    "task_messages": task("Ask for the caller's name."),
                    "functions": [
                        {"name": "lookup", "transition_to": "return"},
                        named("named", "The caller gave their name.", "return"),
                    ],
                    "pre_actions": [{"type": "bell", "handler": "ring_bell", "model": "loud"}],
                    "data": {
                        "settings": {
                            **CHECK_ID,
                            "functions": [
                                {"name": "lookup", "transition_only": False, "description": None},
                                CHECK_ID["functions"][1],
                            ],
                            "role_message": None,
                            "post_actions": [],
                            "respond_immediately": True,
                            "context_strategy": None,
                        },
                    },
                },
            },
        },
    },
    "global_functions": [{"name": "help_me"}],
    "inputs": ["caller"],
}


def dumped(config: FlowConfig) -> dict[str, Any]:
    return config.model_dump(mode="json", exclude_unset=True)


@pytest.mark.parametrize(
    "unwired, check",
    [
        (["check:true"], {"name": "check", "transition_to": "hello"}),
        (["check:true", "check:default"], {"name": "check"}),
    ],
)
def test_a_branch_leads_only_where_its_wires_do(unwired, check):
    document = sample()
    wires = document["flow"]["wires"]
    wires[:] = [w for w in wires if (w["source"], w["exit"]) not in {("ask", e) for e in unwired}]
    config = export_flow_config(document, TOY)
    assert dumped(config)["nodes"]["ask"]["functions"][3] == check
    Flow(config, handlers=TOY)


def test_a_graph_with_issues_is_refused_with_them():
    document = sample()
    document["flow"]["wires"].append({"source": "ask", "exit": "x", "target": "bye", "id": "w9"})
    with pytest.raises(GraphError) as raised:
        export_flow_config(document, TOY)
    assert raised.value.issues == validate_graph(document, TOY)
    assert "- flow/ask[x] (wire w9): unknown_exit: " in str(raised.value)


class Ticket(NodeData):
    ticket: str


@function
async def peek(flow_manager: Any, ticket: Ticket):
    """Peek at the node's ticket."""
    return {"ticket": ticket.ticket}


def test_what_flows_refuses_is_placed_on_the_graph_node_once():
    registry = NodeRegistry(
        node_types=[Ask, Look], functions=[lookup, peek], actions=[ring_bell], inputs=TOY.inputs
    )
    document = sample()
    document["subflows"]["verify"]["nodes"][1]["settings"]["functions"].append({"name": "peek"})
    issues = validate_graph(document, registry)
    assert [(i.code, i.subflow, i.node_id) for i in issues] == [
        ("not_runnable", "verify", "check_id")
    ]
    assert "peek" in issues[0].message and "ticket: Field required" in issues[0].message


def nodes(flow: Flow) -> dict[str, Any]:
    """What each node of the sample's flow says, by the name Flows runs it under."""
    names = ["hello", "ask", "look", "bye", "verify_first.check_id", "verify_again.check_id"]
    return {name: flow.node(name)["task_messages"] for name in names}


def test_a_graph_exports_as_the_flow_config_it_is_a_drawing_of_which_runs_once_written_out(
    tmp_path: Path,
):
    config = export_flow_config(sample(), TOY)
    assert dumped(config) == EXPECTED
    (tmp_path / "flow.yaml").write_text(yaml.safe_dump(dumped(config), sort_keys=False))
    (tmp_path / "flow.json").write_text(json.dumps(dumped(config)))
    for path in (tmp_path / "flow.yaml", tmp_path / "flow.json"):
        ejected = FlowConfig.from_file(path)
        assert dumped(ejected) == EXPECTED
        assert nodes(Flow(ejected, handlers=TOY)) == nodes(Flow(config, handlers=TOY))


def test_importing_flows_doesnt_import_graphs():
    script = "import sys, pipecat.flows; print('pipecat.flows.graph' in sys.modules)"
    loaded = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert loaded.stdout.strip() == "False"


def test_graphs_import_nothing_private_from_flows():
    imported = []
    for path in Path(pipecat.flows.graph.__file__).parent.glob("*.py"):
        for statement in ast.walk(ast.parse(path.read_text())):
            if isinstance(statement, ast.ImportFrom):
                imported += [f"{statement.module}.{alias.name}" for alias in statement.names]
            elif isinstance(statement, ast.Import):
                imported += [alias.name for alias in statement.names]
    flows = [
        name
        for name in imported
        if name.startswith("pipecat.flows.") and not name.startswith("pipecat.flows.graph.")
    ]
    assert "pipecat.flows.FlowConfig" in flows
    assert [name for name in flows if any(part.startswith("_") for part in name.split("."))] == []
