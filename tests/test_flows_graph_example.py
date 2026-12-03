#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The bike_repair example: its graph, its eject, and a call along each of its paths."""

import asyncio
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

import pipecat.flows.graph
from pipecat.flows import Flow, FlowConfig, FlowManager
from pipecat.flows.graph import NodeRegistry, export_flow_config
from tests.flows_graph_helpers import call, make_manager, prompts

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/flows/graph/bike_repair"
GRAPH = (EXAMPLE / "graph.json").read_text(encoding="utf-8")


def registry() -> NodeRegistry:
    spec = importlib.util.spec_from_file_location("bike_repair_nodes", EXAMPLE / "nodes.py")
    assert spec is not None and spec.loader is not None
    nodes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nodes)
    return nodes.REGISTRY


REGISTRY = registry()


def python(*args: str) -> str:
    """Run Python in the example's folder, as its README does, with no API keys set."""
    env = {name: value for name, value in os.environ.items() if not name.endswith("_API_KEY")}
    ran = subprocess.run(
        [sys.executable, *args], cwd=EXAMPLE, env=env, capture_output=True, text=True, timeout=60
    )
    assert ran.returncode == 0, ran.stderr
    return ran.stdout


def test_the_graph_fits_the_schema_and_ejects_as_yaml_that_runs_with_no_graph():
    schema_path = Path(pipecat.flows.graph.__file__).parent / "graph.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    document = Draft202012Validator({"$defs": schema["$defs"], "$ref": "#/$defs/GraphDocument"})
    assert document.is_valid(json.loads(GRAPH))
    ejected = FlowConfig.from_yaml(python("eject.py"))
    exported = export_flow_config(GRAPH, REGISTRY)
    assert ejected.model_dump(mode="json", exclude_unset=True) == exported.model_dump(
        mode="json", exclude_unset=True
    )
    assert Flow(ejected, handlers=REGISTRY).initial_node["name"] == "hello"


def test_the_bot_imports_without_api_keys():
    python("-c", "import bot")


async def call_in(**state: str) -> FlowManager:
    flow_manager = make_manager()
    flow = Flow(export_flow_config(GRAPH, REGISTRY), handlers=REGISTRY)
    async with asyncio.timeout(1):
        await flow_manager.initialize(flow, state={"shop": "Corner Cycles", **state})
    return flow_manager


@pytest.mark.asyncio
async def test_a_caller_books_a_bike_in_for_the_nodes_turnaround():
    flow_manager = await call_in(caller_phone="+15550199")
    await call(flow_manager, "book")
    assert prompts(flow_manager)[-1].endswith("Repairs take 2 days.")
    await call(flow_manager, "book_in", bike="red mountain bike", problem="sticking brake")
    assert flow_manager.current_node == "booked"
    assert "Your red mountain bike will be ready in 2 days." in prompts(flow_manager)[-1]


@pytest.mark.parametrize(
    "phone, reached, says",
    [
        ("+15550100", "report", "Your blue road bike is ready to collect."),
        ("+15550199", "unknown", "I can't find a repair under this number."),
    ],
)
@pytest.mark.asyncio
async def test_a_caller_asking_after_a_repair_is_told_what_the_lookup_found(phone, reached, says):
    flow_manager = await call_in(caller_phone=phone)
    await call(flow_manager, "check")
    assert flow_manager.current_node == reached
    assert says in prompts(flow_manager)[-1]
