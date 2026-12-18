#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Described state, resolved handlers and advisory checks at the point of use."""

from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, Field

from pipecat.flows.graph import (
    Node,
    NodeDeclarationError,
    NodeRegistry,
    Result,
    StateField,
    analyze_state,
    export_flow_config,
    function,
    on_enter,
    on_leave,
    outcome,
    state_access,
    transition,
    validate_graph,
)
from tests.flows_graph_helpers import TOY, graph, sample


class Item(BaseModel):
    model_config = ConfigDict(extra="forbid")
    price: int = Field(title="Price each", description="Unit price.")


class Find(Node):
    """A Find node."""

    type = "find"
    task_messages = ["Check {{ account }}."]
    found = outcome("found", save=Result("item", "The item.", schema=Item))
    missing = outcome("missing", save={"reason": "Why it is missing."})

    @function(edge=True, save={"stock": StateField("Count.", title="In stock", schema=int)})
    async def count(flow_manager: Any):
        """Check stock."""
        return {"stock": 1}


def document(task="{{ item.price }}"):
    return {
        "flow": graph(
            {
                "start": "start",
                "ask": "find",
                "ok": ("task", {"task": task}),
                "other": ("end", {"text": "Sorry, {{ reason }}."}),
            },
            ("start", "next", "ask"),
            ("ask", "found", "ok"),
            ("ask", "missing", "other"),
            ("ask", "count", "other"),
        )
    }


def reports(doc, registry):
    return {report.node: report for report in analyze_state(doc, registry)}


def test_the_catalog_describes_outputs_and_the_export_only_contains_flows_saves():
    registry = NodeRegistry(
        node_types=[Find], inputs={"account": StateField("Account.", schema=str)}
    )
    catalog = registry.catalog()
    assert catalog.state_fields["item.price"].description == "Unit price."
    assert catalog.state_fields["item.price"].title == "Price each"
    assert catalog.state_fields["item.price"].sources == ["node.find.outcome.found"]
    assert catalog.state_fields["stock"].value_schema["type"] == "integer"
    assert catalog.node_types[-1].prompt_fields == {"task_messages": []}
    catalog.state_fields["stock"].sources.clear()
    assert registry.catalog().state_fields["stock"].sources == ["node.find.function.count"]
    config = export_flow_config(document(), registry)
    node = config.nodes["ask"]
    assert node.exits["found"].save_as == "item"
    assert node.exits["missing"].save == ["reason"]
    assert node.functions[0].save == ["stock"]
    assert "Unit price." not in config.model_dump_json()


def test_nested_fields_on_closed_and_open_values_and_class_defaults():
    registry = NodeRegistry(node_types=[Find], state={"open": "External data."})
    (issue,) = validate_graph(document("{{ item.prcie }}"), registry)
    assert issue.code == "unknown_state" and "item.prcie" in issue.message
    result = reports(document("{{ open.anything }}"), registry)
    assert result["ask"].warnings[0].code == "unverified"
    assert result["ask"].availability["open"] == "external"
    assert result["ok"].availability["item"] == "available"
    assert result["ok"].availability["item.price"] == "conditional"
    assert result["other"].availability["item.price"] == "unavailable"
    assert "ask.count" in result["other"].warnings[0].message


def test_declared_access_is_checked_only_where_the_handler_is_used():
    @state_access(reads=["caller.name"], optional_reads=["extra"], writes={"locale": "Language."})
    async def choose(action, flow_manager):
        """Choose a language."""
        flow_manager.state["locale"] = "en"

    registry = NodeRegistry(actions=[choose])
    assert registry["choose"] is choose
    assert registry.catalog().access["action.choose"].writes == ["locale"]
    settings = {"task_messages": [{"role": "developer", "content": "{{ locale }}"}]}
    doc = {"flow": graph({"start": "start", "a": ("node", settings)}, ("start", "next", "a"))}
    assert reports(doc, registry)["a"].warnings[0].code == "too_early"
    settings["pre_actions"] = [{"type": "custom", "handler": "choose"}]
    (issue,) = validate_graph(doc, registry)
    assert issue.code == "unknown_state" and "caller.name" in issue.message
    registry = NodeRegistry(actions=[choose], inputs={"caller.name": "Name."})
    warnings = reports(doc, registry)["a"].warnings
    assert [(w.path, w.code) for w in warnings] == [
        ("locale", "too_early"),
        ("caller.name", "conditional"),
        ("extra", "unverified"),
    ]


def test_prompts_precede_leave_and_enter_handlers_and_loops_keep_the_first_entry():
    class First(Node):
        """A First node."""

        type = "first"
        task_messages = ["{{ value }}"]
        go = transition("go", "Go.")

        @on_leave
        @state_access(writes={"value": "A value."})
        async def mark(flow_manager: Any):
            flow_manager.state["value"] = 1

    class Second(Node):
        """A Second node."""

        type = "second"
        task_messages = ["{{ value }}"]
        back = transition("back", "Back.")

        @on_enter
        @state_access(reads=["value"])
        async def check(flow_manager: Any):
            pass

    registry = NodeRegistry(node_types=[First, Second])
    doc = {
        "flow": graph(
            {"start": "start", "a": "first", "b": "second"},
            ("start", "next", "a"),
            ("a", "go", "b"),
            ("b", "back", "a"),
        )
    }
    result = reports(doc, registry)
    assert result["a"].first_entry["value"] == "unavailable"
    assert result["a"].availability["value"] == "conditional"
    assert result["a"].warnings[0].code == "too_early"
    assert "first entry" in result["a"].warnings[0].message
    assert result["b"].warnings[-1].source == "enter.check"
    assert result["b"].warnings[-1].code == "conditional"
    doc["flow"]["wires"].pop()
    doc["flow"]["nodes"][-1] = {"id": "b", "type": "task", "settings": {"task": "{{ value }}"}}
    assert reports(doc, registry)["b"].warnings[0].code == "too_early"


def test_subflow_reports_combine_callers_but_returns_follow_their_own_wires():
    doc = sample()
    result = reports(doc, TOY)
    assert result["check_id"].subflow == "verify"
    assert result["check_id"].availability["answer"] == "conditional"
    assert result["look"].availability["answer"] == "unavailable"
    assert result["bye"].availability["answer"] == "conditional"
    assert "todo" not in result


def test_selected_and_named_functions_use_their_own_save_policy():
    @function(edge=True, save=Result("info", "Details."))
    @state_access(reads=["user"])
    async def lookup(flow_manager: Any):
        """Look up details."""
        return {}

    class Own(Node):
        """A Own node."""

        type = "own"
        task_messages = ["Ask."]
        lookup = function("lookup", edge=True)

    registry = NodeRegistry(node_types=[Own], functions=[lookup])
    doc = {
        "flow": graph(
            {"start": "start", "a": "own", "b": ("end", {"text": "{{ info }}"})},
            ("start", "next", "a"),
            ("a", "lookup", "b"),
        )
    }
    assert validate_graph(doc, registry)[0].code == "unknown_state"
    registry = NodeRegistry(node_types=[Own], functions=[lookup], inputs={"user": "Name."})
    assert reports(doc, registry)["b"].availability["info"] == "unavailable"
    doc["flow"]["nodes"][1] = {
        "id": "a",
        "type": "node",
        "settings": {"functions": [{"name": "lookup"}]},
    }
    assert reports(doc, registry)["b"].availability["info"] == "available"


def test_conflicting_sources_are_reported_and_compatible_ones_are_preserved():
    with pytest.raises(NodeDeclarationError, match="conflicting declarations"):
        NodeRegistry(node_types=[Find], state={"stock": "Other."})
    registry = NodeRegistry(node_types=[Find], state={"stock": "Count."})
    assert registry.catalog().state_fields["stock"].sources == [
        "external",
        "node.find.function.count",
    ]


@pytest.mark.parametrize("bad", [Result("a.b"), {"settings": "Settings."}, {"a.b": "Field."}])
def test_described_saves_take_top_level_keys(bad):
    with pytest.raises(NodeDeclarationError):
        outcome("found", save=bad)


def test_legacy_dotted_saves_warn_without_turning_a_literal_key_into_a_nested_path():
    class Record(Node):
        """Keep the lookup's result."""

        type = "record"
        done = outcome("done", save_as="record.name")

    doc = {
        "flow": graph(
            {"s": "start", "r": "record", "t": ("task", {"task": "{{ record.name }}"})},
            ("s", "next", "r"),
            ("r", "done", "t"),
        )
    }
    result = reports(doc, NodeRegistry(node_types=[Record]))
    assert result["r"].warnings[0].code == "literal_key"
    assert result["t"].warnings[0].code == "too_early"


def test_staying_functions_and_globals_can_write_before_a_transition():
    @function(save=Result("notes"))
    async def note(flow_manager: Any):
        """Take a note."""
        return {}

    class Desk(Node):
        """Handle a request."""

        type = "desk"
        done = transition("done", "Finish.")

        @function(save={"name": "Name."})
        async def learn(flow_manager: Any):
            """Learn the name."""
            return {}

    doc = {
        "flow": graph(
            {"s": "start", "r": "desk", "t": ("task", {"task": "{{ notes }} {{ name }}"})},
            ("s", "next", "r"),
            ("r", "done", "t"),
        )
    }
    result = reports(doc, NodeRegistry(node_types=[Desk], global_functions=[note]))
    assert result["t"].availability == {"notes": "conditional", "name": "conditional"}
