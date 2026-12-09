#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A graph's document, and the rules validate_graph holds it to."""

import json
from typing import Any

import pytest

from pipecat.flows.graph import GraphDocument, validate_graph
from tests.flows_graph_helpers import TOY, graph, sample


def node(graph: dict[str, Any], id: str) -> dict[str, Any]:
    return next(n for n in graph["nodes"] if n["id"] == id)


def unwire(graph: dict[str, Any], source: str, exit: str) -> None:
    graph["wires"].remove(
        next(w for w in graph["wires"] if (w["source"], w["exit"]) == (source, exit))
    )


def rename(graph: dict[str, Any], old: str, new: str) -> None:
    node(graph, old)["id"] = new
    for wire in graph["wires"]:
        wire.update({end: new for end in ("source", "target") if wire[end] == old})


def wire(source: str, exit: str, target: str, **fields: Any) -> dict[str, Any]:
    return {"source": source, "exit": exit, "target": target, **fields}


def test_a_document_keeps_what_it_doesnt_read_and_is_read_as_a_model_parsed_json_or_text():
    text = json.dumps(sample())
    document = GraphDocument.model_validate_json(text)
    assert document.model_dump(mode="json", exclude_unset=True) == sample()
    for given in (sample(), text, text.encode(), document):
        assert validate_graph(given, TOY) == []


# Each row breaks one rule with the least change to the sample: the issue's code, its
# place (subflow, node, exit, wire) and words its message has.
BROKEN = [
    ("invalid_document", lambda d: d.update(format="2"), (None, None, None, None), "format"),
    (
        "invalid_id",
        lambda d: d["subflows"].update({"Draft": d["subflows"].pop("draft")}),
        ("Draft", None, None, None),
        "'Draft' isn't lower case",
    ),
    (
        "reserved_id",
        lambda d: rename(d["subflows"]["draft"], "todo", "return"),
        ("draft", "return", None, None),
        "can't be called 'return'",
    ),
    (
        "duplicate_id",
        lambda d: d["flow"]["nodes"].append({"id": "bye", "type": "end"}),
        (None, "bye", None, None),
        "more than once",
    ),
    (
        "unknown_type",
        lambda d: node(d["flow"], "bye").update(type="goodbye"),
        (None, "bye", None, None),
        "'goodbye'",
    ),
    (
        # Its wires leave by exits its settings would add, and aren't checked.
        "invalid_settings",
        lambda d: node(d["flow"], "hello")["settings"].update(role=1),
        (None, "hello", None, None),
        "role: Input should be a valid string",
    ),
    (
        # It runs no subflow the document lacks: it names none.
        "invalid_settings",
        lambda d: node(d["flow"], "verify_again")["settings"].clear(),
        (None, "verify_again", None, None),
        "subflow: Field required",
    ),
    (
        "unknown_function",
        lambda d: node(d["subflows"]["verify"], "check_id")["settings"]["functions"].append(
            {"name": "missing"}
        ),
        ("verify", "check_id", None, None),
        "'missing'",
    ),
    (
        "unknown_action",
        lambda d: node(d["subflows"]["verify"], "check_id")["settings"]["pre_actions"][0].update(
            handler="ring"
        ),
        ("verify", "check_id", None, None),
        "'ring'",
    ),
    (
        "duplicate_function",
        lambda d: node(d["flow"], "hello")["settings"]["transitions"].append(
            {"name": "question", "description": "Again."}
        ),
        (None, "hello", None, None),
        "more than one function called 'question'",
    ),
    (
        "entry_count",
        lambda d: d["subflows"].update(draft=graph({"todo": ("end", {"text": "Not yet."})})),
        ("draft", None, None, None),
        "no start",
    ),
    (
        "misplaced_node",
        lambda d: d["flow"]["nodes"].append({"id": "back", "type": "return"}),
        (None, "back", None, None),
        "only a subflow's graph",
    ),
    (
        "missing_subflow",
        lambda d: node(d["flow"], "verify_again")["settings"].update(subflow="nope"),
        (None, "verify_again", None, None),
        "'nope'",
    ),
    (
        "unknown_node",
        lambda d: d["flow"]["wires"].append(wire("ask", "lookup", "nowhere")),
        (None, "ask", "lookup", None),
        "'nowhere'",
    ),
    (
        "unknown_exit",
        lambda d: d["flow"]["wires"].append(wire("ask", "maybe", "bye")),
        (None, "ask", "maybe", None),
        "doesn't have",
    ),
    (
        "exit_already_wired",
        lambda d: d["flow"]["wires"].append(wire("ask", "check:true", "hello", id="w2")),
        (None, "ask", "check:true", "w2"),
        "second wire",
    ),
    (
        "no_entrance",
        lambda d: d["flow"]["wires"].append(wire("ask", "lookup", "start")),
        (None, "ask", "lookup", None),
        "into start 'start'",
    ),
    (
        "not_started",
        lambda d: unwire(d["subflows"]["draft"], "start", "next"),
        ("draft", "start", "next", None),
        "leads nowhere",
    ),
    (
        "initial_node",
        lambda d: d["subflows"]["verify"]["wires"][0].update(target="back"),
        ("verify", "start", "next", None),
        "straight back out",
    ),
    (
        # The subflow's graph has a return node, so the node running it says where it leads.
        "unwired_exit",
        lambda d: unwire(d["flow"], "verify_first", "return"),
        (None, "verify_first", "return", None),
        "has to be wired",
    ),
    (
        # Flows refuses an empty flow id, which no rule of a graph looks at.
        "not_runnable",
        lambda d: d["flow"].update(id=""),
        (None, None, None, None),
        "id: String should have at least 1 character",
    ),
]


@pytest.mark.parametrize("code, mutate, place, says", BROKEN, ids=[row[0] for row in BROKEN])
def test_each_rule_gives_one_issue_where_it_is_broken(code, mutate, place, says):
    document = sample()
    mutate(document)
    issues = validate_graph(document, TOY)
    assert [(i.code, i.subflow, i.node_id, i.exit, i.wire_id) for i in issues] == [(code, *place)]
    assert says in issues[0].message
