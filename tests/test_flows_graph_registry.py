#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A NodeRegistry: node types, the code behind them, and Flows' handlers."""

import asyncio
import types
from collections.abc import Sequence
from typing import Annotated, Any

import pytest
from pydantic import AfterValidator, Field, computed_field

from pipecat.flows import Flow, FlowConfig
from pipecat.flows.graph import (
    FlowConfigNode,
    GoToFlowNode,
    Node,
    NodeCatalog,
    NodeDeclarationError,
    NodeDisplay,
    NodeRegistry,
    NodeSettings,
    StartNode,
    TaskNode,
    Transition,
    export_flow_config,
    function,
    outcome,
    transition,
    validate_graph,
)
from tests.flows_graph_helpers import (
    TOY,
    Ask,
    Look,
    MarkA,
    MarkB,
    call,
    graph,
    help_me,
    lookup,
    make_manager,
    ring_bell,
)

CORE = ["start", "node", "task", "end", "return", "subflow", "go_to_flow"]


def node_type(name: str, base: type[Node] = Node, **namespace: Any) -> type[Node]:
    """A node type made on the fly, of type ``name``, in a class named ``<Name>Type``."""
    body = {"__doc__": f"A {name}.", "__module__": __name__, "type": name, **namespace}
    return types.new_class(f"{name.title()}Type", (base,), exec_body=lambda ns: ns.update(body))


def test_a_node_type_is_replaced_by_its_subclass_in_place():
    task, ask = node_type("task", TaskNode), node_type("ask", Ask)
    registry = NodeRegistry(node_types=[Ask, task, ask], functions=[lookup])
    assert list(registry.node_types) == [*CORE, "ask"]
    assert registry.node_types["task"] is task and registry.node_types["ask"] is ask


def test_node_types_bring_their_companions_unless_a_subclass_is_registered():
    helper = node_type("helper")
    more = node_type("more", _companions=(helper,))
    needy = node_type("needy", _companions=(more, helper))
    assert list(NodeRegistry(node_types=[needy]).node_types)[-3:] == ["needy", "more", "helper"]
    mine = node_type("helper", helper)
    registry = NodeRegistry(node_types=[needy, mine])
    assert list(registry.node_types)[-3:] == ["needy", "helper", "more"]
    assert registry.node_types["helper"] is mine


class One(NodeSettings):
    days: int = 1


class Two(NodeSettings):
    days: int = 2


async def note(flow_manager: Any, settings: "Settings"):  # noqa: F821
    """Note the days, as the node type declaring this reads its Settings."""


def noting(name: str, settings: type[NodeSettings]) -> type[Node]:
    return node_type(name, Settings=settings, note=function("note", implementation=note))


def test_one_function_node_types_resolve_alike_is_one_callable():
    registry = NodeRegistry(node_types=[noting("a", One), noting("b", One)])
    assert registry["note"].__annotations__["settings"] is One


async def other(flow_manager: Any):
    """Do something else."""


async def bell(action: dict, flow_manager: Any) -> None:
    """Ring a bell."""


async def settled(flow_manager: Any, settings: Ask.Settings):
    """Read a node type's settings."""


class Maybe(NodeSettings):
    more: list[Transition] | None = None


class Listed(NodeSettings):
    calls: Sequence[FlowConfigNode.Settings.Function] = ()


def acting(**listed: Any) -> type[Node]:
    return node_type("x", **{f"{when}_actions": [action] for when, action in listed.items()})


REFUSED = [
    ("isn't a node type: a Node subclass with a type", {"node_types": [Node]}),
    ("TaskType is called 'task', as TaskNode is", {"node_types": [node_type("task")]}),
    (
        "is of kind 'entry', so it subclasses StartNode",
        {"node_types": [node_type("go", kind="entry")]},
    ),
    (
        "isn't a Flows node, so it has no functions",
        {"node_types": [node_type("start", StartNode, f=function("f", implementation=other))]},
    ),
    (
        "XType needs Look, but LookType is called 'look' and doesn't subclass it",
        {"node_types": [node_type("look"), node_type("x", _companions=(Look,))]},
    ),
    ("offers 'lookup', which isn't one of the registry's functions", {"node_types": [Ask]}),
    ("function 'lookup' is given without its code", {"functions": [function("lookup")]}),
    ("two of the functions are called 'lookup'", {"functions": [lookup, lookup]}),
    ("function 'ring_bell' isn't a Flows direct function", {"functions": [ring_bell]}),
    (
        "'answer' is two callables, in the registry's functions and in node type 'ask'",
        {"node_types": [Ask], "functions": [lookup, function("answer", implementation=other)]},
    ),
    (
        "'bell' is two callables, in the registry's functions and in the actions",
        {"functions": [function("bell", implementation=other)], "actions": [bell]},
    ),
    (
        "'note' is one function with settings annotated differently, in node type 'a' and in "
        "node type 'b'",
        {"node_types": [noting("a", One), noting("b", Two)]},
    ),
    ("global function 'lookup' is offered at every node", {"global_functions": [lookup]}),
    ("can't take one type's settings", {"global_functions": [settled]}),
    (
        "node type 'x' offers 'lookup', but it reads Ask.Settings, which NodeSettings doesn't "
        "subclass",
        {
            "node_types": [node_type("x", lookup=function(edge=True))],
            "functions": [function("lookup", edge=True, implementation=settled)],
        },
    ),
    ("setting Maybe.more holds transitions", {"node_types": [node_type("x", Settings=Maybe)]}),
    ("setting Listed.calls holds", {"node_types": [node_type("x", Settings=Listed)]}),
    (
        "node type 'ask' offers 'lookup', which is a global function",
        {"node_types": [Ask], "global_functions": [function("lookup", implementation=other)]},
    ),
    (
        "actions name ring, which none",
        {"node_types": [acting(pre={"type": "b", "handler": "ring"})]},
    ),
    ("actions name notify, which none", {"node_types": [acting(post={"type": "notify"})]}),
    ("input 'settings' isn't state", {"inputs": {"settings": "Mine."}}),
    ("input 'settings.shop' isn't state", {"inputs": {"settings.shop": "Mine."}}),
    ("input 'a..b' isn't state", {"inputs": {"a..b": "Gapped."}}),
    ("input 'a.1b' isn't state", {"inputs": {"a.1b": "Numbered."}}),
    ("input 'a.' isn't state", {"inputs": {"a.": "Trailing."}}),
    ("input 'shop' is described by a string", {"inputs": {"shop": 3}}),
]


@pytest.mark.parametrize("problem, given", REFUSED, ids=[row[0] for row in REFUSED])
def test_a_registry_refuses_what_flows_couldnt_run(problem, given):
    with pytest.raises(NodeDeclarationError) as raised:
        NodeRegistry(**given)
    assert problem in str(raised.value)


def test_a_registry_is_a_read_only_mapping_of_names_to_code():
    assert dict(TOY) == {
        "lookup": lookup.implementation,
        "help_me": help_me,
        "ring_bell": ring_bell,
        "answer": Ask.answer.bound,
        "check": Ask.check.bound,
        "go_to_flow.go": GoToFlowNode.go.bound,
        "look.look": Look.look.bound,
        "look.leave": Look.leave.bound,
        "mark_a.mark": MarkA.hooks[0].bound,
        "mark_b.mark": MarkB.hooks[0].bound,
    }
    assert TOY.get("start_over") is None and len(TOY) == 10
    with pytest.raises(TypeError):
        TOY["lookup"] = help_me  # type: ignore[index]
    with pytest.raises(TypeError):
        TOY.node_types["ask"] = Ask  # type: ignore[index]


@pytest.mark.asyncio
async def test_a_flow_finds_its_code_in_a_registry():
    ask = {
        "task_messages": [{"role": "developer", "content": "Ask about brakes."}],
        "data": {"type": "ask", "settings": {"topic": "brakes"}},
        "functions": [{"name": "answer", "save": ["answer"]}, {"name": "lookup"}],
        "on_enter": ["mark_a.mark", "mark_b.mark"],
        "pre_actions": [{"type": "bell", "handler": "ring_bell", "times": 2}],
    }
    config = FlowConfig.model_validate(
        {"initial_node": "ask", "nodes": {"ask": ask}, "global_functions": [{"name": "help_me"}]}
    )
    flow_manager = make_manager()
    async with asyncio.timeout(1):
        await flow_manager.initialize(Flow(config, handlers=TOY))
    assert flow_manager.state == {"marks": ["mark_a", "mark_b"], "rung": 2}
    assert await call(flow_manager, "answer", text="yes") == {"answer": "yes", "topic": "brakes"}
    assert await call(flow_manager, "help_me") == {"help": "anything"}
    assert flow_manager.state["answer"] == "yes"


class Pick(Node):
    """Picks a size."""

    type = "pick"
    display = NodeDisplay(title="Pick")
    start_over = transition("start_over", "Start over.")
    picked = outcome("picked", later=True, save=["size"], save_as="pick")

    class Settings(NodeSettings):
        more: list[Transition] = []

    @function(field="size", cases={"s": "small"}, default="other", save_as="size")
    async def choose(flow_manager: Any, size: str):
        """Choose a size.

        Args:
            size: The size.
        """
        return {"size": size}


NO_SAVE = {"later": False, "save": []}


def described(name: str, kind: str, description: str, *exits: Any, **parameters: str) -> dict:
    """A function as a catalog describes it, each of its parameters a string."""
    properties = {p: {"type": "string", "description": text} for p, text in parameters.items()}
    return {
        "name": name,
        "kind": kind,
        "description": description,
        "parameters": {"type": "object", "properties": properties, "required": list(parameters)},
        "save": [],
        "exits": list(exits),
    }


def test_a_catalog_says_what_each_node_type_is_and_what_its_nodes_can_name():
    registry = NodeRegistry(
        node_types=[Pick],
        functions=[lookup],
        actions=[ring_bell],
        global_functions=[help_me],
        inputs={"caller": "The caller's name."},
    )
    catalog = registry.catalog()
    for text in (catalog.model_dump_json(), catalog.model_dump_json(exclude_none=True)):
        assert NodeCatalog.model_validate_json(text) == catalog
    for node_type in catalog.node_types:
        assert (
            node_type.settings == registry.node_types[node_type.type].Settings.model_json_schema()
        )
    dumped = catalog.model_dump(mode="json", exclude_none=True)
    *core, pick = dumped.pop("node_types")
    assert [
        (t["type"], t["kind"], [e["id"] for e in t["exits"]], t["exit_settings"]) for t in core
    ] == [
        ("start", "entry", ["next"], {}),
        ("node", "node", [], {"functions": "functions"}),
        ("task", "node", [], {"transitions": "transitions"}),
        ("end", "node", [], {}),
        ("return", "boundary", [], {}),
        ("subflow", "subflow", ["return"], {}),
        ("go_to_flow", "node", ["unreachable"], {}),
    ]
    del pick["settings"]
    choose = {"function": "choose", "required": False, **NO_SAVE}
    assert pick == {
        "type": "pick",
        "kind": "node",
        "description": "Picks a size.",
        "display": {"title": "Pick"},
        "exits": [
            {"id": "start_over", "function": "start_over", "required": True, **NO_SAVE},
            {"id": "choose:s", "label": "small", "case": "s", **choose},
            {"id": "choose:default", "label": "other", **choose},
            {"id": "picked", "required": False, "later": True, "save": ["size"], "save_as": "pick"},
        ],
        "exit_settings": {"more": "transitions"},
        "functions": [
            described("start_over", "transition_only", "Start over."),
            {
                **described("choose", "branch", "Choose a size.", size="The size."),
                "save_as": "size",
            },
        ],
        # Its prompts are its settings, so its code writes no text of its own.
        "texts": [],
    }
    found = {"id": "lookup", "label": "found", "function": "lookup", "required": False, **NO_SAVE}
    assert dumped == {
        "format": "1",
        "functions": [
            described("lookup", "edge", "Look a record up.", found, query="What to look for.")
        ],
        "global_functions": [described("help_me", "node", "Say what you can do.")],
        "actions": [{"name": "ring_bell", "description": "Ring the shop's bell."}],
        "inputs": {"caller": "The caller's name."},
        "state": {},
    }


def with_node(kind, settings):
    return {
        "format": "1",
        "flow": graph({"start": "start", "a": (kind, settings)}, ("start", "next", "a")),
    }


def test_graph_rules_see_what_a_node_names_that_the_registry_lacks():
    settings = {
        "functions": [
            {"name": "lookup"},
            {"name": "on", "description": "On.", "transition_only": True},
            {"name": "ring_bell"},
        ],
        "pre_actions": [{"type": "bell", "handler": "ring"}, {"type": "notify"}],
    }
    issues = validate_graph(with_node("node", settings), TOY)
    assert [(i.code, i.exit) for i in issues] == [
        ("unknown_function", None),
        ("unknown_action", None),
        ("unknown_action", None),
        ("unwired_exit", "on"),
    ]
    for issue, name in zip(issues, ["ring_bell", "ring", "notify"]):
        assert repr(name) in issue.message

    [issue] = validate_graph(with_node("task", {"task": "{{ settings.role }}"}), TOY)
    assert issue.code == "invalid_settings"
    assert "a prompt names {{ settings.role }} once its settings are filled in" in issue.message
    assert [f.name for f in TOY.catalog().global_functions] == ["help_me"]


def cents(amount: int) -> int:
    return amount * 100


class Cents(NodeSettings):
    amount: Annotated[int, AfterValidator(cents)] = Field(2, le=1000)


class Doubled(NodeSettings):
    count: int = 2

    @computed_field
    @property
    def double(self) -> int:
        return self.count * 2


class InCents(Cents):
    amount: int = 2


async def quote(flow_manager: Any, settings: Cents):
    """Quote the amount, read as Cents."""


def test_graph_rules_see_settings_a_node_would_read_back_as_others():
    quoting = node_type("quote", Settings=Cents, quote=function("quote", implementation=quote))
    registry = NodeRegistry(
        node_types=[
            node_type("cost", Settings=Cents),
            node_type("doubled", Settings=Doubled),
            node_type("in_cents", quoting, Settings=InCents),
        ]
    )
    assert validate_graph(with_node("doubled", {}), registry) == []
    for kind, settings, problem in (
        (
            "cost",
            {},
            "amount is written to the node's data as 200, but Cents reads it back as 20000",
        ),
        (
            "cost",
            {"amount": 20},
            "Cents doesn't read the settings back from the node's data: amount: Input should be less than or equal to 1000",
        ),
        (
            "in_cents",
            {},
            "amount is written to the node's data as 2, but Cents reads it back as 200",
        ),
    ):
        [issue] = validate_graph(with_node(kind, settings), registry)
        assert issue.code == "invalid_settings"
        assert problem in issue.message


def test_graph_rules_see_a_function_a_node_cant_hand_its_settings():
    document = with_node("node", {"functions": [{"name": "settled"}]})
    [issue] = validate_graph(document, NodeRegistry(functions=[settled]))
    assert issue.code == "invalid_settings"
    assert (
        "function 'settled' reads Ask.Settings, which FlowConfigNode.Settings doesn't subclass"
        in issue.message
    )


def test_core_node_types_fill_in_their_flows_fields():
    fields = {
        "task_messages": [{"role": "system", "content": "Hi."}],
        "role_message": None,
        "pre_actions": [{"type": "bell", "handler": "ring_bell", "model": "m"}],
        "post_actions": [{"type": "end_conversation"}],
        "respond_immediately": False,
        "context_strategy": "reset",
    }
    task = export_flow_config(with_node("task", {"task": "Ask about {{ caller }}."}), TOY).nodes[
        "a"
    ]
    assert task.task_messages == [
        FlowConfig.Message(role="developer", content="Ask about {{ caller }}.")
    ]
    assert task.role_message is None
    node = (
        export_flow_config(with_node("node", fields), TOY)
        .nodes["a"]
        .model_dump(mode="json", exclude_none=True)
    )
    assert {key: node.get(key) for key in fields} == fields


@pytest.mark.parametrize(
    "kind, settings, exits, functions",
    [
        (
            "task",
            {"task": "t", "transitions": [{"name": "on", "description": "On."}]},
            ["on"],
            ["on"],
        ),
        (
            "ask",
            {},
            ["start_over", "lookup", "answer", "check:true", "check:false", "check:default"],
            ["start_over", "lookup", "answer", "check"],
        ),
    ],
)
def test_graph_rules_see_a_node_through_its_type_and_settings(kind, settings, exits, functions):
    document = with_node(kind, settings)
    document["flow"]["wires"].extend(
        {"source": "a", "exit": exit_id, "target": "a"} for exit_id in exits
    )
    node = export_flow_config(document, TOY).nodes["a"]
    assert [f.name for f in node.functions] == functions


@pytest.mark.parametrize(
    "text, rendered",
    [
        ("{{ settings.topic }} for {{settings.tries}}", "bikes for 2"),
        ("{{ name }}, {{ settings_x }}", "{{ name }}, {{ settings_x }}"),
        (r"\{{ settings.topic }}", r"\{{ settings.topic }}"),
        ("{{ settings.items }}", "a, b"),
        ("{{ settings.none }}!", "!"),
        ("{{ settings.held }}", "{{ name }}"),
    ],
)
def test_settings_placeholders_are_filled_in(text, rendered):
    class Report(Node):
        """Read the settings aloud."""

        type = "report"
        task_messages = [text]

        class Settings(NodeSettings):
            topic: str = "bikes"
            tries: int = 2
            items: list[str] = ["a", "b"]
            none: str | None = None
            held: str = "{{ name }}"

    registry = NodeRegistry(
        node_types=[Report], inputs={"name": "A name.", "settings_x": "A value."}
    )
    config = export_flow_config(with_node("report", {}), registry)
    assert config.nodes["a"].task_messages[0].content == rendered
