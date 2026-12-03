#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Declaring node types as classes."""

import asyncio
import dataclasses
import types
from typing import Annotated, Any, ClassVar
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic.alias_generators import to_camel
from typing_extensions import TypeAliasType

from pipecat.flows import FlowError, FlowNode
from pipecat.flows.graph import (
    Node,
    NodeDeclarationError,
    NodeDisplay,
    NodeSettings,
    function,
    on_enter,
    on_leave,
    outcome,
    setting,
    transition,
)
from pipecat.flows.graph.node import _render
from pipecat.flows.types import FlowsDirectFunctionWrapper


async def find(flow_manager: Any, query: str):
    """Find something."""
    return {"found": query}


class Ask(Node):
    """Asks the caller about a topic."""

    type = "ask"
    display = NodeDisplay(title="Ask", category="Talk")
    task_messages = ["Ask about {{ settings.topic }}.", {"role": "user", "content": "{{ name }}"}]
    start_over = transition("start_over", "The caller is done with {{ settings.topic }}.")
    lookup = function(edge=True)

    class Settings(NodeSettings):
        topic: str = setting("bikes", title="Topic")
        tries: int = setting(2, min=1, max=5)

    @function(edge=True, label="answered", save=["answer"])
    async def answer(flow_manager: Any, settings: Settings, node: FlowNode, text: str):
        """Note the caller's answer.

        Args:
            text: What the caller said.
        """
        return {"answer": text, "topic": settings.topic, "node": node.name}

    @function(field="ok", cases={True: "yes", "no": "no"}, default="other")
    @staticmethod
    async def check(flow_manager: Any):
        """Check the answer."""
        return {"ok": True}

    found = outcome("found", save_as="found")
    gone = outcome("gone", label="gone", later=True)

    @on_enter
    async def hello(flow_manager: Any, node: FlowNode):
        pass

    @on_leave
    async def bye(flow_manager: Any):
        pass


class AskMore(Ask):
    """Asks about a topic, at length."""

    display = NodeDisplay(icon="chat")
    more = transition("more", "The caller has more to say.")

    class Settings(Ask.Settings):
        depth: int = 1

    @function(edge=True)
    async def answer(flow_manager: Any, settings: "Settings", text: str):
        """Note the answer."""
        return {"depth": settings.depth}


def exits(cls: type[Node]) -> list[tuple[str, bool]]:
    found = [e for f in cls.functions for e in f.exits] + [o.exit for o in cls.outcomes]
    return [(e.id, e.required) for e in found]


def test_declarations_are_gathered_in_order():
    assert [(f.name, f.kind) for f in Ask.functions] == [
        ("start_over", "transition_only"),
        ("lookup", "edge"),
        ("answer", "edge"),
        ("check", "branch"),
    ]
    assert exits(Ask) == [
        ("start_over", True),
        ("lookup", False),
        ("answer", False),
        ("check:true", False),
        ("check:no", False),
        ("check:default", False),
        ("found", True),
        ("gone", False),
    ]
    assert [(h.name, h.when) for h in Ask.hooks] == [("hello", "enter"), ("bye", "leave")]
    assert Ask.lookup.implementation is None
    assert (Ask.answer.label, Ask.answer.save, Ask.found.save_as) == (
        "answered",
        ("answer",),
        "found",
    )


def test_a_subclass_replaces_declarations_by_name_in_place():
    assert [f.name for f in AskMore.functions] == [
        "start_over",
        "lookup",
        "answer",
        "check",
        "more",
    ]
    assert AskMore.answer is not Ask.answer
    assert AskMore.check is Ask.check
    assert AskMore.display == NodeDisplay(title="Ask", category="Talk", icon="chat")


class Shared(Node):
    """A base whose code the node types built on it share."""

    limit: ClassVar[int]
    tries = 3

    def helper(self) -> int:
        return self.tries


@pytest.mark.parametrize("name", ["helper", "tries", "limit"])
def test_a_declaration_cant_be_named_as_what_a_base_class_defines(name):
    with pytest.raises(NodeDeclarationError, match=f"Shared defines '{name}'"):
        types.new_class(
            "Bad", (Shared,), exec_body=lambda ns: ns.update(TYPE, **{name: outcome(name)})
        )


def test_functions_can_be_listed():
    class Pick(Node):
        """Picks something."""

        type = "pick"
        go = transition("go", "Go on.")

        @function
        async def tally(flow_manager: Any, node: FlowNode):
            """Tally what was picked."""

        functions = [function("find", implementation=find), tally, go]

    assert [(f.name, f.kind) for f in Pick.functions] == [
        ("find", "node"),
        ("tally", "node"),
        ("go", "transition_only"),
    ]
    assert Pick.functions[0].bound is find
    assert Pick.functions[1] is Pick.tally and Pick.tally.bound is not None


async def ok(flow_manager: Any):
    """Do nothing."""


async def lookup(flow_manager: Any):
    """Look it up."""


async def needs(flow_manager: Any, text: str):
    """Need text."""


def not_async(flow_manager: Any):
    """Not async."""


async def misnamed(manager: Any):
    """Misnamed."""


async def maybe_node(flow_manager: Any, node: FlowNode | None):
    """Maybe a node."""


async def unresolved(flow_manager: Any, thing: "Missing"):  # noqa: F821
    """Unresolved."""


class Strict(Ask.Settings):
    days: int = setting(0, min=1)


class Loose(Ask.Settings):
    tries: int = setting(9, max=9)


class Aliased(Ask.Settings):
    where_from: str = Field("here", alias="from")


class Camel(Ask.Settings):
    model_config = ConfigDict(alias_generator=to_camel)

    long_name: int = 1


class Excluded(Ask.Settings):
    note: str = Field("", exclude=True)


class Made(Ask.Settings):
    days: int = Field(default_factory=lambda: 1)


class Leaf(BaseModel):
    leaves: list["Leaf"] = []
    label: str = Field(default_factory=str)


class Holds(Ask.Settings):
    leaves: dict[str, Annotated[Leaf, "a leaf"]] | None = None


class Named(BaseModel):
    name: str = Field(default_factory=str)


NamedAlias = TypeAliasType("NamedAlias", Named)


class ByAlias(Ask.Settings):
    named: NamedAlias


@dataclasses.dataclass
class Plain:
    label: str = dataclasses.field(default_factory=str)


class HoldsPlain(Ask.Settings):
    plain: Plain


class Other(NodeSettings):
    days: int = 1


async def other_days(flow_manager: Any, settings: Other):
    """Read another node type's settings."""


def tts(text: str) -> dict:
    return {"post_actions": [{"type": "tts_say", "text": text}]}


REFUSED = [
    ("type 'Bad Name'", lambda: {"type": "Bad Name"}),
    ("class docstring", lambda: {"__doc__": None}),
    ("kind 'start'", lambda: {"kind": "start"}),
    ("'go' is assigned to 'other'", lambda: {"other": transition("go", "Go.")}),
    ("Ask declares 'hello' as a hook", lambda: {"hello": outcome("hello")}),
    ("Ask declares 'found' as an outcome", lambda: {"found": transition("found", "Found it.")}),
    ("Ask declares 'lookup' as a function", lambda: {"lookup": on_enter(lookup)}),
    ("'kind' is what a node type says", lambda: {"kind": outcome("kind")}),
    (
        "go names more than one",
        lambda: {"go": transition("go", "Go."), "outcomes": [outcome("go")]},
    ),
    ("a name is a Python identifier", lambda: {"x": outcome("a:b")}),
    ("can't be '' or 'default'", lambda: {"f": function("f", field="x", cases={"default": "d"})}),
    ("two cases are one value", lambda: {"f": function("f", field="x", cases={1: "a", "1": "b"})}),
    ("needs field= and cases=", lambda: {"f": function("f", field="x")}),
    ("its exits are its cases", lambda: {"f": function("f", edge=True, field="x", cases={1: "a"})}),
    ("add edge=True", lambda: {"f": function("f", label="done")}),
    ("save: Input should be a valid list", lambda: {"f": function("f", save="answer")}),
    ("needs a description", lambda: {"t": transition("t", "")}),
    ("{{ settings.nope }} names none", lambda: {"task_messages": ["{{ settings.nope }}"]}),
    ("{{ settings.topic.x }} names none", lambda: {"role_message": "{{ settings.topic.x }}"}),
    ("{{ settings }} names none of its settings (topic, tries)", lambda: tts("{{ settings }}")),
    ("must be async", lambda: {"not_async": function(not_async)}),
    ("must be named 'flow_manager'", lambda: {"misnamed": on_enter(misnamed)}),
    ("annotate it FlowNode", lambda: {"maybe_node": function(maybe_node)}),
    ("'unresolved' can't be resolved", lambda: {"unresolved": function(unresolved)}),
    ("takes text, which nothing fills in", lambda: {"needs": on_enter(needs)}),
    ("'ok' is shared by name", lambda: {"ok": function(classmethod(ok))}),
    ("@staticmethod over the declaration of 'ok'", lambda: {"ok": staticmethod(function(ok))}),
    ("@classmethod over the declaration of 'ok'", lambda: {"ok": classmethod(on_enter(ok))}),
    (
        "function 'other_days' reads Other, which Ask.Settings doesn't subclass",
        lambda: {"other_days": function(other_days)},
    ),
    (
        "function 'answer' reads Ask.Settings, which the defaults of Loose don't fit: tries",
        lambda: {"Settings": Loose},
    ),
    ("where_from has an alias", lambda: {"Settings": Aliased}),
    ("long_name has an alias", lambda: {"Settings": Camel}),
    ("note is excluded from a dump", lambda: {"Settings": Excluded}),
    (
        "Made.days has a default_factory, whose value can change between checking a graph and "
        "exporting it: give it a plain default",
        lambda: {"Settings": Made},
    ),
    ("Leaf.label has a default_factory", lambda: {"Settings": Holds}),
    ("Named.name has a default_factory", lambda: {"Settings": ByAlias}),
    ("Plain.label has a default_factory", lambda: {"Settings": HoldsPlain}),
    ("functions lists only", lambda: {"functions": [function(edge=True)]}),
    ("a default doesn't fit: days", lambda: {"Settings": Strict}),
    ("isn't a NodeSettings subclass", lambda: {"Settings": dict}),
    ("must subclass Ask.Settings", lambda: {"Settings": NodeSettings}),
    ("isn't a NodeDisplay", lambda: {"display": {"title": "X"}}),
    ("context_strategy", lambda: {"context_strategy": "forget"}),
    ("task_messages.0.content: Field required", lambda: {"task_messages": [{"role": "user"}]}),
    ("requires a 'handler'", lambda: {"pre_actions": [{"type": "function"}]}),
]


@pytest.mark.parametrize("problem, namespace", REFUSED, ids=[row[0] for row in REFUSED])
def test_a_wrongly_declared_node_type_is_refused(problem, namespace):
    with pytest.raises(NodeDeclarationError) as raised:
        types.new_class("Bad", (Ask,), exec_body=lambda ns: ns.update(TYPE, **namespace()))
    assert problem in str(raised.value)
    assert isinstance(raised.value, FlowError) and isinstance(raised.value, TypeError)


TYPE = {"__doc__": "A node.", "type": "bad", "__module__": __name__}


FUTURE = '''
from __future__ import annotations

from typing import Any

from pipecat.flows import FlowNode
from pipecat.flows.graph import Node, NodeSettings, function, on_enter


class Settings(NodeSettings):
    other: int = 0


class Quoted(Node):
    """A node whose annotations are strings."""

    type = "quoted"

    class Settings(NodeSettings):
        days: int = 2

    @function
    async def days(flow_manager: Any, settings: Settings, node: FlowNode) -> dict:
        """Say the days."""
        return {"days": settings.days, "node": node.name}

    @on_enter
    @classmethod
    async def enter(cls, flow_manager: Any, settings: Settings):
        return cls.type, settings.days


class Later(Quoted):
    """A node of a subclass."""

    type = "later"
'''


@pytest.fixture(scope="module")
def future() -> types.ModuleType:
    module = types.ModuleType("future_nodes")
    exec(compile(FUTURE, "future_nodes", "exec"), module.__dict__)
    return module


@pytest.mark.asyncio
async def test_a_function_is_resolved_in_a_copy_only_if_flows_cant_read_it_and_hides_settings(
    future,
):
    assert Ask.answer.bound is Ask.answer.implementation
    days = future.Quoted.days
    assert days.implementation.__annotations__["settings"] == "Settings"
    assert days.bound.__annotations__["settings"] is future.Quoted.Settings
    wrapper = FlowsDirectFunctionWrapper(days.bound)
    node = FlowNode("q", data={"type": "quoted", "settings": {"days": 5}})
    chosen_by_the_llm = {"settings": {"days": 1}, "node": "x"}
    async with asyncio.timeout(1):
        result = await wrapper.invoke(chosen_by_the_llm, MagicMock(), node=node)
    assert (list(wrapper.properties), result) == ([], {"days": 5, "node": "q"})


@pytest.mark.asyncio
async def test_a_classmethod_hook_is_handed_the_class_it_runs_for(future):
    node = FlowNode("q", data={"settings": {"days": 4}})
    async with asyncio.timeout(1):
        for cls in (future.Quoted, future.Later):
            hook = FlowsDirectFunctionWrapper(cls.hooks[0].bound)
            assert hook.required == []
            assert await hook.invoke({}, MagicMock(), node=node) == (cls.type, 4)


def test_settings_describe_themselves_as_json_schema():
    class Shop(NodeSettings):
        days: int = setting(3, title="Days", min=1, max=9)
        tone: str = setting("warm", choices={"warm": "Warm", "brisk": "Brisk"})
        name: str = setting(description="The shop's name.")

    schema = Shop.model_json_schema()
    assert schema["required"] == ["name"]
    assert schema["properties"] == {
        "days": {"default": 3, "maximum": 9, "minimum": 1, "title": "Days", "type": "integer"},
        "tone": {
            "default": "warm",
            "oneOf": [{"const": "warm", "title": "Warm"}, {"const": "brisk", "title": "Brisk"}],
            "title": "Tone",
            "type": "string",
        },
        "name": {"description": "The shop's name.", "title": "Name", "type": "string"},
    }
    for wrong in ({"tone": "cold"}, {"days": 0}, {"other": 1}, {}):
        with pytest.raises(ValidationError):
            Shop.model_validate({"name": "Corner Cycles", **wrong} if wrong else wrong)


def test_settings_are_read_from_a_node():
    node = FlowNode("a", data={"type": "ask_more", "settings": {"topic": "t", "depth": 3}})
    assert Ask.Settings.from_node(node) == Ask.Settings(topic="t")
    assert AskMore.Settings.from_node(node).depth == 3
    assert Ask.Settings.from_node(FlowNode("a")) == Ask.Settings()
    with pytest.raises(ValidationError):
        Ask.Settings.from_node(FlowNode("a", data={"settings": {"tries": 0}}))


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
    values = {"topic": "bikes", "tries": 2, "items": ["a", "b"], "none": None, "held": "{{ name }}"}
    assert _render(text, values) == rendered
