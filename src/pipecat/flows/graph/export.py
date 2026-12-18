#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Checking a graph's document, and exporting it as a plain ``FlowConfig``.

A document is checked in three stages: it is parsed, its graphs are held to
the rules of a graph, and, if they keep them, what it exports to is held to
what Flows accepts.
"""

import functools
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping
from typing import Any, TypeGuard, cast

from pydantic import ValidationError

from pipecat.flows import Flow, FlowConfig, FlowProblem, FlowReferenceError
from pipecat.flows.config import RETURN
from pipecat.flows.graph.core import SubflowNode
from pipecat.flows.graph.document import GraphDocument, GraphError, GraphIssue, _parse
from pipecat.flows.graph.node import _NAME, Node, NodeSettings, _Function, _Outcome, _render
from pipecat.flows.graph.registry import NodeRegistry, _NodeTypes, _offered, _Resolved
from pipecat.flows.graph.state import _StateIndex

# The exit of an entry node, which leads to a graph's first node.
_NEXT = "next"

_Document = GraphDocument | Mapping[str, Any] | str | bytes


def validate_graph(document: _Document, registry: NodeRegistry) -> list[GraphIssue]:
    """Find what is wrong with a graph's document.

    No issues means ``Flow(export_flow_config(document, registry), handlers=registry)`` builds.

    Args:
        document: The document, as a model, as parsed JSON, or as JSON text.
        registry: The registry the document's node types are in.

    Returns:
        Every :class:`GraphIssue` found, in the order found.
    """
    return _export(document, registry)[1]


def export_flow_config(document: _Document, registry: NodeRegistry) -> FlowConfig:
    """Export a graph's document as the plain ``FlowConfig`` it is a drawing of.

    A bot runs it joined to the registry's code::

        flow = Flow(export_flow_config(document, REGISTRY), handlers=REGISTRY)

    Each node of kind ``node`` becomes the Flows node of the same name,
    written from its type and settings::

        task_messages, role_message,   the type's, each {{ settings.name }} filled
        pre_actions, post_actions,     in from the node's settings; any other
        respond_immediately,           {{ key }} is left for Flows to fill from
        context_strategy               state
        functions                      the type's, then those its settings add
        exits                          the type's outcomes
        on_enter, on_leave             the type's hooks, as "<type>.<hook>"
        data                           {"settings": ...}, the settings with
                                       their defaults

    Each function and outcome leads where its exit's wire does; a function
    whose exit has no wire stays at its node. A branch leads where its wired
    cases do, an unwired case going the way of its default; a branch whose
    default alone is wired is a plain transition.

    A ``start`` node's wire is its graph's ``initial_node``, and a wire into a
    ``return`` node is a transition to ``return``. A ``subflow`` node runs its
    subflow, with ``return_to`` where its ``return`` exit's wire leads. The
    config's ``flows`` are the subflows some node runs, its
    ``global_functions`` the registry's, its ``inputs`` the keys of the
    registry's (``order`` for ``order.size``), and its ``id`` the flow's
    graph's.

    The config holds nothing graph-only, so it can be written out as plain
    Flows YAML or JSON and run without the graph::

        yaml.safe_dump(config.model_dump(mode="json", exclude_unset=True), sort_keys=False)
        flow = Flow(FlowConfig.from_file("flow.yaml"), handlers=REGISTRY)

    Args:
        document: The document, as a model, as parsed JSON, or as JSON text.
        registry: The registry the document's node types are in.

    Returns:
        The config, which ``Flow(config, handlers=registry)`` builds.

    Raises:
        GraphError: If :func:`validate_graph` finds issues.
    """
    config, issues = _export(document, registry)
    if config is None:
        raise GraphError(issues)
    return config


def _export(
    document: _Document, registry: NodeRegistry
) -> tuple[FlowConfig | None, list[GraphIssue]]:
    """A document's config, or None, and its issues: the rules', or else Flows'."""
    try:
        parsed = _parse(document)
    except GraphError as error:
        return None, error.issues
    if issues := _rules(parsed, registry._view):
        return None, issues
    return _accept(_build(parsed, registry), registry)


def _rules(document: GraphDocument, view: _NodeTypes) -> list[GraphIssue]:
    """The issues of a parsed document's graphs, as node types are seen through ``view``."""
    issues = [
        GraphIssue(code="invalid_id", message=f"subflow key {key!r} {_BAD_ID}", subflow=key)
        for key in document.subflows
        if not _NAME.fullmatch(key)
    ]
    # Whether each subflow's graph can return: a node running one has to wire its return.
    returns = {
        key: any(_kind(view, node) == "boundary" for node in graph.nodes)
        for key, graph in document.subflows.items()
    }
    globals_ = set(view.global_functions())
    state = view.state()
    for key, graph in [(None, document.flow), *document.subflows.items()]:
        issues.extend(_GraphRules(graph, key, view, returns, globals_, state).issues())
    return issues


_BAD_ID = "isn't lower case letters, digits and underscores, starting with a letter"


def _kind(view: _NodeTypes, node: GraphDocument.Node) -> str | None:
    resolved = view.resolve(node.type, node.settings)
    return resolved.kind if resolved is not None else None


class _GraphRules:
    """The rules of one graph: its nodes, its wires, and what has to be wired."""

    def __init__(
        self,
        graph: GraphDocument.Graph,
        subflow: str | None,
        view: _NodeTypes,
        subflows: Mapping[str, bool],
        globals_: Collection[str],
        state: _StateIndex,
    ):
        self._graph = graph
        self._subflow = subflow
        self._view = view
        self._subflows = subflows
        self._globals = globals_
        self._state = state
        self._issues: list[GraphIssue] = []
        # The first node of each id, resolved; None for a type the registry doesn't have.
        self._nodes: dict[str, _Resolved | None] = {}
        # The first wire from each (source, exit).
        self._wired: dict[tuple[str, str], GraphDocument.Wire] = {}
        self._wire_ids: set[str] = set()

    def issues(self) -> list[GraphIssue]:
        for node in self._graph.nodes:
            self._check_node(node)
        entries = [id for id, node in self._nodes.items() if node and node.kind == "entry"]
        if not entries:
            self._issue("entry_count", f"{self._name} has no start")
        for extra in entries[1:]:
            self._issue("entry_count", f"{self._name} has more than one start", node_id=extra)
        for wire in self._graph.wires:
            self._check_wire(wire)
        for entry in entries:
            self._check_start(entry)
        for node_id, node in self._nodes.items():
            self._check_wired(node_id, node)
        return self._issues

    @property
    def _name(self) -> str:
        return "the flow's graph" if self._subflow is None else f"subflow {self._subflow!r}"

    def _issue(self, code: str, message: str, **place: str | None) -> None:
        self._issues.append(GraphIssue(code=code, message=message, subflow=self._subflow, **place))

    def _check_node(self, node: GraphDocument.Node) -> None:
        def issue(code: str, message: str, **place: str | None) -> None:
            self._issue(code, f"node {node.id!r} {message}", node_id=node.id, **place)

        if node.id in self._nodes:
            issue("duplicate_id", f"is in {self._name} more than once")
            return
        if not _NAME.fullmatch(node.id):
            issue("invalid_id", _BAD_ID)
        elif node.id == RETURN:
            issue("reserved_id", f"can't be called {RETURN!r}, which Flows leaves a subflow by")
        resolved = self._nodes[node.id] = self._view.resolve(node.type, node.settings)
        if resolved is None:
            issue("unknown_type", f"is of type {node.type!r}, which the registry doesn't have")
            return
        for problem in resolved.problems:
            issue("invalid_settings", f"has settings that don't fit type {node.type!r}: {problem}")
        for name in resolved.unknown_functions:
            issue("unknown_function", f"names function {name!r}, which the registry doesn't have")
        for name in resolved.unknown_actions:
            issue(
                "unknown_action",
                f"has an action of {name!r}, which names none of the registry's actions",
            )
        twice = _repeated(resolved.functions)
        for name in twice:
            issue("duplicate_function", f"offers more than one function called {name!r}")
        for name in (n for n in dict.fromkeys(resolved.functions) if n in self._globals):
            issue("duplicate_function", f"offers {name!r}, which is a global function")
        for exit_id in _repeated(e.id for e in resolved.exits):
            # A function offered twice is reported once, not again for its exits.
            if exit_id.partition(":")[0] not in twice:
                issue("duplicate_function", f"has more than one exit {exit_id!r}", exit=exit_id)
        if resolved.kind == ("boundary" if self._subflow is None else "subflow"):
            where = "a subflow's graph" if self._subflow is None else "the flow's graph"
            issue("misplaced_node", f"is of type {node.type!r}, which only {where} can have")
        elif (
            _sure(resolved)
            and resolved.kind == "subflow"
            and resolved.subflow not in self._subflows
        ):
            issue("missing_subflow", f"runs subflow {resolved.subflow!r}, which the document lacks")
        if _sure(resolved):
            for path in resolved.state:
                implicit = any(
                    path == key or path.startswith(f"{key}.") for key in resolved.own_state
                )
                if not self._state.knows(path) and (not implicit or self._state.excludes(path)):
                    issue(
                        "unknown_state",
                        f"names {{{{ {path} }}}} in a prompt, which has no declared state source",
                    )
            for source, access in resolved.handlers:
                for path in access.reads:
                    if not self._state.knows(path):
                        issue("unknown_state", f"{source} reads undeclared state {path!r}")

    def _check_wire(self, wire: GraphDocument.Wire) -> None:
        def issue(code: str, message: str) -> None:
            what = f"the wire from {wire.source!r} by {wire.exit!r}"
            self._issue(
                code, f"{what} {message}", node_id=wire.source, exit=wire.exit, wire_id=wire.id
            )

        if wire.id is not None:
            if wire.id in self._wire_ids:
                issue("duplicate_id", f"has id {wire.id!r}, as another wire of {self._name} has")
            self._wire_ids.add(wire.id)
        if missing := [end for end in (wire.source, wire.target) if end not in self._nodes]:
            issue("unknown_node", f"names {', '.join(map(repr, missing))}, no node of the graph")
            return
        source, target = self._nodes[wire.source], self._nodes[wire.target]
        if _sure(source) and wire.exit not in {e.id for e in source.exits}:
            issue("unknown_exit", f"leaves by an exit node {wire.source!r} doesn't have")
            return
        if (wire.source, wire.exit) in self._wired:
            issue("exit_already_wired", "is a second wire from that exit")
            return
        self._wired[(wire.source, wire.exit)] = wire
        if target is not None and target.kind == "entry":
            issue("no_entrance", f"leads into start {wire.target!r}, which no wire can")

    def _check_start(self, entry: str) -> None:
        wire = self._wired.get((entry, _NEXT))
        if wire is None:
            self._issue("not_started", f"start {entry!r} leads nowhere", node_id=entry, exit=_NEXT)
        elif (target := self._nodes[wire.target]) is not None and target.kind == "boundary":
            self._issue(
                "initial_node",
                f"start {entry!r} leads straight back out of {self._name}",
                node_id=entry,
                exit=_NEXT,
                wire_id=wire.id,
            )

    def _check_wired(self, node_id: str, node: _Resolved | None) -> None:
        if not _sure(node) or node.kind == "entry":
            return
        for way_out in node.exits:
            # A subflow node's return has to be wired when its subflow's graph can return.
            required = way_out.required or (
                node.kind == "subflow" and self._subflows.get(node.subflow or "", False)
            )
            if required and (node_id, way_out.id) not in self._wired:
                self._issue(
                    "unwired_exit",
                    f"node {node_id!r} has exit {way_out.id!r}, which has to be wired",
                    node_id=node_id,
                    exit=way_out.id,
                )


def _sure(node: _Resolved | None) -> TypeGuard[_Resolved]:
    """Whether a node's exits are known: its type is, and its settings fit it."""
    return node is not None and not node.problems


def _repeated(items: Iterable[str]) -> list[str]:
    return [item for item, count in Counter(items).items() if count > 1]


def _build(document: GraphDocument, registry: NodeRegistry) -> dict[str, Any]:
    """A ``FlowConfig``, as data, of a document that keeps the rules of a graph."""
    config = _graph(document.flow, registry)
    if document.flow.id is not None:
        config["id"] = document.flow.id
    run = {node["flow"] for node in config["nodes"].values() if "flow" in node}
    if flows := {k: _graph(g, registry) for k, g in document.subflows.items() if k in run}:
        config["flows"] = flows
    if registry._globals:
        config["global_functions"] = [_function(f) for f in registry._globals.values()]
    if registry.inputs:
        config["inputs"] = list(dict.fromkeys(key.partition(".")[0] for key in registry.inputs))
    return config


def _graph(graph: GraphDocument.Graph, registry: NodeRegistry) -> dict[str, Any]:
    """One graph's ``initial_node`` and ``nodes``."""
    types = {node.id: registry._types[node.type] for node in graph.nodes}
    wired = {(wire.source, wire.exit): wire.target for wire in graph.wires}

    def target(node_id: str, exit_id: str) -> str | None:
        found = wired.get((node_id, exit_id))
        return RETURN if found and types[found].kind == "boundary" else found

    initial, nodes = None, {}
    for node in graph.nodes:
        cls = types[node.id]
        settings = cls.Settings.model_validate(node.settings)
        if cls.kind == "entry":
            initial = target(node.id, _NEXT)
        elif cls.kind == "subflow":
            to = target(node.id, RETURN)
            subflow = cast(SubflowNode.Settings, settings).subflow
            nodes[node.id] = {"flow": subflow, **({"return_to": to} if to else {})}
        elif cls.kind == "node":
            nodes[node.id] = _node(cls, settings, registry, functools.partial(target, node.id))
    return {"initial_node": initial, "nodes": nodes}


def _node(
    cls: type[Node],
    settings: NodeSettings,
    registry: NodeRegistry,
    target: Callable[[str], str | None],
) -> dict[str, Any]:
    """A Flows node of type ``cls`` with ``settings``, its exits leading to ``target(exit)``."""
    values = settings.model_dump(mode="json")
    fields = cls._flows_fields(settings)
    offered = _offered(cls, settings, registry._tools)
    functions = []
    for i, offer in enumerate(offered):
        # Settings fill in the type's own descriptions, not those of functions settings add.
        text = offer.description
        functions.append(
            _function(
                offer, target, _render(text, values) if text and i < len(cls.functions) else text
            )
        )
    hooks = {
        when: [f"{cls.type}.{h.name}" for h in cls.hooks if h.when == when]
        for when in ("enter", "leave")
    }
    body = {
        "task_messages": fields["task_messages"],
        **_given(
            role_message=fields["role_message"],
            functions=functions,
            pre_actions=fields["pre_actions"],
            post_actions=fields["post_actions"],
            context_strategy=fields["context_strategy"],
            on_enter=hooks["enter"],
            on_leave=hooks["leave"],
            exits={o.name: _exit(o, target(o.exit.id)) for o in cls.outcomes},
        ),
        "data": {"settings": values},
    }
    if not fields["respond_immediately"]:
        body["respond_immediately"] = False
    return body


def _function(
    declared: _Function,
    target: Callable[[str], str | None] | None = None,
    description: str | None = None,
) -> dict[str, Any]:
    """A function as a ``FlowConfig`` writes it, leading where its exits' wires do."""
    if declared.kind == "transition_only":
        return {
            "name": declared.name,
            "transition_only": True,
            "description": description,
            "transition_to": target(declared.name) if target else None,
        }
    leads: Any = None
    if target is not None and declared.kind == "edge":
        leads = target(declared.name)
    elif target is not None and declared.kind == "branch":
        cases, default = {}, None
        for way_out in declared.exits:
            if (to := target(way_out.id)) is None:
                continue
            if way_out.case is None:
                default = to
            else:
                cases[way_out.case] = to
        # Flows' branch needs a case: with the default alone wired, every value leads there.
        leads = (
            {"field": declared.field, "cases": cases, **_given(default=default)}
            if cases
            else default
        )
    return {
        "name": declared.name,
        **_given(save=list(declared.save), save_as=declared.save_as, transition_to=leads),
    }


def _exit(declared: _Outcome, to: str | None) -> dict[str, Any]:
    return _given(
        transition_to=to,
        later=declared.later,
        save=list(declared.save),
        save_as=declared.save_as,
    )


def _given(**fields: Any) -> dict[str, Any]:
    """``fields`` without the falsy ones, which a hand-written ``FlowConfig`` leaves out."""
    return {key: value for key, value in fields.items() if value}


def _accept(
    data: dict[str, Any], registry: NodeRegistry
) -> tuple[FlowConfig | None, list[GraphIssue]]:
    """``data`` as the ``FlowConfig`` Flows builds a flow of, or None and why Flows refuses it."""
    try:
        config = FlowConfig.model_validate(data)
    except ValidationError as error:
        return None, [_refused(e["msg"], e["loc"]) for e in error.errors()]
    try:
        Flow(config, handlers=registry)
    except FlowReferenceError as error:
        # A subflow run by two nodes is built for each, so Flows can say one thing twice.
        issues: dict[tuple[str | None, ...], GraphIssue] = {}
        for problem in error.problems:
            issue = _flows_problem(problem, config)
            issues.setdefault((issue.subflow, issue.node_id, problem.code, problem.function), issue)
        return None, list(issues.values())
    return config, []


def _refused(message: str, loc: tuple[int | str, ...]) -> GraphIssue:
    """A ``not_runnable`` issue for an error at ``loc`` in a ``FlowConfig``, placed on its node."""
    place: dict[str, Any] = {}
    match loc:
        case ("nodes", str(node_id), *rest):
            place = {"node_id": node_id}
        case ("flows", str(key), "nodes", str(node_id), *rest):
            place = {"subflow": key, "node_id": node_id}
        case ("flows", str(key), *rest):
            place = {"subflow": key}
        case _:
            rest = list(loc)
    message = message.removeprefix("Value error, ")
    if rest:
        message = f"{'.'.join(map(str, rest))}: {message}"
    return GraphIssue(code="not_runnable", message=message, **place)


def _flows_problem(problem: FlowProblem, config: FlowConfig) -> GraphIssue:
    """A ``not_runnable`` issue for a problem Flows found building a flow, placed on its node.

    Flows names a node of a subflow ``<node>.<id>``, after the node running it.
    """
    runner, _, inner = (problem.node or "").rpartition(".")
    if runner:
        subflow = config.nodes[runner].flow
        return GraphIssue(
            code="not_runnable", message=problem.message, subflow=subflow, node_id=inner
        )
    return GraphIssue(code="not_runnable", message=problem.message, node_id=problem.node)
