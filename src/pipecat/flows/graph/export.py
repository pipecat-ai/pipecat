#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Checking a graph's document against a registry's node types.

The rules read node types only through the registry's private view of them,
which resolves a node's kind, exits and functions from its type and settings.
"""

from collections import Counter
from collections.abc import Collection, Iterable, Mapping
from typing import Any, TypeGuard

from pipecat.flows.config import RETURN
from pipecat.flows.graph.document import GraphDocument, GraphError, GraphIssue, _parse
from pipecat.flows.graph.node import _NAME
from pipecat.flows.graph.registry import NodeRegistry, _NodeTypes, _Resolved

# The exit of an entry node, which leads to a graph's first node.
_NEXT = "next"


def validate_graph(
    document: GraphDocument | Mapping[str, Any] | str | bytes, registry: NodeRegistry
) -> list[GraphIssue]:
    """Find what is wrong with a graph's document.

    Args:
        document: The document, as a model, as parsed JSON, or as JSON text.
        registry: The registry the document's node types are in.

    Returns:
        Every issue found, in the order found: none if the graph is right.
        See :class:`GraphIssue` for what each code means.
    """
    try:
        parsed = _parse(document)
    except GraphError as error:
        return error.issues
    return _rules(parsed, registry._view)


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
    for key, graph in [(None, document.flow), *document.subflows.items()]:
        issues.extend(_GraphRules(graph, key, view, returns, globals_).issues())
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
    ):
        self._graph = graph
        self._subflow = subflow
        self._view = view
        self._subflows = subflows
        self._globals = globals_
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
