#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Advisory state analysis for an exported graph, independent of call execution."""

from collections import defaultdict, deque
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel

from pipecat.flows.config import RETURN
from pipecat.flows.graph.document import GraphDocument, _parse
from pipecat.flows.graph.export import _Document, export_flow_config
from pipecat.flows.graph.node import _Function, _Outcome
from pipecat.flows.graph.registry import NodeRegistry, _Resolved
from pipecat.flows.graph.state import _PATH, _Access, _StateIndex

_Status = Literal["available", "conditional", "unavailable", "external", "unverified"]


class StateWarning(BaseModel):
    """An advisory about a read or write at one node. Export is still allowed."""

    code: Literal["too_early", "conditional", "unverified", "literal_key"]
    path: str
    source: str
    message: str


class StateReport(BaseModel):
    """Availability at a node, with the opening visit kept separate from later loops.

    Only the node reached directly from the flow's start has ``first_entry``.
    The other visits, including any other callers of a subflow, contribute
    to ``availability`` alongside the opening visit.
    """

    node: str
    subflow: str | None = None
    availability: dict[str, _Status]
    first_entry: dict[str, _Status] | None = None
    warnings: list[StateWarning]


@dataclass(frozen=True)
class _Facts:
    """Facts on arrival. Flows fills text before running the previous node's leave hooks."""

    possible: frozenset[str]
    certain: frozenset[str]
    pending: frozenset[str] = frozenset()

    def merge(self, other: "_Facts") -> "_Facts":
        return _Facts(
            self.possible | other.possible,
            self.certain & other.certain,
            self.pending | other.pending,
        )

    def write(self, keys: set[str], whole: str | None = None) -> "_Facts":
        # A selected field can be absent. Only a whole result always replaces its key.
        # A replacement invalidates earlier evidence about its children.
        possible = set(self.possible)
        certain = set(self.certain)
        if whole:
            keys = keys | {whole}
            certain.add(whole)
        for key in keys:
            parts = key.split(".")
            possible.update(".".join(parts[:i]) for i in range(1, len(parts) + 1))
            certain = {path for path in certain if not path.startswith(key + ".")}
        return _Facts(frozenset(possible), frozenset(certain))


def _covers(names: frozenset[str], path: str) -> bool:
    return any(path == key or path.startswith(key + ".") for key in names)


def _literal(key: str) -> bool:
    return "." in key or not _PATH.fullmatch(key) or key == "settings"


@dataclass
class _Step:
    resolved: _Resolved
    subflow: str | None
    routes: dict[str, str]
    saves: dict[str, _Function | _Outcome]
    staying: set[str]

    def checks(self, before: _Facts) -> Iterator[tuple[str, _Access, _Facts]]:
        """A handler sees preceding writes. Functions may be called in any order."""
        yield "prompt", _Access(reads=self.resolved.state), before
        current = before.write(set(before.pending))
        functions = set(self.staying)
        for source, access in self.resolved.handlers:
            if source.startswith("function."):
                yield source, access, current.write(functions)
                continue
            if functions and source.startswith(("post_actions.", "leave.")):
                current = current.write(functions)
                functions = set()
            yield source, access, current
            current = current.write({key for key, _ in access.writes})

    def follow(self, before: _Facts) -> Iterator[tuple[str, str, _Facts]]:
        if self.resolved.kind != "node":
            for exit_id, target in self.routes.items():
                yield exit_id, target, before
            return
        writes = set(before.pending) | self.staying
        leave = set()
        for source, access in self.resolved.handlers:
            keys = leave if source.startswith("leave.") else writes
            keys.update(key for key, _ in access.writes)
        current = before.write(writes)
        for exit_id, target in self.routes.items():
            save = self.saves.get(exit_id)
            after = current
            if save:
                after = current.write(
                    {k for k in save.save if not _literal(k)},
                    save.save_as if save.save_as and not _literal(save.save_as) else None,
                )
            yield exit_id, target, _Facts(after.possible, after.certain, frozenset(leave))


def _steps(document: GraphDocument, registry: NodeRegistry) -> tuple[str, dict[str, _Step]]:
    """Expand each subflow at its call site. A return has exactly that caller's continuation."""
    steps: dict[str, _Step] = {}

    def add(
        graph: GraphDocument.Graph,
        prefix: str = "",
        subflow: str | None = None,
        back: str | None = None,
    ) -> str:
        entry = ""
        routes: dict[str, dict[str, str]] = defaultdict(dict)
        for wire in graph.wires:
            routes[wire.source][wire.exit] = prefix + wire.target
        for node in graph.nodes:
            resolved = registry._view.resolve(node.type, node.settings)
            assert resolved is not None  # Export already checked every node.
            name = prefix + node.id
            edges = routes[node.id]
            saves: dict[str, _Function | _Outcome] = {}
            staying: set[str] = set()
            if resolved.kind == "entry":
                entry = name
            elif resolved.kind == "subflow":
                key = resolved.subflow
                assert key is not None
                edges = {"next": add(document.subflows[key], name + ".", key, edges.get(RETURN))}
            elif resolved.kind == "boundary":
                edges = {RETURN: back} if back else {}
            else:
                for f in (*resolved.offers, *registry._globals.values()):
                    for way in f.exits:
                        saves[way.id] = f
                    if (
                        not f.exits
                        or any(way.id not in edges for way in f.exits)
                        or (f.kind == "branch" and f.default is None)
                    ):
                        staying.update(k for k in f.save if not _literal(k))
                        if f.save_as and not _literal(f.save_as):
                            staying.add(f.save_as)
                for outcome in registry.node_types[node.type].outcomes:
                    if outcome.name in edges:
                        saves[outcome.name] = outcome
                for label, access in resolved.handlers:
                    if label.startswith("function."):
                        staying.update(key for key, _ in access.writes)
            steps[name] = _Step(resolved, subflow, edges, saves, staying)
        return entry

    return add(document.flow), steps


def _propagate(steps: dict[str, _Step], entry: str, initial: _Facts) -> dict[str, _Facts]:
    """A finite fixed point. New routes can add possibilities and remove guarantees."""
    arrivals = {entry: initial}
    queue = deque([entry])
    while queue:
        name = queue.popleft()
        for _, target, after in steps[name].follow(arrivals[name]):
            previous = arrivals.get(target)
            merged = previous.merge(after) if previous else after
            if previous != merged:
                arrivals[target] = merged
                queue.append(target)
    return arrivals


def _status(path: str, facts: _Facts, index: _StateIndex, external: frozenset[str]) -> _Status:
    if path in facts.certain:
        return "available"
    if _covers(external, path):
        return "external"
    if not index.knows(path):
        return "unverified"
    if not _covers(facts.possible, path):
        return "unavailable"
    return "conditional" if path in index.fields else "unverified"


def _warnings(
    step: _Step,
    before: _Facts,
    index: _StateIndex,
    external: frozenset[str],
    missing: dict[str, str],
    opening: bool,
) -> Iterator[StateWarning]:
    for source, access, facts in step.checks(before):
        for path in (*access.reads, *access.optional_reads, *access.keys):
            status = _status(path, facts, index, external)
            if path in access.keys and _literal(path):
                yield StateWarning(
                    code="literal_key",
                    source=source,
                    path=path,
                    message=f"{source} looks up the literal key {path!r}, without following a path.",
                )
            elif status == "unverified" or (path not in access.reads and not index.knows(path)):
                yield StateWarning(
                    code="unverified",
                    source=source,
                    path=path,
                    message=f"No declaration verifies {path!r} for {source}.",
                )
            elif path in access.reads and status == "unavailable":
                field = index.fields.get(path)
                producers = f" Sources: {', '.join(field.sources)}." if field else ""
                when = " on first entry" if opening else ""
                yield StateWarning(
                    code="too_early",
                    source=source,
                    path=path,
                    message=f"No declared writer can supply {path!r} before {source}{when}.{producers}",
                )
            elif path in access.reads and status == "conditional":
                route = (
                    f" Missing via {missing[path]}."
                    if path in missing and source == "prompt"
                    else ""
                )
                yield StateWarning(
                    code="conditional",
                    source=source,
                    path=path,
                    message=f"{path!r} may be missing at {source}.{route}",
                )


def analyze_state(document: _Document, registry: NodeRegistry) -> list[StateReport]:
    """Check when declared state can reach prompts and handlers in a valid graph.

    Entry guarantees cover only required input keys. Selected saves, nested
    values and manual writes are possibilities. Application writes, concurrent
    transitions and the contents of arbitrary Python results cannot be proven.

    Args:
        document: A graph document in any form accepted by export.
        registry: The registry the graph is drawn from.

    Returns:
        One report per reachable ordinary node. A shared subflow's reports
        combine its callers, while each return follows its own caller's wire.

    Raises:
        GraphError: The document cannot be exported.
    """
    parsed = _parse(document)
    config = export_flow_config(parsed, registry)
    entry, steps = _steps(parsed, registry)
    initial = _Facts(frozenset(config.inputs), frozenset(config.inputs))
    arrivals = _propagate(steps, entry, initial)
    # Entry, subflow and boundary nodes are structural. No handler runs until
    # the first ordinary node, even when a flow opens inside a subflow.
    first = entry
    while steps[first].resolved.kind != "node":
        first = next(iter(steps[first].routes.values()))
    opening = steps[first].subflow, first.rsplit(".", 1)[-1]
    index = registry._index
    external = frozenset(registry.state)
    combined: dict[tuple[str | None, str], _Facts] = {}
    nodes: dict[tuple[str | None, str], _Step] = {}
    routes: dict[tuple[str | None, str], dict[str, str]] = defaultdict(dict)
    for name, before in arrivals.items():
        step = steps[name]
        if step.resolved.kind == "node":
            location = step.subflow, name.rsplit(".", 1)[-1]
            nodes[location] = step
            combined[location] = (
                combined[location].merge(before) if location in combined else before
            )
        for exit_id, target, after in step.follow(before):
            missing = routes[steps[target].subflow, target.rsplit(".", 1)[-1]]
            for path in index.fields:
                if not _covers(after.possible, path):
                    missing.setdefault(path, f"{name}.{exit_id}")
    result = []
    for location, before in combined.items():
        step = nodes[location]
        availability: dict[str, _Status] = {
            path: _status(path, before, index, external) for path in index.fields
        }
        first_entry: dict[str, _Status] | None = None
        if location == opening:
            first_entry = {path: _status(path, initial, index, external) for path in index.fields}
        warnings = list(
            _warnings(
                step,
                initial if location == opening else before,
                index,
                external,
                routes[location],
                location == opening,
            )
        )
        for f in (*step.resolved.offers, *registry._globals.values(), *step.saves.values()):
            for path in (*f.save, *((f.save_as,) if f.save_as else ())):
                if _literal(path):
                    warnings.append(
                        StateWarning(
                            code="literal_key",
                            path=path,
                            source=f.name,
                            message=f"{f.name} saves {path!r} as a literal key. A prompt cannot read it as a path.",
                        )
                    )
        result.append(
            StateReport(
                subflow=location[0],
                node=location[1],
                availability=availability,
                first_entry=first_entry,
                warnings=list({(w.source, w.path, w.code): w for w in warnings}.values()),
            )
        )
    return result
