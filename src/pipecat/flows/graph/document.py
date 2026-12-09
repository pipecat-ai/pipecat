#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A graph's document, the issues found in one, and the error that carries them."""

from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from pipecat.flows import FlowError
from pipecat.flows.graph.node import _problems


class GraphDocument(BaseModel):
    """A flow drawn as a graph, and the graphs of the subflows its nodes run.

    A graph is nodes, each of a node type in a
    :class:`~pipecat.flows.graph.NodeRegistry` with the settings it gives,
    and wires, each from one of a node's exits to the node it leads to::

        {
          "format": "1",
          "flow": {
            "id": "bike_repair",
            "nodes": [
              {"id": "start", "type": "start"},
              {"id": "hello", "type": "task", "settings": {"task": "Greet the caller."}}
            ],
            "wires": [{"source": "start", "exit": "next", "target": "hello"}]
          },
          "subflows": {}
        }

    It holds only what Pipecat reads. Anything else a document carries, such
    as where an editor draws a node, is kept as it is, at every level, so a
    document read and written again keeps it.

    Parameters:
        format: The document's format.
        flow: The flow's own graph.
        subflows: The graphs of the subflows a ``subflow`` node can run, by
            the key it names one by.
    """

    model_config = ConfigDict(extra="allow")

    class Node(BaseModel):
        """A node of a graph.

        Parameters:
            id: The node's id in its graph: lower case letters, digits and
                underscores, starting with a letter. It is also the Flows
                node's name.
            type: Its node type's ``type``.
            settings: The settings it gives its node type, as JSON.
        """

        model_config = ConfigDict(extra="allow")

        id: str
        type: str
        settings: dict[str, Any] = Field(default_factory=dict)

    class Wire(BaseModel):
        """A wire from one of a node's exits to the node it leads to.

        Parameters:
            source: The id of the node it leaves.
            exit: The id of the exit it leaves by. An exit has one wire at
                most, so ``source`` and ``exit`` name a wire.
            target: The id of the node it leads to.
            id: An id for the wire, which issues about it carry.
        """

        model_config = ConfigDict(extra="allow")

        source: str
        exit: str
        target: str
        id: str | None = None

    class Graph(BaseModel):
        """One graph: the flow's own, or a subflow's.

        Parameters:
            id: For the flow's own graph, the flow's id, which the
                ``FlowConfig`` it is exported to carries.
            nodes: Its nodes.
            wires: Its wires.
        """

        model_config = ConfigDict(extra="allow")

        id: str | None = None
        nodes: list["GraphDocument.Node"] = Field(default_factory=list)
        wires: list["GraphDocument.Wire"] = Field(default_factory=list)

    format: Literal["1"] = "1"
    flow: Graph
    subflows: dict[str, Graph] = Field(default_factory=dict)


class GraphIssue(BaseModel):
    """Something wrong with a graph's document, and where.

    ``code`` says what kind of issue it is, one of::

        invalid_document    the document doesn't parse as a GraphDocument
        invalid_id          a node id or subflow key isn't lower case letters,
                            digits and underscores, starting with a letter
        reserved_id         a node is called "return"
        duplicate_id        two nodes, or two wires, of a graph have one id
        unknown_type        a node's type isn't in the registry
        invalid_settings    a node's settings don't fit its type
        unknown_function    a node's settings name a function the registry lacks
        unknown_action      a node's actions name a handler the registry lacks,
                            or are of a custom type that names none
        duplicate_function  two of a node's functions or exits have one name, or
                            a function has a global function's
        entry_count         a graph doesn't have exactly one start
        misplaced_node      a "return" node in the flow's graph, or a node that
                            runs a subflow in a subflow's
        missing_subflow     a node runs a subflow the document doesn't have
        unknown_node        a wire's source or target isn't a node of its graph
        unknown_exit        a wire leaves by an exit its source doesn't have
        exit_already_wired  a second wire leaves by the same exit
        no_entrance         a wire leads into a start
        not_started         a start's "next" isn't wired
        initial_node        a start leads straight to a "return" node
        unwired_exit        an exit that has to be wired isn't
        unknown_state       a node's prompt names state that no input or state
                            of the registry declares, no function or exit
                            saves, and its type's own prompts don't name
        not_runnable        Flows refuses what the graph exports to

    Every issue blocks exporting the graph.

    Parameters:
        code: What kind of issue it is.
        message: What is wrong, for people.
        subflow: The key of the subflow whose graph the issue is in, or None
            for the flow's own graph or the document as a whole.
        node_id: The node the issue is about. For a wire, its source.
        exit: The exit the issue is about. For a wire, the exit it leaves by.
        wire_id: The id of the wire the issue is about, if it has one.
    """

    code: str
    message: str
    subflow: str | None = None
    node_id: str | None = None
    exit: str | None = None
    wire_id: str | None = None


class GraphError(FlowError, ValueError):
    """Raised for a graph's document with issues, held in ``issues``."""

    def __init__(self, issues: Sequence[GraphIssue]):
        """Initialize with the issues found.

        Args:
            issues: Every issue found, in the order found.
        """
        self.issues = list(issues)
        count = f"{len(self.issues)} issue{'' if len(self.issues) == 1 else 's'}"
        lines = "\n".join(f"- {_place(i)}{i.code}: {i.message}" for i in self.issues)
        super().__init__(f"graph has {count}:\n{lines}")


def _place(issue: GraphIssue) -> str:
    """Where an issue is, as ``subflow/node[exit] (wire id): ``, or nothing for the document."""
    if issue.subflow is None and issue.node_id is None:
        return ""
    where = (issue.subflow or "flow") + (f"/{issue.node_id}" if issue.node_id else "")
    where += f"[{issue.exit}]" if issue.exit else ""
    where += f" (wire {issue.wire_id})" if issue.wire_id else ""
    return f"{where}: "


def _parse(document: GraphDocument | Mapping[str, Any] | str | bytes) -> GraphDocument:
    """Read a document given as a model, as parsed JSON, or as JSON text.

    Raises:
        GraphError: With an ``invalid_document`` issue for each thing wrong
            with it.
    """
    if isinstance(document, GraphDocument):
        return document
    try:
        if isinstance(document, str | bytes):
            return GraphDocument.model_validate_json(document)
        return GraphDocument.model_validate(document)
    except ValidationError as error:
        raise GraphError(
            [GraphIssue(code="invalid_document", message=_problems([e])) for e in error.errors()]
        ) from None
