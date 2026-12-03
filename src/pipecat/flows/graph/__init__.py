#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Pipecat Flows drawn as graphs of typed nodes.

A graph is a flow drawn as nodes and the wires between them. Each node is of
a node type: a class describing one kind of Flows node, with the functions it
offers, the outcomes its code takes and the hooks it runs. Its ``Settings``
are what each node of the type says for itself::

    class BookIn(Node):
        '''Books a bike in for repair.'''

        type = "book_in"
        task_messages = ["Ask which bike it is, then call book_in."]

        class Settings(NodeSettings):
            turnaround_days: int = setting(3, title="Days a repair takes", min=1)

        @function(edge=True, save=["bike", "ready_in"])
        async def book_in(flow_manager: Any, settings: Settings, bike: str):
            '''Book the bike in, given its make and model.'''
            return {"bike": bike, "ready_in": settings.turnaround_days}

Where each function and outcome leads is not part of the class: a graph's
wires say that. Code takes its node's settings as a parameter annotated with
``Settings``, which the LLM never sees.

A bot gathers its node types once, at import, in a :class:`NodeRegistry`,
beside the core node types such as :class:`StartNode` and :class:`TaskNode`::

    REGISTRY = NodeRegistry(node_types=[BookIn], inputs={"shop": "The shop's name."})

An editor or a coding agent draws a :class:`GraphDocument` from the
registry's :class:`NodeCatalog`, written as the bot is built with
``REGISTRY.catalog()``. :func:`validate_graph` checks a document against the
registry, returning each :class:`GraphIssue`. A graph runs as the plain
:class:`~pipecat.flows.FlowConfig` that :func:`export_flow_config` writes,
with the registry as the :class:`~pipecat.flows.Flow`'s handlers::

    config = export_flow_config(document, REGISTRY)
    flow = Flow(config, handlers=REGISTRY)
    await flow_manager.initialize(flow, state={"shop": "Corner Cycles"})

A :class:`WorkerNode` subclass hands a job to the worker it names, another
Pipecat worker on the same bus, and the call moves straight on. Registering
one brings :class:`JobAggregator`, which tells the LLM what several jobs
gave, and :class:`JobWait`, where the call waits for them;
:mod:`pipecat.flows.graph.workers` says how results reach the conversation.

A Flows node is named by its graph node's id. A node of a subflow's graph
runs as ``<node>.<id>``, ``<node>`` being the node running the subflow:
the :class:`~pipecat.flows.FlowNode`'s ``parent``, whose subflow is
``flow.config.nodes[parent].flow``.

Importing :mod:`pipecat.flows` doesn't import this package.
"""

from pipecat.flows.graph.analysis import StateReport, StateWarning, analyze_state
from pipecat.flows.graph.core import (
    EndNode,
    FlowConfigNode,
    GoToFlowNode,
    ReturnNode,
    StartNode,
    SubflowNode,
    TaskNode,
)
from pipecat.flows.graph.document import GraphDocument, GraphError, GraphIssue
from pipecat.flows.graph.export import export_flow_config, validate_graph
from pipecat.flows.graph.node import (
    Node,
    NodeDeclarationError,
    NodeDisplay,
    NodeSettings,
    Transition,
    function,
    on_enter,
    on_leave,
    outcome,
    setting,
    transition,
)
from pipecat.flows.graph.registry import NodeCatalog, NodeRegistry
from pipecat.flows.graph.state import (
    Result,
    StateDependency,
    StateField,
    StateVariable,
    state_access,
)
from pipecat.flows.graph.workers import JobAggregator, JobWait, WorkerNode

__all__ = [
    # Declaring node types
    "Node",
    "NodeSettings",
    "NodeDisplay",
    "Transition",
    "setting",
    "function",
    "transition",
    "outcome",
    "on_enter",
    "on_leave",
    "state_access",
    "StateField",
    "StateVariable",
    "StateDependency",
    "Result",
    # Core node types
    "StartNode",
    "FlowConfigNode",
    "TaskNode",
    "EndNode",
    "ReturnNode",
    "SubflowNode",
    "GoToFlowNode",
    # Worker node types
    "WorkerNode",
    "JobAggregator",
    "JobWait",
    # Registry and catalog
    "NodeRegistry",
    "NodeCatalog",
    # Graph documents
    "GraphDocument",
    "GraphIssue",
    "validate_graph",
    "StateReport",
    "StateWarning",
    "analyze_state",
    "export_flow_config",
    # Errors
    "GraphError",
    "NodeDeclarationError",
]
