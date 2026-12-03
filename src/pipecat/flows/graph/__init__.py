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
wires say that. A node's settings reach its code as Flows hands a node's
``data`` to code, so the LLM never sees them.

Importing :mod:`pipecat.flows` doesn't import this package.
"""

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
    # Errors
    "NodeDeclarationError",
]
