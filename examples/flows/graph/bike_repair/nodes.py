#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The bike shop's own node types, and the registry the bot runs its graphs with.

The registry adds them to the core node types, such as start, task and end. This
module is light to import, so the catalog can be written as the bot is built::

    pipecat flows catalog nodes:REGISTRY -o catalog.json
"""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from pipecat.flows import FlowNode
from pipecat.flows.graph import (
    Node,
    NodeDisplay,
    NodeRegistry,
    NodeSettings,
    Result,
    function,
    on_enter,
    outcome,
    setting,
    state_access,
    transition,
)

# Repairs by the number they were booked under. A real bot would ask the shop's system.
REPAIRS = {"+15550100": {"bike": "blue road bike", "status": "ready to collect"}}


class BookIn(Node):
    """Books a bike in for repair."""

    type = "book_in"
    display = NodeDisplay(title="Book a bike in", category="Shop")
    task_messages = [
        "Ask which bike it is and what is wrong with it, then call book_in. "
        "Repairs take {{ settings.turnaround_days }} days."
    ]
    start_over = transition("start_over", "The caller wants something else after all.")

    class Settings(NodeSettings):
        """How long a repair takes."""

        turnaround_days: int = setting(3, title="Days a repair takes", min=1)

    @function(
        edge=True,
        label="booked",
        save={"bike": "The bike as the caller described it.", "ready_in": "Days until collection."},
    )
    async def book_in(flow_manager: Any, settings: Settings, bike: str, problem: str):
        """Book the bike in.

        Args:
            bike: The bike, as the caller describes it.
            problem: What is wrong with it.
        """
        return {"bike": bike, "problem": problem, "ready_in": settings.turnaround_days}


class Repair(BaseModel):
    """The repair record returned by the shop."""

    model_config = ConfigDict(extra="forbid")
    bike: str = Field(description="The bike left for repair.")
    status: str = Field(description="How the repair is going.")


class LookUpRepair(Node):
    """Looks up the caller's repair by the number they are ringing from."""

    type = "look_up_repair"
    display = NodeDisplay(title="Look up a repair", category="Shop")
    # The LLM takes no turn here: the node's own code moves the call on as it arrives.
    respond_immediately = False
    found = outcome(
        "found", save=Result("repair", description="The caller's repair.", schema=Repair)
    )
    not_found = outcome("not_found", label="not found")

    @on_enter
    @state_access(reads=["caller_phone"])
    async def look_up(flow_manager: Any, node: FlowNode):
        """Find the caller's repair, and leave by whether there is one."""
        repair = REPAIRS.get(flow_manager.state["caller_phone"])
        if repair is None:
            await flow_manager.take_exit("not_found", node=node)
        else:
            await flow_manager.take_exit("found", repair, node=node)


REGISTRY = NodeRegistry(
    node_types=[BookIn, LookUpRepair],
    inputs={
        "shop": "The shop's name",
        "caller_phone": "The number the caller is ringing from",
    },
)
