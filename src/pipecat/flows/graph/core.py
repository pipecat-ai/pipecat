#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The node types every registry has.

``start``, ``subflow`` and ``return`` aren't Flows nodes: they shape how a
graph's wires export (see :func:`~pipecat.flows.graph.export_flow_config`).
``node``, ``task``, ``end`` and ``go_to_flow`` are Flows nodes.

An application changes one by registering a subclass with the same ``type``,
such as a ``task`` whose role has a default::

    class Task(TaskNode):
        '''A task for the LLM, as the bike shop's agent.'''

        class Settings(TaskNode.Settings):
            role: str = setting("You answer the phone for a bike shop.")
"""

from typing import Annotated, Any, Literal, Self, cast

from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from pipecat.flows import FlowConfig, FlowError, FlowNode
from pipecat.flows.graph.node import (
    Node,
    NodeDisplay,
    NodeSettings,
    Transition,
    _problems,
    _role_message_setting,
    _task_messages_setting,
    on_enter,
    outcome,
    setting,
)


class StartNode(Node):
    """Where a graph starts: its ``next`` exit leads to the flow's first node."""

    type = "start"
    kind = "entry"
    display = NodeDisplay(title="Start", category="Flow")


class FlowConfigNode(Node):
    """A Flows node whose every field is a setting, as a ``FlowConfig`` writes it.

    Each of its ``functions`` names a registry function, with the exits its
    declaration gives, or is a transition written in the node: an exit that
    must be wired. Another node type's ``list[FlowConfigNode.Settings.Function]``
    setting adds functions the same way.
    """

    type = "node"
    display = NodeDisplay(title="Flows node", category="Flow")
    # Its prompts are settings it declares itself, with every other field.
    _prompts_as_settings = False

    class Settings(NodeSettings):
        """What a ``node`` node says, offers and does, in Flows' words."""

        class Function(BaseModel):
            """A function a ``node`` node offers, as Flows' ``FlowConfig.Function``.

            Parameters:
                name: A registry function's name, or a transition's, which is
                    also its exit's id.
                transition_only: Whether it is a transition, moving the call on
                    with no code.
                description: A transition's description for the LLM. A
                    registry function describes itself.
            """

            model_config = ConfigDict(extra="forbid")

            name: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
            transition_only: bool = False
            description: str | None = None

            @model_validator(mode="after")
            def _check_shape(self) -> Self:
                # Flows' rule: a transition has a description, a function in code none.
                target = self.name if self.transition_only else None
                try:
                    FlowConfig.Function.model_validate(
                        {**self.model_dump(), "transition_to": target}
                    )
                except ValidationError as error:
                    raise ValueError(_problems(error.errors())) from None
                return self

        task_messages: list[FlowConfig.Message] = _task_messages_setting([])
        role_message: str | None = _role_message_setting(None)
        functions: list[Function] = setting(
            [],
            title="Functions",
            description="What the LLM can call here: the bot's functions by name, and "
            "transitions written here, each an exit to wire.",
        )
        pre_actions: list[FlowConfig.Action] = setting(
            [], title="Pre-actions", description="Run as the call arrives, before the LLM."
        )
        post_actions: list[FlowConfig.Action] = setting(
            [], title="Post-actions", description="Run after the LLM has responded."
        )
        respond_immediately: bool = setting(
            True,
            title="Respond immediately",
            description="Whether the LLM responds as soon as the call arrives.",
        )
        context_strategy: Literal["append", "reset"] | None = setting(
            None,
            title="Context strategy",
            description="How the LLM's context is updated as the call arrives. Left empty, "
            "the flow manager's.",
        )

    @classmethod
    def _flows_fields(cls, settings: NodeSettings) -> dict[str, Any]:
        given = cast(FlowConfigNode.Settings, settings)
        return {
            "task_messages": [message.model_dump() for message in given.task_messages],
            "role_message": given.role_message or None,
            "pre_actions": [a.model_dump(exclude_unset=True) for a in given.pre_actions],
            "post_actions": [a.model_dump(exclude_unset=True) for a in given.post_actions],
            "respond_immediately": given.respond_immediately,
            "context_strategy": given.context_strategy,
        }


class TaskNode(Node):
    """A task for the LLM, and the transitions out of it.

    Each transition is a function the LLM calls when its description fits,
    and an exit to wire. A role lasts until another node sets one, so a
    flow's first task says who the agent is and later tasks leave it empty.
    """

    type = "task"
    display = NodeDisplay(title="Task", category="Flow")
    # Its prompts are its task and role settings, filled in.
    _prompts_as_settings = False
    role_message = "{{ settings.role }}"
    task_messages = ["{{ settings.task }}"]

    class Settings(NodeSettings):
        """What a ``task`` node asks of the LLM, and the ways on."""

        task: str = setting(
            title="Task",
            description="What the LLM should do at the node. Name each transition it can call.",
        )
        role: str = setting(
            "",
            title="Role",
            description="Who the agent is and how it speaks, from this node on. Left empty, "
            "the LLM keeps the role it has.",
        )
        transitions: list[Transition] = setting(
            [],
            title="Transitions",
            description="The ways on: each a function the LLM calls when its description "
            "fits, and an exit to wire.",
        )


class EndNode(Node):
    """Says a last line, then ends the conversation."""

    type = "end"
    display = NodeDisplay(title="End", category="Flow")
    # Its prompt is its text setting, filled in.
    _prompts_as_settings = False
    task_messages = ["Say this and nothing else: {{ settings.text }}"]
    post_actions = [{"type": "end_conversation"}]

    class Settings(NodeSettings):
        """The last line."""

        text: str = setting(title="What to say", description="The last line, said as written.")


class ReturnNode(Node):
    """Hands the call back from a subflow, to where the node running it wires ``return``."""

    type = "return"
    kind = "boundary"
    display = NodeDisplay(title="Return", category="Flow")


class SubflowNode(Node):
    """Runs a subflow from its graph's start.

    The call leaves by ``return`` when the subflow reaches a ``return`` node,
    so ``return`` must be wired when the subflow's graph has one. A subflow
    run from several nodes returns to each one's wire.
    """

    type = "subflow"
    kind = "subflow"
    display = NodeDisplay(title="Subflow", category="Flow")

    class Settings(NodeSettings):
        """Which subflow the node runs."""

        subflow: str = setting(title="Subflow", description="The key of the subflow's graph.")


class GoToFlowNode(Node):
    """Moves the call to another flow, entering it at its first node.

    As the call arrives, the node asks :meth:`FlowManager.set_flow
    <pipecat.flows.FlowManager.set_flow>` for the flow by its id in the
    manager's ``flows``; the move is made right after the entry, and the
    call's state goes with it. If ``set_flow`` refuses, the node leaves by
    ``unreachable`` instead. A move accepted but not made, such as one whose
    node fails to enter, is logged by Flows and leaves the call here with no
    LLM turn.
    """

    type = "go_to_flow"
    display = NodeDisplay(title="Go to flow", category="Flow")
    task_messages = []
    # No LLM turn: the node moves the call on as it arrives.
    respond_immediately = False
    unreachable = outcome("unreachable", label="can't get there")

    class Settings(NodeSettings):
        """Which flow the call goes to."""

        flow: Annotated[str, Field(min_length=1)] = setting(
            title="Flow", description="The id of the flow the call goes to."
        )

    @on_enter
    async def go(flow_manager: Any, node: FlowNode, settings: Settings) -> None:
        """Move the call to the node's flow, or out by ``unreachable``."""
        try:
            await flow_manager.set_flow(settings.flow)
        except FlowError as error:
            logger.warning(f"{node.name}: can't go to flow '{settings.flow}': {error}")
            await flow_manager.take_exit("unreachable", node=node)
