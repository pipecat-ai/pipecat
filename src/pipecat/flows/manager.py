#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Core conversation flow management system.

This module provides the FlowManager class which orchestrates
conversations across different LLM providers. It supports:

- Flows with runtime-determined transitions
- State management and transitions
- Function registration and execution
- Action handling
- Cross-provider compatibility

The flow manager coordinates all aspects of a conversation, including:

- LLM context management
- Function registration
- State transitions
- Action execution
- Error handling
"""

import asyncio
import inspect
import json
import re
from collections.abc import Awaitable, Callable, Coroutine, Mapping
from dataclasses import dataclass
from typing import Any, cast

from loguru import logger

import pipecat.processors.frameworks.rtvi.models as RTVI
from pipecat.adapters.llm.schemas.direct_function import tool_options
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.flows.actions import (
    _ENTERING,
    _FUNCTION_ACTION,
    ActionError,
    ActionManager,
    _FunctionActionRun,
)
from pipecat.flows.adapters import LLMAdapter
from pipecat.flows.exceptions import (
    FlowError,
    FlowInitializationError,
    FlowTransitionError,
    InvalidFunctionError,
)
from pipecat.flows.flow import Flow, _save
from pipecat.flows.types import (
    NO_RESPONSE,
    TRANSITION_IN_YAML,
    ActionConfig,
    ConsolidatedFunctionResult,
    ContextStrategy,
    ContextStrategyConfig,
    ExitConfig,
    FlowArgs,
    FlowFunctionHandler,
    FlowNode,
    FlowsDirectFunction,
    FlowsDirectFunctionWrapper,
    FlowsFunctionSchema,
    FunctionHandler,
    LegacyFunctionHandler,
    NodeConfig,
    NodeEntered,
    ZeroArgFunctionHandler,
    _wrap_hook,
    get_or_generate_node_name,
)
from pipecat.frames.frames import (
    Frame,
    FunctionCallResultProperties,
    LLMMessagesAppendFrame,
    LLMMessagesUpdateFrame,
    LLMRunFrame,
    LLMSetToolsFrame,
    LLMUpdateSettingsFrame,
)
from pipecat.pipeline.llm_switcher import LLMSwitcher
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import NOT_GIVEN, LLMContext, NotGiven
from pipecat.processors.aggregators.llm_response_universal import LLMAssistantAggregator
from pipecat.processors.frameworks.rtvi.frames import RTVIFlowNodeEnteredFrame
from pipecat.services.llm_service import FunctionCallParams, LLMService
from pipecat.services.settings import LLMSettings
from pipecat.transports.base_transport import BaseTransport
from pipecat.utils.base_object import BaseObject
from pipecat.utils.deprecation import deprecated, warn_deprecated

# A ``{{ key }}`` or ``{{ key.sub.key }}`` placeholder in a node's prompt text.
# Only identifiers and dots are accepted, so prose braces are left alone. A
# leading backslash escapes it: ``\{{ key }}`` renders as ``{{ key }}``.
_PLACEHOLDER = re.compile(
    r"(\\?)\{\{\s*([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)\s*\}\}"
)


def _function_name(function: FlowsFunctionSchema | FlowsDirectFunction) -> str:
    """The name the LLM is offered ``function`` under."""
    if isinstance(function, FlowsFunctionSchema):
        return function.name
    return getattr(function, "__name__", repr(function))


def _flow_name(flow: Flow) -> str:
    """``flow`` as the log and errors name it."""
    return f"flow '{flow.config.id}'" if flow.config.id else "the flow"


def _missing_inputs(flow: Flow, state: Mapping[str, Any], given: Mapping[str, Any] | None) -> str:
    """The keys ``flow``'s inputs name that neither ``state`` nor ``given`` has, listed."""
    given = given or {}
    return ", ".join(repr(k) for k in flow.config.inputs if k not in state and k not in given)


def _as_json_object(value: Mapping[str, Any] | None, field: str, node: str) -> dict | None:
    """``value`` as a client receives it, or None when it isn't a JSON object."""
    if value is None:
        return None
    try:
        sent = json.loads(json.dumps(value))
    except (TypeError, ValueError):
        sent = None
    if not isinstance(sent, dict):
        logger.warning(
            f"Node '{node}': {field} is not a JSON object, so it is left out of the RTVI message"
        )
        return None
    return sent


@dataclass(frozen=True, eq=False)
class _Visit:
    """One entry into a node, as the FlowNode handed out for it records it.

    Parameters:
        exits: The node's exits.
        run: The manager's run of a flow that the entry was made in.
    """

    exits: Mapping[str, ExitConfig]
    run: object


def _visit_of(node: FlowNode) -> _Visit | None:
    """The entry ``node`` was handed out for, or None for a node made by hand."""
    visit = node._visit
    return visit if isinstance(visit, _Visit) else None


@dataclass(eq=False)
class _ExitTaken:
    """An exit a node's code took.

    Parameters:
        name: The exit's name.
        node: The node whose exit it is, as its code was handed it.
        config: The exit.
        result: What the exit was taken with.
    """

    name: str
    node: FlowNode
    config: ExitConfig
    result: Any

    @property
    def later(self) -> bool:
        """Whether the exit can be taken once the flow has left its node."""
        return self.config.get("later", False)

    def save(self, state: dict[str, Any]) -> None:
        """Keep in ``state`` what the exit saves from its result."""
        _save(state, self.result, self.config.get("save", []), self.config.get("save_as"))


@dataclass(eq=False)
class _NodeChange:
    """A move to a node.

    Parameters:
        node_id: Name of the node to enter.
        config: Configuration of the node to enter.
        via: Name of the function whose call asked for the move, if any.
        leaving: For a move a function asked for, the node the flow was at
            when the function returned.
        visit: For a move a function asked for, that visit to ``leaving``.
            The move is dropped unless the flow is still on it when the move
            is made, so a later visit to the same node doesn't take it.
        exit: For a move by an exit, the exit taken.
        flow: For a move to another flow, the flow.
        accepted: Whether a move by an exit or to another flow was accepted
            before being made. An accepted exit has already saved, and an
            accepted move not made is reported as dropped.
        action: For a move a ``function`` action's handler asked for, the
            handler's run. A waiting move waits for it to end.
        made: Whether its node was entered. An error after that doesn't undo
            the move.
    """

    node_id: str
    config: NodeConfig
    via: str | None = None
    leaving: str | None = None
    visit: object | None = None
    exit: _ExitTaken | None = None
    flow: Flow | None = None
    accepted: bool = False
    action: _FunctionActionRun | None = None
    made: bool = False


@dataclass(eq=False)
class _NodeEntry:
    """A node change in progress: a node being entered, then each change kept meanwhile.

    Parameters:
        initial: Whether initialize() asked for it. If its first node isn't
            entered, the manager is uninitialized again.
        next_node: The change to make once the node being entered is.
        entered: Whether the first node of the change has been entered.
        llm_run_skipped: Whether the node entered last gave up its LLM run
            for ``next_node``.
        passes: How many nodes in a row were entered without an LLM run.
        node: The node being entered, as its code is handed it, once it is
            built. For the code entering it, the flow is at this node.
    """

    initial: bool = False
    next_node: _NodeChange | None = None
    entered: bool = False
    llm_run_skipped: bool = False
    passes: int = 0
    node: FlowNode | None = None


# Nodes a node change may enter in a row without an LLM run before it counts as a loop.
_MAX_PASSES = 32


class FlowManager(BaseObject):
    r"""Manages conversation flows.

    The FlowManager orchestrates conversation flows by managing state transitions,
    function registration, and message handling across different LLM providers,
    with comprehensive action handling and error management.

    The manager coordinates all aspects of a conversation including LLM context
    management, function registration, state transitions, and action execution.

    A node with ``render_placeholders`` set may refer to ``state`` with
    ``{{ key }}`` placeholders, in ``role_message``, ``task_messages`` content,
    and ``tts_say`` text. They are filled in each time the node is entered, so
    a value a handler stored earlier in the conversation can appear in a later
    prompt, including after a context reset. ``{{ order.size }}`` walks into a
    stored mapping, a key that is missing raises
    :class:`~pipecat.flows.FlowError` on entry, and ``\{{ key }}`` is left as
    the literal ``{{ key }}``. :class:`~pipecat.flows.Flow` sets
    ``render_placeholders`` on the nodes it builds. Any other node is sent as
    written, so text a handler builds from caller or LLM input is never read as
    a placeholder.

    A function that returns a next node moves the flow there once its result
    is in the context and every other function call in progress has ended or
    been cancelled. A result that lands while the move waits doesn't run the
    LLM at the node being left; one that landed before has run it already,
    and a call that times out asks for a run as it is cancelled, made as well
    as the new node's.

    Node changes are made one at a time. One asked for while a node is being
    entered, a function's move included, waits for that entry, post-actions
    included; one the code entering the node asks for is made right after it
    (see :meth:`set_node_from_config`). A function's move is dropped if the
    flow has left the function's node by then.

    A manager runs the :class:`~pipecat.flows.Flow` given to
    :meth:`initialize` or :meth:`set_flow`, offering its global functions
    too, in place of any of the manager's own of the same name.

    A node's ``on_enter`` and ``on_leave`` hooks are
    ``async def hook(flow_manager, ...)``, handed their node through
    parameters annotated :class:`~pipecat.flows.FlowNode` or with a
    :class:`~pipecat.flows.NodeData` subclass; any other parameter needs a
    default. ``on_leave`` runs once the next node is validated, rendered and
    its actions registered, before its pre-actions; ``on_enter`` runs once
    the node is current and its context and tools are queued, before the
    ``on_node_entered`` handlers. Re-entering the current node runs both. A
    hook that raises is logged and the entry carries on. If the entry fails
    after ``on_leave`` ran, the flow stays at that node and runs it again
    when it does leave. Nothing runs ``on_leave`` when the call ends.

    The entry waits for its hooks, so they must be quick and start a task for
    slow work. A task started during an entry counts as part of it until the
    entry ends, so start background work that may change the node later in a
    fresh :class:`contextvars.Context`::

        flow_manager.worker.create_task(watch(flow_manager), context=contextvars.Context())

    A node's ``exits`` are taken by its own code with :meth:`take_exit`,
    which says when the move is made.

    Event handlers available:

    - on_node_entered: Called each time the flow enters a node, including the
      first node and a node it re-enters, with a
      :class:`~pipecat.flows.NodeEntered`. Handlers run in order before the
      node's LLM response starts, so they must be fast; create a task for
      slow work.
    - on_exit_dropped: Called when an exit :meth:`take_exit` accepted is not
      taken after all, with the exit's node as its code was handed it, its
      name and its result. What it saved stays in :attr:`state`. A node change
      a handler asks for waits for the one that dropped the exit.

    Example::

        @flow_manager.event_handler("on_node_entered")
        async def on_node_entered(flow_manager, entered: NodeEntered):
            ...

        @flow_manager.event_handler("on_exit_dropped")
        async def on_exit_dropped(flow_manager, node: FlowNode, name: str, result: Any):
            ...

    An RTVI client is told about each node too, so it can follow the
    conversation through the flow. On entering a node the manager sends an
    RTVI ``flow-node-entered`` message whose data is::

        {
            "node": "booking.find_slot",
            "previous_node": "start",
            "function": "begin",
            "metadata": {"step": 2},
            "function_metadata": {"exit": "chosen"},
            "parent": "booking"
        }

    The fields are those of :class:`~pipecat.flows.NodeEntered`; ``node`` is
    always present, and a field with no value is left out. The message is sent
    to RTVI clients of protocol 2.4.0 or later, and to any client before it
    sends ``client-ready``, so keep anything the end user should not see out of
    node names, function names and metadata. Metadata that is
    not a JSON object is left out of the message, with a warning;
    ``on_node_entered`` handlers still receive it.
    """

    def __init__(
        self,
        *,
        llm: LLMService | LLMSwitcher,
        context_aggregator: Any,
        worker: PipelineWorker | None = None,
        task: PipelineWorker | None = None,
        context_strategy: ContextStrategyConfig | None = None,
        transport: BaseTransport | None = None,
        global_functions: list[FlowsFunctionSchema | FlowsDirectFunction] | None = None,
        flows: Mapping[str, Flow] | Callable[[str], Flow | Awaitable[Flow]] | None = None,
    ):
        """Initialize the flow manager.

        Args:
            llm: LLM service or LLMSwitcher.
            context_aggregator: Context aggregator for updating user context.
            worker: PipelineWorker instance for queueing frames.
            task: PipelineWorker instance for queueing frames.

                .. deprecated:: 1.5.0
                    Use ``worker`` instead. Will be removed in 2.0.0.

            context_strategy: Context strategy configuration for managing conversation
                context during transitions.
            transport: Transport instance for communication.
            global_functions: Optional list of FlowsFunctionSchemas or FlowsDirectFunctions
                that will be available at every node. These functions are registered once
                during initialization and automatically included alongside node-specific
                functions. A :class:`~pipecat.flows.Flow` the manager runs adds its own,
                in place of any of these of the same name.
            flows: How :meth:`set_flow` gets a flow by its id: a mapping of ids to
                flows, or a function, sync or async, that takes an id and returns
                the flow, or None if it has none.
        """
        super().__init__()

        if worker is not None and task is not None:
            raise ValueError("Pass either 'worker' or 'task' (deprecated), not both.")
        if task is not None:
            warn_deprecated(
                "`FlowManager(task=...)` is deprecated since 1.5.0 and will be removed "
                "in 2.0.0. Use `worker` instead.",
                stacklevel=2,
            )
            worker = task
        if worker is None:
            raise ValueError("FlowManager requires a 'worker' (PipelineWorker).")

        self._worker = worker
        self._llm = llm
        self._action_manager = ActionManager(worker, flow_manager=self)
        self._adapter = LLMAdapter()
        self._initialized = False
        self._context_aggregator = context_aggregator
        self._pending_transition: _NodeChange | None = None
        # Handlers running now, which the assistant aggregator may not have heard of yet.
        self._calls_running = 0
        self._context_strategy = context_strategy or ContextStrategyConfig(
            strategy=ContextStrategy.APPEND
        )
        self._transport = transport
        self._global_functions = global_functions or []
        self._flow: Flow | None = None
        self._flows = flows
        # The run nodes are entered in, started by initialize and set_flow; a ``later``
        # exit can't be taken in another.
        self._run = object()
        # Started by set_flow; a function offered in an earlier run can't move the flow.
        self._flow_run = object()

        self._state: dict[str, Any] = {}  # Internal state storage
        self._current_functions: set[str] = set()  # Track registered functions
        self._current_function_metadata: dict[str, dict[str, Any]] = {}
        self._current_node: str | None = None
        # A new object for each node entered, so a visit is told from a later one.
        self._visit: object | None = None
        # The current node as its code was handed it, and its on_leave hooks.
        self._here: FlowNode | None = None
        self._leave_hooks: list[Callable[..., Awaitable[Any]]] = []

        # Node changes are made one at a time; see _change_node.
        self._node_change_lock = asyncio.Lock()
        self._entry: _NodeEntry | None = None
        self._node_change_tasks: set[asyncio.Task] = set()
        # Set as the worker's on_pipeline_finished handlers run; see _pipeline_finished.
        self._pipeline_ended = False

        self._showed_deprecation_warning_for_role_messages = False
        self._showed_deprecation_warning_for_reset_with_summary = False
        self._showed_deprecation_warning_for_zero_arg_handler = False
        self._showed_deprecation_warning_for_legacy_handler = False

        self._register_event_handler("on_node_entered", sync=True)
        self._register_event_handler("on_exit_dropped")

        # A cancelled function call reports no result, so only the assistant
        # aggregator can say that the calls a transition waits for have ended.
        assistant = context_aggregator.assistant() if context_aggregator else None
        if isinstance(assistant, LLMAssistantAggregator):
            assistant.add_event_handler(
                "on_function_calls_settled", self._on_function_calls_settled
            )
        worker.event_handler("on_pipeline_finished")(self._on_pipeline_finished)

    @property
    def state(self) -> dict[str, Any]:
        """Access the shared state dictionary across nodes.

        This property provides access to a persistent dictionary that maintains
        data across node transitions. It can be used to store and retrieve
        conversation state, user preferences, or any other data that needs
        to persist throughout the flow.

        Returns:
            Dict[str, Any]: The shared state dictionary that can be used for
                reading and writing state data.

        Examples:
            Setting state::

                flow_manager.state["user_name"] = "Alice"
                flow_manager.state["age"] = 25

            Getting state::

                name = flow_manager.state.get("user_name", "Unknown")
                age = flow_manager.state["age"]

            Checking for state::

                if "user_preferences" in flow_manager.state:
                    preferences = flow_manager.state["user_preferences"]
        """
        return self._state

    @property
    def transport(self) -> BaseTransport | None:
        """Access the transport instance used for communication.

        This property provides access to the transport instance that handles
        communication with the client (e.g., DailyTransport for Daily rooms).
        The transport can be used to interact with participants, manage
        audio/video settings, or access platform-specific features.

        Returns:
            Optional[BaseTransport]: The transport instance if provided during
                initialization, None otherwise.

        Examples:
            Accessing transport in action handlers::

                async def mute_participant(action: dict, flow_manager: FlowManager):
                    transport = flow_manager.transport
                    if transport and hasattr(transport, 'update_participant'):
                        await transport.update_participant(participant_id, {"canSnd": False})

            Working with Daily transport features::

                async def get_room_info(action: dict, flow_manager: FlowManager):
                    transport = flow_manager.transport
                    if isinstance(transport, DailyTransport):
                        participants = transport.participants()
                        return {"participant_count": len(participants)}
        """
        return self._transport

    @property
    def current_node(self) -> str | None:
        """Access the identifier of the currently active conversation node.

        This property provides access to the current node name/identifier in the
        conversation flow. It can be used to make decisions based on the current
        state of the conversation, implement conditional logic, or for debugging
        and logging purposes.

        Returns:
            Optional[str]: The identifier of the current node if a node is active,
                None if no node has been set or before initialization.

        Examples:
            Conditional logic based on current node::

                async def participant_joined(action: dict, flow_manager: FlowManager):
                    current = flow_manager.current_node
                    if current == "transferring_to_human_agent":
                        await start_human_agent_interaction(flow_manager)
                    elif current == "collecting_payment":
                        await setup_secure_session(flow_manager)

            Logging and debugging::

                async def log_conversation_state(action: dict, flow_manager: FlowManager):
                    node = flow_manager.current_node
                    logger.info(f"Current conversation node: {node}")
                    return {"current_node": node}
        """
        return self._current_node

    @property
    def flow(self) -> Flow | None:
        """The :class:`~pipecat.flows.Flow` the manager runs.

        The flow given to :meth:`initialize` or last moved to with
        :meth:`set_flow`. :meth:`set_node_from_config` doesn't change it.

        Returns:
            The flow, or None when the manager was initialized without one.
        """
        return self._flow

    @property
    def settling(self) -> bool:
        """Whether a function call is in progress, or a node change waits for one.

        Meanwhile, a message appended without running the LLM is heard in the
        run the results or the node change bring; one that runs the LLM runs
        it before the results are in.

        Returns:
            True while a function call is in progress or a node change waits
            for one.
        """
        return self._function_calls_in_progress() or self._pending_transition is not None

    @property
    def initialized(self) -> bool:
        """Whether :meth:`initialize` has been called.

        Already True while the initial node is being entered, so the code
        entering it can set nodes, and False again if that entry fails.

        Returns:
            True once :meth:`initialize` has been called, unless entering its
            initial node failed.
        """
        return self._initialized

    @property
    def worker(self) -> PipelineWorker:
        """Access the pipeline worker instance for frame queueing.

        This property provides access to the PipelineWorker instance used by the
        FlowManager. The worker can be used to queue custom frames directly into
        the pipeline, enabling advanced flow control and custom frame injection.

        Returns:
            The pipeline worker instance used for frame processing and queueing
            operations.

        Examples:
            Queueing frames in handlers::

                async def send_custom_notification(action: dict, flow_manager: FlowManager):
                    from pipecat.frames.frames import TTSUpdateSettingsFrame

                    # Queue a TTS settings update frame
                    await flow_manager.worker.queue_frame(
                        TTSUpdateSettingsFrame(settings={"voice": "your-new-voice-id"})
                    )
        """
        return self._worker

    @property
    @deprecated(
        "`FlowManager.task` is deprecated since 1.5.0 and will be removed in 2.0.0. "
        "Use `FlowManager.worker` instead."
    )
    def task(self) -> PipelineWorker:
        """Access the pipeline worker instance for frame queueing.

        .. deprecated:: 1.5.0
            Use :attr:`worker` instead. Will be removed in 2.0.0.

        Returns:
            The pipeline worker instance used for frame processing and queueing
            operations.
        """
        return self._worker

    async def initialize(
        self,
        initial_node: NodeConfig | Flow | None = None,
        *,
        state: Mapping[str, Any] | None = None,
    ) -> None:
        """Initialize the flow manager.

        Given a :class:`~pipecat.flows.Flow`, the manager runs it, entering
        its initial node once it has checked that :attr:`state`, with
        ``state`` added, has every key the flow's ``inputs`` name. While it
        runs a flow, an action runs with a handler registered in code for its
        type (see :meth:`register_action`), or else with the one its own config
        gives, so no node lends its handler to another. A manager
        is initialized once: calling again logs a warning and changes nothing,
        or raises if given a flow; :meth:`set_flow` moves to another flow.

        Args:
            initial_node: The flow to run, or the configuration of the node
                to start at, entered at once.
            state: Values to add to :attr:`state` before the first node is
                entered.

        Raises:
            ~pipecat.flows.FlowInitializationError: If the flow's inputs are
                not in state, which changes nothing, or the manager is already
                initialized and given a flow. Also if entering the initial node
                fails, leaving the manager uninitialized and running no flow,
                with ``state`` added; or if a node change asked for during that
                entry fails, leaving it initialized at the initial node. Also,
                changing nothing, if the pipeline has finished.

        Examples:
            Initialize with an initial node::

                flow_manager = FlowManager(
                    ... # Initialization parameters
                )
                await flow_manager.initialize(create_initial_node())

            Initialize without an initial node (set later via set_node_from_config)::

                flow_manager = FlowManager(
                    ... # Initialization parameters
                )
                await flow_manager.initialize()

            Run a flow::

                flow = Flow(FlowConfig.from_file("flow.yaml"), handlers=handlers)
                await flow_manager.initialize(flow, state={"caller_name": caller_name})
        """
        if self._pipeline_finished:
            raise FlowInitializationError("Can't initialize: the pipeline has finished")
        flow = initial_node if isinstance(initial_node, Flow) else None
        if self._initialized:
            if flow is not None:
                raise FlowInitializationError(
                    f"{self.__class__.__name__} already initialized; move it to another flow "
                    "with set_flow()"
                )
            logger.warning(f"{self.__class__.__name__} already initialized")
            return
        if flow is not None and (missing := _missing_inputs(flow, self._state, state)):
            raise FlowInitializationError(f"Can't start {_flow_name(flow)}: state has no {missing}")
        node = flow.initial_node if flow is not None else cast(NodeConfig | None, initial_node)

        try:
            if state:
                self._state.update(state)
            # Set initial node if provided (otherwise initial node
            # will be set later via set_node_from_config())
            change = _NodeChange(get_or_generate_node_name(node), node) if node else None
            self._initialized = True
            logger.debug(f"Initialized {self.__class__.__name__}")
            self._flow = flow
            self._run = object()
            if change is not None:
                logger.debug(f"Setting initial node: {change.node_id}")
                # If the node isn't entered, the entry makes the manager uninitialized
                # again, even once this call is cancelled.
                await self._change_node(change, entry=_NodeEntry(initial=True))

        except Exception as e:
            raise FlowInitializationError(f"Failed to initialize flow: {str(e)}") from e

    def get_current_context(self) -> list[dict]:
        """Get the current conversation context.

        Returns:
            List of messages in the current context, including system messages,
            user messages, and assistant responses.

        Raises:
            ~pipecat.flows.FlowError: If context aggregator is not available.
        """
        if not self._context_aggregator:
            raise FlowError("No context aggregator available")

        context = self._context_aggregator.user()._context

        return context.get_messages()

    def register_action(self, action_type: str, handler: Callable) -> None:
        """Register a handler for a specific action type.

        Args:
            action_type: String identifier for the action (e.g., "tts_say").
            handler: Async or sync function that handles the action.

        Example::

            async def custom_notification(action: dict):
                text = action.get("text", "")
                await notify_user(text)

            flow_manager.register_action("notify", custom_notification)
        """
        self._action_manager._register_action(action_type, handler)

    def _register_action_from_config(self, action: ActionConfig, *, flow: bool = False) -> None:
        """Register an action handler from action configuration.

        Args:
            action: Action configuration dictionary containing type and optional handler.
            flow: Whether the manager runs a Flow or is moving to one, whose
                actions run with their own handlers: then nothing is registered.

        Raises:
            ~pipecat.flows.ActionError: If action type is not registered and no valid handler provided.
        """
        action_type = action.get("type")
        handler = action.get("handler")
        if flow:
            if action_type and self._action_manager._handler(action, flow=True) is None:
                raise ActionError(
                    f"Action '{action_type}' not registered. "
                    "Provide handler in action config or register manually."
                )
            return

        # Register action if not already registered
        if action_type and action_type not in self._action_manager._action_handlers:
            # Register handler if provided
            if handler and callable(handler):
                self.register_action(action_type, handler)
                self._action_manager._config_action_types.add(action_type)
                logger.debug(f"Registered action handler from config: {action_type}")
            else:
                raise ActionError(
                    f"Action '{action_type}' not registered. "
                    "Provide handler in action config or register manually."
                )

    async def _call_handler(
        self, handler: FunctionHandler, args: FlowArgs
    ) -> Any | ConsolidatedFunctionResult:
        """Call handler with appropriate parameters based on its signature.

        Detects whether the handler can accept a flow_manager parameter and
        calls it accordingly to maintain backward compatibility with legacy handlers.

        Args:
            handler: The function handler to call (either legacy or modern format).
            args: Arguments dictionary from the function call.

        Returns:
            The result returned by the handler.
        """
        # Get the function signature
        sig = inspect.signature(handler)

        # Calculate effective parameter count
        effective_param_count = len(sig.parameters)

        # Handle different function signatures. inspect.signature has already
        # proven the shape, so each cast narrows the union to the branch we know
        # we're in.
        if effective_param_count == 0:
            if not self._showed_deprecation_warning_for_zero_arg_handler:
                self._showed_deprecation_warning_for_zero_arg_handler = True
                warn_deprecated(
                    "`async def handler()` is deprecated since 1.5.0 and will be "
                    "removed in 2.0.0. Use `async def handler(args: FlowArgs, "
                    "flow_manager: FlowManager)` instead.",
                    stacklevel=2,
                )
            return await cast(ZeroArgFunctionHandler, handler)()
        elif effective_param_count == 1:
            if not self._showed_deprecation_warning_for_legacy_handler:
                self._showed_deprecation_warning_for_legacy_handler = True
                warn_deprecated(
                    "`async def handler(args)` is deprecated since 1.5.0 and will be "
                    "removed in 2.0.0. Use `async def handler(args: FlowArgs, "
                    "flow_manager: FlowManager)` instead.",
                    stacklevel=2,
                )
            return await cast(LegacyFunctionHandler, handler)(args)
        else:
            return await cast(FlowFunctionHandler, handler)(args, self)

    async def _create_transition_func(
        self,
        name: str,
        handler: Callable | FlowsDirectFunctionWrapper,
        flow_node: FlowNode | None = None,
    ) -> Callable:
        """Create a transition function for the given name and handler.

        Args:
            name: Name of the function being registered.
            handler: Function to process the call: a Flows function handler or a
                direct-function wrapper.
            flow_node: The node the function is offered at, for a direct
                function that takes it.

        Returns:
            Async function that handles the tool invocation.
        """
        offered_in = self._flow_run

        def properties_while_transition_waits() -> FunctionCallResultProperties:
            return FunctionCallResultProperties(
                run_llm=False, on_context_updated=self._check_and_execute_transition
            )

        async def transition_func(params: FunctionCallParams) -> None:
            """Inner function that handles the actual tool invocation."""
            try:
                logger.debug(f"Function called: {name}")

                is_transition_only_function = False
                acknowledged_result = {"status": "acknowledged"}

                # Invoke the handler with the provided arguments
                self._calls_running += 1
                try:
                    if isinstance(handler, FlowsDirectFunctionWrapper):
                        handler_response = await handler.invoke(
                            params.arguments, self, node=flow_node
                        )
                    else:
                        # Convert Pipecat's Mapping to a fresh dict so handlers may
                        # mutate without touching Pipecat's internal state. (In 2.0.0
                        # FlowArgs is planned to widen to Mapping; this conversion
                        # can go away then.)
                        handler_response = await self._call_handler(handler, dict(params.arguments))
                finally:
                    self._calls_running -= 1
                # Support both "consolidated" handlers that return (result, next_node) and handlers
                # that return just the result.
                if isinstance(handler_response, tuple):
                    result, next_node = handler_response
                    if result is None:
                        result = acknowledged_result
                        is_transition_only_function = True
                else:
                    result = handler_response
                    next_node = None
                    # FlowsDirectFunctions should always be "consolidated" functions that return a tuple
                    if isinstance(handler, FlowsDirectFunctionWrapper):
                        raise InvalidFunctionError(
                            f"Direct function {name} expected to return a tuple (result, next_node) but got {type(result)}"
                        )

                logger.debug(
                    f"{'Transition-only function called for' if is_transition_only_function else 'Function handler completed for'} {name}"
                )

                if next_node is TRANSITION_IN_YAML:
                    raise InvalidFunctionError(
                        f"Function {name} returned TRANSITION_IN_YAML, but this node was not "
                        "built from a flow config, so nothing can decide the transition; "
                        "return a NodeConfig or None"
                    )

                is_no_response = next_node is NO_RESPONSE
                run_llm = not is_no_response
                if next_node and not is_no_response:
                    # Edge function: transition to the returned node.
                    node = cast(NodeConfig, next_node)
                    node_id = get_or_generate_node_name(node)
                    if offered_in is self._flow_run:
                        await self._wait(
                            _NodeChange(
                                node_id,
                                node,
                                via=name,
                                leaving=self._current_node,
                                visit=self._visit,
                            )
                        )
                    else:
                        # Offered in a flow the manager has left: like a dropped move, no LLM run.
                        logger.warning(
                            f"Not moving to node {node_id}: function {name} is of a flow the "
                            "manager has left"
                        )
                        run_llm = False
                if self._pending_transition:
                    properties = properties_while_transition_waits()
                else:
                    # Node function: stay on the current node.
                    properties = FunctionCallResultProperties(
                        run_llm=run_llm,
                        on_context_updated=None,
                    )

                await params.result_callback(result, properties=properties)

            except Exception as e:
                logger.error(f"Error in transition function {name}: {str(e)}")
                error_result = {"status": "error", "error": str(e)}
                if self._pending_transition:
                    await params.result_callback(
                        error_result, properties=properties_while_transition_waits()
                    )
                else:
                    await params.result_callback(error_result)

        return transition_func

    async def _on_function_calls_settled(self, aggregator: LLMAssistantAggregator) -> None:
        """Make the waiting transition in a task of its own.

        Entering a node waits for its actions, and the aggregator waits for its
        event handlers as the pipeline ends, so the entry can't run here.
        """
        if not self._pending_transition:
            return
        self._start_node_change(self._check_and_execute_transition(), "flow_transition")

    def _start_node_change(self, change: Coroutine[Any, Any, Any], name: str) -> None:
        """Make a node change in a task of the worker's, cancelled if the pipeline finishes."""
        task = self._worker.create_task(change, name)
        self._node_change_tasks.add(task)
        task.add_done_callback(self._node_change_tasks.discard)

    async def _on_pipeline_finished(self, worker: PipelineWorker, frame: Frame) -> None:
        """Cancel node changes still to be made, whose actions can no longer finish.

        Each is cancelled once, before any is awaited, so none waiting its turn
        starts and none is cancelled again while it cleans up. A change asked
        for later, as by an action the pipeline's end releases, isn't made.
        """
        self._pipeline_ended = True
        tasks = list(self._node_change_tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            _, pending = await asyncio.wait(tasks, timeout=1.0)
            for task in pending:
                logger.warning(f"{task.get_name()}: timed out waiting for task to cancel")

    @property
    def _pipeline_finished(self) -> bool:
        """Whether the pipeline has finished, so no node change is made.

        Either counts: the worker runs its ``on_pipeline_finished`` handlers
        before it says it has finished, and can finish without running them,
        as when its setup times out.
        """
        worker = self._worker
        return self._pipeline_ended or (
            isinstance(worker, PipelineWorker) and worker.has_finished()
        )

    def _function_calls_in_progress(self) -> bool:
        """Whether a Flows handler is running or the assistant aggregator has a call in progress."""
        return (
            self._calls_running > 0
            or self._context_aggregator.assistant().has_function_calls_in_progress
        )

    async def _check_and_execute_transition(self) -> None:
        """Make the waiting transition if no function call, or action it waits for, is in progress.

        Nothing is awaited between the check and taking the transition, so
        however many callers race, it is made once.
        """
        change = self._pending_transition
        if (
            change is None
            or self._function_calls_in_progress()
            or change.action in self._action_manager._function_action_runs
        ):
            return
        self._pending_transition = None
        await self._execute_transition(change)

    async def _execute_transition(self, change: _NodeChange) -> None:
        """Execute the stored transition."""
        try:
            logger.debug(f"Transition to function-returned node: {change.node_id}")
            await self._change_node(change)
        except Exception as e:
            logger.error(f"Error executing transition: {str(e)}")
            raise

    async def _create_function_schema(
        self, tool: FlowsFunctionSchema | FlowsDirectFunctionWrapper, flow_node: FlowNode
    ) -> FunctionSchema:
        """Build a FunctionSchema that carries the handler the LLM service will run.

        Flows wraps each tool's handler in a "transition function" that runs the
        tool's work and coordinates any node transition.

        Args:
            tool: The node's function, as a ``FlowsFunctionSchema`` or a wrapped
                direct function.
            flow_node: The node it is offered at.

        Returns:
            A ``FunctionSchema`` describing the tool and carrying its handler.
        """
        # For a direct function the wrapper itself is the handler; a
        # FlowsFunctionSchema carries its handler separately.
        handler = tool if isinstance(tool, FlowsDirectFunctionWrapper) else tool.handler
        # Stamp the resolved call options onto the handler so the LLM service
        # applies them when it registers the advertised tool. This is base
        # Pipecat's ``tool_options`` (not ``flows_tool_options``): the handler
        # rides on a base ``FunctionSchema``, and ``tool`` already carries Flows'
        # resolved option values.
        transition_func = tool_options(
            cancel_on_interruption=tool.cancel_on_interruption,
            timeout_secs=tool.timeout_secs,
        )(await self._create_transition_func(tool.name, handler, flow_node))
        base = tool.to_function_schema()
        return FunctionSchema(
            name=base.name,
            description=base.description,
            properties=base.properties,
            required=base.required,
            handler=transition_func,
        )

    async def set_node_from_config(self, node_config: NodeConfig) -> None:
        """Set up a new conversation node and transition to it.

        Used to manually transition between nodes in a flow. Cancelling the
        call doesn't stop the change; the pipeline finishing does.

        Node changes are made one at a time: a call made while another node is
        being entered waits for that entry, post-actions included, and returns
        once its own node is entered.

        A call from the code entering a node (a pre- or post-action, a hook, an
        ``on_node_entered`` handler, or a task one of them started) returns at
        once, before ``current_node`` changes, and the change is made right
        after that entry; the last one asked for wins, and an error entering
        its node is raised to whoever asked for the entry in progress. One
        asked for before the node's LLM run is queued replaces that run, which
        the node gets back if the change fails. After 32 nodes in a row are
        entered without an LLM run, the next kept change fails as a loop.

        A ``function`` action's handler never waits for the change it asks
        for, since entering a node waits for the handler's own action: a node
        being entered keeps it, or else it is made once the handler ends.

        Args:
            node_config: Configuration for the new node.

        Raises:
            ~pipecat.flows.FlowTransitionError: If manager not initialized.
            ~pipecat.flows.FlowError: If node setup fails.
        """
        await self._change_node(_NodeChange(get_or_generate_node_name(node_config), node_config))

    async def take_exit(
        self, name: str, result: Any = None, *, node: FlowNode | None = None
    ) -> bool:
        """Take one of a node's exits, as the node's own code decides.

        Keeps in :attr:`state` what the exit saves from ``result``, then moves
        to the exit's node (see :class:`~pipecat.flows.ExitConfig`).

        The exit is ``node``'s: a hook or function passes the node it was
        handed, and so does a task it started. Without ``node``, or with a
        hand-made :class:`~pipecat.flows.FlowNode` of its name, it is the node
        the flow is at; for the code entering a node (see
        :meth:`set_node_from_config`) that is the node being entered, so in an
        ``on_leave`` hook it is the next node.

        Each entry into a node hands out a node of its own, and an exit can be
        taken while the flow is at the entry ``node`` was handed out for. After
        that, only a ``later`` exit can be taken, while the flow is at a node
        with the same ``parent`` and the manager hasn't been initialized again
        or moved with :meth:`set_flow` since.

        When the move is made:

        - Taken by the code entering a node: right after that entry, as with
          :meth:`set_node_from_config`.
        - Taken while a function call is in progress, or by a ``function``
          action's handler with no node being entered: once the calls and the
          handler have ended, cancelled or not, if it can still be taken then.
          It replaces a waiting transition a function returned, and one
          returned later replaces it.
        - Otherwise: at once, after any node being entered; this method
          returns once the node is entered. Cancelling the call doesn't stop
          the move.

        An exit accepted and then not made, because another node change took
        its place or came first or its node failed to enter, is logged as a
        warning and reported to ``on_exit_dropped`` handlers; what it saved
        stays saved.

        Args:
            name: The exit's name.
            result: What the exit's ``save`` and ``save_as`` keep.
            node: The node whose exit it is, as its code was handed it.

        Returns:
            True if the move is made, or accepted and waiting its turn. False,
            with nothing saved, if the exit leads nowhere or can't be taken
            from where the flow is.

        Raises:
            ~pipecat.flows.FlowTransitionError: If the manager isn't
                initialized or the flow is at no node.
            ~pipecat.flows.FlowError: If the node has no exit called ``name``,
                or the move is made at once and its node fails to enter. An
                error once it is entered, as from a post-action, is logged:
                the move was made, and this returns True.

        Example::

            async def start_quote(flow_manager: FlowManager, node: FlowNode):
                async def quote():
                    price = await fetch_quote()
                    await flow_manager.take_exit("quoted", {"price": price}, node=node)

                flow_manager.worker.create_task(quote(), context=contextvars.Context())
        """
        if not self._initialized:
            raise FlowTransitionError(f"{self.__class__.__name__} must be initialized first")
        entry, function_action = self._asker()
        here = (entry.node if entry is not None else None) or self._here
        if here is None:
            raise FlowTransitionError(f"Can't take exit '{name}': the flow is at no node")
        if node is None or (_visit_of(node) is None and node.name == here.name):
            node = here
        visit = _visit_of(node)
        if visit is None:
            logger.debug(f"Not taking exit '{name}': the flow is not at node '{node.name}'")
            return False
        config = visit.exits.get(name)
        if config is None:
            raise FlowError(f"Node '{node.name}' has no exit '{name}'")
        target = config.get("transition_to")
        if target is None:
            logger.debug(f"Not taking exit '{name}' of node '{node.name}': it leads nowhere")
            return False
        taken = _ExitTaken(name, node, config, result)
        if not self._can_take(taken, here):
            logger.debug(
                f"Not taking exit '{name}' of node '{node.name}': the flow has left it for "
                f"node '{here.name}'"
            )
            return False

        change = _NodeChange(get_or_generate_node_name(target), target, exit=taken)
        return await self._ask(change, entry, function_action)

    async def set_flow(
        self,
        flow: Flow | str,
        *,
        initial_node: str | None = None,
        state: Mapping[str, Any] | None = None,
    ) -> None:
        """Move the conversation to another :class:`~pipecat.flows.Flow`.

        First, changing nothing if any check fails, the manager checks that
        :attr:`state`, with ``state`` added, has every key the flow's
        ``inputs`` and the start node's prompts name, and that each of the
        node's actions has a handler. Then ``state`` is added and the move is
        made in its turn, as an exit's is (see :meth:`take_exit`). A move
        accepted and then not made is logged as a warning; ``state`` stays
        added.

        The node left runs its ``on_leave`` hooks in the old flow; then
        :attr:`flow` is the new flow and its global functions are offered.
        Actions run as :meth:`initialize` describes for a :class:`Flow`, so
        neither flow's actions run the other's handlers.
        From then on the ``later`` exits of the nodes left can't be taken, and
        a function offered in the old flow that returns a next node has its
        result added to the context without an LLM run, and the node isn't
        entered.

        Args:
            flow: The flow, or its id for the ``flows`` the manager was
                constructed with to resolve.
            initial_node: The node of the flow to start at, as
                :meth:`Flow.node <pipecat.flows.Flow.node>` names it. Defaults
                to the flow's own ``initial_node``.
            state: Values to add to :attr:`state` once the checks pass.

        Raises:
            ~pipecat.flows.FlowTransitionError: If the manager isn't
                initialized, or the flow's inputs are not in state.
            ~pipecat.flows.FlowError: If the manager has no ``flows`` or they
                don't give a flow for ``flow``, the flow has no such node, or
                the node can't be entered; also if the move is made at once
                and the node fails to enter. An error once it is entered is
                logged: the move was made.

        Example::

            async def transfer(args: FlowArgs, flow_manager: FlowManager):
                await flow_manager.set_flow("billing", state={"account": args["account"]})
                return {"status": "transferred"}, None
        """
        if not self._initialized:
            raise FlowTransitionError(f"{self.__class__.__name__} must be initialized first")
        target = flow if isinstance(flow, Flow) else await self._load_flow(flow)
        config = target.initial_node if initial_node is None else target.node(initial_node)
        node_id = get_or_generate_node_name(config)
        if missing := _missing_inputs(target, self._state, state):
            raise FlowTransitionError(f"Can't move to {_flow_name(target)}: state has no {missing}")
        try:
            self._validate_node_config(node_id, config)
            self._prepare_node(node_id, config, state={**self._state, **(state or {})})
            self._check_action_handlers(config)
        except Exception as e:
            raise FlowError(f"Can't move to node '{node_id}' of {_flow_name(target)}: {e}") from e

        self._state.update(state or {})
        entry, function_action = self._asker()
        await self._ask(_NodeChange(node_id, config, flow=target), entry, function_action)

    async def _load_flow(self, flow_id: str) -> Flow:
        """The flow the manager's ``flows`` give for ``flow_id``."""
        flows = self._flows
        if flows is None:
            raise FlowError(f"Can't get flow '{flow_id}': the manager was given no flows")
        if isinstance(flows, Mapping):
            found = flows.get(flow_id)
        else:
            try:
                found = flows(flow_id)
                if inspect.isawaitable(found):
                    found = await found
            except Exception as e:
                raise FlowError(f"Can't get flow '{flow_id}': {e}") from e
        if found is None:
            raise FlowError(f"Can't get flow '{flow_id}': the manager's flows have none")
        if not isinstance(found, Flow):
            raise FlowError(
                f"Can't get flow '{flow_id}': the manager's flows give a "
                f"{type(found).__name__}, not a Flow"
            )
        return found

    def _check_action_handlers(self, config: NodeConfig) -> None:
        """Raise if an action of the node has no handler, given or registered in code."""
        for action in [*config.get("pre_actions", []), *config.get("post_actions", [])]:
            action_type = action.get("type")
            if action_type and self._action_manager._handler(action, flow=True) is None:
                raise ActionError(
                    f"Action '{action_type}' not registered. "
                    "Provide handler in action config or register manually."
                )

    def _asker(self) -> tuple[_NodeEntry | None, _FunctionActionRun | None]:
        """The entry that keeps a move the caller asks for, and the action the caller is in.

        The entry is the one in progress if the caller is the code entering
        its node or a ``function`` action's handler.
        """
        function_action = self._action_manager._running_function_action()
        entry = self._entry
        if entry is not None and entry not in _ENTERING.get() and function_action is None:
            entry = None  # Not the caller's entry: it waits for it to end.
        return entry, function_action

    async def _ask(
        self,
        change: _NodeChange,
        entry: _NodeEntry | None,
        function_action: _FunctionActionRun | None,
    ) -> bool:
        """Make a move a node's code asks for, by an exit or to another flow, in its turn.

        Kept by ``entry`` or left waiting for ``function_action`` and the calls
        in progress, and accepted at once either way; otherwise made now.

        Returns:
            False if the move was dropped as it came to be made, True otherwise.
        """
        if entry is None and function_action is None and not self._function_calls_in_progress():
            try:
                return await self._change_node(change)
            except Exception as e:
                if not change.made:
                    raise
                # Its node was entered, so the move was made.
                logger.error(f"The move to node {change.node_id} was made, then: {e}")
                return True
        change.accepted = True
        if change.exit is not None:
            change.exit.save(self._state)
        if entry is not None:
            await self._keep(entry, change)
            return True
        change.action = function_action
        await self._wait(change)
        if function_action is not None:
            function_action.after = lambda: self._start_node_change(
                self._check_and_execute_transition(), "flow_move"
            )
        return True

    @staticmethod
    def _can_take(taken: _ExitTaken, here: FlowNode) -> bool:
        """Whether ``taken`` can be taken with the flow at ``here``."""
        if taken.node._visit is here._visit:
            return True
        visit, at = _visit_of(taken.node), _visit_of(here)
        return (
            taken.later
            and visit is not None
            and at is not None
            and visit.run is at.run
            and taken.node.parent == here.parent
        )

    async def _keep(self, entry: _NodeEntry, change: _NodeChange) -> None:
        """Have ``entry`` make ``change`` right after itself, in place of what it kept."""
        replaced, entry.next_node = entry.next_node, change
        await self._drop(replaced, "another node change took its place")

    async def _wait(self, change: _NodeChange) -> None:
        """Have ``change`` wait for the function calls in progress, in place of what waits."""
        replaced, self._pending_transition = self._pending_transition, change
        await self._drop(replaced, "another node change took its place")

    async def _drop(self, change: _NodeChange | None, reason: str) -> None:
        """Report a move by an exit, or to another flow, that was accepted and won't be made."""
        if change is None or not change.accepted:
            return
        if change.flow is not None:
            logger.warning(f"The move to {_flow_name(change.flow)} is not made: {reason}")
        if (taken := change.exit) is not None:
            logger.warning(
                f"Exit '{taken.name}' of node '{taken.node.name}' is not taken: {reason}"
            )
            # Handlers run outside the dropping entry or action, so their changes wait.
            entering, acting = _ENTERING.set(()), _FUNCTION_ACTION.set(None)
            try:
                await self._call_event_handler(
                    "on_exit_dropped", taken.node, taken.name, taken.result
                )
            finally:
                _FUNCTION_ACTION.reset(acting)
                _ENTERING.reset(entering)

    async def _change_node(self, change: _NodeChange, *, entry: _NodeEntry | None = None) -> bool:
        """Make a node change once the one in progress has finished.

        A change asked for from inside the entry in progress, or by a
        ``function`` action's handler, is kept and made later instead. A
        function's move is dropped if the flow has left the function's node,
        and an exit's if it can't be taken from where the flow is by then. An
        exit made at once saves only once it is sure to be made.

        Args:
            change: The change to make.
            entry: The record of the entry this makes.

        Returns:
            False if the change was dropped as it came to be made, True otherwise.
        """
        function_action = self._action_manager._running_function_action()
        if self._entry is not None and (self._entry in _ENTERING.get() or function_action):
            await self._keep(self._entry, change)
            return True
        if function_action:
            function_action.after = lambda: self._start_node_change(
                self._change_node(change), "flow_node_change"
            )
            return True
        # Made in a task, so cancelling the caller doesn't stop it. Not a worker
        # task: one logs its error instead of raising it, and needs the worker running.
        task = asyncio.create_task(self._make_node_change(change, entry))
        self._node_change_tasks.add(task)
        task.add_done_callback(self._node_change_tasks.discard)
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            task.add_done_callback(self._log_node_change_error)
            raise

    @staticmethod
    def _log_node_change_error(task: asyncio.Task) -> None:
        """Log the error of a node change that its cancelled caller can't raise."""
        if not task.cancelled() and (error := task.exception()) is not None:
            logger.error(f"Node change failed: {error}")

    async def _make_node_change(self, change: _NodeChange, entry: _NodeEntry | None) -> bool:
        """Make ``change`` once the change in progress has finished."""
        async with self._node_change_lock:
            if self._pipeline_finished:
                logger.debug(f"Not moving to node {change.node_id}: the pipeline has finished")
                return False
            if change.via is not None and change.visit is not self._visit:
                logger.debug(
                    f"Not moving to node {change.node_id}: the flow left node {change.leaving} "
                    f"before {change.via}'s move was made"
                )
                return False
            if (taken := change.exit) is not None:
                if self._here is None or not self._can_take(taken, self._here):
                    await self._drop(change, f"the flow left node '{taken.node.name}' first")
                    return False
                if not change.accepted:
                    taken.save(self._state)
            entry = self._entry = entry or _NodeEntry()
            token = _ENTERING.set((*_ENTERING.get(), entry))
            making, visit = change, self._visit
            try:
                await self._set_node(
                    change.node_id, change.config, via=change.via, flow=change.flow
                )
                entry.entered = change.made = True
                # Not after the pipeline's end, as when code caught the entry's cancel.
                while (kept := entry.next_node) and not self._pipeline_finished:
                    entry.next_node = None
                    making, visit = kept, self._visit
                    if entry.passes >= _MAX_PASSES:
                        raise FlowError(
                            f"Not entering node {kept.node_id}: {entry.passes} nodes in a "
                            "row were entered without an LLM run"
                        )
                    # A loop of nodes passed through mustn't hold the event loop.
                    await asyncio.sleep(0)
                    if (taken := kept.exit) is not None and (
                        self._here is None or not self._can_take(taken, self._here)
                    ):
                        # Taken from a node the flow has since left.
                        making = None
                        await self._drop(kept, f"the flow left node '{taken.node.name}' first")
                        continue
                    await self._set_node(kept.node_id, kept.config, via=kept.via, flow=kept.flow)
                if entry.llm_run_skipped:
                    # The node the flow is at gave up its run for an exit not taken.
                    await self._worker.queue_frames([LLMRunFrame()])
            except Exception:
                if entry.initial and not entry.entered:
                    # Here, not in initialize(), which may no longer be waiting.
                    self._initialized = False
                    self._flow = None
                if self._visit is not visit and making is not None:
                    making.made = True  # It entered its node, so it was made.
                    making = None
                await self._drop(making, "entering its node failed")
                await self._drop(entry.next_node, "a node change before it failed")
                if entry.llm_run_skipped:
                    # The node the flow is at gave up its run for a change not made.
                    await self._worker.queue_frames([LLMRunFrame()])
                raise
            finally:
                _ENTERING.reset(token)
                self._entry = None
        return True

    @staticmethod
    def _node_entered_data(entered: NodeEntered) -> RTVI.FlowNodeEnteredMessageData:
        """The ``flow-node-entered`` message data that announces a node; see the class docstring."""
        return RTVI.FlowNodeEnteredMessageData(
            node=entered.node,
            previous_node=entered.previous_node,
            function=entered.function,
            metadata=_as_json_object(entered.metadata, "metadata", entered.node),
            function_metadata=_as_json_object(
                entered.function_metadata, "function_metadata", entered.node
            ),
            parent=entered.parent,
        )

    def _prepare_node(
        self, node_id: str, node_config: NodeConfig, state: Mapping[str, Any] | None = None
    ) -> NodeConfig:
        r"""Copy the node for one entry, filling placeholders if it asks for it.

        Every ``task_messages`` entry and action is copied, so the context and
        deferred post-actions never hold the application's own dicts and lists:
        an in-place edit to them can't change a node that is entered again or
        shared by other conversations.

        With ``render_placeholders`` set, ``{{ key }}`` placeholders are filled
        from ``self.state`` in ``role_message``, each ``task_messages`` content,
        and ``tts_say`` action text. ``{{ order.size }}`` walks into a stored
        mapping, and ``\{{ key }}`` is left as the literal ``{{ key }}``. This
        happens on every entry, so a prompt sees whatever handlers have stored
        by then.

        Args:
            node_id: The node's name.
            node_config: The node.
            state: The state to fill them from, in place of :attr:`state`.

        Raises:
            ~pipecat.flows.FlowError: If a placeholder names a key that is
                not in state.
        """

        def value(path: str) -> str:
            current: Any = self.state if state is None else state
            for part in path.split("."):
                if not isinstance(current, Mapping) or part not in current:
                    raise FlowError(
                        f"node '{node_id}' uses '{{{{ {path} }}}}', which is not in state"
                    )
                current = current[part]
            return str(current)

        def substitute(match: re.Match) -> str:
            if match.group(1):
                return match.group(0)[1:]
            return value(match.group(2))

        def render(text: Any) -> Any:
            if node_config.get("render_placeholders") and isinstance(text, str):
                return _PLACEHOLDER.sub(substitute, text)
            return text

        prepared = dict(node_config)
        if role_message := node_config.get("role_message"):
            prepared["role_message"] = render(role_message)
        prepared["task_messages"] = [
            {**message, "content": render(message["content"])}
            if "content" in message
            else dict(message)
            for message in node_config["task_messages"]
        ]
        for key in ("pre_actions", "post_actions"):
            if actions := node_config.get(key):
                prepared[key] = [
                    {**action, "text": render(action["text"])}
                    if action.get("type") == "tts_say" and "text" in action
                    else dict(action)
                    for action in actions
                ]
        return cast(NodeConfig, prepared)

    async def _set_node(
        self,
        node_id: str,
        node_config: NodeConfig,
        *,
        via: str | None = None,
        flow: Flow | None = None,
    ) -> None:
        """Set up a new conversation node and transition to it.

        Handles the complete node transition process in the following order:
        1. Run the ``on_leave`` hooks of the node being left, then, for a move
           to another flow, start running that flow
        2. Execute pre-actions (if any)
        3. Set up messages (role and task)
        4. Register node functions
        5. Update LLM context with messages and tools
        6. Update state (current node and functions)
        7. Run the node's ``on_enter`` hooks
        8. Call ``on_node_entered`` handlers and tell an RTVI client
        9. Trigger LLM completion with new context, unless a node change
           asked for during this entry is to follow it
        10. Execute post-actions (if any)

        Args:
            node_id: Identifier for the new node.
            node_config: Complete configuration for the node.
            via: Name of the function whose call caused the move, if any.
            flow: The flow to move to, for a move to another flow. If the
                entry fails before the node is the current one, the manager
                is still in the flow it was in.

        Raises:
            ~pipecat.flows.FlowTransitionError: If manager not initialized.
            ~pipecat.flows.FlowError: If node setup fails.
        """
        if not self._initialized:
            raise FlowTransitionError(f"{self.__class__.__name__} must be initialized first")

        previous_node = self._current_node
        previous_post_actions: list[ActionConfig] = []
        took_over = False
        # A move to another flow starts a run of it, which the entry is made in.
        run = object() if flow is not None else self._run
        left: tuple[Flow | None, object, object] | None = None
        flow_node: FlowNode | None = None
        try:
            # Clear any pending transition state when starting a new node
            # This ensures clean state regardless of how we arrived here:
            # - Normal transition flow (already cleared in _check_and_execute_transition)
            # - Direct calls to set_node/set_node_from_config
            cleared, self._pending_transition = self._pending_transition, None
            await self._drop(cleared, f"the flow entered node '{node_id}' first")

            self._validate_node_config(node_id, node_config)
            node_config = self._prepare_node(node_id, node_config)
            # The node as this entry hands it to the code that runs at it.
            flow_node = FlowNode(
                node_id,
                parent=node_config.get("parent"),
                metadata=node_config.get("metadata"),
                data=node_config.get("data"),
                _visit=_Visit(node_config.get("exits") or {}, run),
            )
            if self._entry is not None:
                self._entry.node = flow_node
            logger.debug(f"Setting node: {node_id}")

            # Set aside the previous node's deferred post-actions, so they can't
            # run while this node is set up, and are back if setup fails.
            previous_post_actions = self._action_manager.clear_deferred_post_actions()

            # Register action handlers from config
            for action_list in [
                node_config.get("pre_actions", []),
                node_config.get("post_actions", []),
            ]:
                for action in action_list:
                    self._register_action_from_config(
                        action, flow=flow is not None or self._flow is not None
                    )

            # Only now that the node can be entered is the node being left told.
            if self._leave_hooks and self._here is not None:
                await self._run_hooks("on_leave", self._leave_hooks, self._here)

            if flow is not None:
                # on_leave ran in the old flow; pre-actions and functions are the new flow's.
                left = self._flow, self._run, self._flow_run
                self._flow, self._run, self._flow_run = flow, run, run

            # Execute pre-actions if any
            if pre_actions := node_config.get("pre_actions"):
                await self._execute_actions(pre_actions=pre_actions)

            # Build the node's function schemas (carrying handlers)
            new_functions: set[str] = set()
            new_function_metadata: dict[str, dict[str, Any]] = {}

            # Mix in global functions that should be available at every node
            functions_list = self._offered_global_functions() + node_config.get("functions", [])

            standard_functions: list[FunctionSchema] = []
            for func_config in functions_list:
                if callable(func_config):
                    tool = FlowsDirectFunctionWrapper(function=func_config)
                elif isinstance(func_config, FlowsFunctionSchema):
                    tool = func_config
                else:
                    raise InvalidFunctionError(
                        f"Invalid function format in node '{node_id}'. "
                        "Use FlowsFunctionSchema or direct functions."
                    )
                standard_functions.append(await self._create_function_schema(tool, flow_node))
                new_functions.add(tool.name)
                if isinstance(tool, FlowsFunctionSchema) and tool.metadata is not None:
                    new_function_metadata[tool.name] = tool.metadata

            formatted_tools = (
                ToolsSchema(standard_tools=standard_functions) if standard_functions else NOT_GIVEN
            )

            role_message = node_config.get("role_message")
            role_messages = node_config.get("role_messages")

            if role_message and role_messages:
                logger.warning(
                    "Both 'role_message' and 'role_messages' specified; using 'role_message'"
                )

            if role_messages and not role_message:
                if not self._showed_deprecation_warning_for_role_messages:
                    self._showed_deprecation_warning_for_role_messages = True
                    warn_deprecated(
                        "`role_messages` is deprecated since 1.5.0 and will be removed in "
                        "2.0.0. Use `role_message` (singular, str) instead.",
                        stacklevel=2,
                    )

            # Update LLM context
            await self._update_llm_context(
                role_message=role_message,
                role_messages=role_messages if not role_message else None,
                task_messages=node_config["task_messages"],
                functions=formatted_tools,
                strategy=node_config.get("context_strategy"),
            )
            logger.debug("Updated LLM context")

            # Update state. ``via`` is a function of the node being left, so
            # its metadata is read before that node's functions are replaced.
            entered = NodeEntered(
                node=node_id,
                previous_node=self._current_node,
                function=via,
                metadata=node_config.get("metadata"),
                function_metadata=self._current_function_metadata.get(via) if via else None,
                parent=node_config.get("parent"),
            )
            self._current_node = node_id
            took_over = True
            self._visit = object()
            self._current_functions = new_functions
            self._current_function_metadata = new_function_metadata
            self._here = flow_node
            self._leave_hooks = node_config.get("on_leave", [])

            if enter_hooks := node_config.get("on_enter"):
                await self._run_hooks("on_enter", enter_hooks, flow_node)
            await self._call_event_handler("on_node_entered", entered)
            await self._worker.queue_frame(
                RTVIFlowNodeEnteredFrame(data=self._node_entered_data(entered))
            )

            # Trigger completion with new context
            respond_immediately = node_config.get("respond_immediately", True)
            entry = self._entry
            skip_llm_run = respond_immediately and entry is not None and entry.next_node is not None
            if entry is not None:
                entry.llm_run_skipped = skip_llm_run
                entry.passes = 0 if respond_immediately and not skip_llm_run else entry.passes + 1
            if respond_immediately and not skip_llm_run:
                await self._worker.queue_frames([LLMRunFrame()])

            # Execute post-actions if any
            if post_actions := node_config.get("post_actions"):
                if respond_immediately:
                    await self._execute_actions(post_actions=post_actions)
                else:
                    # Schedule post-actions for execution after first LLM response in this node
                    self._schedule_deferred_post_actions(post_actions=post_actions)

            logger.debug(f"Successfully set node: {node_id}")

        except Exception as e:
            # A pre-action may itself have moved the flow on; the previous
            # node's post-actions only come back if it is still current.
            if not took_over and self._current_node == previous_node and previous_post_actions:
                self._schedule_deferred_post_actions(post_actions=previous_post_actions)
            if left is not None and self._here is not flow_node:
                self._flow, self._run, self._flow_run = left
            logger.error(f"Error setting node {node_id}: {str(e)}")
            raise FlowError(f"Failed to set node {node_id}: {str(e)}") from e

    def _offered_global_functions(self) -> list[FlowsFunctionSchema | FlowsDirectFunction]:
        """The functions offered at every node.

        The manager's own, with the running flow's in place of any of the same
        name, so a flow's also handed to the constructor is offered once.
        """
        if self._flow is None:
            return self._global_functions
        functions = {_function_name(f): f for f in self._global_functions}
        functions.update((_function_name(f), f) for f in self._flow.global_functions)
        return list(functions.values())

    async def _run_hooks(
        self, which: str, hooks: list[Callable[..., Awaitable[Any]]], node: FlowNode
    ) -> None:
        """Run a node's hooks in order, each handed ``node``; one that raises is logged."""
        for hook in hooks:
            try:
                await _wrap_hook(hook).invoke({}, self, node=node)
            except Exception as e:
                name = getattr(hook, "__name__", repr(hook))
                logger.error(f"{self}: node '{node.name}' {which} hook '{name}' failed: {e}")

    def _schedule_deferred_post_actions(self, post_actions: list[ActionConfig]) -> None:
        self._action_manager.schedule_deferred_post_actions(post_actions=post_actions)

    async def _create_conversation_summary(
        self, summary_prompt: str, context: LLMContext
    ) -> str | None:
        """Generate a conversation summary from a given context."""
        return await self._adapter.generate_summary(self._llm, summary_prompt, context)

    async def _update_llm_context(
        self,
        role_message: str | None,
        role_messages: list[dict] | None,
        task_messages: list[dict],
        functions: ToolsSchema | NotGiven,
        strategy: ContextStrategyConfig | None = None,
    ) -> None:
        """Update LLM context with new messages and functions.

        If ``role_message`` is provided, it is sent as an
        ``LLMUpdateSettingsFrame`` (system instruction on the LLM itself).

        If ``role_messages`` (deprecated) is provided, the messages are
        prepended to the conversation context alongside ``task_messages``.

        Args:
            role_message: Optional role/personality string sent as the LLM
                system instruction via ``LLMUpdateSettingsFrame``.
            role_messages: Deprecated list-of-dicts prepended to context
                messages for backward compatibility.
            task_messages: Task messages to add to context.
            functions: New functions to make available.
            strategy: Optional context update configuration.

        Raises:
            ~pipecat.flows.FlowError: If context update fails.
        """
        try:
            frames = []

            # New path: role_message as LLM system instruction (persists until changed)
            if role_message:
                frames.append(
                    LLMUpdateSettingsFrame(delta=LLMSettings(system_instruction=role_message))
                )

            messages = []

            # Legacy path: role_messages prepended to context messages
            if role_messages:
                messages.extend(role_messages)

            update_config = strategy or self._context_strategy

            if update_config.strategy == ContextStrategy.RESET_WITH_SUMMARY:
                if not self._showed_deprecation_warning_for_reset_with_summary:
                    self._showed_deprecation_warning_for_reset_with_summary = True
                    warn_deprecated(
                        "`RESET_WITH_SUMMARY` is deprecated since 1.5.0 and will be removed "
                        "in 2.0.0. Use Pipecat's native context summarization instead. To trigger "
                        "on-demand summarization during a node transition, push an "
                        "LLMSummarizeContextFrame in a pre-action. See "
                        "https://docs.pipecat.ai/guides/fundamentals/context-summarization",
                        stacklevel=2,
                    )

            if (
                update_config.strategy == ContextStrategy.RESET_WITH_SUMMARY
                and self._context_aggregator
                and self._context_aggregator.user()._context
            ):
                # We know summary_prompt exists because of __post_init__ validation in ContextStrategyConfig
                summary_prompt = cast(str, update_config.summary_prompt)
                try:
                    # Try to get summary with 5 second timeout
                    summary = await asyncio.wait_for(
                        self._create_conversation_summary(
                            summary_prompt,
                            self._context_aggregator.user()._context,
                        ),
                        timeout=5.0,
                    )

                    if summary:
                        summary_message = self._adapter.format_summary_message(summary)
                        messages.append(summary_message)
                        logger.debug(f"Added conversation summary to context: {summary_message}")
                    else:
                        # Fall back to APPEND strategy if summary fails
                        logger.warning(
                            "Failed to generate summary, falling back to APPEND strategy"
                        )
                        update_config.strategy = ContextStrategy.APPEND

                except TimeoutError:
                    logger.warning("Summary generation timed out, falling back to APPEND strategy")
                    update_config.strategy = ContextStrategy.APPEND

            # Add task messages
            messages.extend(task_messages)

            # Use an "update" (replace) frame for the RESET/RESET_WITH_SUMMARY
            # strategies; otherwise append. (Note that even the first node follows
            # the same rule: appending ensures any prior context contributions,
            # such as by tts_say pre-actions, is preserved rather than replaced).
            frame_type = (
                LLMMessagesUpdateFrame
                if update_config.strategy
                in [ContextStrategy.RESET, ContextStrategy.RESET_WITH_SUMMARY]
                else LLMMessagesAppendFrame
            )

            # A node's context and tools must land even if the user interrupts
            # while they are queued, or the LLM runs with the previous node's.
            context_frame = frame_type(messages=messages)
            context_frame.interruptible = False
            tools_frame = LLMSetToolsFrame(tools=functions)
            tools_frame.interruptible = False
            frames += [context_frame, tools_frame]

            await self._worker.queue_frames(frames)

            logger.debug(
                f"Updated LLM context using {frame_type.__name__} with strategy {update_config.strategy}"
            )

        except Exception as e:
            logger.error(f"Failed to update LLM context: {str(e)}")
            raise FlowError(f"Context update failed: {str(e)}") from e

    async def _execute_actions(
        self,
        pre_actions: list[ActionConfig] | None = None,
        post_actions: list[ActionConfig] | None = None,
    ) -> None:
        """Execute pre and post actions.

        Args:
            pre_actions: Actions to execute before context update.
            post_actions: Actions to execute after context update.
        """
        if pre_actions:
            await self._action_manager.execute_actions(pre_actions)
        if post_actions:
            await self._action_manager.execute_actions(post_actions)

    def _validate_node_config(self, node_id: str, config: NodeConfig) -> None:
        """Validate the configuration of a conversation node.

        This method ensures that:
        1. Required fields (task_messages) are present.
        2. Each function is either a ``FlowsFunctionSchema`` or a valid direct
           function.
        3. Each ``on_enter`` and ``on_leave`` hook is a valid hook.

        Args:
            node_id: Identifier for the node being validated.
            config: Complete node configuration to validate.

        Raises:
            ~pipecat.flows.FlowError: If required fields are missing.
            ~pipecat.flows.InvalidFunctionError: If function format is invalid.
        """
        # Check required fields
        if "task_messages" not in config:
            raise FlowError(f"Node '{node_id}' missing required 'task_messages' field")

        # Get functions list with default empty list if not provided
        functions_list = config.get("functions", [])

        # Validate each function configuration if there are any
        for func in functions_list:
            if callable(func):
                FlowsDirectFunctionWrapper.validate_function(func)
            elif not isinstance(func, FlowsFunctionSchema):
                raise InvalidFunctionError(
                    f"Invalid function format in node '{node_id}'. "
                    "Use FlowsFunctionSchema or direct functions."
                )

        for hook in [*config.get("on_enter", []), *config.get("on_leave", [])]:
            _wrap_hook(hook)
