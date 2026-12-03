#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Type definitions for the conversation flow system.

This module defines the core types used throughout the flow system:

- FlowResult: Function return type
- FlowArgs: Function argument type
- NodeConfig: Node configuration type
- FlowsFunctionSchema: A uniform schema for function calls in flows
- FlowNode and NodeData: A node, as the code that runs at it is handed it
- ExitConfig: A way out of a node that the node's own code takes

These types provide structure and validation for flow configurations
and function interactions.
"""

import inspect
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Any,
    Required,
    Self,
    TypedDict,
    get_args,
    get_type_hints,
)

from pydantic import BaseModel

from pipecat.adapters.llm.schemas.direct_function import BaseDirectFunctionWrapper, tool_options
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.flows.exceptions import FlowError, InvalidFunctionError
from pipecat.utils.deprecation import deprecated

if TYPE_CHECKING:
    from pipecat.flows.manager import FlowManager


@deprecated("`FlowResult` is deprecated since 1.5.0 and will be removed in 2.0.0. No replacement.")
class FlowResult(TypedDict, total=False):
    """Optional convention TypedDict for ``status``/``error`` results.

    .. deprecated:: 1.5.0
        No replacement. ``FlowResult`` is no longer required or referenced by
        any handler type, and Pipecat's upstream function-call-result contract
        is ``Any`` — define your own ``TypedDict`` or return any
        JSON-serializable value. Will be removed in 2.0.0.

    Parameters:
        status: Status of the function execution.
        error: Optional error message if execution failed.
    """

    status: str
    error: str


FlowArgs = dict[str, Any]
"""Type alias for function handler arguments.

Each invocation gets its own dict, so handlers may mutate it freely without
affecting Pipecat's internal state.

.. note::

    In 2.0.0 this alias is planned to widen to ``Mapping[str, Any]`` to align
    with Pipecat's typing of ``FunctionCallParams.arguments``. Handlers that
    only read args will be unaffected; handlers that mutate args will need to
    keep the annotation as ``dict[str, Any]`` explicitly.

Example::

    {
        "user_name": "John",
        "age": 25,
        "preferences": {"color": "blue"}
    }
"""


LegacyActionHandler = Callable[[dict[str, Any]], Awaitable[None]]
"""Legacy action handler type that only receives the action dictionary.

.. deprecated:: 1.5.0
    Use :data:`FlowActionHandler` (``(action, flow_manager)``) instead. Will be
    removed in 2.0.0.

Args:
    action: Dictionary containing action configuration and parameters.

Example::

    async def simple_handler(action: dict):
        await notify(action["text"])
"""

FlowActionHandler = Callable[[dict[str, Any], "FlowManager"], Awaitable[None]]
"""Modern action handler type that receives both action and flow_manager.

Args:
    action: Dictionary containing action configuration and parameters.
    flow_manager: Reference to the FlowManager instance.

Example::

    async def advanced_handler(action: dict, flow_manager: FlowManager):
        await flow_manager.transport.notify(action["text"])
"""


class ActionConfig(TypedDict, total=False):
    """Configuration for an action.

    Parameters:
        type: Action type identifier (e.g. "tts_say", "notify_slack").
        handler: Callable to handle the action.
        text: Text to speak for the "tts_say" action, or the optional goodbye
            message for the "end_conversation" action.
        append_text_to_context: For the built-in TTS actions ("tts_say" and
            "end_conversation"), whether the spoken ``text`` is appended to the
            LLM context. Defaults to True.

    Note:
        Additional fields are allowed and passed to the handler.
    """

    type: Required[str]
    handler: LegacyActionHandler | FlowActionHandler
    text: str
    append_text_to_context: bool


class ContextStrategy(Enum):
    """Strategy for managing context during node transitions.

    Parameters:
        APPEND: Append new messages to existing context (default).
        RESET: Reset context with new messages only.
        RESET_WITH_SUMMARY: Reset context but include an LLM-generated summary.

            .. deprecated:: 1.5.0
                Use :class:`LLMSummarizeContextFrame` instead — push it in a
                pre-action to trigger on-demand summarization during a node
                transition. See
                https://docs.pipecat.ai/guides/fundamentals/context-summarization.
                Will be removed in 2.0.0.
    """

    APPEND = "append"
    RESET = "reset"
    RESET_WITH_SUMMARY = "reset_with_summary"


@dataclass
class ContextStrategyConfig:
    """Configuration for context management.

    Parameters:
        strategy: Strategy to use for context management.
        summary_prompt: Required prompt text when using RESET_WITH_SUMMARY.

            .. deprecated:: 1.5.0
                Use ``LLMContextSummaryConfig.summarization_prompt`` instead.
                Deprecated together with ``RESET_WITH_SUMMARY``. Will be removed
                in 2.0.0.
    """

    strategy: ContextStrategy
    summary_prompt: str | None = None

    def __post_init__(self):
        """Validate configuration.

        Raises:
            ValueError: If summary_prompt is missing when using RESET_WITH_SUMMARY.
        """
        if self.strategy == ContextStrategy.RESET_WITH_SUMMARY and not self.summary_prompt:
            raise ValueError("summary_prompt is required when using RESET_WITH_SUMMARY strategy")


class NodeConfig(TypedDict, total=False):
    """Configuration for a single node in the flow.

    Parameters:
        task_messages: List of message dicts defining the current node's objectives.
        name: Name of the node, useful for debug logging when returning a next node
            from a "consolidated" function.
        role_message: The bot's role/personality as a plain string, sent as the
            LLM's system instruction via ``LLMUpdateSettingsFrame``. When
            provided, the system instruction persists across node transitions
            until a new node explicitly sets ``role_message`` again.
        role_messages: Deprecated list-of-dicts format for the bot's role/personality.

            .. deprecated:: 1.5.0
                Use ``role_message`` (str) instead. Will be removed in 2.0.0.

        functions: List of FlowsFunctionSchema definitions or direct functions
            whose definitions are automatically extracted from their signatures.
        pre_actions: Actions to execute before LLM inference.
        post_actions: Actions to execute after LLM inference.
        context_strategy: Strategy for updating context during transitions.
        respond_immediately: Whether to run LLM inference as soon as the node is
            set (default: True).
        metadata: JSON-serializable data the application attaches to the
            node. Flows never acts on it and never sends it to the LLM. An
            RTVI client receives it when the node is entered, so keep anything
            the end user should not see out of it.
        data: Data for the code that runs at the node (see :class:`NodeData`).
            Flows never sends it to the LLM or to an RTVI client.
        parent: For a node of a subflow, the name of the node that runs the
            subflow. :class:`~pipecat.flows.Flow` sets it.
        render_placeholders: Whether to fill ``{{ key }}`` placeholders in the
            node's prompts from ``flow_manager.state`` each time it is entered
            (default: False). :class:`~pipecat.flows.Flow` sets it on every
            node it builds. Leave it off for a node whose prompt text includes
            caller or LLM input, which would otherwise be read as placeholders.
        on_enter: Hooks to run as the flow enters the node; see
            :class:`~pipecat.flows.FlowManager`.
        on_leave: Hooks to run as the flow leaves the node.
        exits: The node's exits, by name. See :class:`ExitConfig`.

    Example::

        {
            "role_message": "You are a helpful assistant...",
            "task_messages": [
                {
                    "role": "developer",
                    "content": "Ask the user for their name..."
                }
            ],
            "functions": [...],
            "pre_actions": [...],
            "post_actions": [...],
            "context_strategy": ContextStrategyConfig(strategy=ContextStrategy.APPEND),
            "respond_immediately": true,
        }
    """

    task_messages: Required[list[dict]]
    name: str
    role_message: str
    role_messages: list[dict[str, Any]]
    # ``FlowsFunctionSchema`` and ``FlowsDirectFunction`` are defined below
    # (see the note above ``ConsolidatedFunctionResult``); string forward
    # references keep ``NodeConfig`` definable here without re-introducing the
    # cross-module forward reference that ``ConsolidatedFunctionResult`` used
    # to require.
    functions: "list[FlowsFunctionSchema | FlowsDirectFunction]"
    pre_actions: list[ActionConfig]
    post_actions: list[ActionConfig]
    context_strategy: ContextStrategyConfig
    respond_immediately: bool
    metadata: dict[str, Any]
    data: dict[str, Any]
    parent: str
    render_placeholders: bool
    on_enter: list[Callable[..., Awaitable[Any]]]
    on_leave: list[Callable[..., Awaitable[Any]]]
    exits: "dict[str, ExitConfig]"


class ExitConfig(TypedDict, total=False):
    """A way out of a node that the node's own code takes.

    Taken with :meth:`FlowManager.take_exit <pipecat.flows.FlowManager.take_exit>`,
    such as when work a hook started has finished.

    Parameters:
        transition_to: The node the exit leads to, or None for an exit that
            leads nowhere: taking it moves nothing and saves nothing.
        later: Whether the exit can still be taken after the flow has left the
            node, while it is at a node with the same ``parent``. Defaults to
            False.
        save: Fields of the result to keep in the manager's ``state``, each
            under its own name, if the result is a mapping that has it.
        save_as: A ``state`` key to keep the whole result under.
    """

    transition_to: Required[NodeConfig | None]
    later: bool
    save: list[str]
    save_as: str


class _NoResponse:
    """Type of the :data:`NO_RESPONSE` sentinel."""

    def __repr__(self) -> str:
        return "NO_RESPONSE"


NO_RESPONSE = _NoResponse()
"""Function return value (in the "next node" slot) indicating "don't immediately respond".

Return ``(result, NO_RESPONSE)`` from a "consolidated" function when the bot
should remain silent after the function finishes, rather than immediately
responding. The function result will make it into the context, but the next
response will be triggered by something else, like a user utterance.

For functions that transition to another node,
``NodeConfig.respond_immediately`` provides the equivalent control.
"""


class _TransitionInYaml:
    """Type of the :data:`TRANSITION_IN_YAML` sentinel."""

    def __repr__(self) -> str:
        return "TRANSITION_IN_YAML"


TRANSITION_IN_YAML = _TransitionInYaml()
"""Function return value (in the "next node" slot) deferring the transition to a flow config.

Return ``(result, TRANSITION_IN_YAML)`` from a tool that a
:class:`~pipecat.flows.FlowConfig` names: the config's ``transition_to`` for
that entry decides the next node. Such a tool may return its result alone to
the same effect; the tuple is needed only for a result that is itself a
two-item tuple. Only a flow built from a config accepts the sentinel; a node
built in Python rejects it, since nothing there can decide.
"""


# ``ConsolidatedFunctionResult`` is the public return-type alias for "direct"
# functions. It must be defined **after** ``NodeConfig`` and without a string
# forward reference: ``get_type_hints()`` on a user-defined direct function
# resolves names against the user's module globals, not this module's, so a
# ``"NodeConfig"`` forward reference here would fail unless the user happened
# to import ``NodeConfig`` themselves.
ConsolidatedFunctionResult = tuple[Any, NodeConfig | None | _NoResponse]
"""Return type for "consolidated" functions.

Return type for "consolidated" functions that do either or both of:
- doing some work
- specifying the next node to transition to after the work is done

The first tuple element is the function-call result delivered to the LLM.
Any JSON-serializable value is accepted (matching Pipecat's upstream
``FunctionCallResultCallback`` contract). The second element is the next node
to transition to, ``None`` to stay on the current node and respond, or
:data:`NO_RESPONSE` to finish without transitioning or responding. Pass a
``None`` *result* to signal a transition-only handler; FlowManager substitutes
an acknowledgement result.
"""


ZeroArgFunctionHandler = Callable[[], Awaitable[Any]]
"""Function handler that takes no arguments.

.. deprecated:: 1.5.0
    Use :data:`FlowFunctionHandler` (``(args, flow_manager)``) instead. Will be
    removed in 2.0.0.

Returns:
    Any JSON-serializable value, or a :data:`ConsolidatedFunctionResult`
    tuple to also specify the next node.
"""

LegacyFunctionHandler = Callable[[FlowArgs], Awaitable[Any]]
"""Legacy function handler that only receives arguments.

.. deprecated:: 1.5.0
    Use :data:`FlowFunctionHandler` (``(args, flow_manager)``) instead. Will be
    removed in 2.0.0.

Args:
    args: Dictionary of arguments from the function call.

Returns:
    Any JSON-serializable value, or a :data:`ConsolidatedFunctionResult`
    tuple to also specify the next node.
"""

FlowFunctionHandler = Callable[[FlowArgs, "FlowManager"], Awaitable[Any]]
"""Modern function handler that receives both arguments and flow_manager.

Args:
    args: Dictionary of arguments from the function call.
    flow_manager: Reference to the FlowManager instance.

Returns:
    Any JSON-serializable value, or a :data:`ConsolidatedFunctionResult`
    tuple to also specify the next node.
"""


FunctionHandler = ZeroArgFunctionHandler | LegacyFunctionHandler | FlowFunctionHandler
"""Union type for function handlers supporting 0-arg, legacy, and modern patterns."""


FlowsDirectFunction = Callable[..., Awaitable[ConsolidatedFunctionResult]]
"""Type alias for "direct" functions with automatic metadata extraction.

"Direct" functions have their definition automatically extracted from the
function signature and docstring. This can be used in :data:`NodeConfig`
directly, in lieu of a :class:`FlowsFunctionSchema` or function definition
dict.

Expected shape:

.. code-block:: python

    async def f(flow_manager: FlowManager, **params) -> ConsolidatedFunctionResult:
        ...

where ``**params`` are any named parameters described by the function's
docstring.

This is defined as ``Callable[..., ...]`` rather than a Protocol because
Python's Protocol system cannot express "any concrete named-parameter list"
against ``**kwargs: Any`` — a function with named params like ``llm: str``
is not structurally compatible with a ``**kwargs: Any`` protocol signature.
Runtime validation of the expected shape happens in
:meth:`FlowsDirectFunctionWrapper.validate_function`.
"""


@dataclass
class FlowsFunctionSchema:
    """Function schema with Flows-specific properties.

    This class extends a standard function schema with the Flows-specific
    ``handler`` that runs when the function is called, plus its call options.

    Parameters:
        name: Name of the function.
        description: Description of the function.
        properties: Dictionary defining parameter types and descriptions.
        required: List of required parameter names.
        handler: Function handler to process the function call.
        cancel_on_interruption: Whether to cancel this function call when an
            interruption occurs. Defaults to False.
        timeout_secs: Optional per-tool timeout in seconds, overriding the global
            ``function_call_timeout_secs``. Defaults to None (use global timeout).
        metadata: JSON-serializable data the application attaches to the
            function. Flows never acts on it and never sends it to the LLM. An
            RTVI client receives it when the function's call enters a node, so
            keep anything the end user should not see out of it.
    """

    name: str
    description: str
    properties: dict[str, Any]
    required: list[str]
    handler: FunctionHandler
    cancel_on_interruption: bool = False
    timeout_secs: float | None = None
    metadata: dict[str, Any] | None = None

    def to_function_schema(self) -> FunctionSchema:
        """Convert to a standard FunctionSchema for use with LLMs.

        Returns:
            FunctionSchema without flow-specific fields.
        """
        return FunctionSchema(
            name=self.name,
            description=self.description,
            properties=self.properties,
            required=self.required,
        )


@dataclass
class NodeEntered:
    """Where a flow has just arrived, as passed to ``on_node_entered`` handlers.

    Parameters:
        node: The node entered, by name.
        previous_node: The node the flow left, or None when this is the first
            node.
        function: The function whose call caused the move, or None when the
            node was set directly (``initialize``, ``set_node_from_config``).
        metadata: The entered node's ``metadata``, or None.
        function_metadata: The ``metadata`` of ``function``, or None.
        parent: When the entered node is a node of a subflow, the name of the
            node that runs the subflow; None otherwise.
    """

    node: str
    previous_node: str | None = None
    function: str | None = None
    metadata: dict[str, Any] | None = None
    function_metadata: dict[str, Any] | None = None
    parent: str | None = None


@dataclass(frozen=True, eq=False)
class FlowNode:
    """A node, as the code that runs at it is handed it.

    A direct function or hook with a parameter annotated ``FlowNode`` is
    handed the node it was offered at or hooked to, even if the flow moves
    while it runs; the LLM never sees the parameter. The annotation must be
    ``FlowNode`` itself: one built from it, such as ``FlowNode | None``, is
    refused with :class:`~pipecat.flows.InvalidFunctionError`. Each entry into
    a node hands out a node of its own, so compare nodes by ``name``.

    Example::

        async def check_stock(flow_manager: FlowManager, node: FlowNode, item: str):
            '''Check whether an item is in stock.'''
            logger.info(f"Checking stock at {node.name}")
            ...

    Parameters:
        name: The node's name: ``<parent>.<node>`` for a node of a subflow.
        parent: For a node of a subflow, the name of the node that runs the
            subflow; None otherwise.
        metadata: The node's ``metadata``, or None.
        data: The node's ``data``, or None. A :class:`NodeData` subclass reads
            it as a model.
    """

    name: str
    parent: str | None = None
    metadata: Mapping[str, Any] | None = None
    data: Mapping[str, Any] | None = None
    # FlowManager's record of the entry that handed the node out.
    _visit: object | None = field(default=None, repr=False, kw_only=True)


class NodeData(BaseModel):
    """A base for the typed ``data`` of a node.

    A direct function or hook with a parameter annotated with a subclass is
    handed its node's ``data``, read by :meth:`from_node`; the LLM never sees
    the parameter. As with :class:`FlowNode`, the annotation must be the
    subclass itself. A :class:`~pipecat.flows.Flow` checks the data of every
    node that offers the function as it is built.

    Example::

        class Lookup(NodeData):
            table: str
            limit: int = 10

        async def search(flow_manager: FlowManager, lookup: Lookup, query: str):
            '''Search the records for a query.'''
            ...
    """

    @classmethod
    def from_node(cls, node: FlowNode) -> Self:
        """Read a node's data as this model.

        Override it to read the data some other way.

        Args:
            node: The node.

        Returns:
            The node's ``data`` validated as this model, with no ``data``
            read as an empty mapping.

        Raises:
            pydantic.ValidationError: If the data doesn't fit the model.
        """
        return cls.model_validate(dict(node.data or {}))


def _is_node_parameter(hint: Any) -> bool:
    """Whether a parameter annotated ``hint`` is filled in with the node or its data."""
    return hint is FlowNode or (inspect.isclass(hint) and issubclass(hint, NodeData))


def _mentions_node_parameter(hint: Any) -> bool:
    """Whether ``hint`` is, or is built from, a type Flows fills in."""
    if isinstance(hint, list):
        # The parameter list of a Callable.
        return any(_mentions_node_parameter(item) for item in hint)
    return _is_node_parameter(hint) or any(_mentions_node_parameter(a) for a in get_args(hint))


def _node_parameters(function: Callable) -> dict[str, Any]:
    """The parameters of ``function`` after its first that Flows fills in, with their types.

    Raises:
        ~pipecat.flows.InvalidFunctionError: If a parameter's annotation is
            built from :class:`FlowNode` or a :class:`NodeData` subclass
            without being one, such as ``FlowNode | None``.
    """
    hints = get_type_hints(function)
    parameters: dict[str, Any] = {}
    for name in list(inspect.signature(function).parameters)[1:]:
        hint = hints.get(name)
        if _is_node_parameter(hint):
            parameters[name] = hint
        elif _mentions_node_parameter(hint):
            raise InvalidFunctionError(
                f"{getattr(function, '__name__', repr(function))} parameter '{name}' is "
                f"annotated {hint}, which Flows can't fill in: annotate it FlowNode or a "
                "NodeData subclass itself"
            )
    return parameters


def flows_tool_options(
    *, cancel_on_interruption: bool = False, timeout_secs: float | None = None
) -> Callable[[Callable], Callable]:
    """Configure a Flows direct function's call options.

    This decorator is optional; use it to override the defaults for a Flows
    direct function (an async function whose first parameter is ``flow_manager``).

    Args:
        cancel_on_interruption: Whether to cancel the function call when the user
            interrupts. Defaults to False.
        timeout_secs: Optional per-tool timeout in seconds, overriding the global
            ``function_call_timeout_secs``. Defaults to None (use global timeout).

    Returns:
        A decorator that attaches the metadata to the function.

    Example::

        @flows_tool_options(cancel_on_interruption=False, timeout_secs=30)
        async def long_running_task(flow_manager: FlowManager, query: str):
            '''Perform a long-running task that should not be cancelled on interruption.'''
            # ... implementation
            return {"status": "complete"}, None
    """
    return tool_options(cancel_on_interruption=cancel_on_interruption, timeout_secs=timeout_secs)


@deprecated(
    "`flows_direct_function` is deprecated since 1.5.0 and will be removed in 2.0.0. "
    "Use `flows_tool_options` instead."
)
def flows_direct_function(
    *, cancel_on_interruption: bool = False, timeout_secs: float | None = None
) -> Callable[[Callable], Callable]:
    """Configure a Flows direct function's call options.

    .. deprecated:: 1.5.0
        Renamed to :func:`flows_tool_options` to align with Pipecat's
        ``@tool_options`` and make clearer that it configures call options.
        Will be removed in 2.0.0.

    Args:
        cancel_on_interruption: Whether to cancel the function call when the user
            interrupts. Defaults to False.
        timeout_secs: Optional per-tool timeout in seconds, overriding the global
            ``function_call_timeout_secs``. Defaults to None (use global timeout).

    Returns:
        A decorator that attaches the metadata to the function.
    """
    return flows_tool_options(
        cancel_on_interruption=cancel_on_interruption, timeout_secs=timeout_secs
    )


class FlowsDirectFunctionWrapper(BaseDirectFunctionWrapper):
    """Wrapper around a FlowsDirectFunction for metadata extraction and invocation.

    The wrapper:

    - extracts metadata from the function signature and docstring
    - generates a corresponding FunctionSchema
    - helps with function invocation

    A parameter annotated :class:`FlowNode` or with a :class:`NodeData`
    subclass is left out of the schema and filled in on invocation.
    """

    @classmethod
    def special_first_param_name(cls) -> str:
        """Get the special first parameter name for Flows direct functions.

        Returns:
            The string "flow_manager" which is expected as the first parameter.
        """
        return "flow_manager"

    @classmethod
    def validate_function(cls, function: Callable) -> None:
        """Validate the function signature and docstring.

        Args:
            function: The function to validate.

        Raises:
            ~pipecat.flows.InvalidFunctionError: If the function does not meet the requirements.
        """
        try:
            super().validate_function(function)
        except Exception as e:
            raise InvalidFunctionError(str(e)) from e

    def _initialize_metadata(self):
        """Initialize metadata from function signature, docstring, and decorator.

        Raises:
            ~pipecat.flows.InvalidFunctionError: If a parameter takes a value JSON can't hold.
        """
        self._node_parameters = _node_parameters(self.function)
        try:
            super()._initialize_metadata()
        except TypeError as e:
            raise InvalidFunctionError(str(e)) from e
        for name in self._node_parameters:
            self.properties.pop(name, None)
        self.required = [name for name in self.required if name not in self._node_parameters]
        # Read the call options attached by @flows_tool_options (built on Pipecat's
        # @tool_options, which stores them under the _pipecat_* attributes). Fall
        # back to Flows' defaults when the function is undecorated.
        self.cancel_on_interruption = getattr(
            self.function, "_pipecat_cancel_on_interruption", False
        )
        self.timeout_secs = getattr(self.function, "_pipecat_timeout_secs", None)

    def _typehint_to_jsonschema(self, type_hint: Any) -> dict[str, Any]:
        # The LLM never sees a parameter Flows fills in, so its type isn't read.
        if _is_node_parameter(type_hint):
            return {}
        return super()._typehint_to_jsonschema(type_hint)

    async def invoke(
        self, args: Mapping[str, Any], flow_manager: "FlowManager", *, node: FlowNode | None = None
    ):
        """Invoke the wrapped function with the provided arguments.

        Args:
            args: Arguments to pass to the function. One named like a
                parameter Flows fills in is dropped.
            flow_manager: FlowManager instance for function execution context.
            node: The node the function was offered at, for its
                :class:`FlowNode` and :class:`NodeData` parameters.

        Returns:
            The result of the function call.

        Raises:
            ValueError: If an argument isn't one of its enum's values.
            ~pipecat.flows.FlowError: If the function takes its node and
                ``node`` is None.
        """
        arguments = self._from_json(
            {key: value for key, value in args.items() if key not in self._node_parameters}
        )
        if self._node_parameters:
            if node is None:
                raise FlowError(f"Function {self.name} takes the node it runs at, but has none")
            for name, hint in self._node_parameters.items():
                arguments[name] = node if hint is FlowNode else hint.from_node(node)
        return await self.function(flow_manager=flow_manager, **arguments)


def _wrap_hook(hook: Callable) -> FlowsDirectFunctionWrapper:
    """``hook`` wrapped to run as a node's ``on_enter`` or ``on_leave`` hook.

    A hook is a direct function the LLM never calls, so each parameter Flows
    doesn't fill in needs a default.

    Raises:
        ~pipecat.flows.InvalidFunctionError: If ``hook`` has a parameter that
            would have to come from the LLM.
        Exception: If ``hook`` isn't a valid direct function.
    """
    wrapper = FlowsDirectFunctionWrapper(hook)
    if wrapper.required:
        raise InvalidFunctionError(
            f"Hook {wrapper.name} takes {', '.join(repr(p) for p in wrapper.required)}, which "
            "nothing fills in: give it a default, or annotate it FlowNode or a NodeData subclass"
        )
    return wrapper


def get_or_generate_node_name(node_config: NodeConfig) -> str:
    """Get the node name from configuration or generate a UUID if not set.

    Args:
        node_config: Node configuration dictionary.

    Returns:
        Node name from config or generated UUID string.
    """
    return node_config.get("name", str(uuid.uuid4()))
