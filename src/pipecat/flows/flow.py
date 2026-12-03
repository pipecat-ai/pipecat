#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A flow config joined to the application's handlers.

A :class:`Flow` is a :class:`~pipecat.flows.FlowConfig` joined to the code it
names: the config's nodes turned into runnable
:data:`~pipecat.flows.NodeConfig` dicts, with every tool reference resolved
to a Flows direct function, every ``transition_only`` function built from the
config alone, and every transition wired to the node the config names.

Constructing a flow validates the references the config could not: each
tool exists and has a valid direct-function signature, each ``function``
action names a callable, each hook is valid, and each node's data fits the
:class:`~pipecat.flows.NodeData` its tools and hooks take. Tool return values
are checked at call time: a tool returns its result, alone or as
``(result, TRANSITION_IN_YAML)``, and the config decides the next node. Any
two-item tuple is read as ``(result, next node)``, so a result that is itself
one must be returned as ``(result, TRANSITION_IN_YAML)``. A sentinel returned
alone has no result, and a ``None`` result is acknowledged to the LLM.
``{{ key }}`` placeholders in prompts are left in place and each node is built
with ``render_placeholders`` set, so :class:`~pipecat.flows.FlowManager` fills
them from its state when it enters the node.

A config's subflows are flattened before anything is built: a subflow's nodes
are copied in once for each node that runs it, under the name
``<node>.<subflow node>``, with every transition and exit pointing at the
node it leads to.
"""

import inspect
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from loguru import logger
from pydantic import ValidationError

from pipecat.flows.config import RETURN, case_key
from pipecat.flows.exceptions import FlowError, FlowProblem, FlowReferenceError
from pipecat.flows.types import (
    NO_RESPONSE,
    TRANSITION_IN_YAML,
    ActionConfig,
    ConsolidatedFunctionResult,
    ContextStrategyConfig,
    ExitConfig,
    FlowArgs,
    FlowNode,
    FlowsDirectFunction,
    FlowsDirectFunctionWrapper,
    FlowsFunctionSchema,
    NodeConfig,
    _wrap_hook,
)

if TYPE_CHECKING:
    from pipecat.flows.config import FlowConfig
    from pipecat.flows.manager import FlowManager


class Flow:
    """A :class:`~pipecat.flows.FlowConfig` joined to handlers.

    A :class:`~pipecat.flows.FlowManager` runs it::

        config = FlowConfig.from_file("flow.yaml")
        flow = Flow(config, handlers=handlers)
        flow_manager = FlowManager(...)
        await flow_manager.initialize(flow, state={"caller_name": caller_name})

    Its node configs also work with a manager set up by hand, as
    ``FlowManager(..., global_functions=flow.global_functions)`` and
    ``initialize(flow.initial_node)``.
    """

    def __init__(
        self,
        config: "FlowConfig",
        *,
        handlers: Mapping[str, Callable] | Sequence[Mapping[str, Callable] | Any] | Any,
    ):
        """Join a config to the handlers it refers to.

        Args:
            config: The flow config.
            handlers: The Python behind the config: the direct functions
                that implement its tools and the callables that implement
                its actions. A mapping of names to callables, or any object
                whose attributes are the callables, typically a module. A
                list or tuple of those lets tools and action handlers live in
                separate modules; a name that resolves to different callables
                in more than one of them is an error rather than a silent
                choice. Only the names the config references are looked up.

        Raises:
            ~pipecat.flows.FlowReferenceError: If a referenced tool or handler
                is missing or ambiguous, or a tool is not a valid direct
                function. Every such problem is collected and reported
                together.
        """
        self._config = config
        self._handlers = list(handlers) if isinstance(handlers, (list, tuple)) else [handlers]
        self._problems: list[FlowProblem] = []

        nodes, global_functions, self._entries, parents = _flatten(config)
        # Each node as its code is handed it, to check the data its tools read.
        self._flow_nodes = {
            name: FlowNode(name, parent=parents.get(name), metadata=node.metadata, data=node.data)
            for name, node in nodes.items()
        }
        self._nodes: dict[str, NodeConfig] = {
            name: self._build_node(name, node) for name, node in nodes.items()
        }
        for name, parent in parents.items():
            self._nodes[name]["parent"] = parent
        # An exit holds the node config it leads to, so every node is built first.
        for name, node in nodes.items():
            if node.exits:
                self._nodes[name]["exits"] = {
                    exit_name: self._build_exit(way_out)
                    for exit_name, way_out in node.exits.items()
                }
        self._global_functions = [
            schema
            for ref in global_functions
            if (schema := self._build_function(ref, where="global_functions", node=None))
        ]
        # Building continues past each problem so all of them are found; the
        # partially built state never escapes because this raise comes last.
        if self._problems:
            raise FlowReferenceError(self._problems)

    @property
    def config(self) -> "FlowConfig":
        """The config this flow was constructed from."""
        return self._config

    @property
    def initial_node(self) -> NodeConfig:
        """The node config the flow starts in."""
        return self._nodes[self._entries[self._config.initial_node]]

    @property
    def global_functions(self) -> list[FlowsFunctionSchema | FlowsDirectFunction]:
        """Tools available at every node, for ``FlowManager(global_functions=...)``.

        A fresh list each time, so the caller may extend it.
        """
        return list(self._global_functions)

    def node(self, name: str) -> NodeConfig:
        """The node config for ``name``.

        Args:
            name: A node name from the config, or ``<node>.<subflow node>``
                for a node of a subflow. For a node that runs a subflow, this
                is the subflow's first node.

        Raises:
            ~pipecat.flows.FlowError: If the config has no such node.
        """
        try:
            return self._nodes[self._entries.get(name, name)]
        except KeyError:
            raise FlowError(f"flow has no node '{name}'") from None

    # Building

    def _build_node(self, name: str, node: "FlowConfig.Node") -> NodeConfig:
        where = f"node '{name}'"
        config: NodeConfig = {
            "name": name,
            "task_messages": [{"role": m.role, "content": m.content} for m in node.task_messages],
            "respond_immediately": node.respond_immediately,
            "render_placeholders": True,
        }
        if node.role_message is not None:
            config["role_message"] = node.role_message
        if node.functions:
            config["functions"] = [
                schema
                for ref in node.functions
                if (schema := self._build_function(ref, where=where, node=name))
            ]
        if node.pre_actions:
            config["pre_actions"] = [
                self._build_action(a, where=f"{where} pre_actions", node=name)
                for a in node.pre_actions
            ]
        if node.post_actions:
            config["post_actions"] = [
                self._build_action(a, where=f"{where} post_actions", node=name)
                for a in node.post_actions
            ]
        if node.on_enter:
            config["on_enter"] = self._build_hooks(
                node.on_enter, where=f"{where} on_enter", node=name
            )
        if node.on_leave:
            config["on_leave"] = self._build_hooks(
                node.on_leave, where=f"{where} on_leave", node=name
            )
        strategy = node.context_strategy_enum()
        if strategy is not None:
            config["context_strategy"] = ContextStrategyConfig(strategy=strategy)
        if node.metadata is not None:
            config["metadata"] = node.metadata
        if node.data is not None:
            config["data"] = node.data
        return config

    def _build_function(
        self, ref: "FlowConfig.Function", *, where: str, node: str | None
    ) -> FlowsFunctionSchema | None:
        """Build the schema for one function entry, or record why it cannot be built."""
        if ref.transition_only:
            return FlowsFunctionSchema(
                name=ref.name,
                description=ref.description or "",
                properties={},
                required=[],
                handler=self._make_transition_handler(ref),
                metadata=ref.metadata,
            )
        function = self._lookup(ref.name, kind="tool", where=where, node=node)
        if function is None:
            return None
        try:
            wrapper = _ConfiguredFunction(function, ref=ref, flow=self, where=where)
        except Exception as e:
            self._problem(
                "invalid_tool",
                f"{where} tool '{ref.name}' is not a valid direct function: {e}",
                node=node,
                function=ref.name,
            )
            return None
        _warn_if_annotated_with_node(function, ref.name, where)
        self._check_node_data(
            wrapper,
            ref.name,
            where,
            [self._flow_nodes[node]] if node else list(self._flow_nodes.values()),
        )

        # The config's name is the tool's identity: it is what the LLM sees,
        # what the config's other entries and the evals refer to, and it may
        # map several names to one callable.
        schema = wrapper.to_function_schema()
        return FlowsFunctionSchema(
            name=ref.name,
            description=schema.description,
            properties=schema.properties,
            required=schema.required,
            handler=wrapper if wrapper._node_parameters else _plain_handler(wrapper),
            cancel_on_interruption=wrapper.cancel_on_interruption,
            timeout_secs=wrapper.timeout_secs,
            metadata=ref.metadata,
        )

    def _build_exit(self, way_out: "FlowConfig.Exit") -> ExitConfig:
        target = way_out.transition_to
        config: ExitConfig = {
            "transition_to": self._nodes[target] if target is not None else None,
            "later": way_out.later,
            "save": list(way_out.save),
        }
        if way_out.save_as is not None:
            config["save_as"] = way_out.save_as
        return config

    def _build_action(self, action: "FlowConfig.Action", *, where: str, node: str) -> ActionConfig:
        config: ActionConfig = {"type": action.type}
        if action.handler is not None:
            handler = self._lookup(action.handler, kind="action handler", where=where, node=node)
            if handler is not None:
                config["handler"] = handler
        for key, value in action.extras().items():
            config[key] = value  # type: ignore[literal-required]
        return config

    def _build_hooks(self, names: list[str], *, where: str, node: str) -> list[Callable]:
        """Resolve a node's hooks, recording why any of them can't be used."""
        hooks = []
        for name in names:
            hook = self._lookup(name, kind="hook", where=where, node=node)
            if hook is None:
                continue
            try:
                wrapper = _wrap_hook(hook)
            except Exception as e:
                self._problem(
                    "invalid_hook", f"{where} hook '{name}' is not a valid hook: {e}", node=node
                )
                continue
            self._check_node_data(wrapper, name, where, [self._flow_nodes[node]], kind="hook")
            hooks.append(hook)
        return hooks

    def _lookup(self, name: str, *, kind: str, where: str, node: str | None) -> Callable | None:
        """Resolve ``name`` in the handlers, or record why it cannot be resolved."""
        is_tool = kind == "tool"
        matches: dict[int, tuple[Any, Callable]] = {}
        for index, namespace in enumerate(self._handlers):
            if isinstance(namespace, Mapping):
                target = namespace.get(name)
            else:
                target = getattr(namespace, name, None)
            # The same callable reachable through two namespaces is one tool,
            # not a conflict.
            if target is not None and id(target) not in matches:
                matches[id(target)] = (index, target)
        if len(matches) > 1:
            found = ", ".join(self._describe_namespace(i) for i, _ in matches.values())
            self._problem(
                "ambiguous_tool" if is_tool else "ambiguous_handler",
                f"{where} {kind} '{name}' is defined in more than one of the handlers ({found})",
                node=node,
                function=name if is_tool else None,
            )
            return None
        target = next(iter(matches.values()))[1] if matches else None
        if target is None:
            self._problem(
                "missing_tool" if is_tool else "missing_handler",
                f"{where} references {kind} '{name}', which is not in the handlers",
                node=node,
                function=name if is_tool else None,
            )
            return None
        if not callable(target):
            self._problem(
                "invalid_tool" if is_tool else "missing_handler",
                f"{where} {kind} '{name}' is not callable",
                node=node,
                function=name if is_tool else None,
            )
            return None
        return target

    def _check_node_data(
        self,
        wrapper: FlowsDirectFunctionWrapper,
        name: str,
        where: str,
        nodes: list[FlowNode],
        *,
        kind: str = "tool",
    ) -> None:
        """Record each node whose data doesn't fit a :class:`NodeData` the tool or hook takes."""
        for parameter, hint in wrapper._node_parameters.items():
            if hint is FlowNode:
                continue
            for node in nodes:
                try:
                    hint.from_node(node)
                except Exception as e:
                    self._problem(
                        "invalid_node_data",
                        f"{where} {kind} '{name}' takes {parameter}: {hint.__name__}, which the "
                        f"data of node '{node.name}' doesn't fit: {_one_line(e)}",
                        node=node.name,
                        function=name if kind == "tool" else None,
                    )

    def _describe_namespace(self, index: int) -> str:
        namespace = self._handlers[index]
        name = getattr(namespace, "__name__", None)
        return f"handlers[{index}] {name}" if isinstance(name, str) else f"handlers[{index}]"

    def _problem(
        self, code: str, message: str, *, node: str | None = None, function: str | None = None
    ) -> None:
        self._problems.append(FlowProblem(code, message, node=node, function=function))

    # Calling

    def _make_transition_handler(
        self, ref: "FlowConfig.Function"
    ) -> Callable[[FlowArgs, "FlowManager"], Any]:
        async def handler(
            args: FlowArgs, flow_manager: "FlowManager"
        ) -> ConsolidatedFunctionResult:
            return None, self._nodes[ref.transition_to]  # type: ignore[index]

        return handler

    def _destination(
        self, ref: "FlowConfig.Function", result: Any, where: str
    ) -> NodeConfig | None:
        target = ref.transition_to
        if target is None:
            return None
        if isinstance(target, str):
            return self._nodes[target]

        if not isinstance(result, Mapping) or target.field not in result:
            raise FlowError(
                f"{where} tool '{ref.name}' branches on result field '{target.field}', "
                f"but its result has no such field"
            )
        node_name = target.cases.get(case_key(result[target.field]), target.default)
        if node_name is None:
            logger.debug(f"{where} tool '{ref.name}': no branch case matched, staying")
            return None
        return self._nodes[node_name]


class _ConfiguredFunction(FlowsDirectFunctionWrapper):
    """A tool a config names, whose next node is the one its config entry leads to.

    It is the handler of a tool that takes its node, which FlowManager invokes
    with the node it was offered at. Any other tool's handler is
    :func:`_plain_handler` of it.
    """

    def __init__(self, function: Callable, *, ref: "FlowConfig.Function", flow: Flow, where: str):
        self._ref = ref
        self._flow = flow
        self._where = where
        super().__init__(function)
        self.name = ref.name

    async def invoke(
        self, args: Mapping[str, Any], flow_manager: "FlowManager", *, node: FlowNode | None = None
    ) -> ConsolidatedFunctionResult:
        """Run the tool, then pick the next node from its result."""
        response = await super().invoke(args, flow_manager, node=node)
        result, next_node = _check_contract(response, self._ref.name, self._where)
        if self._ref.save or self._ref.save_as is not None:
            # Saved before the next node is chosen, so its prompts can name them.
            _save(flow_manager.state, result, self._ref.save, self._ref.save_as)
        if next_node is NO_RESPONSE:
            return result, NO_RESPONSE
        return result, self._flow._destination(self._ref, result, self._where)

    async def __call__(
        self, args: FlowArgs, flow_manager: "FlowManager"
    ) -> ConsolidatedFunctionResult:
        """Run the tool as a handler, at no node."""
        return await self.invoke(args, flow_manager)


def _plain_handler(function: _ConfiguredFunction) -> Callable[[FlowArgs, "FlowManager"], Any]:
    """``function`` as a plain async function, for a tool that doesn't take its node.

    A coroutine function like any other handler, which a deep copy of its node
    config shares rather than copying the flow behind it.
    """

    async def handler(args: FlowArgs, flow_manager: "FlowManager") -> ConsolidatedFunctionResult:
        return await function.invoke(args, flow_manager)

    return handler


def _flatten(
    config: "FlowConfig",
) -> tuple[
    dict[str, "FlowConfig.Node"], list["FlowConfig.Function"], dict[str, str], dict[str, str]
]:
    """Copy each subflow in under the node that runs it.

    Returns:
        The nodes to build, keyed by the name each is built under; the global
        functions; for every node name in the config, the name of the built
        node it leads to; and, for every node copied from a subflow, the name
        of the node that runs the subflow. Every transition in the nodes and
        functions returned names a built node.
    """

    def entry(name: str) -> str:
        flow = config.nodes[name].flow
        return name if flow is None else f"{name}.{config.flows[flow].initial_node}"

    nodes: dict[str, FlowConfig.Node] = {}
    parents: dict[str, str] = {}
    for name, node in config.nodes.items():
        if node.flow is None:
            nodes[name] = _retarget_node(node, entry)
            continue

        def inside(target: str, name: str = name, return_to: str | None = node.return_to) -> str:
            if target == RETURN:
                return entry(return_to)  # type: ignore[arg-type]
            return f"{name}.{target}"

        for inner_name, inner in config.flows[node.flow].nodes.items():
            nodes[f"{name}.{inner_name}"] = _retarget_node(inner, inside)
            parents[f"{name}.{inner_name}"] = name

    global_functions = [_retarget(func, entry) for func in config.global_functions]
    return nodes, global_functions, {name: entry(name) for name in config.nodes}, parents


def _retarget_node(node: "FlowConfig.Node", resolve: Callable[[str], str]) -> "FlowConfig.Node":
    """A copy of ``node`` with each function's and exit's targets passed through ``resolve``."""
    update: dict[str, Any] = {"functions": [_retarget(func, resolve) for func in node.functions]}
    if node.exits:
        update["exits"] = {
            name: way_out.model_copy(update={"transition_to": resolve(way_out.transition_to)})
            if way_out.transition_to is not None
            else way_out
            for name, way_out in node.exits.items()
        }
    return node.model_copy(update=update)


def _retarget(func: "FlowConfig.Function", resolve: Callable[[str], str]) -> "FlowConfig.Function":
    target = func.transition_to
    if target is None:
        return func
    if isinstance(target, str):
        return func.model_copy(update={"transition_to": resolve(target)})
    branch = target.model_copy(
        update={
            "cases": {key: resolve(value) for key, value in target.cases.items()},
            "default": resolve(target.default) if target.default else None,
        }
    )
    return func.model_copy(update={"transition_to": branch})


def _save(state: dict[str, Any], result: Any, save: list[str], save_as: str | None) -> None:
    """Keep the ``save`` fields ``result`` has in ``state``, and all of it under ``save_as``."""
    if isinstance(result, Mapping):
        state.update({key: result[key] for key in save if key in result})
    if save_as is not None:
        state[save_as] = result


def _one_line(error: Exception) -> str:
    """``error`` described on one line."""
    if isinstance(error, ValidationError):
        return "; ".join(
            f"{'.'.join(str(part) for part in e['loc']) or 'data'}: {e['msg']}"
            for e in error.errors()
        )
    return str(error)


def _check_contract(response: Any, name: str, where: str) -> tuple[Any, Any]:
    """Check a tool's return value against the configured-flow contract.

    The module docstring gives the contract; ``(result, NO_RESPONSE)`` stays
    on the node without a bot turn. Returns ``(result, next)``.
    """
    if response is NO_RESPONSE or response is TRANSITION_IN_YAML:
        return None, response
    if not isinstance(response, tuple) or len(response) != 2:
        return response, TRANSITION_IN_YAML
    result, next_node = response
    if next_node is NO_RESPONSE or next_node is TRANSITION_IN_YAML:
        return result, next_node
    if isinstance(next_node, str):
        problem = f"returned node name '{next_node}'"
    elif next_node is None:
        problem = "returned None as the next node"
    else:
        problem = f"returned {type(next_node).__name__} as the next node"
    raise FlowError(
        f"{where} tool '{name}' {problem}. In a configured flow the config decides the "
        "next node, and any two-item tuple is read as (result, next node): return the "
        f"result alone, or return (result, {TRANSITION_IN_YAML!r}) if the result is itself "
        "a two-item tuple"
    )


def _warn_if_annotated_with_node(function: Callable, name: str, where: str) -> None:
    """Log when a tool's return annotation mentions ``NodeConfig``.

    A configured-flow tool never returns a node, so an annotation that names
    ``NodeConfig``, including ``NodeConfig | None`` and the
    ``ConsolidatedFunctionResult`` alias, says the tool was written for a flow
    built in Python.
    """
    try:
        annotation = inspect.signature(function).return_annotation
    except (TypeError, ValueError):
        return
    if annotation is inspect.Signature.empty:
        return
    text = annotation if isinstance(annotation, str) else repr(annotation)
    if "NodeConfig" in text:
        logger.warning(
            f"{where} tool '{name}' is annotated as returning a NodeConfig; "
            "in a configured flow it returns its result alone or as "
            f"(result, {TRANSITION_IN_YAML!r})"
        )
