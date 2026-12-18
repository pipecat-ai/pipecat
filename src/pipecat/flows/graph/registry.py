#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A bot's node types, the code behind them, and the catalog that describes them."""

import functools
import inspect
import typing
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from types import MappingProxyType
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field, ValidationError

from pipecat.flows import FlowConfig, FlowNode, node_placeholders
from pipecat.flows.config import RETURN
from pipecat.flows.graph.core import (
    EndNode,
    FlowConfigNode,
    GoToFlowNode,
    ReturnNode,
    StartNode,
    SubflowNode,
    TaskNode,
)
from pipecat.flows.graph.node import (
    _PROMPTS,
    Node,
    NodeDeclarationError,
    NodeDisplay,
    NodeSettings,
    Transition,
    _Code,
    _Exit,
    _fields,
    _Function,
    _FunctionKind,
    _Kind,
    _misread,
    _Outcome,
    _problems,
    _reads,
    _settings_named,
    function,
)
from pipecat.flows.graph.state import (
    StateDependency,
    StateField,
    StateVariable,
    _Access,
    _access,
    _described,
    _Fields,
    _StateIndex,
)
from pipecat.flows.types import FlowsDirectFunctionWrapper

_CORE: tuple[type[Node], ...] = (
    StartNode,
    FlowConfigNode,
    TaskNode,
    EndNode,
    ReturnNode,
    SubflowNode,
    GoToFlowNode,
)

_CORE_OF_KIND: dict[str, type[Node]] = {
    "entry": StartNode,
    "subflow": SubflowNode,
    "boundary": ReturnNode,
}

_KIND_EXITS: dict[str, tuple[_Exit, ...]] = {
    "entry": (_Exit("next"),),
    "subflow": (_Exit(RETURN, required=False),),
    "boundary": (),
}

_ExitSetting = Literal["transitions", "functions"]


class NodeCatalog(BaseModel):
    """A registry's node types, for an editor or a coding agent to draw graphs with.

    :meth:`NodeRegistry.catalog` writes it as a bot is built. It holds no
    code: a graph drawn from it is checked and run where the registry is.

    A node's exits, each the ``exit`` a wire from it names, are its type's
    ``exits``, then, for each setting in ``exit_settings`` in property order,
    those its items add: for ``transitions``, a required exit named as each
    item; for ``functions``, the same for each ``transition_only`` item, and
    the ``exits`` of the function each other item names in ``functions``.

    A ``required`` exit must be wired, and so must a ``subflow`` node's
    ``return`` when its subflow's graph has a ``boundary`` node. An unwired
    ``edge`` exit keeps the call at its node, an unwired ``later`` outcome
    leads nowhere, and an unwired ``branch`` case goes the way of
    ``default``, or stays at the node when that isn't wired either.

    Parameters:
        format: The catalog's format.
        node_types: The node types, the core ones first.
        functions: The functions a node type declares by name alone, and
            that a ``functions`` setting's items can name.
        global_functions: The functions offered at every node.
        actions: The handlers a node's actions can name.
        inputs: The state the bot's code sets before a flow starts, each a
            key or a path into a mapping under one, such as ``order.size``,
            with its description. A graph's prompts can name them.
        state: The state the bot's code sets during a call, in a hook, an
            action or a function, written as ``inputs`` are. A graph's
            prompts can name it too, at a node it is set before.
        state_fields: When any source declares field or dependency metadata,
            all known paths with descriptions, shapes and sources.
        access: Dependencies declared by handlers, keyed by source.
    """

    class Exit(BaseModel):
        """One of a node's exits.

        Parameters:
            id: The ``exit`` a wire from it names.
            label: Its label, for people.
            function: The function it belongs to.
            case: For a branch function, its case.
            required: Whether it must be wired.
            later: Whether the node's code can take it once the flow has left the node.
            save: For an outcome, result fields kept in state under their own names.
            save_as: For an outcome, the state key the whole result is kept under.
        """

        id: str
        label: str | None = None
        function: str | None = None
        case: str | None = None
        required: bool = True
        later: bool = False
        save: list[str] = Field(default_factory=list)
        save_as: str | None = None

    class Function(BaseModel):
        """A function a node offers.

        Parameters:
            name: The function's name, as the LLM sees it.
            kind: ``node`` (stays at the node), ``edge`` (one exit),
                ``branch`` (an exit per case) or ``transition_only`` (a
                transition with no code).
            description: What the LLM is told it is for. A transition's may
                name its node's settings as ``{{ settings.name }}``.
            parameters: What the LLM gives it, as JSON Schema.
            save: Result fields kept in state under their own names.
            save_as: The state key the whole result is kept under.
            exits: For one of the catalog's ``functions``, the exits it gives
                a node whose settings name it; empty elsewhere.
        """

        name: str
        kind: _FunctionKind
        description: str
        parameters: dict[str, Any]
        save: list[str] = Field(default_factory=list)
        save_as: str | None = None
        exits: list["NodeCatalog.Exit"] = Field(default_factory=list)

    class Action(BaseModel):
        """An action handler.

        Parameters:
            name: The name an action's ``handler`` gives.
            description: What it does.
        """

        name: str
        description: str = ""

    class NodeType(BaseModel):
        """A node type.

        Parameters:
            type: What a graph's node calls the node type.
            kind: ``node`` (a Flows node), ``entry`` (where a graph starts),
                ``subflow`` (runs a subflow) or ``boundary`` (the way back
                out of one).
            description: What the node type is, from its docstring.
            display: How it would like an editor to offer and draw it.
            settings: Its nodes' settings, as JSON Schema.
            exits: The exits every node of the type has, in order.
            exit_settings: The settings whose items add exits, each with what
                its items are: ``transitions`` or ``functions``.
            functions: The functions every node of the type offers.
            texts: The texts the type's code writes that Flows fills from
                state on entering a node of it: its role message and task
                messages where they aren't its settings, and the text of
                each ``tts_say`` action it declares. Each is as written,
                ``{{ settings.name }}`` and all, so an editor fills a
                node's settings into it to find the state it names.
            prompt_fields: Editable prompts and the local settings each can
                interpolate. An empty list means only state can be inserted.
        """

        type: str
        kind: _Kind
        description: str
        display: NodeDisplay = Field(default_factory=NodeDisplay)
        settings: dict[str, Any]
        exits: list["NodeCatalog.Exit"] = Field(default_factory=list)
        exit_settings: dict[str, _ExitSetting] = Field(default_factory=dict)
        functions: list["NodeCatalog.Function"] = Field(default_factory=list)
        texts: list[str] = Field(default_factory=list)
        prompt_fields: dict[str, list[str]] | None = None

    format: Literal["1"] = "1"
    node_types: list[NodeType]
    functions: list[Function] = Field(default_factory=list)
    global_functions: list[Function] = Field(default_factory=list)
    actions: list[Action] = Field(default_factory=list)
    inputs: dict[str, str] = Field(default_factory=dict)
    state: dict[str, str] = Field(default_factory=dict)
    state_fields: dict[str, StateVariable] | None = None
    access: dict[str, StateDependency] | None = None


class NodeRegistry(Mapping[str, Callable[..., Any]]):
    """A bot's node types and the code behind them.

    Build one once, at import, beside the node types::

        REGISTRY = NodeRegistry(
            node_types=[BookIn, LookUpRepair],
            functions=[look_up_part],
            inputs={"shop": "The shop's name."},
        )

    The core node types are always in it, first. A node type with the
    ``type`` of one already registered, or of one a node type brings along
    for its code, must subclass it and takes its place: that is how an
    application changes a core node type.

    It is also the read-only mapping of names to the code a graph's
    ``FlowConfig`` names, for ``Flow(config, handlers=registry)``: a function
    under its name, an action handler under its ``__name__``, and a hook
    under ``"<type>.<hook>"``, such as ``"go_to_flow.go"``.
    """

    def __init__(
        self,
        *,
        node_types: Sequence[type[Node]] = (),
        functions: Sequence[_Code | _Function] = (),
        actions: Sequence[Callable[..., Any]] = (),
        global_functions: Sequence[_Code | _Function] = (),
        inputs: _Fields | None = None,
        state: _Fields | None = None,
    ):
        """Gather and check the node types and the code behind them.

        Args:
            node_types: The application's node types, after the core ones, in
                the order an editor offers them.
            functions: Flows direct functions, or ``function(...)``
                declarations, that node types declare by name alone or a
                ``node`` node's settings name.
            actions: The handlers a node's actions name, by ``__name__``.
            global_functions: Functions offered at every node, given as
                ``functions`` are. They have no exits and can't take a node
                type's settings.
            inputs: The state the bot's code sets before a flow starts, each
                a key or a path into a mapping under one, such as
                ``order.size``, with a description or :class:`StateField`.
                A graph's prompts may
                name them, and a ``FlowConfig``'s ``inputs`` are their keys.
            state: State supplied externally during a call, such as from
                application events. Prefer :func:`state_access` for handlers.
                Each entry is
                written as ``inputs`` are. A graph's prompts may name it, and
                it isn't in a ``FlowConfig``'s ``inputs``, as it isn't set
                when a flow starts. Flows still fails to enter a node whose
                prompt names it before it is set.

        Raises:
            NodeDeclarationError: If a node type, function, action, input or
                state is wrong, a key is both an input and state, or two
                callables share a name.
        """
        self._types = MappingProxyType(_node_types(node_types))
        self._tools = _declared(functions, "function")
        self._globals = _declared(global_functions, "global function")
        self._actions = _actions(actions)
        required = _described(inputs or {}, "input")
        external = _described(state or {}, "state")
        self._inputs = MappingProxyType({k: v.description for k, v in required.items()})
        self._state = MappingProxyType({k: v.description for k, v in external.items()})
        if both := sorted(set(self._inputs) & set(self._state)):
            raise NodeDeclarationError(
                f"{', '.join(both)} is both an input, set before a flow starts, and state set "
                "during a call: declare it as one"
            )
        self._handlers = MappingProxyType(
            _handlers(self._types, self._tools, self._globals, self._actions)
        )
        self._index = _StateIndex()
        self._index.add("input", required)
        self._index.add("external", external)
        self._extended = any(
            isinstance(v, StateField) for v in (*(inputs or {}).values(), *(state or {}).values())
        )
        for source, declaration in self._declarations():
            fields = dict.fromkeys(declaration.save, StateField())
            if declaration.save_as:
                fields[declaration.save_as] = StateField()
            fields.update(declaration.outputs)
            self._extended |= bool(declaration.outputs)
            self._index.add(source, fields)
            if isinstance(declaration, _Function):
                self._index.handler(source, _access(declaration.implementation))
        for name, action in self._actions.items():
            self._index.handler(f"action.{name}", _access(action))
        for cls in self._types.values():
            self._index.handler(f"node.{cls.type}", cls._state_access())
            for hook in cls.hooks:
                self._index.handler(
                    f"node.{cls.type}.hook.{hook.name}", _access(hook.implementation)
                )
        self._view = _RegistryNodeTypes(self)

    def _declarations(self) -> Iterator[tuple[str, _Function | _Outcome]]:
        for name, tool in self._tools.items():
            yield f"function.{name}", tool
        for name, tool in self._globals.items():
            yield f"global.{name}", tool
        for cls in self._types.values():
            for offer in cls.functions:
                yield f"node.{cls.type}.function.{offer.name}", offer
            for exit in cls.outcomes:
                yield f"node.{cls.type}.outcome.{exit.name}", exit

    @property
    def node_types(self) -> Mapping[str, type[Node]]:
        """The node types, by ``type``: the core ones first, then the application's."""
        return self._types

    @property
    def inputs(self) -> Mapping[str, str]:
        """The state the bot's code sets before a flow starts, with descriptions."""
        return self._inputs

    @property
    def state(self) -> Mapping[str, str]:
        """The state the bot's code sets during a call, with descriptions."""
        return self._state

    def catalog(self) -> NodeCatalog:
        """The registry's node types, functions, actions, inputs and state, as a :class:`NodeCatalog`."""
        tools = self._tools
        return NodeCatalog(
            node_types=[_node_type_item(cls, tools) for cls in self._types.values()],
            functions=[_function_item(f, tools, exits=True) for f in tools.values()],
            global_functions=[_function_item(f, tools) for f in self._globals.values()],
            actions=[
                NodeCatalog.Action(name=name, description=inspect.getdoc(action) or "")
                for name, action in self._actions.items()
            ],
            inputs=dict(self._inputs),
            state=dict(self._state),
            state_fields=deepcopy(self._index.fields)
            if self._extended or self._index.access
            else None,
            access=deepcopy(self._index.access) or None,
        )

    def __getitem__(self, name: str) -> Callable[..., Any]:
        return self._handlers[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._handlers)

    def __len__(self) -> int:
        return len(self._handlers)


def _node_types(listed: Sequence[Any]) -> dict[str, type[Node]]:
    """The core node types, the listed ones and their companions, by ``type``, in order."""
    types: dict[str, type[Node]] = {cls.type: cls for cls in _CORE}
    for cls in listed:
        _check_type(cls)
        held = types.get(cls.type)
        if held is not None and not issubclass(cls, held):
            raise NodeDeclarationError(
                f"{cls.__qualname__} is called {cls.type!r}, as {held.__qualname__} is: a node "
                "type replaces another only as its subclass"
            )
        types[cls.type] = cls
    # Breadth first, so a companion comes after every node type that was listed.
    waiting = list(types.values())
    while waiting:
        needer = waiting.pop(0)
        for cls in needer._companions:
            _check_type(cls)
            held = types.get(cls.type)
            if held is None:
                types[cls.type] = cls
                waiting.append(cls)
            elif not issubclass(held, cls):
                raise NodeDeclarationError(
                    f"{needer.__qualname__} needs {cls.__qualname__}, but {held.__qualname__} "
                    f"is called {cls.type!r} and doesn't subclass it"
                )
    return types


def _check_type(cls: Any) -> None:
    if not (isinstance(cls, type) and issubclass(cls, Node) and hasattr(cls, "type")):
        raise NodeDeclarationError(f"{cls!r} isn't a node type: a Node subclass with a type")
    core = _CORE_OF_KIND.get(cls.kind)
    if core is not None and not issubclass(cls, core):
        raise NodeDeclarationError(
            f"{cls.__qualname__} is of kind {cls.kind!r}, so it subclasses {core.__name__}"
        )
    if cls.kind != "node" and (cls.functions or cls.outcomes or cls.hooks):
        raise NodeDeclarationError(
            f"{cls.__qualname__} isn't a Flows node, so it has no functions, outcomes or hooks"
        )
    _exit_settings(cls.Settings)


def _declared(listed: Sequence[Any], what: str) -> dict[str, _Function]:
    """Functions given to a registry, by name, each with what Flows runs for it."""
    declared: dict[str, _Function] = {}
    for item in listed:
        found = item if isinstance(item, _Function) else function(item)
        if found.implementation is None:
            raise NodeDeclarationError(f"{what} {found.name!r} is given without its code")
        if found.name in declared:
            raise NodeDeclarationError(f"two of the {what}s are called {found.name!r}")
        if found.bound is None:
            # Declared outside a node type, so its annotations are its module's.
            try:
                FlowsDirectFunctionWrapper(found.implementation)
            except Exception as error:
                raise NodeDeclarationError(
                    f"{what} {found.name!r} isn't a Flows direct function: {error}"
                ) from None
            found = replace(found, bound=found.implementation)
        declared[found.name] = found
    return declared


def _actions(listed: Sequence[Any]) -> dict[str, Callable[..., Any]]:
    actions: dict[str, Callable[..., Any]] = {}
    for action in listed:
        name = getattr(action, "__name__", None)
        if not callable(action) or not isinstance(name, str):
            raise NodeDeclarationError(f"action {action!r} isn't a function")
        if name in actions:
            raise NodeDeclarationError(f"two actions are called {name!r}")
        actions[name] = action
    return actions


def _handlers(
    types: Mapping[str, type[Node]],
    tools: Mapping[str, _Function],
    globals_: Mapping[str, _Function],
    actions: Mapping[str, Callable[..., Any]],
) -> dict[str, Callable[..., Any]]:
    """The code a graph's ``FlowConfig`` names, by name, one callable to a name."""
    handlers: dict[str, Callable[..., Any]] = {}
    owners: dict[str, str] = {}

    def add(name: str, code: Any, owner: str) -> None:
        held = handlers.setdefault(name, code)
        owners.setdefault(name, owner)
        if held is not code and (differ := _differ(held, code)):
            raise NodeDeclarationError(
                f"{name!r} is {differ}, in {owners[name]} and in {owner}: a name is one callable"
            )

    for name, tool in tools.items():
        add(name, tool.bound, "the registry's functions")
    for name, offered in globals_.items():
        if offered.kind != "node":
            raise NodeDeclarationError(
                f"global function {name!r} is offered at every node, where nothing wires its "
                "exits: declare it without edge= or cases="
            )
        if _reads(offered.bound):
            raise NodeDeclarationError(
                f"global function {name!r} is offered at nodes of every type, so it can't take "
                "one type's settings"
            )
        add(name, offered.bound, "the global functions")
    for name, action in actions.items():
        add(name, action, "the actions")
    for cls in types.values():
        owner = f"node type {cls.type!r}"
        for offered in cls.functions:
            if offered.name in globals_:
                raise NodeDeclarationError(
                    f"{owner} offers {offered.name!r}, which is a global function: Flows offers "
                    "that at every node already"
                )
            if offered.bound is not None:
                add(offered.name, offered.bound, owner)
            elif offered.kind != "transition_only" and offered.name not in tools:
                raise NodeDeclarationError(
                    f"{owner} offers {offered.name!r}, which isn't one of the registry's functions"
                )
            elif offered.kind != "transition_only" and (
                problem := _misread(cls.Settings, tools[offered.name].bound)
            ):
                raise NodeDeclarationError(f"{owner} offers {offered.name!r}, but it {problem}")
        for hook in cls.hooks:
            add(f"{cls.type}.{hook.name}", hook.bound, owner)
        fields = _fields(cls)
        if unknown := _unknown_actions([*fields["pre_actions"], *fields["post_actions"]], actions):
            raise NodeDeclarationError(
                f"{owner}'s actions name {', '.join(unknown)}, which none of the registry's "
                "actions is: name a handler for each action type Flows doesn't have"
            )
    return handlers


def _differ(held: Any, code: Any) -> str | None:
    """How two callables under one name differ, or None if Flows runs them alike.

    A function two node types declare may be a partial for each, annotated
    as that type resolves it.
    """
    if not (isinstance(held, functools.partial) and isinstance(code, functools.partial)):
        return "two callables"
    if held.func is not code.func or held.args != code.args:
        return "two callables"
    ours, theirs = held.__annotations__, code.__annotations__
    if changed := [name for name in {**ours, **theirs} if ours.get(name) != theirs.get(name)]:
        return f"one function with {', '.join(changed)} annotated differently"
    return None


def _unknown_actions(actions: Iterable[Mapping[str, Any]], known: Collection[str]) -> list[str]:
    """The handlers ``actions`` name that aren't ``known``, and the custom types that name none."""
    unknown = []
    for action in actions:
        handler = action.get("handler")
        if handler is not None and handler not in known:
            unknown.append(handler)
        elif handler is None and FlowConfig.Action.model_validate(action).registered_in_code:
            unknown.append(action["type"])
    return unknown


def _exit_settings(settings: type[NodeSettings]) -> dict[str, _ExitSetting]:
    """The settings whose items add functions and exits to a node, in order.

    ``list[Transition]`` adds transitions, and ``list[FlowConfigNode.Settings.Function]``
    the functions it names.

    Raises:
        NodeDeclarationError: If a setting holds either in another shape.
    """
    found: dict[str, _ExitSetting] = {}
    for name, field in settings.model_fields.items():
        items = typing.get_args(field.annotation)
        if typing.get_origin(field.annotation) is list and isinstance(items[0], type):
            if issubclass(items[0], Transition):
                found[name] = "transitions"
                continue
            if issubclass(items[0], FlowConfigNode.Settings.Function):
                found[name] = "functions"
                continue
        if _holds_exits(field.annotation):
            raise NodeDeclarationError(
                f"setting {settings.__qualname__}.{name} holds transitions or functions, which "
                "add exits only as list[Transition] or list[FlowConfigNode.Settings.Function]"
            )
    return found


def _holds_exits(annotation: Any) -> bool:
    if isinstance(annotation, type):
        return issubclass(annotation, Transition | FlowConfigNode.Settings.Function)
    return any(_holds_exits(arg) for arg in typing.get_args(annotation))


def _offered(
    cls: type[Node], settings: NodeSettings, tools: Mapping[str, _Function]
) -> list[_Function]:
    """The functions a node offers: its type's, then those its settings add, in order.

    One a setting names that ``tools`` lack is offered with no exits.
    """
    offered = list(cls.functions)
    for name, adds in _exit_settings(cls.Settings).items():
        for item in getattr(settings, name):
            if adds == "transitions" or item.transition_only:
                offered.append(
                    _Function(item.name, "transition_only", description=item.description)
                )
            else:
                offered.append(tools.get(item.name) or _Function(item.name, "node"))
    return offered


def _exits(cls: type[Node], offered: Sequence[_Function] | None = None) -> tuple[_Exit, ...]:
    """A node's exits: its kind's, or its functions' (``offered``, or its type's) and outcomes'."""
    if cls.kind in _KIND_EXITS:
        return _KIND_EXITS[cls.kind]
    functions = cls.functions if offered is None else offered
    return (*(e for f in functions for e in f.exits), *(o.exit for o in cls.outcomes))


def _prompt_fields(cls: type[Node]) -> dict[str, list[str]] | None:
    if issubclass(cls, FlowConfigNode):
        return {field: [] for field in (*_PROMPTS, "pre_actions", "post_actions")}
    if issubclass(cls, TaskNode):
        return {"task": [], "role": []}
    if issubclass(cls, EndNode):
        return {"text": []}
    if not cls._prompts_as_settings:
        return None
    fields = cls.Settings.model_fields
    names = [name for name in fields if name not in _PROMPTS]
    return {name: names for name in _PROMPTS if name in fields} or None


def _node_type_item(cls: type[Node], tools: Mapping[str, _Function]) -> NodeCatalog.NodeType:
    """A node type's catalog item."""
    return NodeCatalog.NodeType(
        type=cls.type,
        kind=cls.kind,
        description=inspect.getdoc(cls) or "",
        display=cls.display,
        settings=cls.Settings.model_json_schema(),
        exits=[_exit_item(e) for e in _exits(cls)],
        exit_settings=_exit_settings(cls.Settings),
        functions=[_function_item(f, tools) for f in cls.functions],
        texts=_own_texts(cls),
        prompt_fields=_prompt_fields(cls),
    )


def _function_item(
    declared: _Function, tools: Mapping[str, _Function], *, exits: bool = False
) -> NodeCatalog.Function:
    """A function's catalog item, described by its code or, if declared by name, the registry's."""
    code = declared.bound
    if code is None and declared.kind != "transition_only":
        code = tools[declared.name].bound
    description, properties, required = declared.description or "", {}, []
    if code is not None:
        wrapper = FlowsDirectFunctionWrapper(code)
        description, properties, required = (
            wrapper.description,
            wrapper.properties,
            wrapper.required,
        )
    return NodeCatalog.Function(
        name=declared.name,
        kind=declared.kind,
        description=description,
        parameters={"type": "object", "properties": properties, "required": required},
        save=list(declared.save),
        save_as=declared.save_as,
        exits=[_exit_item(e) for e in declared.exits] if exits else [],
    )


def _exit_item(way_out: _Exit) -> NodeCatalog.Exit:
    return NodeCatalog.Exit.model_validate(asdict(way_out))


@dataclass(frozen=True)
class _Resolved:
    """A graph's node as the graph rules see it, from its type and settings.

    With ``problems``, the settings don't fit the type, and the rest is the type's alone.

    Parameters:
        kind: The node type's kind.
        problems: What is wrong with the node's settings, a line each.
        exits: The node's exits, in order.
        functions: The names of the functions the node offers, in order.
        unknown_functions: Functions the settings name that the registry lacks.
        unknown_actions: Action handlers the settings name that the registry
            lacks, and action types Flows lacks that name no handler.
        subflow: For a ``subflow`` node, the subflow it runs.
        state: The state the node's prompts name, its settings filled in.
        own_state: The state the node type's own prompts name, which its
            code is relied on to set.
        handlers: Dependencies in execution order.
        offers: Resolved declarations including the node's save policy.
    """

    kind: _Kind
    problems: tuple[str, ...] = ()
    exits: tuple[_Exit, ...] = ()
    functions: tuple[str, ...] = ()
    unknown_functions: tuple[str, ...] = ()
    unknown_actions: tuple[str, ...] = ()
    subflow: str | None = None
    state: tuple[str, ...] = ()
    own_state: tuple[str, ...] = ()
    handlers: tuple[tuple[str, _Access], ...] = ()
    offers: tuple[_Function, ...] = ()


# The graph rules read node types only through this.
class _NodeTypes(Protocol):
    def resolve(self, node_type: str, settings: Mapping[str, Any]) -> _Resolved | None:
        """A node of ``node_type`` with ``settings``, or None for a type there isn't."""
        ...

    def global_functions(self) -> Collection[str]:
        """The names of the functions offered at every node."""
        ...

    def state(self) -> _StateIndex:
        """The state a prompt can name at any node: keys, and paths under them."""
        ...


class _RegistryNodeTypes:
    """A registry's node types, as a graph's rules see them."""

    def __init__(self, registry: NodeRegistry):
        self._registry = registry

    def resolve(self, node_type: str, settings: Mapping[str, Any]) -> _Resolved | None:
        registry = self._registry
        cls = registry._types.get(node_type)
        if cls is None:
            return None
        try:
            given = cls.Settings.model_validate(settings)
        except ValidationError as error:
            problems = tuple(_problems([e]) for e in error.errors())
            return _Resolved(cls.kind, problems=problems, exits=_exits(cls))
        if cls.kind != "node":
            subflow = given.subflow if isinstance(given, SubflowNode.Settings) else None
            return _Resolved(cls.kind, exits=_exits(cls), subflow=subflow)
        offered = _offered(cls, given, registry._tools)
        # The type's own functions are checked as the registry is built.
        misread = [
            f"function {f.name!r} {problem}"
            for f in offered[len(cls.functions) :]
            if f.bound is not None and (problem := _misread(cls.Settings, f.bound))
        ]
        tools = registry._tools
        # What Flows runs for each function: its own code, or the registry's of its name.
        code = [
            f.bound or tools[f.name].bound
            for f in offered
            if f.bound or (f.kind != "transition_only" and f.name in tools)
        ]
        fields = cls._flows_fields(given)
        actions = [*fields["pre_actions"], *fields["post_actions"]]
        return _Resolved(
            "node",
            problems=(
                *misread,
                *_unread(cls, given, [*code, *(h.bound for h in cls.hooks)]),
                *_unfilled(fields),
            ),
            exits=_exits(cls, offered),
            functions=tuple(f.name for f in offered),
            unknown_functions=tuple(
                f.name
                for f in offered
                if f.kind != "transition_only" and f.bound is None and f.name not in registry._tools
            ),
            unknown_actions=tuple(_unknown_actions(actions, registry._actions)),
            state=tuple(node_placeholders(fields)),
            own_state=_own_state(cls),
            offers=tuple(offered),
            handlers=tuple(_handlers_used(registry, cls, offered, fields)),
        )

    def global_functions(self) -> Collection[str]:
        return self._registry._globals.keys()

    def state(self) -> _StateIndex:
        return self._registry._index


def _handlers_used(
    registry: NodeRegistry, cls: type[Node], offered: Sequence[_Function], fields: Mapping[str, Any]
) -> Iterator[tuple[str, _Access]]:
    """Dependencies in call order. Leave hooks can supply later handlers, after prompt filling."""
    for phase in ("pre_actions", "enter", "function", "post_actions", "leave"):
        if phase in ("pre_actions", "post_actions"):
            for action in fields[phase]:
                name = action.get("handler")
                if name in registry._actions:
                    yield f"{phase}.{name}", _access(registry._actions[name])
        elif phase == "function":
            for f in (*offered, *registry._globals.values()):
                if f.kind != "transition_only":
                    tool = f if f.implementation else registry._tools.get(f.name)
                    if tool:
                        yield f"function.{f.name}", _access(tool.implementation)
        else:
            if phase == "enter":
                yield "enter", cls._state_access()
            for hook in cls.hooks:
                if hook.when == phase:
                    yield f"{phase}.{hook.name}", _access(hook.implementation)


def _own_texts(cls: type[Node]) -> list[str]:
    """The texts a node type's class writes that Flows fills from state.

    Its prompts are left out where they are its settings, which a node's settings hold.
    """
    fields = _fields(cls)
    texts = [] if cls._prompts_as_settings else _prompt_texts(fields)
    for key in ("pre_actions", "post_actions"):
        texts += [
            action["text"]
            for action in fields[key]
            if action.get("type") == "tts_say" and isinstance(action.get("text"), str)
        ]
    return texts


def _prompt_texts(fields: Mapping[str, Any]) -> list[str]:
    """A node's role message and the content of each of its task messages."""
    role = fields["role_message"]
    contents = [message["content"] for message in fields["task_messages"]]
    return [text for text in [role, *contents] if isinstance(text, str) and text]


def _own_state(cls: type[Node]) -> tuple[str, ...]:
    """The state a node type's own prompts name, as its class declares them."""
    return tuple(p for p in node_placeholders(_fields(cls)) if p.partition(".")[0] != "settings")


def _unread(cls: type[Node], settings: NodeSettings, code: Iterable[Any]) -> Iterator[str]:
    """A problem for each setting a node of type ``cls`` would read back as another value.

    A node's data holds its settings dumped as JSON, which fill in its
    prompts. They are read back with ``from_node`` as the type's ``Settings``
    and as each base of it that ``code``, the node's functions and hooks, takes.
    """
    written = settings.model_dump(mode="json")
    node = FlowNode(cls.type, data={"settings": written})
    readers = [cls.Settings, *(read for c in code if c is not None for read in _reads(c))]
    for reader in dict.fromkeys(r for r in readers if issubclass(cls.Settings, r)):
        try:
            read = reader.from_node(node).model_dump(mode="json")
        except ValidationError as error:
            yield (
                f"{reader.__qualname__} doesn't read the settings back from the node's data: "
                f"{_problems(error.errors())}"
            )
            continue
        for name, value in read.items():
            if name in written and written[name] != value:
                yield (
                    f"{name} is written to the node's data as {written[name]!r}, but "
                    f"{reader.__qualname__} reads it back as {value!r}"
                )


def _unfilled(fields: Mapping[str, Any]) -> Iterator[str]:
    """A problem for each ``{{ settings... }}`` left in a node's filled-in prompts.

    A setting's value goes in verbatim, so one naming a setting leaves a
    placeholder Flows would look up in state.
    """
    texts = [
        fields["role_message"] or "",
        *(message["content"] for message in fields["task_messages"]),
        *(
            action.get("text")
            for action in [*fields["pre_actions"], *fields["post_actions"]]
            if action.get("type") == "tts_say"
        ),
    ]
    for text in texts:
        for path in _settings_named(text) if isinstance(text, str) else ():
            placeholder = ".".join(["settings", *path])
            yield (
                f"a prompt names {{{{ {placeholder} }}}} once its settings are filled in, which "
                "Flows would look up in its state"
            )
