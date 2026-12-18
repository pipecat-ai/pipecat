#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

r"""Declaring node types.

A node type is a class describing one kind of Flows node in Flows' words: its
``task_messages``, functions and actions. A graph's wires, not the class, say
where each function leads. See :class:`Node`. A node type declared wrongly
raises :class:`NodeDeclarationError` at import.

Declared text names a setting as ``{{ settings.name }}``, filled in from each
node's settings when a graph is exported to a :class:`~pipecat.flows.FlowConfig`.
Every other ``{{ key }}`` is Flows', filled from state, and an escaped
``\{{ settings.name }}`` is left for Flows to show as written.

A node type's ``task_messages`` and ``role_message`` are the defaults of
settings of the same names, so each node can say its own.
"""

import builtins
import functools
import inspect
import re
import typing
import weakref
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, ClassVar, Literal, Self, TypeVar, overload

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    create_model,
    field_validator,
)
from pydantic_core import ErrorDetails, PydanticCustomError, PydanticUndefined

from pipecat.flows import FlowConfig, FlowNode, NodeData
from pipecat.flows.config import case_key
from pipecat.flows.graph.state import NodeDeclarationError as NodeDeclarationError
from pipecat.flows.graph.state import StateField, _Access, _Save, _saving
from pipecat.flows.types import FlowsDirectFunctionWrapper

# What a node type, and a graph's node and subflow, can be called.
_NAME = re.compile(r"^[a-z][a-z0-9_]*$")

# The part of a branch's exit id that stands for its default.
_DEFAULT_CASE = "default"

# The role of a task message given as a string.
_ROLE = "developer"

# ``{{ settings.name }}``, maybe escaped. The whole path is captured so that
# ``{{ settings }}`` and ``{{ settings.a.b }}`` are refused, not left to Flows.
_SETTINGS_PLACEHOLDER = re.compile(r"(\\?)\{\{\s*settings((?:\.[A-Za-z_][A-Za-z0-9_]*)*)\s*\}\}")

# The settings a node type's prompts become, as core ``node`` declares them too.
_PROMPTS = ("task_messages", "role_message")
# What a Flows node says or is told, which only a node of kind ``node`` is exported with.
_SAID = (*_PROMPTS, "pre_actions", "post_actions")

_Code = Callable[..., Awaitable[Any]]
_Kind = Literal["entry", "node", "subflow", "boundary"]
_FunctionKind = Literal["node", "edge", "branch", "transition_only"]
_Model = TypeVar("_Model", bound=BaseModel)


class NodeDisplay(BaseModel):
    """How a node type would like an editor to offer and draw it.

    Carried as it is into the catalog; nothing in Pipecat reads it. What a
    subclass's display leaves out is its base's.

    Parameters:
        title: The node type's name for people.
        category: The group to offer it in.
        icon: The name of an icon, in whatever set the editor uses.
        color: A color, as the editor takes one.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    title: str | None = None
    category: str | None = None
    icon: str | None = None
    color: str | None = None


class Transition(BaseModel):
    """A transition a node's settings add: an item of a ``list[Transition]`` setting.

    It becomes a ``transition_only`` function and a required exit of the same name.

    Parameters:
        name: The function's name, and the exit's id.
        description: What tells the LLM to call it.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=_NAME.pattern)
    description: str = Field(min_length=1)


class NodeSettings(NodeData):
    """Base class of a node type's settings: what each node of the type says for itself.

    Declare each setting with :func:`setting` or as any Pydantic field; one
    without a default must be given by each node. A default is a plain value,
    never a ``default_factory``, in the settings or in any type they hold.
    Unknown settings are refused, and every default is checked as the node
    type is defined.

    A function or hook parameter annotated with the node type's ``Settings``
    is handed the settings of the node it runs at, hidden from the LLM.
    """

    model_config = ConfigDict(extra="forbid", validate_default=True)

    @classmethod
    def from_node(cls, node: FlowNode) -> Self:
        """Read a node's settings, held under ``settings`` in its ``data``.

        Settings this class doesn't declare are skipped, so a base node type's
        code reads its own ``Settings`` from a node of a subclass.

        Args:
            node: The node, as Flows hands it to code.

        Returns:
            The node's settings; a node with none reads as every default.

        Raises:
            pydantic.ValidationError: If a setting doesn't fit, or a required
                one is missing.
        """
        held = (node.data or {}).get("settings", {})
        if isinstance(held, Mapping):
            held = {key: value for key, value in held.items() if key in cls.model_fields}
        return cls.model_validate(held)


def setting(
    default: Any = ...,
    *,
    title: str | None = None,
    description: str | None = None,
    min: float | None = None,
    max: float | None = None,
    choices: Mapping[Any, str] | None = None,
) -> Any:
    """Declare a setting of a node type's ``Settings``.

    A Pydantic field. In the settings' JSON Schema, ``min`` and ``max`` become
    ``minimum`` and ``maximum``, and ``choices`` a ``oneOf`` of ``const`` and
    ``title``. ``min``, ``max`` and ``choices`` are also enforced.

    Example::

        class Settings(NodeSettings):
            days: int = setting(3, title="Days a repair takes", min=1)
            tone: str = setting("warm", choices={"warm": "Warm", "brisk": "Brisk"})
            shop: str = setting(title="Shop name")  # each node must give one

    Args:
        default: The value when a node doesn't give one. Leave it out for a
            setting each node must give.
        title: The setting's name for people.
        description: A line of help about it.
        min: The least a number can be.
        max: The most a number can be.
        choices: The values the setting can take, each with its title.

    Returns:
        The field, to assign to the setting.
    """
    extra: dict[str, Any] = {}
    if choices is not None:
        extra["oneOf"] = [{"const": value, "title": label} for value, label in choices.items()]
    info = Field(
        default, title=title, description=description, ge=min, le=max, json_schema_extra=extra
    )
    if choices is not None:
        allowed = list(choices)

        def one_of(value: Any) -> Any:
            if value not in allowed:
                raise PydanticCustomError(
                    "choice", "Input should be one of {choices}", {"choices": allowed}
                )
            return value

        info.metadata.append(AfterValidator(one_of))
    return info


def _task_messages_setting(default: Any) -> Any:
    """The ``task_messages`` setting: core ``node``'s, and each node type's that declares them."""
    return setting(
        default, title="Task messages", description="What the LLM should do at the node."
    )


def _role_message_setting(default: Any) -> Any:
    """The ``role_message`` setting: core ``node``'s, and each node type's that declares one."""
    return setting(
        default,
        title="Role message",
        description="Who the agent is and how it speaks, from this node on. Left empty, the "
        "LLM keeps the role it has.",
    )


@dataclass(frozen=True)
class _Exit:
    """One of a node's exits: what a graph's wire leaves it by."""

    id: str
    label: str | None = None
    required: bool = True
    function: str | None = None
    case: str | None = None
    later: bool = False
    save: tuple[str, ...] = ()
    save_as: str | None = None


@dataclass(frozen=True)
class _Function:
    """A function a node offers, as ``function()`` or ``transition()`` declares it.

    ``bound`` is what Flows runs: the implementation, or a partial carrying its
    annotations resolved for the declaring class. None without an implementation.
    """

    name: str
    kind: _FunctionKind
    implementation: _Code | None = None
    bound: _Code | None = None
    description: str | None = None
    label: str | None = None
    field: str | None = None
    cases: tuple[tuple[str, str], ...] = ()
    default: str | None = None
    save: tuple[str, ...] = ()
    save_as: str | None = None
    outputs: tuple[tuple[str, StateField], ...] = ()

    @property
    def exits(self) -> tuple[_Exit, ...]:
        """The exits the function gives a node, in order."""
        if self.kind == "edge":
            return (_Exit(self.name, self.label, required=False, function=self.name),)
        if self.kind == "transition_only":
            return (_Exit(self.name, self.label, function=self.name),)
        exits = [
            _Exit(f"{self.name}:{key}", label, required=False, function=self.name, case=key)
            for key, label in self.cases
        ]
        if self.default is not None:
            exits.append(
                _Exit(f"{self.name}:{_DEFAULT_CASE}", self.default, False, function=self.name)
            )
        return tuple(exits)


@dataclass(frozen=True)
class _Outcome:
    """A way out of a node its own code takes, as ``outcome()`` declares it."""

    name: str
    label: str | None = None
    later: bool = False
    save: tuple[str, ...] = ()
    save_as: str | None = None
    outputs: tuple[tuple[str, StateField], ...] = ()

    @property
    def exit(self) -> _Exit:
        """The exit the outcome gives a node."""
        return _Exit(
            self.name,
            self.label,
            required=not self.later,
            later=self.later,
            save=self.save,
            save_as=self.save_as,
        )


@dataclass(frozen=True)
class _Hook:
    """Code a node runs as the flow enters or leaves it, as ``on_enter``/``on_leave`` declare it.

    ``hints`` are its annotations resolved for the declaring class, and ``bound``
    is what Flows runs for the class whose ``hooks`` hold it.
    """

    name: str
    when: Literal["enter", "leave"]
    implementation: _Code
    per_class: bool = False
    hints: Mapping[str, Any] | None = None
    bound: _Code | None = None


class _PendingFunction:
    """``function(...)`` waiting for its name: from the function it decorates, or its attribute."""

    def __init__(self, declare: Callable[[str, _Code | None], _Function]):
        self._declare = declare

    def __call__(self, implementation: _Code | staticmethod) -> _Function:
        code = _code(implementation, "a function")
        return self._declare(code.__name__, code)


@overload
def function(name: _Code | staticmethod, /) -> _Function: ...


@overload
def function(
    name: str,
    /,
    *,
    implementation: _Code | staticmethod | None = None,
    edge: bool = False,
    label: str | None = None,
    field: str | None = None,
    cases: Mapping[Any, str] | None = None,
    default: str | None = None,
    save: _Save = (),
    save_as: str | None = None,
) -> _Function: ...


@overload
def function(
    *,
    edge: bool = False,
    label: str | None = None,
    field: str | None = None,
    cases: Mapping[Any, str] | None = None,
    default: str | None = None,
    save: _Save = (),
    save_as: str | None = None,
) -> _PendingFunction: ...


def function(
    name: str | _Code | staticmethod | None = None,
    /,
    *,
    implementation: _Code | staticmethod | None = None,
    edge: bool = False,
    label: str | None = None,
    field: str | None = None,
    cases: Mapping[Any, str] | None = None,
    default: str | None = None,
    save: _Save = (),
    save_as: str | None = None,
) -> _Function | _PendingFunction:
    """Declare a function a node offers: a Flows direct function the LLM calls.

    Its kind, and the exits it gives a node by the ids a graph's wires use::

        function()                         node: works and stays, no exit
        function(edge=True)                edge: exit "<name>", wired or not
        function(field=, cases=, default=) branch: exit "<name>:<case>" per
                                           case, and "<name>:default"

    An unwired edge keeps the call on the node. A branch takes the wired exit
    of its result's case, else its wired default, else stays on the node.
    Cases match as Flows matches them, so ``True`` and ``"true"`` are one case.

    Decorate the implementation, bare or with arguments, to name the function
    after it, or pass it as ``implementation=`` with the name. Given only a
    name, or assigned to a class attribute that names it, the function's
    implementation is found by name among a registry's functions.

    An implementation is a Flows direct function: async, with
    ``flow_manager`` first (see :class:`Node`), returning what the LLM gets.
    Its docstring and other parameters are what the LLM sees, except those
    annotated with the node type's ``Settings`` or
    :class:`~pipecat.flows.FlowNode`, which Flows fills in with the settings
    and the node it is called at. Put ``@staticmethod`` under the decorator so
    a type checker reads it as a plain function. Every node type offering the
    function shares it by name, so it can't be a classmethod.

    Args:
        name: The function's name, or the implementation as a bare decorator.
        implementation: The implementation, given with the name.
        edge: Whether the function has one exit, named as it is.
        label: The label of an edge's exit.
        field: The field of the result a branch picks its case by.
        cases: A branch's cases: each value's exit label, by value.
        default: The label of a branch's exit for any other value.
        save: Result fields to keep under their own names, as a mapping of names
            to descriptions or :class:`StateField` values, or a list of names.
            Use :class:`Result` to keep the whole value under a single name.
        save_as: A state key to keep the whole result under.

    Returns:
        The declaration; without a name, a decorator or class attribute
        waiting for one.

    Raises:
        NodeDeclarationError: If the arguments don't make one kind of
            function, or Flows would refuse its ``save``.
    """
    options = {"edge": edge, "label": label, "field": field, "cases": cases, "default": default}

    def declare(name: str, code: _Code | None) -> _Function:
        return _declare_function(name, code, save=save, save_as=save_as, **options)

    if name is None:
        if implementation is not None:
            raise NodeDeclarationError("a function given as implementation= needs its name")
        return _PendingFunction(declare)
    if isinstance(name, str):
        code = None if implementation is None else _code(implementation, f"function {name!r}")
        return declare(name, code)
    code = _code(name, "a function")
    return declare(code.__name__, code)


def transition(name: str, description: str, *, label: str | None = None) -> _Function:
    """Declare a transition-only function: the LLM calls it to move the call on.

    It runs no code. Its one exit, named as it is, must be wired.

    Args:
        name: The function's name, as the LLM sees it. Assign the declaration
            to a class attribute of the same name.
        description: What tells the LLM to call it.
        label: The label of its exit.

    Returns:
        The declaration.

    Raises:
        NodeDeclarationError: If Flows would refuse the function.
    """
    what = f"transition {name!r}"
    _check_name(name, what)
    entry = {"name": name, "transition_only": True, "description": description}
    _flows(FlowConfig.Function, {**entry, "transition_to": name}, what)
    return _Function(name, "transition_only", description=description, label=label)


def outcome(
    name: str,
    *,
    label: str | None = None,
    later: bool = False,
    save: _Save = (),
    save_as: str | None = None,
) -> _Outcome:
    """Declare a way out of a node that its own code takes, not the LLM.

    It becomes one of the Flows node's ``exits``, named as it is, which the
    node's code takes with
    :meth:`FlowManager.take_exit <pipecat.flows.FlowManager.take_exit>`. Its
    exit must be wired unless it is ``later``; an unwired ``later`` exit leads
    nowhere.

    Example::

        class CheckStock(Node):
            '''Checks whether the item the caller wants is in stock.'''

            type = "check_stock"
            in_stock = outcome("in_stock", save=["count"])
            sold_out = outcome("sold_out", label="sold out")

            @on_enter
            async def check(flow_manager: Any, node: FlowNode):
                count = STOCK.get(flow_manager.state["item"], 0)
                way_out = "in_stock" if count else "sold_out"
                await flow_manager.take_exit(way_out, {"count": count}, node=node)

    Args:
        name: The outcome's name, and its exit's id. Assign the declaration
            to a class attribute of the same name.
        label: The label of its exit.
        later: Whether code can take it after the flow has left the node, as
            Flows' ``later``.
        save: Result fields to keep under their own names, as a mapping of names
            to descriptions or :class:`StateField` values, or a list of names.
            Use :class:`Result` to keep the whole value under a single name.
        save_as: A state key to keep the whole result under.

    Returns:
        The declaration.

    Raises:
        NodeDeclarationError: If Flows would refuse the exit.
    """
    what = f"outcome {name!r}"
    _check_name(name, what)
    save, save_as, outputs = _saving(save, save_as, what)
    way_out = _flows(FlowConfig.Exit, {"later": later, "save": save, "save_as": save_as}, what)
    return _Outcome(
        name, label, way_out.later, tuple(way_out.save), way_out.save_as, tuple(outputs.items())
    )


def on_enter(hook: _Code | staticmethod | classmethod) -> _Hook:
    """Declare code to run each time the flow enters a node of this type.

    A Flows ``on_enter`` hook: async, with ``flow_manager`` first, and other
    parameters filled in as a function's are (the node, its settings) or
    defaulted. It runs inside the entry, before the LLM's turn, so it must be
    quick: start a task for slow work. See :class:`~pipecat.flows.FlowManager`.

    Put ``@classmethod`` under the decorator to be handed the node type's
    class first; a base's hook is then handed the subclass it runs for.

    Args:
        hook: The function.

    Returns:
        The declaration, named as the function is.
    """
    return _declare_hook(hook, "enter")


def on_leave(hook: _Code | staticmethod | classmethod) -> _Hook:
    """Declare code to run each time the flow leaves a node of this type.

    A Flows ``on_leave`` hook, for putting away what an ``on_enter`` hook
    started. It takes what :func:`on_enter` takes.

    Args:
        hook: The function.

    Returns:
        The declaration, named as the function is.
    """
    return _declare_hook(hook, "leave")


# An alias, so ``Node.type`` can't shadow the builtin in ``Node``'s annotations.
_SettingsClass = type[NodeSettings]


class Node:
    """Base class of every node type.

    A subclass with a ``type`` is a node type; one without is a base for
    others. Its body declares functions (:func:`function`,
    :func:`transition`), outcomes (:func:`outcome`) and hooks
    (:func:`on_enter`, :func:`on_leave`), each assigned to an attribute of its
    own name and gathered in the order written, after the base's. One named
    as a base's replaces it in place and must be of the same kind; none can
    take the name of anything else a base defines.

    A function or hook in a class body takes the flow manager first: annotate
    it ``Any``, since a type checker takes it for the class, or put
    ``@staticmethod`` under the decorator and annotate it
    :class:`~pipecat.flows.FlowManager`.

    Text in ``role_message``, ``task_messages``, the actions and transition
    descriptions may name a setting as ``{{ settings.name }}``.

    A node type's ``task_messages`` and ``role_message`` are defaults: its
    ``Settings`` gain a setting of each name, declared as core ``node``'s,
    holding them, so a graph's node can say its own. One without either gains
    neither. The ``Settings`` written in its body are left as they are, so
    code annotated with them is handed a node's settings without the two; the
    type's ``Settings`` attribute becomes a subclass of them that adds the two.
    Core ``node``, ``task`` and ``end`` write their prompts from settings of
    their own, and so do their subclasses, which can't declare prompts.

    Attributes:
        type: What a graph's node calls the node type: lower case letters,
            digits and underscores, starting with a letter. A node type must
            describe itself in its class docstring.
        kind: What a node of the type is to a graph: ``node``, a Flows node;
            ``entry``, where a graph starts; ``subflow``, a node that runs a
            subflow; ``boundary``, the way back out of one. Kinds other than
            ``node`` are for the core node types and their subclasses.
        display: A :class:`NodeDisplay`, merged over the base's.
        task_messages: The Flows node's ``task_messages``, unless a node's
            settings say others. A string is a ``developer`` message.
        role_message: The Flows node's ``role_message``, unless a node's
            settings say another.
        functions: The node's functions, gathered from the body or listed here.
        outcomes: The node's outcomes, gathered from the body or listed here.
        hooks: The node's hooks, gathered from the body or listed here.
        pre_actions: The Flows node's ``pre_actions``.
        post_actions: The Flows node's ``post_actions``.
        respond_immediately: The Flows node's ``respond_immediately``.
        context_strategy: The Flows node's ``context_strategy``, ``append``
            or ``reset``, or None for the manager's.
        Settings: The settings each node of the type gives: a
            :class:`NodeSettings` subclass of the base type's ``Settings``.
    """

    type: ClassVar[str]
    kind: ClassVar[_Kind] = "node"
    display: ClassVar[NodeDisplay] = NodeDisplay()
    task_messages: ClassVar[Sequence[str | Mapping[str, str]]] = ()
    role_message: ClassVar[str | None] = None
    functions: ClassVar[Sequence[_Function]] = ()
    outcomes: ClassVar[Sequence[_Outcome]] = ()
    hooks: ClassVar[Sequence[_Hook]] = ()
    pre_actions: ClassVar[Sequence[Mapping[str, Any]]] = ()
    post_actions: ClassVar[Sequence[Mapping[str, Any]]] = ()
    respond_immediately: ClassVar[bool] = True
    context_strategy: ClassVar[str | None] = None
    Settings: ClassVar[_SettingsClass] = NodeSettings
    # Node types this one's code relies on, which a registry adds unless it
    # already has one of the same ``type``.
    _companions: ClassVar[Sequence[builtins.type["Node"]]] = ()
    # Whether the class's prompts become settings: not for the core types
    # whose prompts are written from settings they declare themselves.
    _prompts_as_settings: ClassVar[bool] = True

    @classmethod
    def _state_access(cls) -> _Access:
        """Dependencies of built-in node code outside its decorated handlers."""
        return _Access()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Gather the node type's declarations and check it."""
        super().__init_subclass__(**kwargs)
        try:
            _gather(cls)
            _check(cls)
            _prompt_settings(cls)
        except NodeDeclarationError as error:
            raise NodeDeclarationError(f"{cls.__module__}.{cls.__qualname__}: {error}") from None

    @classmethod
    def _flows_fields(cls, settings: NodeSettings) -> dict[str, Any]:
        """The Flows node fields of a node of this type, with ``settings`` filled in.

        A ``role_message`` that fills in empty is None, so the LLM keeps its role.
        """
        values = settings.model_dump(mode="json")
        fields = _fields(cls)
        if cls._prompts_as_settings:
            fields.update({name: values[name] for name in _PROMPTS if name in values})

        def fill(value: Any) -> Any:
            return _render(value, values) if isinstance(value, str) else value

        def actions(listed: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return [{key: fill(value) for key, value in action.items()} for action in listed]

        return {
            **fields,
            "task_messages": [
                {**message, "content": fill(message["content"])}
                for message in fields["task_messages"]
            ],
            "role_message": fill(fields["role_message"]) or None,
            "pre_actions": actions(fields["pre_actions"]),
            "post_actions": actions(fields["post_actions"]),
        }


_RESERVED = frozenset(Node.__annotations__)

_DECLARATIONS = (_Function, _Outcome, _Hook)

# Each attribute a class's declarations are gathered into, and what declares them.
_GATHERED = (
    ("functions", _Function, "function() and transition()"),
    ("outcomes", _Outcome, "outcome()"),
    ("hooks", _Hook, "on_enter and on_leave"),
)


def _declare_function(
    name: str,
    code: _Code | None,
    *,
    edge: bool,
    label: str | None,
    field: str | None,
    cases: Mapping[Any, str] | None,
    default: str | None,
    save: _Save,
    save_as: str | None,
) -> _Function:
    what = f"function {name!r}"
    _check_name(name, what)
    save, save_as, outputs = _saving(save, save_as, what)
    entry = _flows(FlowConfig.Function, {"name": name, "save": save, "save_as": save_as}, what)
    common = {
        "implementation": code,
        "save": tuple(entry.save),
        "save_as": entry.save_as,
        "outputs": tuple(outputs.items()),
    }
    if field is None and cases is None and default is None:
        if label is not None and not edge:
            raise NodeDeclarationError(f"{what}: label= labels an edge's exit; add edge=True")
        return _Function(name, "edge" if edge else "node", label=label, **common)
    if edge or label is not None:
        raise NodeDeclarationError(f"{what} branches, so its exits are its cases, not an edge")
    if field is None or not cases:
        raise NodeDeclarationError(f"{what}: a branch needs field= and cases=")
    keys = [case_key(value) for value in cases]
    if "" in keys or _DEFAULT_CASE in keys:
        raise NodeDeclarationError(
            f"{what}: a case can't be '' or {_DEFAULT_CASE!r}, which names the exit for "
            "any other value"
        )
    if len(set(keys)) < len(keys):
        raise NodeDeclarationError(f"{what}: two cases are one value, {keys}")
    pairs = tuple(zip(keys, cases.values()))
    return _Function(name, "branch", field=field, cases=pairs, default=default, **common)


def _declare_hook(hook: Any, when: Literal["enter", "leave"]) -> _Hook:
    per_class = isinstance(hook, classmethod)
    code = hook.__func__ if per_class else _code(hook, f"an on_{when} hook")
    return _Hook(code.__name__, when, code, per_class=per_class)


def _code(implementation: Any, what: str) -> _Code:
    """The function a declaration was handed, out of its ``staticmethod``."""
    if isinstance(implementation, classmethod):
        raise NodeDeclarationError(
            f"function {implementation.__func__.__name__!r} is shared by name by every node "
            "type that offers it, so it can't be a classmethod"
        )
    if isinstance(implementation, staticmethod):
        implementation = implementation.__func__
    if not callable(implementation) or not hasattr(implementation, "__name__"):
        raise NodeDeclarationError(f"{what} needs a function, not {implementation!r}")
    return typing.cast(_Code, implementation)


def _check_name(name: Any, what: str) -> None:
    # An identifier, so it can be a class attribute and an exit id's ':' is a separator.
    if not isinstance(name, str) or not name.isidentifier():
        raise NodeDeclarationError(f"{what}: a name is a Python identifier")


def _flows(model: type[_Model], data: Any, what: str) -> _Model:
    """``data`` read as one of Flows' config models, so Flows' own rules hold it."""
    try:
        return model.model_validate(data)
    except ValidationError as error:
        raise NodeDeclarationError(f"{what}: {_problems(error.errors())}") from None


def _problems(errors: list[ErrorDetails]) -> str:
    return "; ".join(
        ": ".join(
            part
            for part in (".".join(map(str, e["loc"])), e["msg"].removeprefix("Value error, "))
            if part
        )
        for e in errors
    )


def _gather(cls: type[Node]) -> None:
    """Name, resolve and gather the functions, outcomes and hooks a class declares."""
    resolved: dict[int, Any] = {}
    own: list[Any] = []
    for attribute, value in list(vars(cls).items()):
        if isinstance(value, staticmethod | classmethod) and isinstance(
            value.__func__, (*_DECLARATIONS, _PendingFunction)
        ):
            wrapper = type(value).__name__
            raise NodeDeclarationError(
                f"@{wrapper} over the declaration of {attribute!r} hides it: put @{wrapper} "
                "under @function, @on_enter or @on_leave"
            )
        declared = value._declare(attribute, None) if isinstance(value, _PendingFunction) else value
        if not isinstance(declared, _DECLARATIONS):
            continue
        if declared.name != attribute:
            raise NodeDeclarationError(
                f"{declared.name!r} is assigned to {attribute!r}: name them the same, so a "
                "subclass replaces it by name"
            )
        if attribute in _RESERVED:
            raise NodeDeclarationError(
                f"{attribute!r} is what a node type says of itself, so no function, outcome or "
                "hook can be called that"
            )
        if (base := _defined_by(cls, attribute)) is not None:
            raise NodeDeclarationError(
                f"{base.__qualname__} defines {attribute!r}, so no function, outcome or hook "
                "can be called that"
            )
        if (base := _declared_by(cls, attribute)) is not None:
            kind = _kind(vars(base)[attribute])
            if kind != _kind(declared):
                raise NodeDeclarationError(
                    f"{base.__qualname__} declares {attribute!r} as {kind}, so only {kind} can "
                    "replace it"
                )
        resolved[id(value)] = _resolve(cls, declared)
        setattr(cls, attribute, resolved[id(value)])
        own.append(resolved[id(value)])

    for attribute, kind, makers in _GATHERED:
        if attribute in vars(cls):
            listed = vars(cls)[attribute]
            if isinstance(listed, str) or not all(isinstance(item, kind) for item in listed):
                raise NodeDeclarationError(f"{attribute} lists only what {makers} declare")
            items = [resolved.get(id(item)) or _resolve(cls, item) for item in listed]
        else:
            items = list(getattr(cls, attribute))
            for declared in (d for d in own if isinstance(d, kind)):
                names = [item.name for item in items]
                if declared.name in names:
                    items[names.index(declared.name)] = declared
                else:
                    items.append(declared)
        setattr(cls, attribute, tuple(items))
    cls.hooks = tuple(_for_class(cls, hook) for hook in cls.hooks)


def _defined_by(cls: type[Node], attribute: str) -> type | None:
    """The nearest base class that has ``attribute`` as something other than a declaration."""
    for base in cls.__mro__[1:-1]:
        if attribute in vars(base) or attribute in inspect.get_annotations(base):
            return None if isinstance(vars(base).get(attribute), _DECLARATIONS) else base
    return None


def _declared_by(cls: type[Node], attribute: str) -> type | None:
    """The nearest base class that declares ``attribute``, if it is a declaration there."""
    for base in cls.__mro__[1:-1]:
        if attribute in vars(base):
            return base if isinstance(vars(base)[attribute], _DECLARATIONS) else None
    return None


def _kind(declared: Any) -> str:
    """Whether a declaration is a function, an outcome or a hook."""
    return {_Function: "a function", _Outcome: "an outcome", _Hook: "a hook"}[type(declared)]


def _resolve(cls: type[Node], declared: Any) -> Any:
    """A declaration with its implementation's annotations resolved for ``cls``, and checked."""
    if (
        isinstance(declared, _Function)
        and declared.implementation is not None
        and not declared.bound
    ):
        bound = _bound(declared.implementation, _hints(cls, declared.implementation))
        try:
            FlowsDirectFunctionWrapper(bound)
        except Exception as error:
            raise NodeDeclarationError(
                f"function {declared.name!r} isn't a Flows direct function: {error}"
            ) from None
        return replace(declared, bound=bound)
    if isinstance(declared, _Hook) and declared.hints is None:
        hints = _hints(cls, declared.implementation)
        if declared.per_class:
            # The class is handed to the first parameter, so Flows never sees it.
            first = next(iter(inspect.signature(declared.implementation).parameters), None)
            hints.pop(first or "", None)
            return replace(declared, hints=hints)
        bound = _bound(declared.implementation, hints)
        _check_hook(declared.name, bound)
        return replace(declared, hints=hints, bound=bound)
    return declared


def _for_class(cls: type[Node], hook: _Hook) -> _Hook:
    """``hook`` as it runs for ``cls``: a classmethod hook is handed the class."""
    if not hook.per_class:
        return hook
    bound = _bound(hook.implementation, hook.hints or {}, cls)
    _check_hook(hook.name, bound)
    return replace(hook, bound=bound)


def _check_hook(name: str, bound: _Code) -> None:
    try:
        wrapper = FlowsDirectFunctionWrapper(bound)
    except Exception as error:
        raise NodeDeclarationError(f"hook {name!r} isn't a Flows hook: {error}") from None
    if wrapper.required:
        raise NodeDeclarationError(
            f"hook {name!r} takes {', '.join(wrapper.required)}, which nothing fills in: give "
            "it a default, or annotate it FlowNode or the node type's Settings"
        )


def _hints(cls: type, code: _Code) -> dict[str, Any]:
    """The type hints of code a class declares, resolved with the class's own names.

    A deferred annotation may name the class or one it holds, such as ``Settings``.
    """
    names = {
        name: value
        for base in reversed(cls.__mro__)
        for name, value in vars(base).items()
        if isinstance(value, type)
    }
    try:
        return typing.get_type_hints(code, localns={**names, cls.__name__: cls})
    except Exception as error:
        raise NodeDeclarationError(
            f"the annotations of {code.__name__!r} can't be resolved: {error!r}"
        ) from None


def _bound(code: _Code, hints: Mapping[str, Any], *given: Any) -> _Code:
    """What Flows runs for ``code``: itself, or a partial carrying its resolved hints.

    Flows reads hints against the function's module, where a class's
    ``Settings`` isn't defined. ``given`` are passed first, positionally, so
    Flows' signature never offers them.
    """
    if not given:
        try:
            if typing.get_type_hints(code) == hints:
                return code
        except Exception:
            pass
    carrying: Any = functools.partial(code, *given)
    # What a decorator set, such as call options, but not ``__wrapped__``: a
    # signature read through it would offer ``given``.
    own = getattr(code, "__dict__", {})
    carrying.__dict__.update({k: v for k, v in own.items() if k != "__wrapped__"})
    carrying.__annotations__ = dict(hints)
    carrying.__name__ = code.__name__
    carrying.__doc__ = code.__doc__
    return carrying


def _fields(cls: type[Node]) -> dict[str, Any]:
    """The Flows node fields a node type declares, as a ``FlowConfig`` node writes them."""
    messages: Any = cls.task_messages
    if not isinstance(messages, str):
        messages = [
            {"role": _ROLE, "content": m} if isinstance(m, str) else _as_dict(m) for m in messages
        ]
    return {
        "task_messages": messages,
        "role_message": cls.role_message,
        "pre_actions": [_as_dict(a) for a in cls.pre_actions],
        "post_actions": [_as_dict(a) for a in cls.post_actions],
        "respond_immediately": cls.respond_immediately,
        "context_strategy": cls.context_strategy,
    }


def _as_dict(value: Any) -> Any:
    return dict(value) if isinstance(value, Mapping) else value


def _check(cls: type[Node]) -> None:
    """Refuse what is wrong with a node type as a whole, once it is gathered."""
    if hasattr(cls, "type"):
        if not isinstance(cls.type, str) or not _NAME.fullmatch(cls.type):
            raise NodeDeclarationError(
                f"type {cls.type!r} isn't lower case letters, digits and underscores, starting "
                "with a letter"
            )
        if not (cls.__doc__ or "").strip():
            raise NodeDeclarationError("a node type describes itself in a class docstring")
    if cls.kind not in typing.get_args(_Kind):
        raise NodeDeclarationError(f"kind {cls.kind!r} isn't one of {typing.get_args(_Kind)}")
    # Only a node of kind ``node`` is exported as a Flows node: another's prompts and actions
    # would be offered as settings and never said. A role message is declared when it isn't
    # None, empty or not, as that is when it becomes a setting.
    fields = _fields(cls)
    declared = [k for k in _SAID if (fields[k] is not None if k == "role_message" else fields[k])]
    if cls.kind != "node" and (said := declared):
        raise NodeDeclarationError(
            f"a node type of kind {cls.kind!r} exports no Flows node of its own, so it can't "
            f"declare {', '.join(said)}: only a node type of kind 'node' is said"
        )
    _merge_display(cls)
    _check_settings(cls)
    for what, code in [
        *((f"function {f.name!r}", f.bound) for f in cls.functions),
        *((f"hook {h.name!r}", h.bound) for h in cls.hooks),
    ]:
        if code is not None and (problem := _misread(cls.Settings, code)):
            raise NodeDeclarationError(f"{what} {problem}")

    node = _flows(FlowConfig.Node, _fields(cls), "its Flows node")
    names = [*(f.name for f in cls.functions), *(o.name for o in cls.outcomes)]
    if twice := sorted({name for name in names if names.count(name) > 1}):
        raise NodeDeclarationError(f"{', '.join(twice)} names more than one function or outcome")

    texts = [
        node.role_message or "",
        *(m.content for m in node.task_messages),
        *(v for a in [*node.pre_actions, *node.post_actions] for v in a.model_dump().values()),
        *(f.description for f in cls.functions if f.description),
    ]
    for text in texts:
        for path in _settings_named(text) if isinstance(text, str) else ():
            if problem := _misnamed(path, cls.Settings):
                raise NodeDeclarationError(problem)


def _merge_display(cls: type[Node]) -> None:
    own = vars(cls).get("display")
    if own is None:
        return
    if not isinstance(own, NodeDisplay):
        raise NodeDeclarationError(f"display {own!r} isn't a NodeDisplay")
    base = next(vars(b)["display"] for b in cls.__mro__[1:] if "display" in vars(b))
    cls.display = base.model_copy(update={k: getattr(own, k) for k in own.model_fields_set})


def _check_settings(cls: type[Node]) -> None:
    if "Settings" not in vars(cls):
        return
    settings = cls.Settings
    if not (isinstance(settings, type) and issubclass(settings, NodeSettings)):
        raise NodeDeclarationError(f"Settings {settings!r} isn't a NodeSettings subclass")
    for base in cls.__bases__:
        # The base's code reads the class its body declared, not the one its prompts made.
        if issubclass(base, Node) and not issubclass(settings, _declared(base.Settings)):
            raise NodeDeclarationError(
                f"Settings must subclass {base.__qualname__}.Settings, which its code reads"
            )
    if aliased := [
        name
        for name, field in settings.model_fields.items()
        if any(
            alias not in (None, name)
            for alias in (field.alias, field.validation_alias, field.serialization_alias)
        )
    ]:
        raise NodeDeclarationError(
            f"{', '.join(aliased)} has an alias, but a setting is known by its name alone"
        )
    if excluded := [
        name
        for name, field in settings.model_fields.items()
        if field.exclude or getattr(field, "exclude_if", None) is not None
    ]:
        raise NodeDeclarationError(
            f"{', '.join(excluded)} is excluded from a dump, but a node's code reads its "
            "settings from the dump in its data"
        )
    if made := _made_by_factory(settings.__pydantic_core_schema__):
        raise NodeDeclarationError(
            f"{made} has a default_factory, whose value can change between checking a graph "
            "and exporting it: give it a plain default, which Pydantic copies for each node, "
            "even a mutable one such as []"
        )
    try:
        settings.model_validate({})
    except ValidationError as error:
        if wrong := [e for e in error.errors() if e["type"] != "missing"]:
            raise NodeDeclarationError(f"a default doesn't fit: {_problems(wrong)}") from None
    try:
        settings.model_json_schema()
    except Exception as error:
        raise NodeDeclarationError(f"Settings has no JSON Schema: {error}") from None


def _made_by_factory(
    schema: Any, owner: str = "", where: str = "Settings", key: Any = None
) -> str | None:
    """Where a ``default_factory`` applies in a Pydantic core schema, as ``Class.field``.

    Pydantic's schema records a factory wherever one applies, so this finds one
    in any model, dataclass or TypedDict the schema reaches, through any
    container, union, alias or recursive reference.
    """
    if isinstance(schema, list):
        parts = list(enumerate(schema))
    elif isinstance(schema, Mapping):
        kind = schema.get("type")
        if kind == "default" and "default_factory" in schema:
            return where
        if isinstance(cls := schema.get("cls"), type):
            owner = cls.__qualname__
            where = f"{owner}.root" if schema.get("root_model") else owner
        if kind in ("model-field", "typed-dict-field", "dataclass-field"):
            where = f"{owner}.{schema.get('name', key)}"
        # A schema's default and metadata are values, not schemas.
        values = ("default", "metadata") if isinstance(kind, str) else ()
        parts = [(name, part) for name, part in schema.items() if name not in values]
    else:
        return None
    return next(filter(None, (_made_by_factory(p, owner, where, k) for k, p in parts)), None)


def _reads(code: Any) -> list[type[NodeSettings]]:
    """The settings classes Flows hands ``code``, from its parameters' annotations."""
    return [
        hint
        for name, hint in typing.get_type_hints(code).items()
        if name != "return" and isinstance(hint, type) and issubclass(hint, NodeSettings)
    ]


def _misread(settings: type[NodeSettings], code: Any) -> str | None:
    """Why ``code`` can't read the settings of a node whose type's are ``settings``, if it can't.

    Code reading a class ``settings`` doesn't subclass would be handed that
    class's defaults, whatever the node says.
    """
    for read in _reads(code):
        if not issubclass(settings, read):
            return f"reads {read.__qualname__}, which {settings.__qualname__} doesn't subclass"
        defaults = {
            name: field.default
            for name, field in settings.model_fields.items()
            if name in read.model_fields and field.default is not PydanticUndefined
        }
        try:
            read.model_validate(defaults)
        except ValidationError as error:
            if wrong := [e for e in error.errors() if e["type"] != "missing"]:
                return (
                    f"reads {read.__qualname__}, which the defaults of {settings.__qualname__} "
                    f"don't fit: {_problems(wrong)}"
                )
    return None


def _misnamed(path: list[str], settings: type[NodeSettings]) -> str | None:
    """Why ``{{ settings.<path> }}`` names none of a node's settings that a prompt can, if it doesn't.

    A prompt can't name the prompts, ``task_messages`` and ``role_message``.
    """
    named = [name for name in settings.model_fields if name not in _PROMPTS]
    if len(path) == 1 and path[0] in named:
        return None
    placeholder = ".".join(["settings", *path])
    return (
        f"{{{{ {placeholder} }}}} names none of its settings ({', '.join(named) or 'it has none'})"
    )


# The ``Settings`` classes made by :func:`_prompt_settings`, which an
# application's own can subclass but never are.
_MADE: "weakref.WeakSet[type[NodeSettings]]" = weakref.WeakSet()


def _declared(settings: type[NodeSettings]) -> type[NodeSettings]:
    """The ``Settings`` a node type's body declared, under any that its prompts made."""
    return next(owner for owner in settings.__mro__ if owner not in _MADE)


def _prompt_settings(cls: type[Node]) -> None:
    """Make a node type's ``task_messages`` and ``role_message`` the defaults of its settings.

    Its ``Settings`` become a subclass of the declared ones with each setting
    the type has prompts for, or its base's settings have: a subclass's
    prompts are its own nodes' defaults.
    """
    if not cls._prompts_as_settings:
        _check_core_prompts(cls)
        return
    declared = cls.Settings
    for owner in declared.__mro__:
        if owner in _MADE or not issubclass(owner, NodeSettings):
            continue
        if own := [name for name in _PROMPTS if name in inspect.get_annotations(owner)]:
            raise NodeDeclarationError(
                f"{owner.__qualname__} declares {', '.join(own)}, which are the settings a "
                "node type's own task_messages and role_message become: declare those instead"
            )
    fields = _fields(cls)
    made: dict[str, Any] = {}
    if fields["task_messages"] or "task_messages" in declared.model_fields:
        made["task_messages"] = (
            list[FlowConfig.Message],
            _task_messages_setting(fields["task_messages"]),
        )
    if fields["role_message"] is not None or "role_message" in declared.model_fields:
        made["role_message"] = (str | None, _role_message_setting(fields["role_message"]))
    if not made:
        return
    settings = create_model(
        declared.__name__,
        __base__=declared,
        __module__=declared.__module__,
        __doc__=declared.__doc__,
        __validators__={"_prompts_name_settings": field_validator(*made)(_prompts_name_settings)},
        **made,
    )
    settings.__qualname__ = declared.__qualname__
    _MADE.add(settings)
    cls.Settings = settings


def _check_core_prompts(cls: type[Node]) -> None:
    """Refuse prompts that a subclass of a core type writing its own from its settings declares.

    Export writes such a type's prompts from the settings its core type reads,
    so prompts its class writes, or settings of their names that its core type
    doesn't have, would be offered and never said.
    """
    core = next(base for base in cls.__mro__ if "_prompts_as_settings" in vars(base))
    if cls is core:
        return
    if written := [name for name in _PROMPTS if name in vars(cls)]:
        raise NodeDeclarationError(
            f"a subclass of {core.type!r} writes its prompts from its settings, as "
            f"{core.type!r} does, so it can't declare {', '.join(written)}"
        )
    if added := [
        name
        for name in _PROMPTS
        if name in cls.Settings.model_fields and name not in core.Settings.model_fields
    ]:
        raise NodeDeclarationError(
            f"its Settings declare {', '.join(added)}, which {core.type!r} doesn't read: its "
            "prompts are written from its other settings"
        )


def _prompts_name_settings(cls: type[NodeSettings], value: Any) -> Any:
    """Refuse a prompt naming a setting the node hasn't, which it couldn't fill in."""
    texts = [value] if isinstance(value, str) else [message.content for message in value or ()]
    for text in texts:
        for path in _settings_named(text):
            if problem := _misnamed(path, cls):
                raise ValueError(problem)
    return value


def _settings_named(text: str) -> list[list[str]]:
    """The path after ``settings`` of each unescaped ``{{ settings... }}`` in ``text``."""
    return [
        match[2].split(".")[1:] for match in _SETTINGS_PLACEHOLDER.finditer(text) if not match[1]
    ]


def _render(text: str, settings: Mapping[str, Any]) -> str:
    r"""Fill each ``{{ settings.name }}`` in ``text`` from a node's settings as JSON values.

    A value is written with ``str()``, a list as its items joined with
    ``", "``, and None as nothing. One pass: a ``{{ key }}`` in a value is left
    for Flows to fill from state, as are every other ``{{ key }}`` and an
    escaped ``\{{ settings.name }}``.
    """

    def value(match: re.Match[str]) -> str:
        path = match[2].split(".")[1:]
        if match[1] or len(path) != 1:
            return match[0]
        found = settings[path[0]]
        if found is None:
            return ""
        if isinstance(found, list | tuple):
            return ", ".join(str(item) for item in found)
        return str(found)

    return _SETTINGS_PLACEHOLDER.sub(value, text)
