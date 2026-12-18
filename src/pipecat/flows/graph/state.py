#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Declarations of state used by graph nodes and application code."""

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

from pydantic import BaseModel, Field, TypeAdapter

from pipecat.flows import FlowError


class NodeDeclarationError(FlowError, TypeError):
    """Raised at import when a node type or one of its declarations is wrong."""


@dataclass(frozen=True)
class StateField:
    """A state value described for authors and tools.

    Parameters:
        description: What the value means.
        title: A short name to show instead of its path.
        schema: A Python type whose JSON Schema describes the mapping or
            value. This declares a shape without converting a handler's result.
    """

    description: str = ""
    title: str | None = None
    schema: Any = None


@dataclass(frozen=True)
class Result:
    """Save a function's or outcome's entire result under one state key.

    Parameters:
        name: A top-level state key.
        description: What the value means.
        title: A short name for people.
        schema: As on :class:`StateField`. Nested mapping fields can carry
            titles and descriptions of their own.
    """

    name: str
    description: str = ""
    title: str | None = None
    schema: Any = None


_Fields = Mapping[str, str | StateField]
_Save = Sequence[str] | _Fields | Result
_CodeT = TypeVar("_CodeT")
_PATH = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")


def _path(name: str, what: str, *, key: bool = False) -> str:
    """Check the grammar of a declared path, or a key that Flows stores literally."""
    if (
        not isinstance(name, str)
        or not _PATH.fullmatch(name)
        or name.partition(".")[0] == "settings"
    ):
        raise NodeDeclarationError(
            f"{what} {name!r} isn't state a prompt can name: a key, or keys joined by dots, "
            "each letters, digits and underscores, not starting with a digit, and not "
            "under 'settings', which names a node's settings"
        )
    if key and "." in name:
        raise NodeDeclarationError(f"{what} {name!r} must be a top-level state key")
    return name


def _described(fields: _Fields, what: str, *, keys: bool = False) -> dict[str, StateField]:
    described = {}
    for name, value in fields.items():
        _path(name, what, key=keys)
        if isinstance(value, str):
            value = StateField(value)
        if not isinstance(value, StateField) or not isinstance(value.description, str):
            raise NodeDeclarationError(f"{what} {name!r} is described by a string or StateField")
        described[name] = value
    return described


def _saving(
    save: _Save, save_as: str | None, what: str
) -> tuple[Sequence[str], str | None, dict[str, StateField]]:
    """Reduce the two described forms to Flows' own operations."""
    if isinstance(save, Result):
        if save_as is not None:
            raise NodeDeclarationError(f"{what} already names a whole result in save=Result(...)")
        field = StateField(save.description, save.title, save.schema)
        return (), save.name, _described({save.name: field}, what, keys=True)
    if isinstance(save, Mapping):
        return tuple(save), save_as, _described(save, what, keys=True)
    return save, save_as, {}


@dataclass(frozen=True)
class _Access:
    reads: tuple[str, ...] = ()
    optional_reads: tuple[str, ...] = ()
    writes: tuple[tuple[str, StateField], ...] = ()
    # Existing worker payloads use get(key), including for a key containing dots.
    keys: tuple[str, ...] = ()


def state_access(
    *, reads: Sequence[str] = (), optional_reads: Sequence[str] = (), writes: _Fields | None = None
) -> Callable[[_CodeT], _CodeT]:
    """Describe a handler's direct use of manager state, leaving the callable unchanged.

    Apply to the implementation, below a function or hook decorator. Actions
    still register by name. This metadata never performs a read or a write.

    Args:
        reads: State paths the handler depends on.
        optional_reads: Paths the handler can do without.
        writes: State paths it may set, each with its description or field.

    Returns:
        A decorator that records the dependencies on the original function.
    """
    if isinstance(reads, str) or isinstance(optional_reads, str):
        raise NodeDeclarationError("reads and optional_reads list paths, not one string")
    access = _Access(
        tuple(_path(k, "read") for k in reads),
        tuple(_path(k, "optional read") for k in optional_reads),
        tuple(_described(writes or {}, "write").items()),
    )
    if set(access.reads).intersection(access.optional_reads):
        raise NodeDeclarationError("a state read can't be both required and optional")

    def describe(code: _CodeT) -> _CodeT:
        target = code.__func__ if isinstance(code, (classmethod, staticmethod)) else code
        if not callable(target):
            raise NodeDeclarationError("put @state_access below the function or hook decorator")
        target.__pipecat_state_access__ = access
        return code

    return describe


def _access(code: Any) -> _Access:
    return getattr(code, "__pipecat_state_access__", _Access())


class StateVariable(BaseModel):
    """A state path, the code that can supply it and its declared JSON Schema."""

    title: str
    description: str
    sources: list[str]
    value_schema: dict[str, Any] = Field(default_factory=dict)


class StateDependency(BaseModel):
    """A handler's required and optional paths, literal optional keys and possible writes."""

    reads: list[str]
    optional_reads: list[str]
    keys: list[str]
    writes: list[str]


class _StateIndex:
    """Collect the metadata once, from declarations. Flows still owns values at call time."""

    def __init__(self):
        self.fields: dict[str, StateVariable] = {}
        self.access: dict[str, StateDependency] = {}
        self._titles: dict[str, str] = {}

    def handler(self, source: str, access: _Access) -> None:
        if access != _Access():
            self.access[source] = StateDependency(
                reads=list(access.reads),
                optional_reads=list(access.optional_reads),
                keys=list(access.keys),
                writes=[k for k, _ in access.writes],
            )
            self.add(source, dict(access.writes))

    def add(self, source: str, fields: Mapping[str, StateField]) -> None:
        for path, field in fields.items():
            schema = TypeAdapter(field.schema).json_schema() if field.schema is not None else {}
            self._add(path, source, field.title, field.description, schema, schema, set())

    def _add(
        self,
        path: str,
        source: str,
        title: str | None,
        description: str,
        schema: dict[str, Any],
        root: dict[str, Any],
        seen: set[str],
    ) -> None:
        ref = schema.get("$ref")
        if ref:
            if ref in seen:
                return
            seen = seen | {ref}
            schema = {**root.get("$defs", {}).get(ref.rsplit("/", 1)[-1], {}), **schema}
        title = title or schema.get("title")
        description = description or schema.get("description", "")
        item = self.fields.setdefault(
            path,
            StateVariable(
                title=path.replace(".", " ").replace("_", " ").capitalize(),
                description="",
                sources=[],
            ),
        )
        if (
            title
            and self._titles.get(path, title) != title
            or description
            and item.description
            and item.description != description
            or schema
            and item.value_schema
            and item.value_schema != schema
        ):
            raise NodeDeclarationError(
                f"conflicting declarations of state {path!r} by {', '.join(item.sources)} and {source}"
            )
        if source not in item.sources:
            item.sources.append(source)
        if title:
            item.title = self._titles[path] = title
        item.description = description or item.description
        item.value_schema = schema or item.value_schema
        for name, child in schema.get("properties", {}).items():
            if _PATH.fullmatch(name) and "." not in name:
                self._add(f"{path}.{name}", source, None, "", child, root, seen)

    def excludes(self, path: str) -> bool:
        """Whether a declared parent forbids a child."""
        return any(path.startswith(f"{key}.") for key in self.fields) and not self.knows(path)

    def knows(self, path: str) -> bool:
        """Open mappings admit unknown children. Closed mappings admit only their fields."""
        if path in self.fields:
            return True
        while "." in path:
            path = path.rsplit(".", 1)[0]
            if parent := self.fields.get(path):
                shape = parent.value_schema
                return shape.get("additionalProperties") is not False and shape.get("type") in (
                    None,
                    "object",
                )
        return False
