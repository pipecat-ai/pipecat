#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Direct function wrapper utilities for LLM function calling.

This module provides utilities for wrapping "direct" functions that handle LLM
function calls. Direct functions have their metadata automatically extracted
from function signatures and docstrings, allowing them to be used without
accompanying configurations (as FunctionSchemas or in provider-specific
formats).
"""

import inspect
import types
from collections.abc import Awaitable, Callable, Mapping
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    TypeAlias,
    Union,
    get_args,
    get_origin,
    get_type_hints,
    is_typeddict,
)

import docstring_parser

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema

if TYPE_CHECKING:
    from pipecat.services.llm_service import FunctionCallParams


DirectFunction: TypeAlias = Callable[..., Awaitable[Any]]
"""A "direct" function that handles LLM function calls.

A direct function is an async function whose first parameter is ``params`` (a
``FunctionCallParams``), followed by the tool's arguments. Its metadata (name,
description, and parameter schemas) is extracted automatically from its
signature and docstring, so it can be used without an accompanying
``FunctionSchema`` or provider-specific configuration.

Typed as a permissive ``Callable`` so that concrete function signatures (which a
stricter ``Protocol`` form would reject) type-check when passed to public APIs.
The precise contract — async, with a first parameter named ``params`` — is
validated at runtime by ``DirectFunctionWrapper.validate_function``.
"""


class BaseDirectFunctionWrapper:
    """Base class for a wrapper around a DirectFunction.

    Provides functionality to:

    - extract metadata from the function signature and docstring
    - use that metadata to generate a corresponding FunctionSchema
    """

    def __init__(self, function: Callable):
        """Initialize the direct function wrapper.

        Args:
            function: The function to wrap and extract metadata from.
        """
        self.__class__.validate_function(function)
        self.function = function
        self._initialize_metadata()

    @classmethod
    def special_first_param_name(cls) -> str:
        """Get the name of the special first function parameter.

        The special first parameter is ignored by metadata extraction as it's
        not relevant to the LLM (e.g., 'params' for FunctionCallParams).

        Returns:
            The name of the special first parameter.
        """
        raise NotImplementedError("Subclasses must define the special first parameter name.")

    @classmethod
    def validate_function(cls, function: Callable) -> None:
        """Validate that the function meets direct function requirements.

        Args:
            function: The function to validate.

        Raises:
            Exception: If function doesn't meet requirements (not async, missing
                parameters, incorrect first parameter name).
        """
        if not inspect.iscoroutinefunction(function):
            raise Exception(f"Direct function {function.__name__} must be async")
        params = list(inspect.signature(function).parameters.items())
        special_first_param_name = cls.special_first_param_name()
        if len(params) == 0:
            raise Exception(
                f"Direct function {function.__name__} must have at least one parameter ({special_first_param_name})"
            )
        first_param_name = params[0][0]
        if first_param_name != special_first_param_name:
            raise Exception(
                f"Direct function {function.__name__} first parameter must be named '{special_first_param_name}'"
            )

    def to_function_schema(self) -> FunctionSchema:
        """Convert the wrapped function to a FunctionSchema.

        Returns:
            A FunctionSchema instance with extracted metadata.
        """
        return FunctionSchema(
            name=self.name,
            description=self.description,
            properties=self.properties,
            required=self.required,
        )

    def _initialize_metadata(self):
        """Initialize metadata from function signature and docstring."""
        # Get function name
        self.name = self.function.__name__

        # Parse docstring for description and parameters
        docstring = docstring_parser.parse(inspect.getdoc(self.function) or "")

        # Get function description
        self.description = (docstring.description or "").strip()

        # Get function parameters as JSON schemas, and the list of required parameters
        self.properties, self.required = self._get_parameters_as_jsonschema(
            self.function, docstring.params
        )

        # Keep each parameter's type, to turn the LLM's arguments back into it
        hints = get_type_hints(self.function)
        self._arg_types = {name: hints.get(name) for name in self.properties}

    def _from_json(self, args: Mapping[str, Any]) -> dict[str, Any]:
        """Turn the arguments an LLM passes into the types the function's parameters have.

        JSON has no enums, so an LLM passes an enum's value: this gives the function the
        member instead.

        Args:
            args: The arguments, as the LLM passed them.

        Returns:
            The arguments, with each enum value turned into its member.

        Raises:
            ValueError: If a value isn't one of its enum's, or a fixed-length
                tuple argument doesn't hold as many values as its type declares.
        """
        return {
            name: self._from_json_value(value, self._arg_types.get(name))
            for name, value in args.items()
        }

    def _from_json_value(self, value: Any, type_hint: Any) -> Any:
        """Turn one value an LLM passes into the type a parameter has.

        Args:
            value: The value, as the LLM passed it.
            type_hint: The type it should have.

        Returns:
            The value, with each enum value in it turned into its member.
        """
        origin = get_origin(type_hint)
        args = get_args(type_hint)

        if isinstance(type_hint, type) and issubclass(type_hint, Enum):
            return type_hint(value)
        if origin is Literal:
            members = (arg for arg in args if isinstance(arg, Enum) and arg.value == value)
            return next(members, value)
        if origin is Union or origin is types.UnionType:
            others = [arg for arg in args if arg is not type(None)]
            if value is None or len(others) != 1:
                return value
            return self._from_json_value(value, others[0])
        if origin in (list, tuple, set, frozenset) and args and isinstance(value, list):
            if origin is tuple and args[1:] != (Ellipsis,):
                # A fixed-length tuple declares a type per position, so the
                # array has to hold exactly that many values: converting a
                # longer or shorter one would silently drop or invent data.
                positions = () if args == ((),) else args
                if len(value) != len(positions):
                    raise ValueError(
                        f"Expected {len(positions)} values for a tuple argument, got {len(value)}"
                    )
                converted = [
                    self._from_json_value(item, arg) for item, arg in zip(value, positions)
                ]
            else:
                converted = [self._from_json_value(item, args[0]) for item in value]
            # JSON only has arrays, so hand the function the collection type
            # its parameter declares instead of the list the LLM sent.
            return converted if origin is list else origin(converted)
        if origin is dict and len(args) == 2 and isinstance(value, dict):
            return {key: self._from_json_value(item, args[1]) for key, item in value.items()}
        if is_typeddict(type_hint) and isinstance(value, dict):
            fields = get_type_hints(type_hint)
            return {
                key: self._from_json_value(item, fields.get(key)) for key, item in value.items()
            }
        return value

    # TODO: maybe to better support complex types, check if each type is a pydantic type and use its convert-to-jsonschema function
    def _get_parameters_as_jsonschema(
        self, func: Callable, docstring_params: list[docstring_parser.DocstringParam]
    ) -> tuple[dict[str, Any], list[str]]:
        """Get function parameters as a dictionary of JSON schemas and a list of required parameters.

        Ignore the first parameter, as it's expected to be the "special" one.

        Args:
            func: Function to get parameters from.
            docstring_params: List of parameters extracted from the function's docstring.

        Returns:
            A tuple of a dictionary mapping each function parameter to its JSON
            schema, and a list of required parameter names.
        """
        sig = inspect.signature(func)
        hints = get_type_hints(func)
        properties = {}
        required = []

        for name, param in sig.parameters.items():
            # Ignore 'self' parameter
            if name == "self":
                continue

            # Ignore the first parameter, which is expected to be the "special" one
            # (We have already validated that this is the case in validate_function())
            is_first_param = name == next(iter(sig.parameters))
            if is_first_param:
                continue

            # *args and **kwargs are not arguments the LLM can pass by name
            if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                continue

            type_hint = hints.get(name)

            # Convert type hint to JSON schema
            properties[name] = self._typehint_to_jsonschema(type_hint)

            # Add whether the parameter is required
            # If the parameter has no default value, it's required
            if param.default is inspect.Parameter.empty:
                required.append(name)

            # Add parameter description from docstring
            for doc_param in docstring_params:
                if doc_param.arg_name == name:
                    properties[name]["description"] = doc_param.description or ""

        return properties, required

    def _typehint_to_jsonschema(self, type_hint: Any) -> dict[str, Any]:
        """Convert a Python type hint to a JSON Schema.

        Args:
            type_hint: A Python type hint

        Returns:
            A dictionary representing the JSON Schema
        """
        if type_hint is None or type_hint is Any:
            return {}

        # Handle basic types
        if type_hint is type(None):
            return {"type": "null"}
        if type_hint is str:
            return {"type": "string"}
        elif type_hint is int:
            return {"type": "integer"}
        elif type_hint is float:
            return {"type": "number"}
        elif type_hint is bool:
            return {"type": "boolean"}
        elif type_hint is dict:
            return {"type": "object"}
        elif type_hint is list:
            return {"type": "array"}

        # Get origin and arguments for complex types
        origin = get_origin(type_hint)
        args = get_args(type_hint)

        # Handle Literal and Enum types as a fixed set of values. Enum comes before the TypedDict
        # check below, since an Enum class has __annotations__ too.
        if origin is Literal:
            return self._enum_to_jsonschema(
                [arg.value if isinstance(arg, Enum) else arg for arg in args]
            )
        if isinstance(type_hint, type) and issubclass(type_hint, Enum):
            return self._enum_to_jsonschema([member.value for member in type_hint])

        # Handle Optional/Union types
        if origin is Union or origin is types.UnionType:
            return {"anyOf": [self._typehint_to_jsonschema(arg) for arg in args]}

        # A fixed-length tuple declares a type per position, so describe each
        # position and pin the length instead of describing every item with
        # the first position's type.
        if origin is tuple and args and args[1:] != (Ellipsis,):
            positions = () if args == ((),) else args
            return {
                "type": "array",
                "prefixItems": [self._typehint_to_jsonschema(arg) for arg in positions],
                "minItems": len(positions),
                "maxItems": len(positions),
            }

        # Handle List, Tuple, Set with specific item types
        if origin in (list, tuple, set, frozenset) and args:
            return {"type": "array", "items": self._typehint_to_jsonschema(args[0])}

        # Handle Dict with specific key/value types
        if origin is dict and len(args) == 2:
            # For JSON Schema, keys must be strings
            return {"type": "object", "additionalProperties": self._typehint_to_jsonschema(args[1])}

        # Handle TypedDict
        if hasattr(type_hint, "__annotations__"):
            properties = {}
            required = []

            # NOTE: this does not yet support some fields being required and others not, which could happen when:
            # - the base class is a TypedDict with required fields (total=True or not specified) and the derived class has optional fields (total=False)
            # - Python 3.11+ NotRequired is used
            all_fields_required = getattr(type_hint, "__total__", True)

            for field_name, field_type in get_type_hints(type_hint).items():
                properties[field_name] = self._typehint_to_jsonschema(field_type)
                if all_fields_required:
                    required.append(field_name)

            schema = {"type": "object", "properties": properties}

            if required:
                schema["required"] = required

            return schema

        # Default to any type if we can't determine the specific schema
        return {}

    def _enum_to_jsonschema(self, values: list[Any]) -> dict[str, Any]:
        """Convert a fixed set of values to a JSON Schema.

        Args:
            values: The values a parameter can take.

        Returns:
            A JSON Schema with the values as its ``enum``, and their ``type`` when they all
            share one.

        Raises:
            TypeError: If a value can't be written in JSON.
        """
        for value in values:
            if value is not None and not isinstance(value, (str, int, float)):
                raise TypeError(
                    f"Direct function {self.name} takes {value!r}, which can't be written in JSON"
                )
        schema: dict[str, Any] = {"enum": values}
        kinds = {type(value) for value in values}
        if len(kinds) == 1:
            json_type = self._typehint_to_jsonschema(kinds.pop()).get("type")
            if json_type:
                schema["type"] = json_type
        return schema


class DirectFunctionWrapper(BaseDirectFunctionWrapper):
    """Wrapper around a DirectFunction for LLM function calling.

    This class:

    - Extracts metadata from the function signature and docstring
    - Generates a corresponding FunctionSchema
    - Helps with function invocation
    """

    @classmethod
    def special_first_param_name(cls) -> str:
        """Get the special first parameter name for direct functions.

        Returns:
            The string "params" which is expected as the first parameter.
        """
        return "params"

    async def invoke(self, args: Mapping[str, Any], params: "FunctionCallParams"):
        """Invoke the wrapped function with the provided arguments.

        Args:
            args: Arguments to pass to the function.
            params: Function call parameters from the LLM service.

        Returns:
            The result of the function call.

        Raises:
            ValueError: If an argument isn't one of its enum's values, or a
                fixed-length tuple argument has the wrong number of values.
        """
        return await self.function(params=params, **self._from_json(args))


def tool_options(
    fn=None,
    *,
    cancel_on_interruption: bool = True,
    timeout_secs: float | None = None,
    cancellable_by_llm: bool = False,
):
    """Configure a handler's call options.

    This decorator is optional. A handler advertised in an ``LLMContext``'s
    tools — a direct function, or the ``handler`` a ``FunctionSchema`` carries —
    is registered automatically with default call options, so the decorator is
    only needed when you want to override those defaults. It attaches the options
    to the handler and returns it unchanged — it does not register anything, so
    decorated handlers can stay at module level.

    On an ``LLMWorker``, use ``@tool`` instead, which applies these same options
    and additionally marks the method for collection as one of the worker's tools.

    Can be used with or without arguments::

        @tool_options
        async def get_weather(params, location: str):
            ...

        @tool_options(cancel_on_interruption=False, timeout_secs=60)
        async def end_call(params, reason: str):
            ...

    Args:
        fn: The function to decorate (when used without arguments).
        cancel_on_interruption: Whether to cancel this function call when an
            interruption occurs. Defaults to True.
        timeout_secs: Optional per-tool timeout in seconds. A call that runs past
            it is cancelled. Defaults to None (uses the LLM service default).
        cancellable_by_llm: Whether the LLM may cancel this call once it is running,
            by calling the ``cancel_<name>`` tool advertised alongside it. Only
            meaningful together with ``cancel_on_interruption=False``: a
            synchronous call blocks the LLM until it returns, so there is no
            moment at which it could ask for the call to stop. What decides it is
            duration: the LLM reaches the cancel tool a few seconds in at best, so
            work that finishes before then can't be stopped whatever it costs.
            Every tool that opts in also adds a tool for the LLM to weigh.
            Defaults to False.

    Returns:
        The decorated function, unchanged except for pipecat call-option metadata
        attached under private ``_pipecat_*`` attributes (read internally; not
        part of the public API).
    """

    def decorator(fn):
        fn._pipecat_cancel_on_interruption = cancel_on_interruption
        fn._pipecat_timeout_secs = timeout_secs
        fn._pipecat_cancellable_by_llm = cancellable_by_llm
        return fn

    if fn is not None:
        return decorator(fn)
    return decorator
