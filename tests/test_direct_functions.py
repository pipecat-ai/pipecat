#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import unittest
from enum import Enum, IntEnum, StrEnum
from typing import Any, Literal, TypedDict

from pipecat.adapters.llm.schemas.direct_function import DirectFunctionWrapper
from pipecat.services.llm_service import FunctionCallParams


class TestDirectFunction(unittest.TestCase):
    def test_name_is_set_from_function(self):
        async def my_function(params: FunctionCallParams):
            return {"status": "success"}, None

        func = DirectFunctionWrapper(function=my_function)
        self.assertEqual(func.name, "my_function")

    def test_description_is_set_from_function(self):
        async def my_function_short_description(params: FunctionCallParams):
            """This is a test function."""
            return {"status": "success"}, None

        func = DirectFunctionWrapper(function=my_function_short_description)
        self.assertEqual(func.description, "This is a test function.")

        async def my_function_long_description(params: FunctionCallParams):
            """
            This is a test function.

            It does some really cool stuff.

            Trust me, you'll want to use it.
            """
            return {"status": "success"}, None

        func = DirectFunctionWrapper(function=my_function_long_description)
        self.assertEqual(
            func.description,
            "This is a test function.\n\nIt does some really cool stuff.\n\nTrust me, you'll want to use it.",
        )

    def test_properties_are_set_from_function(self):
        async def my_function_no_params(params: FunctionCallParams):
            return {"status": "success"}, None

        func = DirectFunctionWrapper(function=my_function_no_params)
        self.assertEqual(func.properties, {})

        async def my_function_simple_params(
            params: FunctionCallParams, name: str, age: int, height: float | None
        ):
            return {"status": "success"}, None

        func = DirectFunctionWrapper(function=my_function_simple_params)
        self.assertEqual(
            func.properties,
            {
                "name": {"type": "string"},
                "age": {"type": "integer"},
                "height": {"anyOf": [{"type": "number"}, {"type": "null"}]},
            },
        )

        async def my_function_complex_params(
            params: FunctionCallParams,
            address_lines: list[str],
            nickname: str | int | float,
            extra: dict[str, str] | None,
        ):
            return {"status": "success"}, None

        func = DirectFunctionWrapper(function=my_function_complex_params)
        self.assertEqual(
            func.properties,
            {
                "address_lines": {"type": "array", "items": {"type": "string"}},
                "nickname": {
                    "anyOf": [{"type": "string"}, {"type": "integer"}, {"type": "number"}]
                },
                "extra": {
                    "anyOf": [
                        {"type": "object", "additionalProperties": {"type": "string"}},
                        {"type": "null"},
                    ]
                },
            },
        )

        class MyInfo1(TypedDict):
            name: str
            age: int

        class MyInfo2(TypedDict, total=False):
            name: str
            age: int

        async def my_function_complex_type_params(
            params: FunctionCallParams, info1: MyInfo1, info2: MyInfo2
        ):
            return {"status": "success"}, None

        func = DirectFunctionWrapper(function=my_function_complex_type_params)
        self.assertEqual(
            func.properties,
            {
                "info1": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "age": {"type": "integer"},
                    },
                    "required": ["name", "age"],
                },
                "info2": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "age": {"type": "integer"},
                    },
                },
            },
        )

    def test_any_params_accept_any_value(self):
        async def my_function_any_params(
            params: FunctionCallParams,
            value: Any,
            tags: list[Any],
            metadata: dict[str, Any],
        ):
            return {"status": "success"}, None

        func = DirectFunctionWrapper(function=my_function_any_params)
        self.assertEqual(
            func.properties,
            {
                "value": {},
                "tags": {"type": "array", "items": {}},
                "metadata": {"type": "object", "additionalProperties": {}},
            },
        )

    def test_literal_and_enum_params_list_their_values(self):
        class Color(StrEnum):
            RED = "red"
            GREEN = "green"

        async def my_function_fixed_values(
            params: FunctionCallParams,
            answer: Literal["yes", "no"],
            stars: Literal[1, 2, 3],
            mixed: Literal["any", 0],
            time_of_day: Literal["morning", "evening"] | None,
            color: Color,
        ):
            return {"status": "success"}, None

        func = DirectFunctionWrapper(function=my_function_fixed_values)
        self.assertEqual(
            func.properties,
            {
                "answer": {"enum": ["yes", "no"], "type": "string"},
                "stars": {"enum": [1, 2, 3], "type": "integer"},
                "mixed": {"enum": ["any", 0]},
                "time_of_day": {
                    "anyOf": [{"enum": ["morning", "evening"], "type": "string"}, {"type": "null"}]
                },
                "color": {"enum": ["red", "green"], "type": "string"},
            },
        )

    def test_enums_whose_members_equal_their_values_list_their_values(self):
        class Size(IntEnum):
            SMALL = 1
            LARGE = 2

        class Mode(str, Enum):  # noqa: UP042 (the older spelling of a StrEnum)
            HEAT = "heat"
            COOL = "cool"

        class Color(StrEnum):
            RED = "red"
            GREEN = "green"

        async def my_function_enums(
            params: FunctionCallParams,
            size: Size,
            modes: list[Mode],
            color: Literal[Color.RED, Color.GREEN],
        ):
            return {"status": "success"}, None

        func = DirectFunctionWrapper(function=my_function_enums)
        self.assertEqual(
            func.properties,
            {
                "size": {"enum": [1, 2], "type": "integer"},
                "modes": {"type": "array", "items": {"enum": ["heat", "cool"], "type": "string"}},
                "color": {"enum": ["red", "green"], "type": "string"},
            },
        )

    def test_plain_enums_list_their_values(self):
        class Mode(Enum):
            HEAT = "heat"
            COOL = "cool"

        async def my_function_enum(params: FunctionCallParams, mode: Mode):
            return {"status": "success"}, None

        func = DirectFunctionWrapper(function=my_function_enum)
        self.assertEqual(func.properties, {"mode": {"enum": ["heat", "cool"], "type": "string"}})

    def test_invoke_turns_enum_values_into_members(self):
        class Mode(Enum):
            HEAT = "heat"
            COOL = "cool"

        class Setting(TypedDict):
            mode: Mode
            degrees: int

        received = {}

        async def my_function_enums(
            params: FunctionCallParams,
            mode: Mode,
            fallback: Mode | None,
            modes: list[Mode],
            by_room: dict[str, Mode],
            setting: Setting,
            literal: Literal[Mode.HEAT, "off"],
            name: str,
        ):
            received.update(locals())

        func = DirectFunctionWrapper(function=my_function_enums)
        asyncio.run(
            func.invoke(
                args={
                    "mode": "heat",
                    "fallback": None,
                    "modes": ["heat", "cool"],
                    "by_room": {"kitchen": "cool"},
                    "setting": {"mode": "heat", "degrees": 20},
                    "literal": "heat",
                    "name": "heat",
                },
                params=None,  # type: ignore[arg-type]
            )
        )
        self.assertIs(received["mode"], Mode.HEAT)
        self.assertIsNone(received["fallback"])
        self.assertEqual(received["modes"], [Mode.HEAT, Mode.COOL])
        self.assertEqual(received["by_room"], {"kitchen": Mode.COOL})
        self.assertEqual(received["setting"], {"mode": Mode.HEAT, "degrees": 20})
        self.assertIs(received["literal"], Mode.HEAT)
        self.assertEqual(received["name"], "heat")

    def test_invoke_turns_arrays_into_declared_collection_types(self):
        received = {}

        async def my_function_collections(
            params: FunctionCallParams,
            tags: set[str],
            pair: tuple[int, str],
            frozen: frozenset[str],
        ):
            received.update(locals())

        func = DirectFunctionWrapper(function=my_function_collections)
        self.assertEqual(func.properties["frozen"], {"type": "array", "items": {"type": "string"}})
        self.assertEqual(
            func.properties["pair"],
            {
                "type": "array",
                "prefixItems": [{"type": "integer"}, {"type": "string"}],
                "minItems": 2,
                "maxItems": 2,
            },
        )
        asyncio.run(
            func.invoke(
                args={"tags": ["a", "b", "a"], "pair": [1, "x"], "frozen": ["y"]},
                params=None,  # type: ignore[arg-type]
            )
        )
        # A set and a frozenset with the same items compare equal, so check
        # the exact types as well as the values.
        self.assertIs(type(received["tags"]), set)
        self.assertEqual(received["tags"], {"a", "b"})
        self.assertEqual(received["pair"], (1, "x"))
        self.assertIs(type(received["frozen"]), frozenset)
        self.assertEqual(received["frozen"], frozenset({"y"}))

    def test_fixed_tuple_schema_describes_each_position(self):
        class Color(Enum):
            RED = "red"
            GREEN = "green"

        class Mode(Enum):
            HEAT = "heat"
            COOL = "cool"

        async def my_function_pair(params: FunctionCallParams, pair: tuple[Color, Mode]):
            return {"status": "success"}, None

        func = DirectFunctionWrapper(function=my_function_pair)
        self.assertEqual(
            func.properties["pair"],
            {
                "type": "array",
                "prefixItems": [
                    {"enum": ["red", "green"], "type": "string"},
                    {"enum": ["heat", "cool"], "type": "string"},
                ],
                "minItems": 2,
                "maxItems": 2,
            },
        )

    def test_invoke_refuses_a_tuple_of_the_wrong_length(self):
        received = {}

        async def my_function_pair(params: FunctionCallParams, pair: tuple[int, int]):
            received.update(locals())

        func = DirectFunctionWrapper(function=my_function_pair)
        for pair in ([1, 2, 3], [1]):
            with self.assertRaisesRegex(ValueError, "Expected 2 values"):
                asyncio.run(func.invoke(args={"pair": pair}, params=None))  # type: ignore[arg-type]
        self.assertEqual(received, {})

    def test_invoke_refuses_a_value_outside_the_enum(self):
        class Mode(Enum):
            HEAT = "heat"
            COOL = "cool"

        async def my_function_enum(params: FunctionCallParams, mode: Mode):
            return {"status": "success"}, None

        func = DirectFunctionWrapper(function=my_function_enum)
        with self.assertRaises(ValueError):
            asyncio.run(func.invoke(args={"mode": "warm"}, params=None))  # type: ignore[arg-type]

    def test_literal_values_that_json_cannot_hold_are_refused(self):
        async def my_function_bytes(params: FunctionCallParams, data: Literal[b"on", b"off"]):
            return {"status": "success"}, None

        with self.assertRaisesRegex(TypeError, "JSON"):
            DirectFunctionWrapper(function=my_function_bytes)

    def test_required_is_set_from_function(self):
        async def my_function_no_params(params: FunctionCallParams):
            return {"status": "success"}, None

        func = DirectFunctionWrapper(function=my_function_no_params)
        self.assertEqual(func.required, [])

        async def my_function_simple_params(
            params: FunctionCallParams, name: str, age: int, height: float | None = None
        ):
            return {"status": "success"}, None

        func = DirectFunctionWrapper(function=my_function_simple_params)
        self.assertEqual(func.required, ["name", "age"])

        async def my_function_complex_params(
            params: FunctionCallParams,
            address_lines: list[str] | None,
            nickname: str | int = "Bud",
            extra: dict[str, str] | None = None,
        ):
            return {"status": "success"}, None

        func = DirectFunctionWrapper(function=my_function_complex_params)
        self.assertEqual(func.required, ["address_lines"])

    def test_var_args_are_not_tool_parameters(self):
        # *args and **kwargs can't be passed by name, so the LLM must not be
        # told they exist, let alone that they are required.
        async def my_function_var_args(
            params: FunctionCallParams, city: str, *args: Any, units: str = "c", **kwargs: Any
        ):
            return {"status": "success"}, None

        func = DirectFunctionWrapper(function=my_function_var_args)
        self.assertEqual(func.properties, {"city": {"type": "string"}, "units": {"type": "string"}})
        self.assertEqual(func.required, ["city"])

    def test_property_descriptions_are_set_from_function(self):
        async def my_function(
            params: FunctionCallParams, name: str, age: int, height: float | None
        ):
            """
            This is a test function.

            Args:
                name (str): The name of the person.
                age (int): The age of the person.
                height (float | None): The height of the person in meters. Defaults to None.
            """
            return {"status": "success"}, None

        func = DirectFunctionWrapper(function=my_function)

        # Validate that the function description is still set correctly even with the longer docstring
        self.assertEqual(func.description, "This is a test function.")

        # Validate that the property descriptions are set correctly
        self.assertEqual(
            func.properties,
            {
                "name": {"type": "string", "description": "The name of the person."},
                "age": {"type": "integer", "description": "The age of the person."},
                "height": {
                    "anyOf": [{"type": "number"}, {"type": "null"}],
                    "description": "The height of the person in meters. Defaults to None.",
                },
            },
        )

    def test_invalid_functions_fail_validation(self):
        def my_function_non_async(params: FunctionCallParams):
            return {"status": "success"}, None

        with self.assertRaisesRegex(Exception, "must be async"):
            DirectFunctionWrapper(function=my_function_non_async)

        async def my_function_missing_params():
            return {"status": "success"}, None

        with self.assertRaisesRegex(Exception, "must have at least one parameter"):
            DirectFunctionWrapper(my_function_missing_params)

        async def my_function_misplaced_params(foo: str, params: FunctionCallParams):
            return {"status": "success"}, None

        with self.assertRaisesRegex(Exception, "first parameter must be named"):
            DirectFunctionWrapper(my_function_misplaced_params)

    def test_invoke_calls_function_with_args_and_params_object(self):
        called = {}

        class DummyParams:
            pass

        async def my_function(params: DummyParams, name: str, age: int):
            called["params"] = params
            called["name"] = name
            called["age"] = age
            return {"status": "success"}, None

        func = DirectFunctionWrapper(function=my_function)
        params = DummyParams()
        args = {"name": "Alice", "age": 30}

        result = asyncio.run(func.invoke(args=args, params=params))
        self.assertEqual(result, ({"status": "success"}, None))
        self.assertIs(called["params"], params)
        self.assertEqual(called["name"], "Alice")
        self.assertEqual(called["age"], 30)


if __name__ == "__main__":
    unittest.main()
