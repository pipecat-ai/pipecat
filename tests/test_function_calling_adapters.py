#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import io
import unittest

from google.genai.types import GenerateContentConfig
from loguru import logger
from openai.types.chat import ChatCompletionToolParam
from openai.types.responses.function_tool_param import FunctionToolParam
from openai.types.responses.tool_search_tool_param import ToolSearchToolParam

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import AdapterType, ToolsSchema
from pipecat.adapters.llm.services.anthropic_adapter import AnthropicLLMAdapter
from pipecat.adapters.llm.services.bedrock_adapter import AWSBedrockLLMAdapter
from pipecat.adapters.llm.services.gemini_adapter import GeminiLLMAdapter
from pipecat.adapters.llm.services.inworld_realtime_adapter import InworldRealtimeLLMAdapter
from pipecat.adapters.llm.services.open_ai_adapter import OpenAILLMAdapter
from pipecat.adapters.llm.services.open_ai_realtime_adapter import OpenAIRealtimeLLMAdapter
from pipecat.adapters.llm.services.open_ai_responses_adapter import OpenAIResponsesLLMAdapter


class TestFunctionAdapters(unittest.TestCase):
    def setUp(self) -> None:
        """Sets up a common tools schema for all tests."""
        function_def = FunctionSchema(
            name="get_weather",
            description="Get the weather in a given location",
            properties={
                "location": {"type": "string", "description": "The city, e.g. San Francisco"},
                "format": {
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "The temperature unit to use.",
                },
            },
            required=["location", "format"],
        )
        self.tools_def = ToolsSchema(standard_tools=[function_def])

    def test_openai_adapter(self):
        """Test OpenAI adapter format transformation."""
        expected = [
            ChatCompletionToolParam(
                type="function",
                function={
                    "name": "get_weather",
                    "description": "Get the weather in a given location",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {
                                "type": "string",
                                "description": "The city, e.g. San Francisco",
                            },
                            "format": {
                                "type": "string",
                                "enum": ["celsius", "fahrenheit"],
                                "description": "The temperature unit to use.",
                            },
                        },
                        "required": ["location", "format"],
                    },
                },
            )
        ]
        assert OpenAILLMAdapter().to_provider_tools_format(self.tools_def) == expected

    def test_anthropic_adapter(self):
        """Test Anthropic adapter format transformation."""
        expected = [
            {
                "name": "get_weather",
                "description": "Get the weather in a given location",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "The city, e.g. San Francisco",
                        },
                        "format": {
                            "type": "string",
                            "enum": ["celsius", "fahrenheit"],
                            "description": "The temperature unit to use.",
                        },
                    },
                    "required": ["location", "format"],
                },
            }
        ]
        assert AnthropicLLMAdapter().to_provider_tools_format(self.tools_def) == expected

    def test_gemini_adapter(self):
        """Test Gemini adapter format transformation."""
        expected = [
            {
                "function_declarations": [
                    {
                        "name": "get_weather",
                        "description": "Get the weather in a given location",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "location": {
                                    "type": "string",
                                    "description": "The city, e.g. San Francisco",
                                },
                                "format": {
                                    "type": "string",
                                    "enum": ["celsius", "fahrenheit"],
                                    "description": "The temperature unit to use.",
                                },
                            },
                            "required": ["location", "format"],
                        },
                    }
                ]
            }
        ]
        assert GeminiLLMAdapter().to_provider_tools_format(self.tools_def) == expected

    def test_gemini_adapter_strips_keys_gemini_rejects(self):
        """Test Gemini adapter dropping schema keys Gemini's validation rejects."""
        function_def = FunctionSchema(
            name="get_file_contents",
            description="Get the contents of a file",
            properties={
                "owner": {
                    "type": "string",
                    "description": "Repository owner",
                    "x-mcp-header": "owner",
                },
                # A parameter whose name looks like a vendor extension is still a
                # parameter, so it survives.
                "x-api-key": {"type": "string", "description": "Caller's API key"},
                "options": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {"x-ref": {"type": "string"}},
                },
            },
            required=["owner"],
        )
        expected = [
            {
                "function_declarations": [
                    {
                        "name": "get_file_contents",
                        "description": "Get the contents of a file",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "owner": {"type": "string", "description": "Repository owner"},
                                "x-api-key": {
                                    "type": "string",
                                    "description": "Caller's API key",
                                },
                                "options": {
                                    "type": "object",
                                    "properties": {"x-ref": {"type": "string"}},
                                },
                            },
                            "required": ["owner"],
                        },
                    }
                ]
            }
        ]
        tools_def = ToolsSchema(standard_tools=[function_def])
        assert GeminiLLMAdapter().to_provider_tools_format(tools_def) == expected

    def test_gemini_adapter_translates_constructs_gemini_rejects(self):
        """Test Gemini adapter rewriting schema constructs Gemini can't express."""
        function_def = FunctionSchema(
            name="issue_write",
            description="Set or clear issue fields",
            properties={
                # Gemini takes one type per schema, so a union becomes anyOf.
                "value": {
                    "type": ["string", "number", "boolean"],
                    "description": "Value to set",
                },
                # Gemini's enum members are strings; a boolean one can't be
                # rendered, so the constraint is dropped and the type kept.
                "delete": {"type": "boolean", "enum": [True], "description": "Clear the field"},
                # A string enum is representable and passes through untouched.
                "mode": {"type": "string", "enum": ["create", "update"]},
            },
            required=["value"],
        )
        expected = [
            {
                "function_declarations": [
                    {
                        "name": "issue_write",
                        "description": "Set or clear issue fields",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "value": {
                                    "anyOf": [
                                        {"type": "string"},
                                        {"type": "number"},
                                        {"type": "boolean"},
                                    ],
                                    "description": "Value to set",
                                },
                                "delete": {
                                    "type": "boolean",
                                    "description": "Clear the field",
                                },
                                "mode": {"type": "string", "enum": ["create", "update"]},
                            },
                            "required": ["value"],
                        },
                    }
                ]
            }
        ]
        tools_def = ToolsSchema(standard_tools=[function_def])
        assert GeminiLLMAdapter().to_provider_tools_format(tools_def) == expected

    def test_gemini_adapter_adapts_json_schema_keywords_gemini_has_no_field_for(self):
        """Test Gemini adapter handling the JSON Schema keywords MCP servers commonly send."""
        string, integer = {"type": "string"}, {"type": "integer"}
        email = {"type": "object", "properties": {"kind": {"type": "string", "const": "email"}}}
        sms = {"type": "object", "properties": {"kind": {"type": "string", "const": "sms"}}}
        string_or_integer = {"type": "array", "items": {"anyOf": [string, integer]}}
        # Parameter name: (schema, what Gemini gets)
        parameters = {
            "bounds": (
                {"type": "integer", "exclusiveMinimum": 0, "maximum": 9, "examples": [3]},
                {"type": "integer", "maximum": 9},
            ),
            "set": (
                {"type": "array", "uniqueItems": True, "items": {**string, "contentEncoding": "x"}},
                {"type": "array", "items": string},
            ),
            "number_const": ({"type": "integer", "const": 2}, integer),
            "const_and_enum": (
                {"type": "string", "const": "a", "enum": ["a", "b"]},
                {"type": "string", "enum": ["a"]},
            ),
            "one_of_after_any_of": (
                {"anyOf": [string], "oneOf": [string, integer]},
                {"anyOf": [string]},
            ),
            "tagged_union": (
                {"oneOf": [email, sms], "discriminator": {"propertyName": "kind"}},
                {
                    "anyOf": [
                        {
                            "type": "object",
                            "properties": {"kind": {"type": "string", "enum": [kind]}},
                        }
                        for kind in ("email", "sms")
                    ]
                },
            ),
            # Gemini takes one item schema per array, so a tuple's types become anyOf.
            "tuple": (
                {"type": "array", "prefixItems": [string, integer], "maxItems": 2},
                {**string_or_integer, "maxItems": 2},
            ),
            "closed_tuple": (
                {"type": "array", "prefixItems": [string, integer], "items": False},
                string_or_integer,
            ),
            "tuple_with_rest": (
                {"type": "array", "prefixItems": [string], "items": integer},
                string_or_integer,
            ),
            "tuple_with_rest_first": (
                {"type": "array", "items": integer, "prefixItems": [string]},
                string_or_integer,
            ),
            "draft_7_tuple": ({"type": "array", "items": [string, integer]}, string_or_integer),
            "any_value": (True, {}),
            "any_items": ({"type": "array", "items": True}, {"type": "array", "items": {}}),
            "definitions": ({"type": "object", "defs": {"Pet": string}},) * 2,
            # The SDK takes its own spelling of a key too.
            "snake_case": ({"any_of": [{**string, "max_length": 5}]},) * 2,
            # These are values, so their keys aren't schema keywords.
            "values": ({"type": "object", "default": {"x-a": 1}, "example": {"const": "a"}},) * 2,
        }
        function_def = FunctionSchema(
            name="notify",
            description="Notify someone",
            properties={name: schema for name, (schema, _) in parameters.items()},
            required=["tuple"],
        )

        tools = GeminiLLMAdapter().to_provider_tools_format(
            ToolsSchema(standard_tools=[function_def])
        )

        adapted = tools[0]["function_declarations"][0]["parameters"]["properties"]
        assert adapted == {name: expected for name, (_, expected) in parameters.items()}
        # The SDK validates the schemas and refuses a key it has no field for.
        GenerateContentConfig(tools=tools)

    def test_gemini_adapter_warns_once_per_adapted_tool(self):
        """Test Gemini adapter reporting adapted schemas without repeating itself."""
        function_def = FunctionSchema(
            name="issue_write",
            description="Set or clear issue fields",
            properties={"value": {"type": ["string", "number"], "x-mcp-header": "value"}},
            required=[],
        )
        tools_def = ToolsSchema(standard_tools=[function_def])
        adapter = GeminiLLMAdapter()

        def convert_capturing_warnings() -> str:
            sink = io.StringIO()
            handler_id = logger.add(sink, level="WARNING", format="{message}")
            try:
                adapter.to_provider_tools_format(tools_def)
            finally:
                logger.remove(handler_id)
            return sink.getvalue()

        warned = convert_capturing_warnings()
        assert "issue_write" in warned
        assert "anyOf" in warned
        assert "x-mcp-header" in warned

        # The same tools on a later inference don't warn again.
        assert convert_capturing_warnings() == ""

    def test_openai_realtime_adapter(self):
        """Test Anthropic adapter format transformation."""
        expected = [
            {
                "type": "function",
                "name": "get_weather",
                "description": "Get the weather in a given location",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "The city, e.g. San Francisco",
                        },
                        "format": {
                            "type": "string",
                            "enum": ["celsius", "fahrenheit"],
                            "description": "The temperature unit to use.",
                        },
                    },
                    "required": ["location", "format"],
                },
            }
        ]
        assert OpenAIRealtimeLLMAdapter().to_provider_tools_format(self.tools_def) == expected

    def test_inworld_realtime_adapter(self):
        """Test Inworld Realtime adapter format transformation."""
        expected = [
            {
                "type": "function",
                "name": "get_weather",
                "description": "Get the weather in a given location",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "The city, e.g. San Francisco",
                        },
                        "format": {
                            "type": "string",
                            "enum": ["celsius", "fahrenheit"],
                            "description": "The temperature unit to use.",
                        },
                    },
                    "required": ["location", "format"],
                },
            }
        ]
        assert InworldRealtimeLLMAdapter().to_provider_tools_format(self.tools_def) == expected

    def test_gemini_adapter_with_custom_tools(self):
        """Test Gemini adapter format transformation."""
        search_tool = {"google_search": {}}
        expected = [
            {
                "function_declarations": [
                    {
                        "name": "get_weather",
                        "description": "Get the weather in a given location",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "location": {
                                    "type": "string",
                                    "description": "The city, e.g. San Francisco",
                                },
                                "format": {
                                    "type": "string",
                                    "enum": ["celsius", "fahrenheit"],
                                    "description": "The temperature unit to use.",
                                },
                            },
                            "required": ["location", "format"],
                        },
                    }
                ]
            },
            search_tool,
        ]
        tools_def = self.tools_def
        tools_def.custom_tools = {AdapterType.GEMINI: [search_tool]}
        assert GeminiLLMAdapter().to_provider_tools_format(tools_def) == expected

    def test_openai_adapter_with_custom_tools(self):
        """Test OpenAI adapter appends custom tools."""
        tool_search = {"type": "tool_search"}
        expected = [
            ChatCompletionToolParam(
                type="function",
                function={
                    "name": "get_weather",
                    "description": "Get the weather in a given location",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {
                                "type": "string",
                                "description": "The city, e.g. San Francisco",
                            },
                            "format": {
                                "type": "string",
                                "enum": ["celsius", "fahrenheit"],
                                "description": "The temperature unit to use.",
                            },
                        },
                        "required": ["location", "format"],
                    },
                },
            ),
            tool_search,
        ]
        tools_def = self.tools_def
        tools_def.custom_tools = {AdapterType.OPENAI: [tool_search]}
        assert OpenAILLMAdapter().to_provider_tools_format(tools_def) == expected

    def test_openai_responses_adapter_with_custom_tools(self):
        """Test OpenAI Responses adapter appends custom tools."""
        tool_search = {"type": "tool_search"}
        expected = [
            FunctionToolParam(
                type="function",
                name="get_weather",
                description="Get the weather in a given location",
                parameters={
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "The city, e.g. San Francisco",
                        },
                        "format": {
                            "type": "string",
                            "enum": ["celsius", "fahrenheit"],
                            "description": "The temperature unit to use.",
                        },
                    },
                    "required": ["location", "format"],
                },
                strict=None,
            ),
            ToolSearchToolParam(type="tool_search"),
        ]
        tools_def = self.tools_def
        tools_def.custom_tools = {AdapterType.OPENAI: [tool_search]}
        assert OpenAIResponsesLLMAdapter().to_provider_tools_format(tools_def) == expected

    def test_openai_responses_adapter(self):
        """Test OpenAI Responses adapter format transformation."""
        expected = [
            {
                "type": "function",
                "name": "get_weather",
                "description": "Get the weather in a given location",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "The city, e.g. San Francisco",
                        },
                        "format": {
                            "type": "string",
                            "enum": ["celsius", "fahrenheit"],
                            "description": "The temperature unit to use.",
                        },
                    },
                    "required": ["location", "format"],
                },
                "strict": None,
            }
        ]
        assert OpenAIResponsesLLMAdapter().to_provider_tools_format(self.tools_def) == expected

    def test_openai_realtime_adapter_with_custom_tools(self):
        """Test OpenAI Realtime adapter appends custom tools."""
        tool_search = {"type": "tool_search"}
        expected = [
            {
                "type": "function",
                "name": "get_weather",
                "description": "Get the weather in a given location",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "The city, e.g. San Francisco",
                        },
                        "format": {
                            "type": "string",
                            "enum": ["celsius", "fahrenheit"],
                            "description": "The temperature unit to use.",
                        },
                    },
                    "required": ["location", "format"],
                },
            },
            tool_search,
        ]
        tools_def = self.tools_def
        tools_def.custom_tools = {AdapterType.OPENAI: [tool_search]}
        assert OpenAIRealtimeLLMAdapter().to_provider_tools_format(tools_def) == expected

    def test_openai_adapter_ignores_other_adapter_custom_tools(self):
        """Test that OpenAI adapter ignores custom tools for other adapters."""
        expected = OpenAILLMAdapter().to_provider_tools_format(self.tools_def)
        tools_def = self.tools_def
        tools_def.custom_tools = {AdapterType.GEMINI: [{"google_search": {}}]}
        assert OpenAILLMAdapter().to_provider_tools_format(tools_def) == expected

    def test_bedrock_adapter(self):
        """Test AWS Bedrock adapter format transformation."""
        expected = [
            {
                "toolSpec": {
                    "name": "get_weather",
                    "description": "Get the weather in a given location",
                    "inputSchema": {
                        "json": {
                            "type": "object",
                            "properties": {
                                "format": {
                                    "type": "string",
                                    "enum": ["celsius", "fahrenheit"],
                                    "description": "The temperature unit to use.",
                                },
                                "location": {
                                    "type": "string",
                                    "description": "The city, e.g. San Francisco",
                                },
                            },
                            "required": ["location", "format"],
                        }
                    },
                }
            }
        ]
        assert AWSBedrockLLMAdapter().to_provider_tools_format(self.tools_def) == expected


if __name__ == "__main__":
    unittest.main()
