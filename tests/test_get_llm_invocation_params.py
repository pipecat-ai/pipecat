#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""
Unit tests for LLM adapters' get_llm_invocation_params() method.

These tests focus specifically on the "messages" field generation for different adapters, ensuring:

For OpenAI adapter:
1. LLMStandardMessage objects are passed through unchanged
2. LLMSpecificMessage objects with llm='openai' are included and others are filtered out
3. Complex message structures (like multi-part content) are preserved
4. System instructions are preserved throughout messages at any position
5. system_instruction is prepended as a system message, with conflict warnings
6. Developer messages pass through when convert_developer_to_user is False
7. Developer messages are converted to user when convert_developer_to_user is True

For Gemini adapter:
1. LLMStandardMessage objects are converted to Gemini Content format
2. LLMSpecificMessage objects with llm='google' are included and others are filtered out
3. Complex message structures (image, audio, multi-text) are converted to appropriate Gemini format
4. System messages are extracted as system_instruction (without duplication)
5. Single system instruction is converted to user message when no other messages exist
6. Multiple system instructions: first extracted, later ones converted to user messages
7. system_instruction overrides context system message, with conflict warnings
8. Developer messages are converted to user
9. Malformed messages raise LLMContextConversionError (preserving the underlying cause)

For Gemini Live adapter (everything the Gemini adapter does, plus):
1. LLMSpecificMessage objects with llm='gemini-live' are included and others are filtered out
2. Tool calls and their results are summarized as text messages

For Anthropic adapter:
1. LLMStandardMessage objects are converted to Anthropic MessageParam format
2. LLMSpecificMessage objects with llm='anthropic' are included and others are filtered out
3. Complex message structures (image, multi-text) are converted to appropriate Anthropic format
4. System messages: first extracted as system parameter, later ones converted to user messages
5. Consecutive messages with same role are merged into multi-content-block messages
6. Empty text content is converted to "(empty)"
7. system_instruction overrides context system message, with conflict warnings
8. Developer messages are converted to user
9. Malformed messages raise LLMContextConversionError (preserving the underlying cause)

For AWS Bedrock adapter:
1. LLMStandardMessage objects are converted to AWS Bedrock format
2. LLMSpecificMessage objects with llm='aws' are included and others are filtered out
3. Complex message structures (image, multi-text) are converted to appropriate AWS Bedrock format
4. System messages: first extracted as system parameter, later ones converted to user messages
5. Consecutive messages with same role are merged into multi-content-block messages
6. Empty text content is converted to "(empty)"
7. system_instruction overrides context system message, with conflict warnings
8. Developer messages are converted to user
9. Malformed messages raise LLMContextConversionError (preserving the underlying cause)

For OpenAI Responses adapter:
1. LLMContext messages are converted to Responses API input items
2. System and developer role messages are converted to developer role
3. Assistant tool_calls produce function_call input items
4. Tool messages produce function_call_output input items
5. Multimodal content conversion (text -> input_text, image_url -> input_image)
6. Tools schema flattening (nested function dict -> flat format)
7. system_instruction sets instructions (or becomes developer message if input is empty)
8. Developer messages pass through as developer role without triggering warnings

For BaseLLMAdapter helpers:
1. _extract_initial_system: system extraction and conversion logic
2. _resolve_system_instruction: conflict resolution between context and settings
"""

import base64
import subprocess
import sys
import unittest
import warnings
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from anthropic import NOT_GIVEN as ANTHROPIC_NOT_GIVEN
from google.genai.types import Content, FunctionCall, FunctionResponse, Part
from openai._types import NotGiven as OpenAINotGiven

from pipecat.adapters.llm.base_llm_adapter import LLMContextConversionError
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.adapters.llm.services.anthropic_adapter import AnthropicLLMAdapter
from pipecat.adapters.llm.services.aws_nova_sonic_adapter import AWSNovaSonicLLMAdapter
from pipecat.adapters.llm.services.azure_voice_live_adapter import AzureVoiceLiveLLMAdapter
from pipecat.adapters.llm.services.bedrock_adapter import AWSBedrockLLMAdapter
from pipecat.adapters.llm.services.deepseek_adapter import DeepSeekLLMAdapter
from pipecat.adapters.llm.services.gemini_adapter import (
    GeminiLLMAdapter,
    gemini_text_bookmark_matches,
    gemini_thought_signature_message,
)
from pipecat.adapters.llm.services.gemini_live_adapter import GeminiLiveLLMAdapter
from pipecat.adapters.llm.services.grok_realtime_adapter import GrokRealtimeLLMAdapter
from pipecat.adapters.llm.services.inworld_realtime_adapter import InworldRealtimeLLMAdapter
from pipecat.adapters.llm.services.open_ai_adapter import OpenAILLMAdapter
from pipecat.adapters.llm.services.open_ai_realtime_adapter import OpenAIRealtimeLLMAdapter
from pipecat.adapters.llm.services.open_ai_responses_adapter import OpenAIResponsesLLMAdapter
from pipecat.adapters.llm.services.perplexity_adapter import PerplexityLLMAdapter
from pipecat.processors.aggregators.llm_context import (
    LLMContext,
    LLMSpecificMessage,
    LLMStandardMessage,
)
from pipecat.utils.file_resolver import FileResolver


class _CachedBytesResolver(FileResolver):
    """A file resolver whose cache holds `data` for `url`."""

    def __init__(self, url: str, data: bytes):
        super().__init__()
        self.url = url
        self.data = data

    def cached_bytes(self, url: str) -> bytes | None:
        return self.data if url == self.url else super().cached_bytes(url)


class TestOpenAIGetLLMInvocationParams(unittest.IsolatedAsyncioTestCase):
    # In production, BaseOpenAILLMService always passes convert_developer_to_user
    # to the adapter (True or False depending on the service's supports_developer_role).
    # Tests below use False to simulate native OpenAI usage, except for the
    # developer-conversion-specific tests which use True.

    def setUp(self) -> None:
        """Sets up a common adapter instance for all tests."""
        self.adapter = OpenAILLMAdapter()

    async def test_unsupported_file_mime_type_raises_conversion_error(self):
        """Test that an unsupported file MIME type raises instead of silently dropping the file.

        A silent drop would leave the file's accompanying text in context
        forever, referencing a file OpenAI never actually receives.
        """
        message = {
            "role": "user",
            "content": [
                {"type": "text", "text": "please summarize"},
                {
                    "type": "file_base64",
                    "file": {
                        "file_data": "data:text/plain;base64,aGVsbG8=",
                        "filename": "notes.txt",
                        "mime_type": "text/plain",
                    },
                },
            ],
        }
        context = LLMContext(messages=[message])

        with self.assertRaises(LLMContextConversionError) as ctx:
            await self.adapter.get_llm_invocation_params(context, convert_developer_to_user=False)

        self.assertIn("Unsupported 'file' MIME type", str(ctx.exception))

    async def test_unsupported_file_url_raises_conversion_error(self):
        """Test that a file_url message raises instead of silently dropping the file.

        OpenAI Chat can't consume non-image URLs, so without resolved content
        in a file resolver's cache the conversion must fail loudly.
        """
        message = {
            "role": "user",
            "content": [
                {
                    "type": "file_url",
                    "file": {"url": "https://example.com/doc.pdf", "mime_type": "application/pdf"},
                },
            ],
        }
        context = LLMContext(messages=[message])

        with self.assertRaises(LLMContextConversionError) as ctx:
            await self.adapter.get_llm_invocation_params(context, convert_developer_to_user=False)

        self.assertIn("Unresolved file URL", str(ctx.exception))

    async def test_image_file_url_converted_to_image_url(self):
        """Test that a file_url with an image MIME type becomes image_url content.

        OpenAI Chat supports public image URLs natively via image_url, so an
        image sent as a file_url shouldn't be rejected as an unsupported file.
        """
        message = {
            "role": "user",
            "content": [
                {
                    "type": "file_url",
                    "file": {"url": "https://example.com/photo.jpg", "mime_type": "image/jpeg"},
                },
            ],
        }
        context = LLMContext(messages=[message])

        params = await self.adapter.get_llm_invocation_params(
            context, convert_developer_to_user=False
        )

        content = params["messages"][0]["content"]
        self.assertEqual(content[0]["type"], "image_url")
        self.assertEqual(content[0]["image_url"]["url"], "https://example.com/photo.jpg")

    async def test_image_file_base64_converted_to_image_url(self):
        """Test that an inline image file becomes image_url content with a data URL.

        An image can arrive as a file_base64 item (e.g. a URL the file
        resolution pass fetched and inlined), not only as image_url.
        """
        data_url = "data:image/png;base64,aGVsbG8="
        message = {
            "role": "user",
            "content": [
                {
                    "type": "file_base64",
                    "file": {"file_data": data_url, "filename": "a.png", "mime_type": "image/png"},
                },
            ],
        }
        context = LLMContext(messages=[message])

        params = await self.adapter.get_llm_invocation_params(
            context, convert_developer_to_user=False
        )

        content = params["messages"][0]["content"]
        self.assertEqual(content[0]["type"], "image_url")
        self.assertEqual(content[0]["image_url"]["url"], data_url)

    async def test_standard_messages_passed_through_unchanged(self):
        """Test that LLMStandardMessage objects are passed through unchanged to OpenAI params."""
        # Create standard messages (OpenAI format)
        standard_messages: list[LLMStandardMessage] = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello, how are you?"},
            {"role": "assistant", "content": "I'm doing well, thank you for asking!"},
        ]

        # Create context with these messages
        context = LLMContext(messages=standard_messages)

        # Get invocation params
        params = await self.adapter.get_llm_invocation_params(
            context, convert_developer_to_user=False
        )

        # Verify messages are passed through unchanged
        self.assertEqual(params["messages"], standard_messages)
        self.assertEqual(len(params["messages"]), 3)

        # Verify content matches exactly
        self.assertEqual(params["messages"][0]["content"], "You are a helpful assistant.")
        self.assertEqual(params["messages"][1]["content"], "Hello, how are you?")
        self.assertEqual(params["messages"][2]["content"], "I'm doing well, thank you for asking!")

    async def test_tools_absent_yields_openai_sentinel(self):
        """A context without tools yields the sentinel the SDK omits from the request."""
        context = LLMContext(messages=[{"role": "user", "content": "Hello"}])
        params = await self.adapter.get_llm_invocation_params(
            context, convert_developer_to_user=False
        )

        self.assertIsInstance(params["tools"], OpenAINotGiven)

    async def test_llm_specific_message_filtering(self):
        """Test that OpenAI-specific messages are included and others are filtered out."""
        # Create messages with different LLM-specific ones
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            AnthropicLLMAdapter().create_llm_specific_message(
                {"role": "user", "content": "Anthropic specific message"}
            ),
            GeminiLLMAdapter().create_llm_specific_message(
                {"role": "user", "content": "Gemini specific message"}
            ),
            {"role": "user", "content": "Standard user message"},
            self.adapter.create_llm_specific_message(
                {"role": "assistant", "content": "OpenAI specific response"}
            ),
        ]

        # Create context with these messages
        context = LLMContext(messages=messages)

        # Get invocation params
        params = await self.adapter.get_llm_invocation_params(
            context, convert_developer_to_user=False
        )

        # Should only include standard messages and OpenAI-specific ones
        # (3 total: system, standard user, openai assistant)
        self.assertEqual(len(params["messages"]), 3)

        # Verify the correct messages are included
        self.assertEqual(params["messages"][0]["content"], "You are a helpful assistant.")
        self.assertEqual(params["messages"][1]["content"], "Standard user message")
        self.assertEqual(
            params["messages"][2], {"role": "assistant", "content": "OpenAI specific response"}
        )

    async def test_complex_message_content_preserved(self):
        """Test that complex message content (like multi-part messages) is preserved."""
        # Create a message with complex content structure (text + image)
        complex_image_message = {
            "role": "user",
            "content": [
                {"type": "text", "text": "What's in this image?"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD..."},
                },
            ],
        }

        # Create a message with multiple text blocks
        multi_text_message = {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Let me analyze this step by step:"},
                {"type": "text", "text": "1. First, I'll examine the visual elements"},
                {"type": "text", "text": "2. Then I'll provide my conclusions"},
            ],
        }

        messages = [
            {"role": "system", "content": "You are a helpful assistant that can analyze images."},
            complex_image_message,
            multi_text_message,
        ]

        # Create context with these messages
        context = LLMContext(messages=messages)

        # Get invocation params
        params = await self.adapter.get_llm_invocation_params(
            context, convert_developer_to_user=False
        )

        # Verify complex content is preserved
        self.assertEqual(len(params["messages"]), 3)
        self.assertEqual(params["messages"][1], complex_image_message)
        self.assertEqual(params["messages"][2], multi_text_message)

        # Verify the image message structure is maintained
        image_content = params["messages"][1]["content"]
        self.assertIsInstance(image_content, list)
        self.assertEqual(len(image_content), 2)
        self.assertEqual(image_content[0]["type"], "text")
        self.assertEqual(image_content[1]["type"], "image_url")

        # Verify the multi-text message structure is maintained
        text_content = params["messages"][2]["content"]
        self.assertIsInstance(text_content, list)
        self.assertEqual(len(text_content), 3)
        for i, text_block in enumerate(text_content):
            self.assertEqual(text_block["type"], "text")
        self.assertEqual(text_content[0]["text"], "Let me analyze this step by step:")
        self.assertEqual(text_content[1]["text"], "1. First, I'll examine the visual elements")
        self.assertEqual(text_content[2]["text"], "2. Then I'll provide my conclusions")

    async def test_system_instructions_preserved_throughout_messages(self):
        """Test that OpenAI adapter preserves system instructions sprinkled throughout messages."""
        # Create messages with system instructions at different positions
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello!"},
            {"role": "assistant", "content": "Hi there!"},
            {"role": "system", "content": "Remember to be concise."},
            {"role": "user", "content": "Tell me about Python."},
            {"role": "system", "content": "Use simple language."},
            {"role": "assistant", "content": "Python is a programming language."},
        ]

        # Create context with these messages
        context = LLMContext(messages=messages)

        # Get invocation params
        params = await self.adapter.get_llm_invocation_params(
            context, convert_developer_to_user=False
        )

        # OpenAI should preserve all messages unchanged, including multiple system messages
        self.assertEqual(len(params["messages"]), 7)

        # Verify system messages are preserved at their original positions
        self.assertEqual(params["messages"][0]["role"], "system")
        self.assertEqual(params["messages"][0]["content"], "You are a helpful assistant.")

        self.assertEqual(params["messages"][3]["role"], "system")
        self.assertEqual(params["messages"][3]["content"], "Remember to be concise.")

        self.assertEqual(params["messages"][5]["role"], "system")
        self.assertEqual(params["messages"][5]["content"], "Use simple language.")

        # Verify other messages remain unchanged
        self.assertEqual(params["messages"][1]["role"], "user")
        self.assertEqual(params["messages"][2]["role"], "assistant")
        self.assertEqual(params["messages"][4]["role"], "user")
        self.assertEqual(params["messages"][6]["role"], "assistant")

    async def test_system_instruction_only(self):
        """system_instruction alone is prepended as a system message."""
        messages: list[LLMStandardMessage] = [
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(
            context, system_instruction="Be helpful.", convert_developer_to_user=False
        )

        self.assertEqual(params["messages"][0]["role"], "system")
        self.assertEqual(params["messages"][0]["content"], "Be helpful.")
        self.assertEqual(params["messages"][1]["role"], "user")

    async def test_initial_system_message_only(self):
        """Initial system message without system_instruction passes through."""
        messages: list[LLMStandardMessage] = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(
            context, convert_developer_to_user=False
        )

        self.assertEqual(len(params["messages"]), 2)
        self.assertEqual(params["messages"][0]["role"], "system")
        self.assertEqual(params["messages"][0]["content"], "You are helpful.")

    async def test_both_system_instruction_and_system_message_warns(self):
        """system_instruction + initial system message warns but allows both."""
        messages: list[LLMStandardMessage] = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)

        with patch("pipecat.adapters.llm.base_llm_adapter.logger") as mock_logger:
            params = await self.adapter.get_llm_invocation_params(
                context, system_instruction="Be concise.", convert_developer_to_user=False
            )
            mock_logger.warning.assert_called_once()
            warning_msg = mock_logger.warning.call_args[0][0]
            self.assertIn("may be unintended", warning_msg)

        # Both are present: prepended system_instruction + original system message
        self.assertEqual(params["messages"][0]["content"], "Be concise.")
        self.assertEqual(params["messages"][1]["content"], "You are helpful.")

    async def test_both_system_instruction_and_developer_message_no_warning(self):
        """system_instruction + initial developer message does NOT warn."""
        messages: list[LLMStandardMessage] = [
            {"role": "developer", "content": "Extra context."},
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)

        with patch("pipecat.adapters.llm.base_llm_adapter.logger") as mock_logger:
            params = await self.adapter.get_llm_invocation_params(
                context, system_instruction="Be concise.", convert_developer_to_user=False
            )
            mock_logger.warning.assert_not_called()

        # system_instruction prepended, developer message stays in messages
        self.assertEqual(params["messages"][0]["content"], "Be concise.")
        self.assertEqual(params["messages"][1]["role"], "developer")

    async def test_warning_fires_only_once(self):
        """Conflict warning fires only once per adapter instance."""
        messages: list[LLMStandardMessage] = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)

        with patch("pipecat.adapters.llm.base_llm_adapter.logger") as mock_logger:
            await self.adapter.get_llm_invocation_params(
                context, system_instruction="Be concise.", convert_developer_to_user=False
            )
            await self.adapter.get_llm_invocation_params(
                context, system_instruction="Be concise.", convert_developer_to_user=False
            )
            mock_logger.warning.assert_called_once()

    async def test_developer_messages_converted_to_user(self):
        """Developer messages are converted to user role when convert_developer_to_user is True."""
        messages: list[LLMStandardMessage] = [
            {"role": "developer", "content": "Extra context."},
            {"role": "user", "content": "Hello"},
        ]

        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(
            context, convert_developer_to_user=True
        )

        self.assertEqual(params["messages"][0]["role"], "user")
        self.assertEqual(params["messages"][0]["content"], "Extra context.")
        self.assertEqual(context.get_messages()[0]["role"], "developer")

    async def test_developer_conversion_does_not_affect_other_roles(self):
        """convert_developer_to_user only affects developer messages, not system/user/assistant."""
        messages: list[LLMStandardMessage] = [
            {"role": "system", "content": "System prompt."},
            {"role": "developer", "content": "Dev guidance."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ]

        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(
            context, convert_developer_to_user=True
        )

        self.assertEqual(params["messages"][0]["role"], "system")
        self.assertEqual(params["messages"][1]["role"], "user")
        self.assertEqual(params["messages"][1]["content"], "Dev guidance.")
        self.assertEqual(params["messages"][2]["role"], "user")
        self.assertEqual(params["messages"][3]["role"], "assistant")


class TestGeminiGetLLMInvocationParams(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        """Sets up a common adapter instance for all tests."""
        self.adapter = GeminiLLMAdapter()

    async def test_malformed_message_raises_conversion_error(self):
        """Test that a malformed message raises LLMContextConversionError, preserving the underlying cause."""
        # A data URL with no comma has no base64 payload, so the adapter's
        # url.split(",")[1] raises IndexError during conversion.
        malformed_message = {
            "role": "user",
            "content": [
                {"type": "text", "text": "What's in this image?"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64"}},
            ],
        }
        context = LLMContext(messages=[malformed_message])

        with self.assertRaises(LLMContextConversionError) as ctx:
            await self.adapter.get_llm_invocation_params(context)

        # The underlying cause is preserved for debugging.
        self.assertIsInstance(ctx.exception.__cause__, IndexError)
        self.assertIn("Error mapping context messages to provider format", str(ctx.exception))

    async def test_standard_messages_converted_to_gemini_format(self):
        """Test that LLMStandardMessage objects are converted to Gemini Content format."""
        # Create standard messages (OpenAI format)
        standard_messages: list[LLMStandardMessage] = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello, how are you?"},
            {"role": "assistant", "content": "I'm doing well, thank you for asking!"},
        ]

        # Create context with these messages
        context = LLMContext(messages=standard_messages)

        # Get invocation params
        params = await self.adapter.get_llm_invocation_params(context)

        # Verify system instruction is extracted
        self.assertEqual(params["system_instruction"], "You are a helpful assistant.")

        # Verify messages are converted to Gemini format (2 messages: user + model)
        self.assertEqual(len(params["messages"]), 2)

        # Check first message (user)
        user_msg = params["messages"][0]
        self.assertIsInstance(user_msg, Content)
        self.assertEqual(user_msg.role, "user")
        self.assertEqual(len(user_msg.parts), 1)
        self.assertEqual(user_msg.parts[0].text, "Hello, how are you?")

        # Check second message (assistant -> model)
        model_msg = params["messages"][1]
        self.assertIsInstance(model_msg, Content)
        self.assertEqual(model_msg.role, "model")
        self.assertEqual(len(model_msg.parts), 1)
        self.assertEqual(model_msg.parts[0].text, "I'm doing well, thank you for asking!")

    async def test_llm_specific_message_filtering(self):
        """Test that Gemini-specific messages are included and others are filtered out."""
        # Create messages with different LLM-specific ones
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            OpenAILLMAdapter().create_llm_specific_message(
                {"role": "user", "content": "OpenAI specific message"}
            ),
            AnthropicLLMAdapter().create_llm_specific_message(
                {"role": "user", "content": "Anthropic specific message"}
            ),
            {"role": "user", "content": "Standard user message"},
            self.adapter.create_llm_specific_message(
                Content(role="model", parts=[Part(text="Gemini specific response")]),
            ),
        ]

        # Create context with these messages
        context = LLMContext(messages=messages)

        # Get invocation params
        params = await self.adapter.get_llm_invocation_params(context)

        # Should only include standard messages and Gemini-specific ones
        # (2 total: converted standard user + gemini model)
        self.assertEqual(len(params["messages"]), 2)

        # Verify system instruction
        self.assertEqual(params["system_instruction"], "You are a helpful assistant.")

        # Verify the correct messages are included
        self.assertEqual(params["messages"][0].role, "user")
        self.assertEqual(params["messages"][0].parts[0].text, "Standard user message")

        self.assertEqual(params["messages"][1].role, "model")
        self.assertEqual(params["messages"][1].parts[0].text, "Gemini specific response")

    async def test_complex_message_content_preserved(self):
        """Test that complex message content (like multi-part messages) is preserved and converted.

        This test covers image, audio, and multi-text content conversion to Gemini format.
        """
        # Create a message with complex content structure (text + image)
        # Using a minimal valid base64 image data
        complex_image_message = {
            "role": "user",
            "content": [
                {"type": "text", "text": "What's in this image?"},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/jpeg;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
                    },
                },
            ],
        }

        # Create a message with multiple text blocks
        multi_text_message = {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Let me analyze this step by step:"},
                {"type": "text", "text": "1. First, I'll examine the visual elements"},
                {"type": "text", "text": "2. Then I'll provide my conclusions"},
            ],
        }

        # Create a message with audio input (text + audio)
        # Using a minimal valid base64 audio data (16 bytes of WAV header)
        audio_message = {
            "role": "user",
            "content": [
                {"type": "text", "text": "Can you transcribe this audio?"},
                {
                    "type": "input_audio",
                    "input_audio": {
                        "data": "UklGRiQAAABXQVZFZm10IBAAAAABAAEARKwAAIhYAQACABAAZGF0YQAAAAA=",
                        "format": "wav",
                    },
                },
            ],
        }

        messages = [
            {
                "role": "system",
                "content": "You are a helpful assistant that can analyze images and audio.",
            },
            complex_image_message,
            multi_text_message,
            audio_message,
        ]

        # Create context with these messages
        context = LLMContext(messages=messages)

        # Get invocation params
        params = await self.adapter.get_llm_invocation_params(context)

        # Verify system instruction
        self.assertEqual(
            params["system_instruction"],
            "You are a helpful assistant that can analyze images and audio.",
        )

        # Verify complex content is converted to Gemini format
        # Note: Gemini adapter may add system instruction back as user message in some cases
        self.assertGreaterEqual(len(params["messages"]), 3)

        # Find the different message types
        user_with_image = None
        model_with_text = None
        user_with_audio = None

        for msg in params["messages"]:
            if msg.role == "user" and len(msg.parts) == 2:
                # Check if it's image or audio based on the text content
                if hasattr(msg.parts[0], "text") and "image" in msg.parts[0].text:
                    user_with_image = msg
                elif hasattr(msg.parts[0], "text") and "audio" in msg.parts[0].text:
                    user_with_audio = msg
            elif msg.role == "model" and len(msg.parts) == 3:
                model_with_text = msg

        # Verify the image message structure is converted properly
        self.assertIsNotNone(user_with_image, "Should have user message with image")
        self.assertEqual(len(user_with_image.parts), 2)

        # First part should be text
        self.assertEqual(user_with_image.parts[0].text, "What's in this image?")

        # Second part should be image data (converted to Blob)
        self.assertIsNotNone(user_with_image.parts[1].inline_data)
        self.assertEqual(user_with_image.parts[1].inline_data.mime_type, "image/jpeg")

        # Verify the audio message structure is converted properly
        self.assertIsNotNone(user_with_audio, "Should have user message with audio")
        self.assertEqual(len(user_with_audio.parts), 2)

        # First part should be text
        self.assertEqual(user_with_audio.parts[0].text, "Can you transcribe this audio?")

        # Second part should be audio data (converted to Blob)
        self.assertIsNotNone(user_with_audio.parts[1].inline_data)
        self.assertEqual(user_with_audio.parts[1].inline_data.mime_type, "audio/wav")

        # Verify the multi-text message structure is converted properly
        self.assertIsNotNone(model_with_text, "Should have model message with multi-text")
        self.assertEqual(len(model_with_text.parts), 3)

        # All parts should be text
        expected_texts = [
            "Let me analyze this step by step:",
            "1. First, I'll examine the visual elements",
            "2. Then I'll provide my conclusions",
        ]
        for i, expected_text in enumerate(expected_texts):
            self.assertEqual(model_with_text.parts[i].text, expected_text)

    async def test_file_url_converted_to_file_uri_part(self):
        """Test that a supported file_url becomes a Gemini file_uri Part.

        The developer API consumes its own Files API URIs directly, so those
        pass through as `Part.from_uri` rather than being inlined.
        """
        url = "https://generativelanguage.googleapis.com/v1beta/files/abc"
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "file_url",
                        "file": {
                            "url": url,
                            "mime_type": "application/pdf",
                            "filename": "report.pdf",
                        },
                    },
                ],
            }
        ]

        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(context)

        self.assertEqual(len(params["messages"]), 1)
        part = params["messages"][0].parts[0]
        self.assertEqual(part.file_data.file_uri, url)
        self.assertEqual(part.file_data.mime_type, "application/pdf")

    async def test_file_base64_uses_cached_raw_bytes(self):
        """Test that conversion consumes bytes cached by the file resolution pass.

        The cache exists so the file's base64 isn't re-decoded on every
        conversational turn; using it must take precedence over decoding
        the data URL.
        """
        data_url = "data:application/pdf;base64,aGVsbG8="
        cached = b"cached raw bytes"
        resolver = _CachedBytesResolver(data_url, cached)
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "file_base64",
                        "file": {
                            "file_data": data_url,
                            "filename": "a.pdf",
                            "mime_type": "application/pdf",
                        },
                    },
                ],
            }
        ]

        context = LLMContext(messages=messages)
        self.adapter.file_resolver = resolver
        params = await self.adapter.get_llm_invocation_params(context)

        part = params["messages"][0].parts[0]
        self.assertEqual(part.inline_data.data, cached)
        self.assertEqual(part.inline_data.mime_type, "application/pdf")

    async def test_single_system_instruction_converted_to_user(self):
        """Test that when there's only a system instruction, it gets converted to user message."""
        # Create context with only a system message
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
        ]

        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(context)

        # When there's only one message, it's converted to user in-place (not extracted)
        # so system_instruction is None
        self.assertIsNone(params["system_instruction"])

        # The system message should be converted to a user message
        self.assertEqual(len(params["messages"]), 1)
        self.assertEqual(params["messages"][0].role, "user")
        self.assertEqual(params["messages"][0].parts[0].text, "You are a helpful assistant.")

    async def test_multiple_system_instructions_handling(self):
        """Test that first system instruction is extracted, later ones converted to user messages."""
        # Create messages with multiple system instructions
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello!"},
            {"role": "assistant", "content": "Hi there!"},
            {"role": "system", "content": "Remember to be concise."},
            {"role": "user", "content": "Tell me about Python."},
            {"role": "system", "content": "Use simple language."},
            {"role": "assistant", "content": "Python is a programming language."},
        ]

        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(context)

        # First system instruction should be extracted
        self.assertEqual(params["system_instruction"], "You are a helpful assistant.")

        # Should have 6 messages (original 7 minus 1 system instruction that was extracted)
        self.assertEqual(len(params["messages"]), 6)

        # Find the converted system messages (should be user role now)
        converted_system_messages = []
        for msg in params["messages"]:
            if msg.role == "user" and (
                msg.parts[0].text == "Remember to be concise."
                or msg.parts[0].text == "Use simple language."
            ):
                converted_system_messages.append(msg.parts[0].text)

        # Should have 2 converted system messages
        self.assertEqual(len(converted_system_messages), 2)
        self.assertIn("Remember to be concise.", converted_system_messages)
        self.assertIn("Use simple language.", converted_system_messages)

        # Verify that regular user and assistant messages are preserved
        user_messages = [msg for msg in params["messages"] if msg.role == "user"]
        model_messages = [msg for msg in params["messages"] if msg.role == "model"]

        # Should have 4 user messages: 2 original + 2 converted from system
        self.assertEqual(len(user_messages), 4)
        # Should have 2 model messages (converted from assistant)
        self.assertEqual(len(model_messages), 2)

    async def test_system_instruction_only(self):
        """system_instruction alone becomes the system_instruction parameter."""
        messages: list[LLMStandardMessage] = [
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(
            context, system_instruction="Be helpful."
        )

        self.assertEqual(params["system_instruction"], "Be helpful.")

    async def test_initial_system_message_only(self):
        """Initial system message is extracted as system_instruction."""
        messages: list[LLMStandardMessage] = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(context)

        self.assertEqual(params["system_instruction"], "You are helpful.")
        self.assertEqual(len(params["messages"]), 1)

    async def test_initial_developer_message_becomes_user(self):
        """Initial developer message without system_instruction becomes user, not system_instruction."""
        messages: list[LLMStandardMessage] = [
            {"role": "developer", "content": "Extra context."},
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(context)

        self.assertIsNone(params["system_instruction"])
        self.assertEqual(len(params["messages"]), 2)
        self.assertEqual(params["messages"][0].role, "user")
        self.assertEqual(params["messages"][0].parts[0].text, "Extra context.")

    async def test_both_system_instruction_and_system_message_warns(self):
        """system_instruction + initial system message warns and uses system_instruction."""
        messages: list[LLMStandardMessage] = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)

        with patch("pipecat.adapters.llm.base_llm_adapter.logger") as mock_logger:
            params = await self.adapter.get_llm_invocation_params(
                context, system_instruction="Be concise."
            )
            mock_logger.warning.assert_called_once()

        self.assertEqual(params["system_instruction"], "Be concise.")

    async def test_both_system_instruction_and_developer_message_no_warning(self):
        """system_instruction + initial developer message: no warning, developer becomes user."""
        messages: list[LLMStandardMessage] = [
            {"role": "developer", "content": "Extra context."},
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)

        with patch("pipecat.adapters.llm.base_llm_adapter.logger") as mock_logger:
            params = await self.adapter.get_llm_invocation_params(
                context, system_instruction="Be concise."
            )
            mock_logger.warning.assert_not_called()

        self.assertEqual(params["system_instruction"], "Be concise.")

    async def test_non_initial_system_message_not_extracted(self):
        """Non-initial system message is converted to user, not extracted as system instruction."""
        messages: list[LLMStandardMessage] = [
            {"role": "user", "content": "Hello"},
            {"role": "system", "content": "Late system message"},
            {"role": "user", "content": "How are you?"},
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(context)

        # No system instruction should be extracted from non-initial position
        self.assertIsNone(params["system_instruction"])
        # The system message should have been converted to user role in the Gemini Content
        # (we check that 3 messages are present, meaning no extraction happened)
        self.assertEqual(len(params["messages"]), 3)

    async def test_subsequent_developer_messages_converted_to_user(self):
        """Subsequent developer messages are converted to user role."""
        messages: list[LLMStandardMessage] = [
            {"role": "user", "content": "Hello"},
            {"role": "developer", "content": "More instructions"},
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(context)

        self.assertEqual(len(params["messages"]), 2)
        # Second message (developer) should be converted to user in Google format
        self.assertEqual(params["messages"][1].role, "user")

    # --- merging parallel tool calls for thinking ---
    #
    # With thinking enabled, a batch of parallel tool calls arrives split across
    # separate messages (each call, then its response). The adapter regroups
    # both sides so the model turn's call count matches the following user
    # turn's response count.

    def _tool_call_message(self, call_id, *, signature=None):
        """Build a model Content with a single function_call Part."""
        part = Part(
            function_call=FunctionCall(id=call_id, name=f"tool_{call_id}", args={"q": call_id})
        )
        if signature:
            part.thought_signature = signature
        return Content(role="model", parts=[part])

    def _tool_response_message(self, call_id):
        """Build a user Content with a single function_response Part."""
        return Content(
            role="user",
            parts=[
                Part(
                    function_response=FunctionResponse(
                        id=call_id, name=f"tool_{call_id}", response={"ok": True}
                    )
                )
            ],
        )

    def _thought_signature(self, call_id):
        """Build a thought signature message bookmarked to a function call."""
        return gemini_thought_signature_message(f"sig-{call_id}", {"function_call": call_id})

    async def _convert(self, thought_signature_dicts, messages):
        """Convert Gemini messages and their thought signatures, as stored in a context."""
        context = LLMContext(
            messages=[
                self.adapter.create_llm_specific_message(m)
                for m in [*messages, *thought_signature_dicts]
            ]
        )
        params = await self.adapter.get_llm_invocation_params(context)
        return params["messages"]

    async def test_merge_parallel_interleaved_calls_and_responses(self):
        """Parallel calls interleaved with responses merge into one model and one user turn."""
        messages = [
            self._tool_call_message("c1", signature="sig-c1"),
            self._tool_response_message("c1"),
            self._tool_call_message("c2"),
            self._tool_response_message("c2"),
        ]
        result = await self._convert([self._thought_signature("c1")], messages)

        self.assertEqual([m.role for m in result], ["model", "user"])
        self.assertEqual([p.function_call.id for p in result[0].parts], ["c1", "c2"])
        self.assertEqual([p.function_response.id for p in result[1].parts], ["c1", "c2"])

    async def test_merge_batch_ordered_calls_and_responses(self):
        """Calls grouped first, then responses, still merge into matching turns."""
        messages = [
            self._tool_call_message("c1", signature="sig-c1"),
            self._tool_call_message("c2"),
            self._tool_response_message("c1"),
            self._tool_response_message("c2"),
        ]
        result = await self._convert([self._thought_signature("c1")], messages)

        self.assertEqual([m.role for m in result], ["model", "user"])
        self.assertEqual([p.function_call.id for p in result[0].parts], ["c1", "c2"])
        self.assertEqual([p.function_response.id for p in result[1].parts], ["c1", "c2"])

    async def test_merge_three_parallel_calls(self):
        """Three parallel calls merge into a single model turn and user turn."""
        messages = [
            self._tool_call_message("c1", signature="sig-c1"),
            self._tool_response_message("c1"),
            self._tool_call_message("c2"),
            self._tool_response_message("c2"),
            self._tool_call_message("c3"),
            self._tool_response_message("c3"),
        ]
        result = await self._convert([self._thought_signature("c1")], messages)

        self.assertEqual([m.role for m in result], ["model", "user"])
        self.assertEqual(len(result[0].parts), 3)
        self.assertEqual(len(result[1].parts), 3)

    async def test_merge_single_call_unchanged(self):
        """A lone signed call and its response pass through as-is."""
        messages = [
            self._tool_call_message("c1", signature="sig-c1"),
            self._tool_response_message("c1"),
        ]
        result = await self._convert([self._thought_signature("c1")], messages)

        self.assertEqual([m.role for m in result], ["model", "user"])
        self.assertEqual(len(result[0].parts), 1)
        self.assertEqual(len(result[1].parts), 1)

    async def test_merge_sequential_calls_with_signatures_not_merged(self):
        """Sequential calls (each with its own signature) stay in separate turns."""
        messages = [
            self._tool_call_message("c1", signature="sig-c1"),
            self._tool_response_message("c1"),
            self._tool_call_message("c2", signature="sig-c2"),
            self._tool_response_message("c2"),
        ]
        result = await self._convert(
            [self._thought_signature("c1"), self._thought_signature("c2")], messages
        )

        self.assertEqual([m.role for m in result], ["model", "user", "model", "user"])
        self.assertTrue(all(len(m.parts) == 1 for m in result))

    async def test_merge_mixed_parallel_and_sequential_groups(self):
        """A parallel group followed by a sequential call are grouped independently."""
        messages = [
            self._tool_call_message("c1", signature="sig-c1"),
            self._tool_response_message("c1"),
            self._tool_call_message("c2"),
            self._tool_response_message("c2"),
            self._tool_call_message("c3", signature="sig-c3"),
            self._tool_response_message("c3"),
        ]
        result = await self._convert(
            [self._thought_signature("c1"), self._thought_signature("c3")], messages
        )

        self.assertEqual([m.role for m in result], ["model", "user", "model", "user"])
        self.assertEqual([len(m.parts) for m in result], [2, 2, 1, 1])

    async def test_merge_collects_interleaved_non_tool_message(self):
        """A non-tool message inside a group is collected and re-emitted after it."""
        text_message = Content(role="model", parts=[Part(text="thinking out loud")])
        messages = [
            self._tool_call_message("c1", signature="sig-c1"),
            self._tool_response_message("c1"),
            text_message,
            self._tool_call_message("c2"),
            self._tool_response_message("c2"),
        ]
        result = await self._convert([self._thought_signature("c1")], messages)

        # Both calls still merge (and both responses), and the interleaved text
        # is preserved after the merged group rather than stopping the merge.
        self.assertEqual([m.role for m in result], ["model", "user", "model"])
        self.assertEqual([p.function_call.id for p in result[0].parts], ["c1", "c2"])
        self.assertEqual([p.function_response.id for p in result[1].parts], ["c1", "c2"])
        self.assertEqual(result[2].parts[0].text, "thinking out loud")

    async def test_merge_no_thought_signatures_unchanged(self):
        """Without any function-call thought signatures, messages pass through unchanged."""
        messages = [
            self._tool_call_message("c1"),
            self._tool_response_message("c1"),
        ]
        result = await self._convert([], messages)

        self.assertEqual(len(result), 2)

    async def test_merge_empty_messages(self):
        """An empty message list returns empty."""
        self.assertEqual(await self._convert([], []), [])

    # --- placeholder thought signatures ---
    #
    # Gemini 3 rejects function calls without a thought signature, so calls
    # another provider produced get the placeholder Google documents for them.

    PLACEHOLDER = b"skip_thought_signature_validator"

    async def test_unsigned_tool_call_gets_placeholder_signature(self):
        """A tool call converted from a standard message carries the placeholder."""
        messages = [
            {"role": "user", "content": "Switch to Gemini."},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "switch_llm", "arguments": '{"llm": "Google"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": '{"ok": true}'},
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(context)

        call_part = params["messages"][1].parts[0]
        self.assertEqual(call_part.function_call.id, "call_1")
        self.assertEqual(call_part.thought_signature, self.PLACEHOLDER)

    async def test_signed_parallel_group_left_unsigned_after_first_call(self):
        """A parallel batch keeps Gemini's shape: the first call signed, the rest unsigned."""
        messages = [
            self._tool_call_message("c1", signature="sig-c1"),
            self._tool_response_message("c1"),
            self._tool_call_message("c2"),
            self._tool_response_message("c2"),
        ]
        messages = await self._convert([self._thought_signature("c1")], messages)

        self.assertEqual([p.thought_signature for p in messages[0].parts], ["sig-c1", None])

    async def test_placeholder_skips_text_and_user_parts(self):
        """Text parts and user turns never receive a signature."""
        messages = await self._convert(
            [],
            [
                Content(role="user", parts=[Part(text="Hi")]),
                Content(role="model", parts=[Part(text="Hello")]),
                self._tool_response_message("c1"),
            ],
        )

        self.assertTrue(all(p.thought_signature is None for m in messages for p in m.parts))

    def test_text_bookmark_matching(self):
        """A text bookmark names a reply it equals or shares a prefix with, whitespace aside."""
        cases = [
            ("Hello there.", "Hello there.", True),
            ("Hello there.", "Hello", True),  # interrupted reply
            ("Hello", "Hello there.", True),  # signature with the first chunk
            ("Hello  there.\n", " Hello there.", True),
            ("Hello there.", "Goodbye.", False),
            ("Hello there.", "  ", False),
        ]
        for bookmark_text, text, expected in cases:
            with self.subTest(bookmark_text=bookmark_text, text=text):
                self.assertEqual(gemini_text_bookmark_matches(bookmark_text, text), expected)

    async def test_ensure_last_message_is_user_appends_when_trailing_model(self):
        """ensure_last_message_is_user=True appends a user message after a trailing model turn."""
        context = LLMContext(
            messages=[
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Let me check on that."},
            ]
        )
        params = await self.adapter.get_llm_invocation_params(
            context, ensure_last_message_is_user=True
        )
        self.assertEqual([m.role for m in params["messages"]], ["user", "model", "user"])
        self.assertEqual(params["messages"][-1].parts[0].text, ".")

    async def test_ensure_last_message_is_user_after_function_response_and_model_text(self):
        """A settled tool result followed by spoken filler ends with a user turn."""
        context = LLMContext(
            messages=[
                {"role": "user", "content": "What's the weather?"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": '{"temperature": "75"}'},
                {"role": "assistant", "content": "Let me check on that."},
            ]
        )
        params = await self.adapter.get_llm_invocation_params(
            context, ensure_last_message_is_user=True
        )
        self.assertEqual(params["messages"][-2].role, "model")
        self.assertEqual(params["messages"][-1].role, "user")
        self.assertEqual(params["messages"][-1].parts[0].text, ".")

    async def test_ensure_last_message_is_user_off_keeps_trailing_model(self):
        """Without the flag (default), a trailing model turn is preserved."""
        context = LLMContext(
            messages=[
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there!"},
            ]
        )
        params = await self.adapter.get_llm_invocation_params(context)
        self.assertEqual([m.role for m in params["messages"]], ["user", "model"])

    async def test_ensure_last_message_is_user_noop_when_trailing_user(self):
        """ensure_last_message_is_user=True does nothing when the list already ends with a user."""
        context = LLMContext(
            messages=[
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there!"},
                {"role": "user", "content": "How are you?"},
            ]
        )
        params = await self.adapter.get_llm_invocation_params(
            context, ensure_last_message_is_user=True
        )
        self.assertEqual(len(params["messages"]), 3)
        self.assertEqual(params["messages"][-1].parts[0].text, "How are you?")

    async def test_assistant_text_with_tool_calls_preserved(self):
        """Assistant content is preserved before function_call parts when tool_calls are present."""
        tool_call = {
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "SF"}'},
        }
        messages = [
            {"role": "user", "content": "What's the weather?"},
            {"role": "assistant", "content": "Let me check that.", "tool_calls": [tool_call]},
            {"role": "tool", "tool_call_id": "call_1", "content": '{"temp": 70}'},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Checking again."},
                    {"type": "text", "text": ""},
                ],
                "tool_calls": [{**tool_call, "id": "call_2"}],
            },
            {"role": "tool", "tool_call_id": "call_2", "content": '{"temp": 71}'},
            {"role": "assistant", "content": "", "tool_calls": [{**tool_call, "id": "call_3"}]},
            {"role": "tool", "tool_call_id": "call_3", "content": '{"temp": 72}'},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{**tool_call, "id": "call_4"}],
            },
            {"role": "tool", "tool_call_id": "call_4", "content": '{"temp": 73}'},
        ]
        params = await self.adapter.get_llm_invocation_params(LLMContext(messages=messages))

        # call_1: string content + function_call
        msg_str = params["messages"][1]
        self.assertEqual(msg_str.role, "model")
        self.assertEqual(len(msg_str.parts), 2)
        self.assertEqual(msg_str.parts[0].text, "Let me check that.")
        self.assertEqual(msg_str.parts[1].function_call.id, "call_1")

        # call_2: list content skips empty text block
        msg_list = params["messages"][3]
        self.assertEqual(len(msg_list.parts), 2)
        self.assertEqual(msg_list.parts[0].text, "Checking again.")
        self.assertEqual(msg_list.parts[1].function_call.id, "call_2")

        # call_3 and call_4: empty or None content does not emit empty text Part
        for idx, cid in ((5, "call_3"), (7, "call_4")):
            msg_empty = params["messages"][idx]
            self.assertEqual(len(msg_empty.parts), 1)
            self.assertEqual(msg_empty.parts[0].function_call.id, cid)

    def test_merge_parallel_tool_calls_with_leading_text(self):
        """A signed tool-call message with leading text merges with parallel tool calls."""
        first_call = self._tool_call_message("c1", signature="sig-c1")
        first_with_text = Content(
            role="model",
            parts=[Part(text="Let me check both."), *first_call.parts],
        )
        messages = [
            first_with_text,
            self._tool_response_message("c1"),
            self._tool_call_message("c2"),
            self._tool_response_message("c2"),
        ]
        result = self.adapter._merge_parallel_tool_calls_for_thinking(
            [self._thought_signature_dict("c1")], messages
        )

        self.assertEqual([m.role for m in result], ["model", "user"])
        self.assertEqual(result[0].parts[0].text, "Let me check both.")
        self.assertEqual([p.function_call.id for p in result[0].parts[1:]], ["c1", "c2"])
        self.assertEqual([p.function_response.id for p in result[1].parts], ["c1", "c2"])


class TestGeminiLiveGetLLMInvocationParams(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        """Sets up a common adapter instance for all tests."""
        self.adapter = GeminiLiveLLMAdapter()

    async def test_standard_messages_converted_to_gemini_format(self):
        """Test that messages with no tool calls are converted just like Gemini's."""
        standard_messages: list[LLMStandardMessage] = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello, how are you?"},
            {"role": "assistant", "content": "I'm doing well, thank you for asking!"},
        ]
        context = LLMContext(messages=standard_messages)

        params = await self.adapter.get_llm_invocation_params(context)

        self.assertEqual(params, await GeminiLLMAdapter().get_llm_invocation_params(context))

    async def test_llm_specific_message_filtering(self):
        """Test that Gemini Live-specific messages are included and others are filtered out."""
        messages = [
            GeminiLLMAdapter().create_llm_specific_message(
                Content(role="model", parts=[Part(text="Gemini specific response")]),
            ),
            self.adapter.create_llm_specific_message(
                Content(role="model", parts=[Part(text="Gemini Live specific response")]),
            ),
        ]
        context = LLMContext(messages=messages)

        params = await self.adapter.get_llm_invocation_params(context)

        self.assertEqual(len(params["messages"]), 1)
        self.assertEqual(params["messages"][0].parts[0].text, "Gemini Live specific response")

    async def test_tool_call_and_result_summarized_as_text(self):
        """Test that a tool call and its result are summarized as text messages."""
        messages: list[LLMStandardMessage] = [
            {"role": "user", "content": "What's the weather?"},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"location": "Paris"}',
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call-1", "content": '{"conditions": "nice"}'},
        ]
        context = LLMContext(messages=messages)

        params = await self.adapter.get_llm_invocation_params(context)

        self.assertEqual(len(params["messages"]), 3)
        # The call is a model turn, its result a user turn.
        call_message = params["messages"][1]
        self.assertEqual(call_message.role, "model")
        self.assertIsNone(call_message.parts[0].function_call)
        self.assertIn("get_weather", call_message.parts[0].text)
        self.assertIn("Paris", call_message.parts[0].text)

        result_message = params["messages"][2]
        self.assertEqual(result_message.role, "user")
        self.assertIsNone(result_message.parts[0].function_response)
        self.assertIn("get_weather", result_message.parts[0].text)
        self.assertIn("nice", result_message.parts[0].text)

    async def test_parallel_tool_calls_summarized_together(self):
        """Test that a message calling several functions is summarized as one message."""
        messages: list[LLMStandardMessage] = [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": "{}"},
                    },
                    {
                        "id": "call-2",
                        "type": "function",
                        "function": {"name": "get_restaurant", "arguments": "{}"},
                    },
                ],
            },
        ]
        context = LLMContext(messages=messages)

        params = await self.adapter.get_llm_invocation_params(context)

        self.assertEqual(len(params["messages"]), 1)
        parts = params["messages"][0].parts
        self.assertEqual(len(parts), 1)
        self.assertIn("get_weather", parts[0].text)
        self.assertIn("get_restaurant", parts[0].text)


class TestAnthropicGetLLMInvocationParams(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        """Sets up a common adapter instance for all tests."""
        self.adapter = AnthropicLLMAdapter()

    async def test_malformed_message_raises_conversion_error(self):
        """Test that a malformed message raises LLMContextConversionError, preserving the underlying cause."""
        # A data URL with no comma has no base64 payload, so the adapter's
        # url.split(",")[1] raises IndexError during conversion.
        malformed_message = {
            "role": "user",
            "content": [
                {"type": "text", "text": "What's in this image?"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64"}},
            ],
        }
        context = LLMContext(messages=[malformed_message])

        with self.assertRaises(LLMContextConversionError) as ctx:
            await self.adapter.get_llm_invocation_params(context, enable_prompt_caching=False)

        # The underlying cause is preserved for debugging.
        self.assertIsInstance(ctx.exception.__cause__, IndexError)
        self.assertIn("Error mapping context messages to provider format", str(ctx.exception))

    async def test_unsupported_file_mime_type_raises_conversion_error(self):
        """Test that an unsupported file MIME type raises instead of silently dropping the file.

        A silent drop would leave the file's accompanying text in context
        forever, referencing a file Anthropic never actually receives.
        """
        message = {
            "role": "user",
            "content": [
                {"type": "text", "text": "please summarize"},
                {
                    "type": "file_base64",
                    "file": {
                        "file_data": "data:text/plain;base64,aGVsbG8=",
                        "filename": "notes.txt",
                        "mime_type": "text/plain",
                    },
                },
            ],
        }
        context = LLMContext(messages=[message])

        with self.assertRaises(LLMContextConversionError) as ctx:
            await self.adapter.get_llm_invocation_params(context, enable_prompt_caching=False)

        self.assertIn("Unsupported 'file' MIME type", str(ctx.exception))

    async def test_image_file_base64_converted_to_image_block(self):
        """Test that an inline image file becomes an Anthropic base64 image block.

        An image can arrive as a file_base64 item (e.g. a URL the file
        resolution pass fetched and inlined), not only as image_url.
        """
        message = {
            "role": "user",
            "content": [
                {
                    "type": "file_base64",
                    "file": {
                        "file_data": "data:image/png;base64,aGVsbG8=",
                        "filename": "a.png",
                        "mime_type": "image/png",
                    },
                },
            ],
        }
        context = LLMContext(messages=[message])

        params = await self.adapter.get_llm_invocation_params(context, enable_prompt_caching=False)

        item = params["messages"][0]["content"][0]
        self.assertEqual(item["type"], "image")
        self.assertEqual(
            item["source"],
            {"type": "base64", "media_type": "image/png", "data": "aGVsbG8="},
        )

    async def test_standard_messages_converted_to_anthropic_format(self):
        """Test that LLMStandardMessage objects are converted to Anthropic MessageParam format."""
        # Create standard messages
        standard_messages: list[LLMStandardMessage] = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello, how are you?"},
            {"role": "assistant", "content": "I'm doing well, thank you!"},
        ]

        # Create context
        context = LLMContext(messages=standard_messages)

        # Get invocation params
        params = await self.adapter.get_llm_invocation_params(context, enable_prompt_caching=False)

        # Verify system instruction is extracted
        self.assertEqual(params["system"], "You are a helpful assistant.")

        # Verify messages are in the params (2 messages after system extraction)
        self.assertIn("messages", params)
        self.assertEqual(len(params["messages"]), 2)

        # Check first message (user)
        user_msg = params["messages"][0]
        self.assertEqual(user_msg["role"], "user")
        self.assertEqual(user_msg["content"], "Hello, how are you?")

        # Check second message (assistant)
        assistant_msg = params["messages"][1]
        self.assertEqual(assistant_msg["role"], "assistant")
        self.assertEqual(assistant_msg["content"], "I'm doing well, thank you!")

    async def test_llm_specific_message_filtering(self):
        """Test that Anthropic-specific messages are included and others are filtered out."""
        # Create anthropic-specific message content
        anthropic_message_content = {
            "role": "user",
            "content": [
                {"type": "text", "text": "Hello"},
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/jpeg", "data": "fake_data"},
                },
            ],
        }

        messages = [
            {"role": "user", "content": "Standard message"},
            OpenAILLMAdapter().create_llm_specific_message(
                {"role": "user", "content": "OpenAI specific"}
            ),
            GeminiLLMAdapter().create_llm_specific_message(
                {"role": "user", "content": "Google specific"}
            ),
            self.adapter.create_llm_specific_message(anthropic_message_content),
            {"role": "assistant", "content": "Response"},
        ]

        # Create context
        context = LLMContext(messages=messages)

        # Get invocation params
        params = await self.adapter.get_llm_invocation_params(context, enable_prompt_caching=False)

        # Should only have 2 messages after merging consecutive user messages: merged user + standard response
        # (openai and google specific filtered out, standard + anthropic-specific merged)
        self.assertEqual(len(params["messages"]), 2)

        # First message: merged user message (standard + anthropic-specific)
        user_msg = params["messages"][0]
        self.assertEqual(user_msg["role"], "user")
        self.assertIsInstance(user_msg["content"], list)
        # Should have 3 content blocks: standard text + anthropic text + anthropic image
        self.assertEqual(len(user_msg["content"]), 3)
        self.assertEqual(user_msg["content"][0]["type"], "text")
        self.assertEqual(user_msg["content"][0]["text"], "Standard message")
        self.assertEqual(user_msg["content"][1]["type"], "text")
        self.assertEqual(user_msg["content"][1]["text"], "Hello")
        self.assertEqual(user_msg["content"][2]["type"], "image")

        # Second message: standard response
        self.assertEqual(params["messages"][1]["content"], "Response")

    async def test_consecutive_same_role_messages_merged(self):
        """Test that consecutive messages with the same role are merged into multi-content blocks."""
        messages = [
            {"role": "user", "content": "First user message"},
            {"role": "user", "content": "Second user message"},
            {"role": "user", "content": "Third user message"},
            {"role": "assistant", "content": "First assistant message"},
            {"role": "assistant", "content": "Second assistant message"},
        ]

        # Create context
        context = LLMContext(messages=messages)

        # Get invocation params
        params = await self.adapter.get_llm_invocation_params(context, enable_prompt_caching=False)

        # Should have 2 messages after merging (1 user, 1 assistant)
        self.assertEqual(len(params["messages"]), 2)

        # Check merged user message
        user_msg = params["messages"][0]
        self.assertEqual(user_msg["role"], "user")
        self.assertIsInstance(user_msg["content"], list)
        self.assertEqual(len(user_msg["content"]), 3)
        self.assertEqual(user_msg["content"][0]["type"], "text")
        self.assertEqual(user_msg["content"][0]["text"], "First user message")
        self.assertEqual(user_msg["content"][1]["type"], "text")
        self.assertEqual(user_msg["content"][1]["text"], "Second user message")
        self.assertEqual(user_msg["content"][2]["type"], "text")
        self.assertEqual(user_msg["content"][2]["text"], "Third user message")

        # Check merged assistant message
        assistant_msg = params["messages"][1]
        self.assertEqual(assistant_msg["role"], "assistant")
        self.assertIsInstance(assistant_msg["content"], list)
        self.assertEqual(len(assistant_msg["content"]), 2)
        self.assertEqual(assistant_msg["content"][0]["type"], "text")
        self.assertEqual(assistant_msg["content"][0]["text"], "First assistant message")
        self.assertEqual(assistant_msg["content"][1]["type"], "text")
        self.assertEqual(assistant_msg["content"][1]["text"], "Second assistant message")

    async def test_empty_text_converted_to_empty_placeholder(self):
        """Test that empty text content is converted to "(empty)" string."""
        messages = [
            {"role": "user", "content": ""},  # Empty string
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": ""},  # Empty text in list content
                    {"type": "text", "text": "Valid text"},
                ],
            },
        ]

        # Create context
        context = LLMContext(messages=messages)

        # Get invocation params
        params = await self.adapter.get_llm_invocation_params(context, enable_prompt_caching=False)

        # Check that empty string content was converted
        user_msg = params["messages"][0]
        self.assertEqual(user_msg["content"], "(empty)")

        # Check that empty text in list content was converted
        assistant_msg = params["messages"][1]
        self.assertIsInstance(assistant_msg["content"], list)
        self.assertEqual(assistant_msg["content"][0]["text"], "(empty)")
        self.assertEqual(assistant_msg["content"][1]["text"], "Valid text")

    async def test_complex_message_content_preserved(self):
        """Test that complex message structures (text + image) are properly converted to Anthropic format."""
        # Create a complex message with both text and image content
        complex_message = {
            "role": "user",
            "content": [
                {"type": "text", "text": "What do you see in this image?"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/jpeg;base64,fake_image_data"},
                },
                {"type": "text", "text": "Please describe it in detail."},
            ],
        }

        messages = [
            complex_message,
            {"role": "assistant", "content": "I can see the image clearly."},
        ]

        # Create context
        context = LLMContext(messages=messages)

        # Get invocation params
        params = await self.adapter.get_llm_invocation_params(context, enable_prompt_caching=False)

        # Verify complex message structure is preserved and converted
        self.assertEqual(len(params["messages"]), 2)
        user_msg = params["messages"][0]
        self.assertEqual(user_msg["role"], "user")
        self.assertIsInstance(user_msg["content"], list)
        self.assertEqual(len(user_msg["content"]), 3)

        # Note: Anthropic adapter reorders single images to come before text, as per Anthropic docs
        # Check image part (should be moved to first position and converted from image_url to image)
        self.assertEqual(user_msg["content"][0]["type"], "image")
        self.assertIn("source", user_msg["content"][0])
        self.assertEqual(user_msg["content"][0]["source"]["type"], "base64")
        self.assertEqual(user_msg["content"][0]["source"]["media_type"], "image/jpeg")
        self.assertEqual(user_msg["content"][0]["source"]["data"], "fake_image_data")

        # Check first text part (moved to second position)
        self.assertEqual(user_msg["content"][1]["type"], "text")
        self.assertEqual(user_msg["content"][1]["text"], "What do you see in this image?")

        # Check second text part (moved to third position)
        self.assertEqual(user_msg["content"][2]["type"], "text")
        self.assertEqual(user_msg["content"][2]["text"], "Please describe it in detail.")

    async def test_multiple_system_instructions_handling(self):
        """Test that first system instruction is extracted, later ones converted to user messages."""
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
            {"role": "system", "content": "Remember to be concise."},  # Later system message
        ]

        # Create context
        context = LLMContext(messages=messages)

        # Get invocation params
        params = await self.adapter.get_llm_invocation_params(context, enable_prompt_caching=False)

        # System instruction should be extracted from first message
        self.assertEqual(params["system"], "You are a helpful assistant.")

        # Should have 3 messages remaining (system message was removed, later system converted to user)
        self.assertEqual(len(params["messages"]), 3)
        self.assertEqual(params["messages"][0]["role"], "user")
        self.assertEqual(params["messages"][0]["content"], "Hello")
        self.assertEqual(params["messages"][1]["role"], "assistant")
        self.assertEqual(params["messages"][1]["content"], "Hi there!")

        # Later system message should be converted to user role
        self.assertEqual(params["messages"][2]["role"], "user")
        self.assertEqual(params["messages"][2]["content"], "Remember to be concise.")

    async def test_single_system_message_converted_to_user(self):
        """Test that a single system message is converted to user role when no other messages exist."""
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
        ]

        # Create context
        context = LLMContext(messages=messages)

        # Get invocation params
        params = await self.adapter.get_llm_invocation_params(context, enable_prompt_caching=False)

        # System should be NOT_GIVEN since we only have one message
        from anthropic import NOT_GIVEN

        self.assertEqual(params["system"], NOT_GIVEN)

        # Single system message should be converted to user role
        self.assertEqual(len(params["messages"]), 1)
        self.assertEqual(params["messages"][0]["role"], "user")
        self.assertEqual(params["messages"][0]["content"], "You are a helpful assistant.")

    async def test_single_system_message_conversion_does_not_mutate_source_context(self):
        """Converting a lone system message to user leaves the source context unchanged."""
        context = LLMContext(messages=[{"role": "system", "content": "You are helpful."}])

        await self.adapter.get_llm_invocation_params(
            context, enable_prompt_caching=False, system_instruction="Be concise."
        )

        self.assertEqual(context.get_messages()[0]["role"], "system")

    async def test_system_instruction_only(self):
        """system_instruction alone becomes the system parameter."""
        messages: list[LLMStandardMessage] = [
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(
            context, enable_prompt_caching=False, system_instruction="Be helpful."
        )

        self.assertEqual(params["system"], "Be helpful.")
        self.assertEqual(len(params["messages"]), 1)
        self.assertEqual(params["messages"][0]["role"], "user")

    async def test_prompt_caching_marks_system_instruction(self):
        """Prompt caching adds a reusable breakpoint to the system prompt."""
        context = LLMContext(messages=[{"role": "user", "content": "Hello"}])

        params = await self.adapter.get_llm_invocation_params(
            context,
            enable_prompt_caching=True,
            system_instruction="Be helpful.",
        )

        self.assertEqual(
            params["system"],
            [
                {
                    "type": "text",
                    "text": "Be helpful.",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        )

    async def test_prompt_caching_keeps_system_instruction_as_string_when_disabled(self):
        """Without prompt caching, the system prompt keeps its string form."""
        context = LLMContext(messages=[{"role": "user", "content": "Hello"}])

        params = await self.adapter.get_llm_invocation_params(
            context,
            enable_prompt_caching=False,
            system_instruction="Be helpful.",
        )

        self.assertEqual(params["system"], "Be helpful.")

    async def test_prompt_caching_leaves_system_omitted_when_not_configured(self):
        """Caching does not add a system block when no system prompt exists."""
        from anthropic import NOT_GIVEN

        context = LLMContext(messages=[{"role": "user", "content": "Hello"}])

        params = await self.adapter.get_llm_invocation_params(context, enable_prompt_caching=True)

        self.assertIs(params["system"], NOT_GIVEN)

    async def test_prompt_caching_system_instruction_ttl(self):
        """The system prompt's cache breakpoint carries the configured TTL."""
        context = LLMContext(messages=[{"role": "user", "content": "Hello"}])

        for ttl in (None, "5m", "1h"):
            with self.subTest(ttl=ttl):
                params = await self.adapter.get_llm_invocation_params(
                    context,
                    enable_prompt_caching=True,
                    system_instruction="Be helpful.",
                    system_prompt_cache_ttl=ttl,
                )

                [system_block] = params["system"]
                self.assertEqual(system_block["cache_control"].get("ttl"), ttl)

    async def test_prompt_caching_system_instruction_ttl_ignored_when_disabled(self):
        """A TTL doesn't mark the system prompt when prompt caching is disabled."""
        context = LLMContext(messages=[{"role": "user", "content": "Hello"}])

        params = await self.adapter.get_llm_invocation_params(
            context,
            enable_prompt_caching=False,
            system_instruction="Be helpful.",
            system_prompt_cache_ttl="1h",
        )

        self.assertEqual(params["system"], "Be helpful.")

    async def test_initial_developer_message_becomes_user(self):
        """Initial developer message without system_instruction becomes user, not system."""
        from anthropic import NOT_GIVEN

        messages: list[LLMStandardMessage] = [
            {"role": "developer", "content": "Extra context."},
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(context, enable_prompt_caching=False)

        self.assertEqual(params["system"], NOT_GIVEN)
        self.assertEqual(len(params["messages"]), 3)
        self.assertEqual(params["messages"][0]["role"], "user")
        self.assertEqual(params["messages"][0]["content"], "Extra context.")

    async def test_both_system_instruction_and_system_message_warns(self):
        """system_instruction + initial system message warns and uses system_instruction."""
        messages: list[LLMStandardMessage] = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)

        with patch("pipecat.adapters.llm.base_llm_adapter.logger") as mock_logger:
            params = await self.adapter.get_llm_invocation_params(
                context,
                enable_prompt_caching=False,
                system_instruction="Be concise.",
            )
            mock_logger.warning.assert_called_once()
            warning_msg = mock_logger.warning.call_args[0][0]
            self.assertIn("Using system_instruction", warning_msg)

        self.assertEqual(params["system"], "Be concise.")

    async def test_both_system_instruction_and_developer_message_no_warning(self):
        """system_instruction + initial developer message: no warning, developer becomes user."""
        messages: list[LLMStandardMessage] = [
            {"role": "developer", "content": "Extra context."},
            {"role": "assistant", "content": "Hi"},
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)

        with patch("pipecat.adapters.llm.base_llm_adapter.logger") as mock_logger:
            params = await self.adapter.get_llm_invocation_params(
                context,
                enable_prompt_caching=False,
                system_instruction="Be concise.",
            )
            mock_logger.warning.assert_not_called()

        self.assertEqual(params["system"], "Be concise.")
        # Developer message should have been converted to "user"
        self.assertEqual(params["messages"][0]["role"], "user")
        self.assertEqual(params["messages"][0]["content"], "Extra context.")

    async def test_subsequent_developer_messages_converted_to_user(self):
        """Subsequent developer messages are converted to user role."""
        messages: list[LLMStandardMessage] = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
            {"role": "developer", "content": "More instructions"},
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(context, enable_prompt_caching=False)

        # Developer message was converted to "user"
        self.assertEqual(params["messages"][2]["role"], "user")
        self.assertEqual(params["messages"][2]["content"], "More instructions")

    async def test_initial_system_discarded_when_system_instruction_provided(self):
        """Initial system message is discarded when system_instruction is provided."""
        messages: list[LLMStandardMessage] = [
            {"role": "system", "content": "Old instruction."},
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)

        with patch("pipecat.adapters.llm.base_llm_adapter.logger"):
            params = await self.adapter.get_llm_invocation_params(
                context,
                enable_prompt_caching=False,
                system_instruction="New instruction.",
            )

        self.assertEqual(params["system"], "New instruction.")
        # Only the user message should remain
        self.assertEqual(len(params["messages"]), 1)
        self.assertEqual(params["messages"][0]["role"], "user")

    async def test_ensure_last_message_is_user_appends_when_trailing_assistant(self):
        """ensure_last_message_is_user=True appends a user message after a trailing assistant."""
        context = LLMContext(
            messages=[
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there!"},
            ]
        )
        params = await self.adapter.get_llm_invocation_params(
            context, enable_prompt_caching=False, ensure_last_message_is_user=True
        )
        self.assertEqual(len(params["messages"]), 3)
        self.assertEqual(params["messages"][-1]["role"], "user")
        self.assertEqual(params["messages"][-1]["content"], [{"type": "text", "text": "."}])

    async def test_ensure_last_message_is_user_off_keeps_trailing_assistant(self):
        """Without the flag (default), a trailing assistant message is preserved."""
        context = LLMContext(
            messages=[
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there!"},
            ]
        )
        params = await self.adapter.get_llm_invocation_params(context, enable_prompt_caching=False)
        self.assertEqual(len(params["messages"]), 2)
        self.assertEqual(params["messages"][-1]["role"], "assistant")

    async def test_ensure_last_message_is_user_noop_when_trailing_user(self):
        """ensure_last_message_is_user=True does nothing when the list already ends with a user."""
        context = LLMContext(
            messages=[
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there!"},
                {"role": "user", "content": "How are you?"},
            ]
        )
        params = await self.adapter.get_llm_invocation_params(
            context, enable_prompt_caching=False, ensure_last_message_is_user=True
        )
        self.assertEqual(len(params["messages"]), 3)
        self.assertEqual(params["messages"][-1]["role"], "user")
        self.assertEqual(params["messages"][-1]["content"], "How are you?")

    async def test_ensure_last_message_is_user_handles_empty_list(self):
        """ensure_last_message_is_user=True handles an empty context."""
        params = await self.adapter.get_llm_invocation_params(
            LLMContext(), enable_prompt_caching=False, ensure_last_message_is_user=True
        )
        self.assertEqual(len(params["messages"]), 0)

    async def test_ensure_last_message_is_user_noop_when_tool_result_trailing(self):
        """ensure_last_message_is_user=True does nothing when a tool result (user role) trails."""
        context = LLMContext(
            messages=[
                {"role": "user", "content": "What's the weather?"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "t1", "function": {"name": "get_weather", "arguments": "{}"}}
                    ],
                },
                {"role": "tool", "content": "Sunny, 22°C", "tool_call_id": "t1"},
            ]
        )
        params = await self.adapter.get_llm_invocation_params(
            context, enable_prompt_caching=False, ensure_last_message_is_user=True
        )
        self.assertEqual(params["messages"][-1]["role"], "user")
        self.assertEqual(params["messages"][-1]["content"][0]["type"], "tool_result")

    async def test_thought_converted_to_thinking_block(self):
        """A signed thought becomes a thinking block merged into the assistant message."""
        context = LLMContext(
            messages=[
                {"role": "user", "content": "What's the weather?"},
                LLMSpecificMessage(
                    llm="anthropic",
                    message={"type": "thought", "text": "Let me check.", "signature": "sig"},
                ),
                {"role": "assistant", "content": "It's sunny."},
            ]
        )
        params = await self.adapter.get_llm_invocation_params(context, enable_prompt_caching=False)

        # The thought and the response merge into a single assistant message,
        # with the thinking block first.
        self.assertEqual(len(params["messages"]), 2)
        content = params["messages"][1]["content"]
        self.assertEqual(
            content[0], {"type": "thinking", "thinking": "Let me check.", "signature": "sig"}
        )
        self.assertEqual(content[1], {"type": "text", "text": "It's sunny."})

    async def test_thought_with_empty_text_preserved(self):
        """A signed thought with no text still round-trips as a thinking block.

        Models that default to ``display: "omitted"`` return thinking blocks whose
        text is empty and whose signature carries the reasoning; Anthropic requires
        those blocks to be passed back.
        """
        context = LLMContext(
            messages=[
                {"role": "user", "content": "What's the weather?"},
                LLMSpecificMessage(
                    llm="anthropic",
                    message={"type": "thought", "text": "", "signature": "sig"},
                ),
                {"role": "assistant", "content": "It's sunny."},
            ]
        )
        params = await self.adapter.get_llm_invocation_params(context, enable_prompt_caching=False)

        self.assertEqual(len(params["messages"]), 2)
        content = params["messages"][1]["content"]
        self.assertEqual(content[0], {"type": "thinking", "thinking": "", "signature": "sig"})
        self.assertEqual(content[1], {"type": "text", "text": "It's sunny."})

    async def test_thought_without_signature_dropped(self):
        """A thought with no signature can't be round-tripped, so it's skipped."""
        context = LLMContext(
            messages=[
                {"role": "user", "content": "What's the weather?"},
                LLMSpecificMessage(
                    llm="anthropic",
                    message={"type": "thought", "text": "Let me check.", "signature": ""},
                ),
                {"role": "assistant", "content": "It's sunny."},
            ]
        )
        params = await self.adapter.get_llm_invocation_params(context, enable_prompt_caching=False)

        self.assertEqual(len(params["messages"]), 2)
        self.assertEqual(params["messages"][0]["content"], "What's the weather?")
        self.assertEqual(params["messages"][1]["content"], "It's sunny.")


class TestAWSBedrockGetLLMInvocationParams(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        """Sets up a common adapter instance for all tests."""
        self.adapter = AWSBedrockLLMAdapter()

    async def test_malformed_message_raises_conversion_error(self):
        """Test that a malformed message raises LLMContextConversionError, preserving the underlying cause."""
        # A data URL with no comma has no base64 payload, so the adapter's
        # url.split(",")[1] raises IndexError during conversion.
        malformed_message = {
            "role": "user",
            "content": [
                {"type": "text", "text": "What's in this image?"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64"}},
            ],
        }
        context = LLMContext(messages=[malformed_message])

        with self.assertRaises(LLMContextConversionError) as ctx:
            await self.adapter.get_llm_invocation_params(context)

        # The underlying cause is preserved for debugging.
        self.assertIsInstance(ctx.exception.__cause__, IndexError)
        self.assertIn("Error mapping context messages to provider format", str(ctx.exception))

    async def test_unsupported_file_mime_type_raises_conversion_error(self):
        """Test that an unsupported file MIME type raises instead of silently dropping the file.

        A silent drop would leave the file's accompanying text in context
        forever, referencing a file Bedrock never actually receives.
        """
        message = {
            "role": "user",
            "content": [
                {"type": "text", "text": "please summarize"},
                {
                    "type": "file_base64",
                    "file": {
                        "file_data": "data:application/zip;base64,aGVsbG8=",
                        "filename": "notes.zip",
                        "mime_type": "application/zip",
                    },
                },
            ],
        }
        context = LLMContext(messages=[message])

        with self.assertRaises(LLMContextConversionError) as ctx:
            await self.adapter.get_llm_invocation_params(context)

        self.assertIn("Unsupported 'file' MIME type for Bedrock", str(ctx.exception))

    async def test_unsupported_s3_url_raises_conversion_error(self):
        """Test that a non-S3 file_url raises instead of silently dropping the file.

        Bedrock only consumes s3:// URIs directly, so without resolved content
        in a file resolver's cache the conversion must fail loudly.
        """
        message = {
            "role": "user",
            "content": [
                {
                    "type": "file_url",
                    "file": {
                        "url": "https://example.com/doc.pdf",
                        "mime_type": "application/pdf",
                    },
                },
            ],
        }
        context = LLMContext(messages=[message])

        with self.assertRaises(LLMContextConversionError) as ctx:
            await self.adapter.get_llm_invocation_params(context)

        self.assertIn("Unresolved file URL", str(ctx.exception))

    async def test_file_base64_document_name_is_sanitized_for_bedrock(self):
        """Test that an ordinary filename is sanitized to satisfy Bedrock's document name rules.

        Bedrock rejects document names containing anything other than
        alphanumerics, whitespace, hyphens, parentheses, and square brackets
        (e.g. no "."), which an ordinary filename like "notes.pdf" violates.
        """
        message = {
            "role": "user",
            "content": [
                {
                    "type": "file_base64",
                    "file": {
                        "file_data": "data:application/pdf;base64,aGVsbG8=",
                        "filename": "notes.pdf",
                        "mime_type": "application/pdf",
                    },
                },
            ],
        }
        context = LLMContext(messages=[message])

        params = await self.adapter.get_llm_invocation_params(context)

        document = params["messages"][0]["content"][0]["document"]
        self.assertEqual(document["name"], "notes pdf")

    async def test_file_url_document_name_is_sanitized_for_bedrock(self):
        """Test that document name sanitization also applies to the S3-URL file path."""
        message = {
            "role": "user",
            "content": [
                {
                    "type": "file_url",
                    "file": {
                        "url": "s3://bucket/notes.pdf",
                        "filename": "notes.pdf",
                        "mime_type": "application/pdf",
                    },
                },
            ],
        }
        context = LLMContext(messages=[message])

        params = await self.adapter.get_llm_invocation_params(context)

        document = params["messages"][0]["content"][0]["document"]
        self.assertEqual(document["name"], "notes pdf")

    async def test_file_base64_image_mime_type_converted_to_image_block(self):
        """An image sent as file_base64 becomes a Bedrock image block, not a document.

        Bedrock's Converse API distinguishes image blocks from document
        blocks, so a base64 image shouldn't be rejected as an unsupported
        file just because it arrived via the generic file path.
        """
        message = {
            "role": "user",
            "content": [
                {
                    "type": "file_base64",
                    "file": {
                        "file_data": "data:image/png;base64,aGVsbG8=",
                        "filename": "photo.png",
                        "mime_type": "image/png",
                    },
                },
            ],
        }
        context = LLMContext(messages=[message])

        params = await self.adapter.get_llm_invocation_params(context)

        image = params["messages"][0]["content"][0]["image"]
        self.assertEqual(image["format"], "png")
        self.assertEqual(image["source"]["bytes"], base64.b64decode("aGVsbG8="))

    async def test_file_base64_uses_cached_raw_bytes(self):
        """Test that conversion consumes bytes cached by the file resolution pass.

        The cache exists so the file's base64 isn't re-decoded on every
        conversational turn; using it must take precedence over decoding
        the data URL.
        """
        data_url = "data:application/pdf;base64,aGVsbG8="
        cached = b"cached raw bytes"
        resolver = _CachedBytesResolver(data_url, cached)
        message = {
            "role": "user",
            "content": [
                {
                    "type": "file_base64",
                    "file": {
                        "file_data": data_url,
                        "filename": "a.pdf",
                        "mime_type": "application/pdf",
                    },
                },
            ],
        }
        context = LLMContext(messages=[message])

        self.adapter.file_resolver = resolver
        params = await self.adapter.get_llm_invocation_params(context)

        document = params["messages"][0]["content"][0]["document"]
        self.assertEqual(document["source"]["bytes"], cached)

    async def test_standard_messages_converted_to_aws_bedrock_format(self):
        """Test that LLMStandardMessage objects are converted to AWS Bedrock format."""
        # Create standard messages
        standard_messages: list[LLMStandardMessage] = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello, how are you?"},
            {"role": "assistant", "content": "I'm doing well, thank you!"},
        ]

        # Create context
        context = LLMContext(messages=standard_messages)

        # Get invocation params
        params = await self.adapter.get_llm_invocation_params(context)

        # Verify system instruction is extracted (in AWS Bedrock format)
        self.assertIsInstance(params["system"], list)
        self.assertEqual(len(params["system"]), 1)
        self.assertEqual(params["system"][0]["text"], "You are a helpful assistant.")

        # Verify messages are in the params (2 messages after system extraction)
        self.assertIn("messages", params)
        self.assertEqual(len(params["messages"]), 2)

        # Check first message (user) - should be converted to AWS Bedrock format
        user_msg = params["messages"][0]
        self.assertEqual(user_msg["role"], "user")
        self.assertIsInstance(user_msg["content"], list)
        self.assertEqual(len(user_msg["content"]), 1)
        self.assertEqual(user_msg["content"][0]["text"], "Hello, how are you?")

        # Check second message (assistant) - should be converted to AWS Bedrock format
        assistant_msg = params["messages"][1]
        self.assertEqual(assistant_msg["role"], "assistant")
        self.assertIsInstance(assistant_msg["content"], list)
        self.assertEqual(len(assistant_msg["content"]), 1)
        self.assertEqual(assistant_msg["content"][0]["text"], "I'm doing well, thank you!")

    async def test_llm_specific_message_filtering(self):
        """Test that AWS-specific messages are included and others are filtered out."""
        # Create aws-specific message content (which is what AWS Bedrock uses)
        aws_message_content = {
            "role": "user",
            "content": [
                {"text": "Hello"},
                {"image": {"format": "jpeg", "source": {"bytes": b"fake_image_data"}}},
            ],
        }

        messages = [
            {"role": "user", "content": "Standard message"},
            OpenAILLMAdapter().create_llm_specific_message(
                {"role": "user", "content": "OpenAI specific"}
            ),
            GeminiLLMAdapter().create_llm_specific_message(
                {"role": "user", "content": "Google specific"}
            ),
            self.adapter.create_llm_specific_message(message=aws_message_content),
            {"role": "assistant", "content": "Response"},
        ]

        # Create context
        context = LLMContext(messages=messages)

        # Get invocation params
        params = await self.adapter.get_llm_invocation_params(context)

        # Should only have 2 messages after merging consecutive user messages: merged user + standard response
        # (openai and google specific filtered out, standard + aws-specific merged)
        self.assertEqual(len(params["messages"]), 2)

        # First message: merged user message (standard + aws-specific)
        user_msg = params["messages"][0]
        self.assertEqual(user_msg["role"], "user")
        self.assertIsInstance(user_msg["content"], list)
        # Should have 3 content blocks: standard text + aws text + aws image
        self.assertEqual(len(user_msg["content"]), 3)
        self.assertEqual(user_msg["content"][0]["text"], "Standard message")
        self.assertEqual(user_msg["content"][1]["text"], "Hello")
        self.assertIn("image", user_msg["content"][2])

        # Second message: standard response
        self.assertEqual(params["messages"][1]["content"][0]["text"], "Response")

    async def test_consecutive_same_role_messages_merged(self):
        """Test that consecutive messages with the same role are merged into multi-content blocks."""
        messages = [
            {"role": "user", "content": "First user message"},
            {"role": "user", "content": "Second user message"},
            {"role": "user", "content": "Third user message"},
            {"role": "assistant", "content": "First assistant message"},
            {"role": "assistant", "content": "Second assistant message"},
        ]

        # Create context
        context = LLMContext(messages=messages)

        # Get invocation params
        params = await self.adapter.get_llm_invocation_params(context)

        # Should have 2 messages after merging (1 user, 1 assistant)
        self.assertEqual(len(params["messages"]), 2)

        # Check merged user message
        user_msg = params["messages"][0]
        self.assertEqual(user_msg["role"], "user")
        self.assertIsInstance(user_msg["content"], list)
        self.assertEqual(len(user_msg["content"]), 3)
        self.assertEqual(user_msg["content"][0]["text"], "First user message")
        self.assertEqual(user_msg["content"][1]["text"], "Second user message")
        self.assertEqual(user_msg["content"][2]["text"], "Third user message")

        # Check merged assistant message
        assistant_msg = params["messages"][1]
        self.assertEqual(assistant_msg["role"], "assistant")
        self.assertIsInstance(assistant_msg["content"], list)
        self.assertEqual(len(assistant_msg["content"]), 2)
        self.assertEqual(assistant_msg["content"][0]["text"], "First assistant message")
        self.assertEqual(assistant_msg["content"][1]["text"], "Second assistant message")

    async def test_empty_text_converted_to_empty_placeholder(self):
        """Test that empty text content is converted to "(empty)" string."""
        messages = [
            {"role": "user", "content": ""},  # Empty string
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": ""},  # Empty text in list content
                    {"type": "text", "text": "Valid text"},
                ],
            },
        ]

        # Create context
        context = LLMContext(messages=messages)

        # Get invocation params
        params = await self.adapter.get_llm_invocation_params(context)

        # Check that empty string content was converted
        user_msg = params["messages"][0]
        self.assertIsInstance(user_msg["content"], list)
        self.assertEqual(user_msg["content"][0]["text"], "(empty)")

        # Check that empty text in list content was converted
        assistant_msg = params["messages"][1]
        self.assertIsInstance(assistant_msg["content"], list)
        self.assertEqual(assistant_msg["content"][0]["text"], "(empty)")
        self.assertEqual(assistant_msg["content"][1]["text"], "Valid text")

    async def test_complex_message_content_preserved(self):
        """Test that complex message structures (text + image) are properly converted to AWS Bedrock format."""
        # Create a complex message with both text and image content
        # Use a valid base64 string for the image
        complex_message = {
            "role": "user",
            "content": [
                {"type": "text", "text": "What do you see in this image?"},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/jpeg;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
                    },
                },
                {"type": "text", "text": "Please describe it in detail."},
            ],
        }

        messages = [
            complex_message,
            {"role": "assistant", "content": "I can see the image clearly."},
        ]

        # Create context
        context = LLMContext(messages=messages)

        # Get invocation params
        params = await self.adapter.get_llm_invocation_params(context)

        # Verify complex message structure is preserved and converted
        self.assertEqual(len(params["messages"]), 2)
        user_msg = params["messages"][0]
        self.assertEqual(user_msg["role"], "user")
        self.assertIsInstance(user_msg["content"], list)
        self.assertEqual(len(user_msg["content"]), 3)

        # Note: AWS Bedrock adapter reorders single images to come before text, like Anthropic
        # Check image part (should be moved to first position and converted from image_url to image)
        self.assertIn("image", user_msg["content"][0])
        self.assertEqual(user_msg["content"][0]["image"]["format"], "jpeg")
        self.assertIn("source", user_msg["content"][0]["image"])
        self.assertIn("bytes", user_msg["content"][0]["image"]["source"])

        # Check first text part (moved to second position)
        self.assertEqual(user_msg["content"][1]["text"], "What do you see in this image?")

        # Check second text part (moved to third position)
        self.assertEqual(user_msg["content"][2]["text"], "Please describe it in detail.")

    async def test_multiple_system_instructions_handling(self):
        """Test that first system instruction is extracted, later ones converted to user messages."""
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
            {"role": "system", "content": "Remember to be concise."},  # Later system message
        ]

        # Create context
        context = LLMContext(messages=messages)

        # Get invocation params
        params = await self.adapter.get_llm_invocation_params(context)

        # System instruction should be extracted from first message (in AWS Bedrock format)
        self.assertIsInstance(params["system"], list)
        self.assertEqual(len(params["system"]), 1)
        self.assertEqual(params["system"][0]["text"], "You are a helpful assistant.")

        # Should have 3 messages remaining (system message was removed, later system converted to user)
        self.assertEqual(len(params["messages"]), 3)
        self.assertEqual(params["messages"][0]["role"], "user")
        self.assertEqual(params["messages"][0]["content"][0]["text"], "Hello")
        self.assertEqual(params["messages"][1]["role"], "assistant")
        self.assertEqual(params["messages"][1]["content"][0]["text"], "Hi there!")

        # Later system message should be converted to user role
        self.assertEqual(params["messages"][2]["role"], "user")
        self.assertEqual(params["messages"][2]["content"][0]["text"], "Remember to be concise.")

    async def test_single_system_message_handling(self):
        """Test that a single system message is converted to user role when no other messages exist."""
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
        ]

        # Create context
        context = LLMContext(messages=messages)

        # Get invocation params
        params = await self.adapter.get_llm_invocation_params(context)

        # When there's only one message, it's converted to user in-place (not extracted)
        # so system is None
        self.assertIsNone(params["system"])

        # Single system message should be converted to user role
        self.assertEqual(len(params["messages"]), 1)
        self.assertEqual(params["messages"][0]["role"], "user")
        self.assertEqual(
            params["messages"][0]["content"][0]["text"], "You are a helpful assistant."
        )

    async def test_system_instruction_only(self):
        """system_instruction alone becomes the system parameter."""
        messages: list[LLMStandardMessage] = [
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(
            context, system_instruction="Be helpful."
        )

        self.assertEqual(params["system"], [{"text": "Be helpful."}])

    async def test_initial_developer_message_becomes_user(self):
        """Initial developer message without system_instruction becomes user, not system."""
        messages: list[LLMStandardMessage] = [
            {"role": "developer", "content": "Extra context."},
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(context)

        self.assertIsNone(params["system"])
        self.assertEqual(len(params["messages"]), 3)
        self.assertEqual(params["messages"][0]["role"], "user")
        self.assertEqual(params["messages"][0]["content"][0]["text"], "Extra context.")

    async def test_both_system_instruction_and_system_message_warns(self):
        """system_instruction + initial system message warns and uses system_instruction."""
        messages: list[LLMStandardMessage] = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)

        with patch("pipecat.adapters.llm.base_llm_adapter.logger") as mock_logger:
            params = await self.adapter.get_llm_invocation_params(
                context, system_instruction="Be concise."
            )
            mock_logger.warning.assert_called_once()

        self.assertEqual(params["system"], [{"text": "Be concise."}])

    async def test_both_system_instruction_and_developer_message_no_warning(self):
        """system_instruction + initial developer message: no warning, developer becomes user."""
        messages: list[LLMStandardMessage] = [
            {"role": "developer", "content": "Extra context."},
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)

        with patch("pipecat.adapters.llm.base_llm_adapter.logger") as mock_logger:
            params = await self.adapter.get_llm_invocation_params(
                context, system_instruction="Be concise."
            )
            mock_logger.warning.assert_not_called()

        self.assertEqual(params["system"], [{"text": "Be concise."}])
        self.assertEqual(params["messages"][0]["role"], "user")

    async def test_subsequent_developer_messages_converted_to_user(self):
        """Subsequent developer messages are converted to user role."""
        messages: list[LLMStandardMessage] = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
            {"role": "developer", "content": "More instructions"},
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(context)

        self.assertEqual(params["messages"][2]["role"], "user")

    async def test_ensure_last_message_is_user_appends_when_trailing_assistant(self):
        """ensure_last_message_is_user=True appends a user message after a trailing assistant."""
        context = LLMContext(
            messages=[
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there!"},
            ]
        )
        params = await self.adapter.get_llm_invocation_params(
            context, ensure_last_message_is_user=True
        )
        self.assertEqual(len(params["messages"]), 3)
        self.assertEqual(params["messages"][-1]["role"], "user")
        self.assertEqual(params["messages"][-1]["content"], [{"text": "."}])

    async def test_ensure_last_message_is_user_off_keeps_trailing_assistant(self):
        """Without the flag (default), a trailing assistant message is preserved."""
        context = LLMContext(
            messages=[
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there!"},
            ]
        )
        params = await self.adapter.get_llm_invocation_params(context)
        self.assertEqual(len(params["messages"]), 2)
        self.assertEqual(params["messages"][-1]["role"], "assistant")

    async def test_ensure_last_message_is_user_noop_when_trailing_user(self):
        """ensure_last_message_is_user=True does nothing when the list already ends with a user."""
        context = LLMContext(
            messages=[
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there!"},
                {"role": "user", "content": "How are you?"},
            ]
        )
        params = await self.adapter.get_llm_invocation_params(
            context, ensure_last_message_is_user=True
        )
        self.assertEqual(len(params["messages"]), 3)
        self.assertEqual(params["messages"][-1]["role"], "user")

    async def test_ensure_last_message_is_user_handles_empty_list(self):
        """ensure_last_message_is_user=True handles an empty context."""
        params = await self.adapter.get_llm_invocation_params(
            LLMContext(), ensure_last_message_is_user=True
        )
        self.assertEqual(len(params["messages"]), 0)

    async def test_ensure_last_message_is_user_noop_when_tool_result_trailing(self):
        """ensure_last_message_is_user=True does nothing when a tool result (user role) trails."""
        context = LLMContext(
            messages=[
                {"role": "user", "content": "What's the weather?"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "t1", "function": {"name": "get_weather", "arguments": "{}"}}
                    ],
                },
                {"role": "tool", "content": "Sunny, 22°C", "tool_call_id": "t1"},
            ]
        )
        params = await self.adapter.get_llm_invocation_params(
            context, ensure_last_message_is_user=True
        )
        self.assertEqual(params["messages"][-1]["role"], "user")
        self.assertIn("toolResult", params["messages"][-1]["content"][0])

    async def test_image_before_text_does_not_raise_unbound_local_error(self):
        """Regression test for issue #4724: image placed before text must not raise UnboundLocalError.

        When a user message's content list places the image *before* the text (e.g. a
        UserImageRawFrame followed by a prompt), _from_standard_message previously
        raised ``UnboundLocalError: cannot access local variable 'image_item'``
        because the ``new_content.insert(...)`` call was outside the
        ``if img_idx > first_txt_idx:`` guard that assigns ``image_item``.
        """
        # Image appears FIRST (before text) — this is the failing shape from the issue.
        message: LLMStandardMessage = {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/jpeg;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
                    },
                },
                {"type": "text", "text": "What do you see?"},
            ],
        }
        context = LLMContext(messages=[message])

        # Must not raise — previously threw UnboundLocalError.
        params = await self.adapter.get_llm_invocation_params(context)

        user_msg = params["messages"][0]
        self.assertEqual(user_msg["role"], "user")
        content = user_msg["content"]
        self.assertEqual(len(content), 2)
        # Image was already first, so the adapter should leave it in place.
        self.assertIn("image", content[0])
        self.assertEqual(content[1]["text"], "What do you see?")

    async def test_image_after_text_reordered_to_first(self):
        """Image placed after text is reordered to come before text (existing behaviour)."""
        message: LLMStandardMessage = {
            "role": "user",
            "content": [
                {"type": "text", "text": "What do you see?"},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/jpeg;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
                    },
                },
            ],
        }
        context = LLMContext(messages=[message])
        params = await self.adapter.get_llm_invocation_params(context)

        user_msg = params["messages"][0]
        content = user_msg["content"]
        self.assertEqual(len(content), 2)
        # Adapter should have moved the image before the text.
        self.assertIn("image", content[0])
        self.assertEqual(content[1]["text"], "What do you see?")

    async def test_thought_converted_to_reasoning_content(self):
        """A signed thought becomes a reasoning block merged into the assistant message."""
        context = LLMContext(
            messages=[
                {"role": "user", "content": "What's the weather?"},
                LLMSpecificMessage(
                    llm="aws",
                    message={"type": "thought", "text": "Let me check.", "signature": "sig"},
                ),
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "t1", "function": {"name": "get_weather", "arguments": "{}"}}
                    ],
                },
                {"role": "tool", "content": "Sunny", "tool_call_id": "t1"},
            ]
        )
        params = await self.adapter.get_llm_invocation_params(context)

        # The thought and the tool call merge into a single assistant message,
        # with the reasoning first.
        self.assertEqual(len(params["messages"]), 3)
        content = params["messages"][1]["content"]
        self.assertEqual(
            content[0],
            {"reasoningContent": {"reasoningText": {"text": "Let me check.", "signature": "sig"}}},
        )
        self.assertEqual(content[1]["toolUse"]["toolUseId"], "t1")

    async def test_thought_without_signature_dropped(self):
        """A thought with no signature can't be passed back, so it's skipped."""
        context = LLMContext(
            messages=[
                {"role": "user", "content": "What's the weather?"},
                LLMSpecificMessage(llm="aws", message={"type": "thought", "text": "[REDACTED]"}),
                {"role": "assistant", "content": "It's sunny."},
            ]
        )
        params = await self.adapter.get_llm_invocation_params(context)

        self.assertEqual(len(params["messages"]), 2)
        self.assertEqual(params["messages"][1]["content"], [{"text": "It's sunny."}])

    def test_thought_signature_elided_from_logs(self):
        """Reasoning signatures are elided from logged messages."""
        context = LLMContext(
            messages=[
                {"role": "user", "content": "What's the weather?"},
                LLMSpecificMessage(
                    llm="aws",
                    message={"type": "thought", "text": "Let me check.", "signature": "sig"},
                ),
            ]
        )
        messages = self.adapter.get_messages_for_logging(context)

        reasoning = messages[1]["content"][0]["reasoningContent"]["reasoningText"]
        self.assertEqual(reasoning, {"text": "Let me check.", "signature": "..."})

    async def test_assistant_text_with_tool_calls_preserved(self):
        """Assistant content is preserved before toolUse blocks when tool_calls are present."""
        tool_call = {
            "id": "t1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "SF"}'},
        }
        messages = [
            {"role": "user", "content": "Weather?"},
            {"role": "assistant", "content": "Let me check.", "tool_calls": [tool_call]},
            {"role": "tool", "tool_call_id": "t1", "content": "Sunny"},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Checking again."},
                    {"type": "text", "text": ""},
                ],
                "tool_calls": [{**tool_call, "id": "t2"}],
            },
            {"role": "tool", "tool_call_id": "t2", "content": "Cloudy"},
            {"role": "assistant", "content": "", "tool_calls": [{**tool_call, "id": "t3"}]},
            {"role": "tool", "tool_call_id": "t3", "content": "Rainy"},
            {"role": "assistant", "content": [], "tool_calls": [{**tool_call, "id": "t4"}]},
            {"role": "tool", "tool_call_id": "t4", "content": "Windy"},
            {"role": "assistant", "content": None, "tool_calls": [{**tool_call, "id": "t5"}]},
            {"role": "tool", "tool_call_id": "t5", "content": "Clear"},
            {"role": "assistant", "content": ""},
        ]
        params = await self.adapter.get_llm_invocation_params(LLMContext(messages=messages))

        self.assertEqual(params["messages"][1]["content"][0], {"text": "Let me check."})
        self.assertEqual(params["messages"][1]["content"][1]["toolUse"]["toolUseId"], "t1")

        self.assertEqual(params["messages"][3]["content"][0], {"text": "Checking again."})
        self.assertEqual(params["messages"][3]["content"][1]["toolUse"]["toolUseId"], "t2")
        self.assertEqual(len(params["messages"][3]["content"]), 2)

        for idx, tid in ((5, "t3"), (7, "t4"), (9, "t5")):
            self.assertEqual(len(params["messages"][idx]["content"]), 1)
            self.assertEqual(params["messages"][idx]["content"][0]["toolUse"]["toolUseId"], tid)

        # Standalone empty assistant message still gets placeholder text
        self.assertEqual(params["messages"][11]["content"], [{"text": "(empty)"}])


class TestSanitizeBedrockDocumentName(unittest.IsolatedAsyncioTestCase):
    """Tests for the document names the Bedrock adapter sends for a file."""

    async def _document_name(self, filename: str) -> str:
        message = {
            "role": "user",
            "content": [
                {
                    "type": "file_url",
                    "file": {
                        "url": "s3://bucket/file.pdf",
                        "filename": filename,
                        "mime_type": "application/pdf",
                    },
                },
            ],
        }
        params = await AWSBedrockLLMAdapter().get_llm_invocation_params(
            LLMContext(messages=[message])
        )
        return params["messages"][0]["content"][0]["document"]["name"]

    async def test_dot_and_underscore_replaced_with_whitespace(self):
        self.assertEqual(await self._document_name("my_notes.pdf"), "my notes pdf")

    async def test_allowed_characters_preserved(self):
        self.assertEqual(
            await self._document_name("Report (v2) [final] - draft"),
            "Report (v2) [final] - draft",
        )

    async def test_consecutive_whitespace_collapsed(self):
        self.assertEqual(await self._document_name("weird   spacing"), "weird spacing")

    async def test_leading_and_trailing_whitespace_stripped(self):
        self.assertEqual(await self._document_name("  notes.txt  "), "notes txt")

    async def test_empty_or_fully_disallowed_name_falls_back_to_document(self):
        self.assertEqual(await self._document_name(""), "document")
        self.assertEqual(await self._document_name("..."), "document")


class TestPerplexityGetLLMInvocationParams(unittest.IsolatedAsyncioTestCase):
    # Perplexity doesn't support the "developer" role, so PerplexityLLMService
    # sets supports_developer_role = False. Tests below pass
    # convert_developer_to_user=True to match production behavior.

    def setUp(self) -> None:
        """Sets up a common adapter instance for all tests."""
        self.adapter = PerplexityLLMAdapter()

    async def test_standard_messages_pass_through(self):
        """Test that a valid [user, assistant, user] sequence passes through unchanged."""
        messages: list[LLMStandardMessage] = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
            {"role": "user", "content": "How are you?"},
        ]

        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(
            context, convert_developer_to_user=True
        )

        self.assertEqual(len(params["messages"]), 3)
        self.assertEqual(params["messages"][0]["role"], "user")
        self.assertEqual(params["messages"][0]["content"], "Hello")
        self.assertEqual(params["messages"][1]["role"], "assistant")
        self.assertEqual(params["messages"][1]["content"], "Hi there!")
        self.assertEqual(params["messages"][2]["role"], "user")
        self.assertEqual(params["messages"][2]["content"], "How are you?")

    async def test_initial_system_message_preserved(self):
        """Test that a valid [system, user, assistant, user] sequence passes through unchanged."""
        messages: list[LLMStandardMessage] = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi!"},
            {"role": "user", "content": "Bye"},
        ]

        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(
            context, convert_developer_to_user=True
        )

        self.assertEqual(len(params["messages"]), 4)
        self.assertEqual(params["messages"][0]["role"], "system")
        self.assertEqual(params["messages"][0]["content"], "You are a helpful assistant.")
        self.assertEqual(params["messages"][1]["role"], "user")
        self.assertEqual(params["messages"][2]["role"], "assistant")
        self.assertEqual(params["messages"][3]["role"], "user")

    async def test_consecutive_same_role_messages_merged(self):
        """Test that consecutive user messages are merged into list-of-dicts content."""
        messages: list[LLMStandardMessage] = [
            {"role": "user", "content": "First message"},
            {"role": "user", "content": "Second message"},
            {"role": "assistant", "content": "Response"},
            {"role": "user", "content": "Third message"},
        ]

        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(
            context, convert_developer_to_user=True
        )

        self.assertEqual(len(params["messages"]), 3)

        # First message should be merged users
        merged = params["messages"][0]
        self.assertEqual(merged["role"], "user")
        self.assertIsInstance(merged["content"], list)
        self.assertEqual(len(merged["content"]), 2)
        self.assertEqual(merged["content"][0]["type"], "text")
        self.assertEqual(merged["content"][0]["text"], "First message")
        self.assertEqual(merged["content"][1]["type"], "text")
        self.assertEqual(merged["content"][1]["text"], "Second message")

        self.assertEqual(params["messages"][1]["role"], "assistant")
        self.assertEqual(params["messages"][2]["role"], "user")

    async def test_non_initial_system_converted_to_user(self):
        """Test that non-initial system messages are converted to user and merged with adjacent user."""
        messages: list[LLMStandardMessage] = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi!"},
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Tell me about Python."},
        ]

        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(
            context, convert_developer_to_user=True
        )

        # system(initial), user, assistant, merged(system→user + user)
        self.assertEqual(len(params["messages"]), 4)
        self.assertEqual(params["messages"][0]["role"], "system")
        self.assertEqual(params["messages"][1]["role"], "user")
        self.assertEqual(params["messages"][2]["role"], "assistant")

        # The converted system→user and the following user should be merged
        merged = params["messages"][3]
        self.assertEqual(merged["role"], "user")
        self.assertIsInstance(merged["content"], list)
        self.assertEqual(len(merged["content"]), 2)
        self.assertEqual(merged["content"][0]["text"], "Be concise.")
        self.assertEqual(merged["content"][1]["text"], "Tell me about Python.")

    async def test_multiple_system_messages_at_start_preserved(self):
        """Test that multiple consecutive system messages at start pass through unchanged."""
        messages: list[LLMStandardMessage] = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "system", "content": "Always be polite."},
            {"role": "user", "content": "Hello"},
        ]

        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(
            context, convert_developer_to_user=True
        )

        self.assertEqual(len(params["messages"]), 3)
        self.assertEqual(params["messages"][0]["role"], "system")
        self.assertEqual(params["messages"][0]["content"], "You are a helpful assistant.")
        self.assertEqual(params["messages"][1]["role"], "system")
        self.assertEqual(params["messages"][1]["content"], "Always be polite.")
        self.assertEqual(params["messages"][2]["role"], "user")
        self.assertEqual(params["messages"][2]["content"], "Hello")

    async def test_trailing_assistant_removed(self):
        """Test that a trailing assistant message is removed."""
        messages: list[LLMStandardMessage] = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
        ]

        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(
            context, convert_developer_to_user=True
        )

        self.assertEqual(len(params["messages"]), 1)
        self.assertEqual(params["messages"][0]["role"], "user")
        self.assertEqual(params["messages"][0]["content"], "Hello")

    async def test_only_system_messages_preserved(self):
        """Test that system-only contexts are left unchanged (no system→user conversion).

        We intentionally do not convert trailing system messages to "user"
        because that would make the transformation unstable across calls —
        Perplexity has statefulness within a conversation, so a message that
        was "user" in one call but becomes "system" in the next causes errors.
        """
        messages: list[LLMStandardMessage] = [
            {"role": "system", "content": "You are a helpful assistant."},
        ]

        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(
            context, convert_developer_to_user=True
        )

        self.assertEqual(len(params["messages"]), 1)
        self.assertEqual(params["messages"][0]["role"], "system")

    async def test_system_exposed_after_trailing_assistant_removed(self):
        """Test that a system message exposed by trailing assistant removal stays system.

        It's important that initial system messages are never converted to
        "user", because Perplexity has statefulness within a conversation — if
        a message was sent as "system" in one call and then becomes "user" in a
        later call (after more messages are appended), the API rejects it.
        """
        messages: list[LLMStandardMessage] = [
            {"role": "system", "content": "You are helpful."},
            {"role": "assistant", "content": "Sure thing."},
        ]

        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(
            context, convert_developer_to_user=True
        )

        # Trailing assistant removed → [system], system stays as-is
        self.assertEqual(len(params["messages"]), 1)
        self.assertEqual(params["messages"][0]["role"], "system")
        self.assertEqual(params["messages"][0]["content"], "You are helpful.")

    async def test_consecutive_assistants_merged_then_trailing_removed(self):
        """Test that consecutive assistant messages are merged, then trailing assistant is removed."""
        messages: list[LLMStandardMessage] = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "First response"},
            {"role": "assistant", "content": "Second response"},
        ]

        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(
            context, convert_developer_to_user=True
        )

        # After merging assistants we get [user, assistant(merged)], then trailing
        # assistant is removed, leaving just [user]
        self.assertEqual(len(params["messages"]), 1)
        self.assertEqual(params["messages"][0]["role"], "user")
        self.assertEqual(params["messages"][0]["content"], "Hello")

    async def test_tool_messages_preserved(self):
        """Test that tool messages pass through without modification."""
        messages: list[LLMStandardMessage] = [
            {"role": "user", "content": "What's the weather?"},
            {
                "role": "assistant",
                "content": "Let me check.",
                "tool_calls": [{"id": "1", "function": {"name": "get_weather", "arguments": "{}"}}],
            },
            {"role": "tool", "content": "Sunny, 72F", "tool_call_id": "1"},
            {"role": "user", "content": "Thanks!"},
        ]

        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(
            context, convert_developer_to_user=True
        )

        self.assertEqual(len(params["messages"]), 4)
        self.assertEqual(params["messages"][0]["role"], "user")
        self.assertEqual(params["messages"][1]["role"], "assistant")
        self.assertEqual(params["messages"][2]["role"], "tool")
        self.assertEqual(params["messages"][2]["content"], "Sunny, 72F")
        self.assertEqual(params["messages"][3]["role"], "user")

    async def test_developer_message_converted_to_user(self):
        """Developer messages are converted to user role."""
        messages: list[LLMStandardMessage] = [
            {"role": "developer", "content": "Extra context."},
            {"role": "assistant", "content": "Hi"},
            {"role": "user", "content": "Hello"},
        ]

        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(
            context, convert_developer_to_user=True
        )

        self.assertEqual(params["messages"][0]["role"], "user")
        self.assertEqual(params["messages"][0]["content"], "Extra context.")

    async def test_developer_message_merged_with_adjacent_user(self):
        """Developer→user conversion merges with adjacent user messages."""
        messages: list[LLMStandardMessage] = [
            {"role": "developer", "content": "Be concise."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
            {"role": "user", "content": "Bye"},
        ]

        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(
            context, convert_developer_to_user=True
        )

        # developer→user merged with following user
        self.assertEqual(len(params["messages"]), 3)
        merged = params["messages"][0]
        self.assertEqual(merged["role"], "user")
        self.assertIsInstance(merged["content"], list)
        self.assertEqual(len(merged["content"]), 2)
        self.assertEqual(merged["content"][0]["text"], "Be concise.")
        self.assertEqual(merged["content"][1]["text"], "Hello")

    async def test_empty_messages(self):
        """Test that empty messages list returns empty."""
        context = LLMContext(messages=[])
        params = await self.adapter.get_llm_invocation_params(
            context, convert_developer_to_user=True
        )

        self.assertEqual(params["messages"], [])


class TestDeepSeekGetLLMInvocationParams(unittest.IsolatedAsyncioTestCase):
    # DeepSeek doesn't support the "developer" role, so DeepSeekLLMService
    # sets supports_developer_role = False. Tests below pass
    # convert_developer_to_user=True to match production behavior.

    def setUp(self) -> None:
        """Sets up a common adapter instance for all tests."""
        self.adapter = DeepSeekLLMAdapter()

    def _tool_call(self) -> dict:
        return {
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"location": "LA"}'},
        }

    async def test_tool_call_message_gets_empty_reasoning_content(self):
        """An assistant tool-call message without reasoning_content gets an empty one."""
        messages: list[LLMStandardMessage] = [
            {"role": "user", "content": "Weather in LA?"},
            {"role": "assistant", "tool_calls": [self._tool_call()]},
            {"role": "tool", "content": '{"temperature": "75"}', "tool_call_id": "call_1"},
        ]

        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(
            context, convert_developer_to_user=True
        )

        assistant = params["messages"][1]
        self.assertEqual(assistant["role"], "assistant")
        self.assertEqual(assistant["reasoning_content"], "")
        self.assertEqual(assistant["tool_calls"], [self._tool_call()])

    async def test_spoken_text_before_tool_call_also_stamped(self):
        """Assistant text recorded before a tool call (e.g. spoken via TTS) is stamped too."""
        messages: list[LLMStandardMessage] = [
            {"role": "user", "content": "Weather in LA?"},
            {"role": "assistant", "content": "Let me check on that."},
            {"role": "assistant", "tool_calls": [self._tool_call()]},
            {"role": "tool", "content": '{"temperature": "75"}', "tool_call_id": "call_1"},
        ]

        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(
            context, convert_developer_to_user=True
        )

        self.assertEqual(params["messages"][1]["content"], "Let me check on that.")
        self.assertEqual(params["messages"][1]["reasoning_content"], "")
        self.assertEqual(params["messages"][2]["reasoning_content"], "")

    async def test_existing_reasoning_content_preserved(self):
        """An assistant message that already carries reasoning_content is left alone."""
        messages: list[LLMStandardMessage] = [
            {"role": "user", "content": "Weather in LA?"},
            {
                "role": "assistant",
                "tool_calls": [self._tool_call()],
                "reasoning_content": "Need the weather tool.",
            },
        ]

        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(
            context, convert_developer_to_user=True
        )

        self.assertEqual(params["messages"][1]["reasoning_content"], "Need the weather tool.")

    async def test_non_assistant_messages_untouched(self):
        """System, user, and tool messages never get the field."""
        messages: list[LLMStandardMessage] = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Weather in LA?"},
            {"role": "assistant", "tool_calls": [self._tool_call()]},
            {"role": "tool", "content": '{"temperature": "75"}', "tool_call_id": "call_1"},
            {"role": "user", "content": "Thanks."},
        ]

        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(
            context, convert_developer_to_user=True
        )

        for i in (0, 1, 3, 4):
            self.assertNotIn("reasoning_content", params["messages"][i])
        self.assertEqual(params["messages"][2]["reasoning_content"], "")

    async def test_context_messages_not_mutated(self):
        """Stamping produces copies; the context's own message dicts are unchanged."""
        assistant: LLMStandardMessage = {"role": "assistant", "content": "Hi!"}
        messages: list[LLMStandardMessage] = [
            {"role": "user", "content": "Hello"},
            assistant,
        ]

        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(
            context, convert_developer_to_user=True
        )

        self.assertEqual(params["messages"][1]["reasoning_content"], "")
        self.assertNotIn("reasoning_content", assistant)
        self.assertNotIn("reasoning_content", context.get_messages()[1])


class TestOpenAIResponsesGetLLMInvocationParams(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        """Sets up a common adapter instance for all tests."""
        self.adapter = OpenAIResponsesLLMAdapter()

    async def test_simple_user_assistant_messages(self):
        """Simple user/assistant text messages are converted correctly."""
        messages: list[LLMStandardMessage] = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(context)

        self.assertEqual(len(params["input"]), 2)
        self.assertEqual(params["input"][0], {"role": "user", "content": "Hello"})
        self.assertEqual(params["input"][1], {"role": "assistant", "content": "Hi there!"})

    async def test_system_role_converted_to_developer(self):
        """System role messages are converted to developer role."""
        messages: list[LLMStandardMessage] = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(context)

        self.assertEqual(params["input"][0]["role"], "developer")
        self.assertEqual(params["input"][0]["content"], "You are helpful.")

    async def test_developer_role_kept_as_developer(self):
        """Developer role messages are kept as developer role."""
        messages: list[LLMStandardMessage] = [
            {"role": "developer", "content": "Extra context."},
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(context)

        self.assertEqual(params["input"][0]["role"], "developer")
        self.assertEqual(params["input"][0]["content"], "Extra context.")

    async def test_system_message_without_system_instruction_no_warning(self):
        """System message without system_instruction does not trigger a warning."""
        adapter = OpenAIResponsesLLMAdapter()
        messages: list[LLMStandardMessage] = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)

        with patch("pipecat.adapters.llm.base_llm_adapter.logger") as mock_logger:
            await adapter.get_llm_invocation_params(context)
            mock_logger.warning.assert_not_called()

    async def test_system_message_with_system_instruction_triggers_warning(self):
        """System message + system_instruction triggers a conflict warning."""
        adapter = OpenAIResponsesLLMAdapter()
        messages: list[LLMStandardMessage] = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)

        with patch("pipecat.adapters.llm.base_llm_adapter.logger") as mock_logger:
            await adapter.get_llm_invocation_params(context, system_instruction="Be concise.")
            mock_logger.warning.assert_called_once()
            warning_msg = mock_logger.warning.call_args[0][0]
            self.assertIn("system_instruction", warning_msg)

    async def test_developer_message_with_system_instruction_no_warning(self):
        """Developer message + system_instruction does NOT trigger a warning."""
        adapter = OpenAIResponsesLLMAdapter()
        messages: list[LLMStandardMessage] = [
            {"role": "developer", "content": "Extra context."},
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)

        with patch("pipecat.adapters.llm.base_llm_adapter.logger") as mock_logger:
            params = await adapter.get_llm_invocation_params(
                context, system_instruction="Be concise."
            )
            mock_logger.warning.assert_not_called()

        # Developer message stays as developer, system_instruction becomes instructions
        self.assertEqual(params["input"][0]["role"], "developer")
        self.assertEqual(params["instructions"], "Be concise.")

    async def test_non_initial_system_message_no_warning(self):
        """Non-initial system messages are converted without a warning."""
        messages: list[LLMStandardMessage] = [
            {"role": "user", "content": "Hello"},
            {"role": "system", "content": "New instruction"},
        ]
        context = LLMContext(messages=messages)

        adapter = OpenAIResponsesLLMAdapter()
        with patch("pipecat.adapters.llm.base_llm_adapter.logger") as mock_logger:
            params = await adapter.get_llm_invocation_params(
                context, system_instruction="Be helpful."
            )
            mock_logger.warning.assert_not_called()

        self.assertEqual(params["input"][1]["role"], "developer")
        self.assertEqual(params["input"][1]["content"], "New instruction")

    async def test_conflict_warning_fires_only_once(self):
        """The conflict warning fires only once per adapter instance."""
        messages: list[LLMStandardMessage] = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)

        adapter = OpenAIResponsesLLMAdapter()
        with patch("pipecat.adapters.llm.base_llm_adapter.logger") as mock_logger:
            await adapter.get_llm_invocation_params(context, system_instruction="Be concise.")
            await adapter.get_llm_invocation_params(context, system_instruction="Be concise.")
            mock_logger.warning.assert_called_once()

    async def test_assistant_tool_calls_to_function_call(self):
        """Assistant messages with tool_calls produce function_call input items."""
        messages = [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_123",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"location": "SF"}',
                        },
                        "type": "function",
                    }
                ],
            }
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(context)

        self.assertEqual(len(params["input"]), 1)
        fc = params["input"][0]
        self.assertEqual(fc["type"], "function_call")
        self.assertEqual(fc["call_id"], "call_123")
        self.assertEqual(fc["name"], "get_weather")
        self.assertEqual(fc["arguments"], '{"location": "SF"}')

    async def test_multiple_tool_calls(self):
        """Multiple tool calls in one assistant message produce multiple function_call items."""
        messages = [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "function": {"name": "get_weather", "arguments": '{"location": "SF"}'},
                        "type": "function",
                    },
                    {
                        "id": "call_2",
                        "function": {
                            "name": "get_restaurant",
                            "arguments": '{"location": "SF"}',
                        },
                        "type": "function",
                    },
                ],
            }
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(context)

        self.assertEqual(len(params["input"]), 2)
        self.assertEqual(params["input"][0]["name"], "get_weather")
        self.assertEqual(params["input"][1]["name"], "get_restaurant")

    async def test_tool_message_to_function_call_output(self):
        """Tool role messages produce function_call_output input items."""
        messages = [
            {
                "role": "tool",
                "content": '{"temperature": "72"}',
                "tool_call_id": "call_123",
            }
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(context)

        self.assertEqual(len(params["input"]), 1)
        fco = params["input"][0]
        self.assertEqual(fco["type"], "function_call_output")
        self.assertEqual(fco["call_id"], "call_123")
        self.assertEqual(fco["output"], '{"temperature": "72"}')

    async def test_mixed_conversation(self):
        """Mixed conversation with text + function calls converts correctly."""
        messages = [
            {"role": "user", "content": "What's the weather in SF?"},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_abc",
                        "function": {"name": "get_weather", "arguments": '{"location": "SF"}'},
                        "type": "function",
                    }
                ],
            },
            {
                "role": "tool",
                "content": '{"temp": "72"}',
                "tool_call_id": "call_abc",
            },
            {"role": "assistant", "content": "It's 72 degrees in SF."},
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(context)

        self.assertEqual(len(params["input"]), 4)
        self.assertEqual(params["input"][0]["role"], "user")
        self.assertEqual(params["input"][1]["type"], "function_call")
        self.assertEqual(params["input"][2]["type"], "function_call_output")
        self.assertEqual(params["input"][3]["role"], "assistant")

    async def test_multimodal_text_conversion(self):
        """Multimodal text content parts are converted to input_text."""
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What's in this image?"},
                ],
            }
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(context)

        content = params["input"][0]["content"]
        self.assertEqual(len(content), 1)
        self.assertEqual(content[0]["type"], "input_text")
        self.assertEqual(content[0]["text"], "What's in this image?")

    async def test_multimodal_image_conversion(self):
        """Multimodal image_url content parts are converted to input_image."""
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this:"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/jpeg;base64,abc123"},
                    },
                ],
            }
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(context)

        content = params["input"][0]["content"]
        self.assertEqual(len(content), 2)
        self.assertEqual(content[0]["type"], "input_text")
        self.assertEqual(content[1]["type"], "input_image")
        self.assertEqual(content[1]["image_url"], "data:image/jpeg;base64,abc123")
        self.assertEqual(content[1]["detail"], "auto")

    async def test_multimodal_image_with_detail(self):
        """Image content parts preserve the detail setting when provided."""
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "https://example.com/img.png", "detail": "high"},
                    },
                ],
            }
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(context)

        content = params["input"][0]["content"]
        self.assertEqual(content[0]["detail"], "high")

    async def test_image_file_url_converted_to_input_image(self):
        """A file_url with an image MIME type becomes input_image, not input_file.

        The Responses API supports public image URLs directly via
        input_image, so an image sent as a file_url shouldn't be mishandled
        as a generic file.
        """
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "file_url",
                        "file": {
                            "url": "https://example.com/photo.jpg",
                            "mime_type": "image/jpeg",
                        },
                    },
                ],
            }
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(context)

        content = params["input"][0]["content"]
        self.assertEqual(content[0]["type"], "input_image")
        self.assertEqual(content[0]["image_url"], "https://example.com/photo.jpg")

    async def test_non_image_file_url_converted_to_input_file(self):
        """A file_url with a non-image MIME type becomes input_file."""
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "file_url",
                        "file": {
                            "url": "https://example.com/doc.pdf",
                            "mime_type": "application/pdf",
                        },
                    },
                ],
            }
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(context)

        content = params["input"][0]["content"]
        self.assertEqual(content[0]["type"], "input_file")
        self.assertEqual(content[0]["file_url"], "https://example.com/doc.pdf")

    async def test_image_file_base64_converted_to_input_image(self):
        """An inline image file becomes input_image content with a data URL.

        An image can arrive as a file_base64 item (e.g. a URL the file
        resolution pass fetched and inlined), not only as image_url.
        """
        data_url = "data:image/png;base64,aGVsbG8="
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "file_base64",
                        "file": {
                            "file_data": data_url,
                            "filename": "a.png",
                            "mime_type": "image/png",
                        },
                    },
                ],
            }
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(context)

        content = params["input"][0]["content"]
        self.assertEqual(content[0]["type"], "input_image")
        self.assertEqual(content[0]["image_url"], data_url)

    async def test_tools_schema_flattening(self):
        """Tools schema with nested function dict is flattened to Responses API format."""
        weather_fn = FunctionSchema(
            name="get_weather",
            description="Get the current weather",
            properties={
                "location": {"type": "string", "description": "The city"},
            },
            required=["location"],
        )
        tools = ToolsSchema(standard_tools=[weather_fn])
        context = LLMContext(tools=tools)
        params = await self.adapter.get_llm_invocation_params(context)

        tool_list = params["tools"]
        self.assertEqual(len(tool_list), 1)
        tool = tool_list[0]
        self.assertEqual(tool["type"], "function")
        self.assertEqual(tool["name"], "get_weather")
        self.assertEqual(tool["description"], "Get the current weather")
        self.assertIn("properties", tool["parameters"])

    async def test_tools_absent_yields_openai_sentinel(self):
        """A context without tools yields the sentinel the SDK omits from the request."""
        context = LLMContext(messages=[{"role": "user", "content": "Hello"}])
        params = await self.adapter.get_llm_invocation_params(context)

        self.assertIsInstance(params["tools"], OpenAINotGiven)

    async def test_empty_messages(self):
        """Empty messages list produces empty input list."""
        context = LLMContext(messages=[])
        params = await self.adapter.get_llm_invocation_params(context)
        self.assertEqual(params["input"], [])

    async def test_llm_specific_message_passthrough(self):
        """LLMSpecificMessage with llm='openai_responses' passes through."""
        specific_msg = self.adapter.create_llm_specific_message(
            {"type": "function_call", "call_id": "x", "name": "foo", "arguments": "{}"}
        )
        messages = [
            {"role": "user", "content": "Hello"},
            specific_msg,
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(context)

        self.assertEqual(len(params["input"]), 2)
        self.assertEqual(params["input"][0]["role"], "user")
        self.assertEqual(params["input"][1]["type"], "function_call")

    async def test_reasoning_message_becomes_reasoning_item(self):
        """A persisted reasoning message converts to a Responses reasoning item."""
        reasoning_msg = self.adapter.create_llm_specific_message(
            {
                "type": "reasoning",
                "id": "rs_1",
                "summary": [{"type": "summary_text", "text": "Let me think."}],
                "encrypted_content": "ENCRYPTED",
            }
        )
        context = LLMContext(messages=[reasoning_msg])
        params = await self.adapter.get_llm_invocation_params(context)

        self.assertEqual(
            params["input"][0],
            {
                "type": "reasoning",
                "id": "rs_1",
                "summary": [{"type": "summary_text", "text": "Let me think."}],
                "encrypted_content": "ENCRYPTED",
            },
        )

    async def test_reasoning_precedes_assistant_message(self):
        """Reasoning round-trips positioned before the assistant reply it produced."""
        reasoning_msg = self.adapter.create_llm_specific_message(
            {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "ENCRYPTED"}
        )
        context = LLMContext(messages=[reasoning_msg, {"role": "assistant", "content": "Hello!"}])
        params = await self.adapter.get_llm_invocation_params(context)

        self.assertEqual(params["input"][0]["type"], "reasoning")
        self.assertEqual(params["input"][1]["role"], "assistant")

    async def test_reasoning_without_encrypted_content_omits_field(self):
        """encrypted_content is optional; omit it rather than send null."""
        reasoning_msg = self.adapter.create_llm_specific_message(
            {"type": "reasoning", "id": "rs_2", "summary": []}
        )
        context = LLMContext(messages=[reasoning_msg])
        params = await self.adapter.get_llm_invocation_params(context)

        self.assertEqual(params["input"][0]["type"], "reasoning")
        self.assertEqual(params["input"][0]["id"], "rs_2")
        self.assertNotIn("encrypted_content", params["input"][0])

    def test_id_for_llm_specific_messages(self):
        """Adapter identifier is 'openai_responses'."""
        self.assertEqual(self.adapter.id_for_llm_specific_messages, "openai_responses")

    async def test_system_instruction_with_messages_sets_instructions(self):
        """When system_instruction is provided and input is non-empty, sets instructions."""
        messages: list[LLMStandardMessage] = [
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(
            context, system_instruction="Be helpful."
        )

        self.assertEqual(params["instructions"], "Be helpful.")
        self.assertEqual(len(params["input"]), 1)
        self.assertEqual(params["input"][0]["role"], "user")

    async def test_system_instruction_with_empty_input_becomes_developer_message(self):
        """When system_instruction is provided but input is empty, it becomes a developer message."""
        context = LLMContext(messages=[])
        params = await self.adapter.get_llm_invocation_params(
            context, system_instruction="Be helpful."
        )

        self.assertNotIn("instructions", params)
        self.assertEqual(len(params["input"]), 1)
        self.assertEqual(params["input"][0]["role"], "developer")
        self.assertEqual(params["input"][0]["content"], "Be helpful.")

    async def test_no_system_instruction_omits_instructions(self):
        """When no system_instruction is provided, instructions key is absent."""
        context = LLMContext(messages=[{"role": "user", "content": "Hi"}])
        params = await self.adapter.get_llm_invocation_params(context)

        self.assertNotIn("instructions", params)


class TestOpenAIRealtimeGetLLMInvocationParams(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.adapter = OpenAIRealtimeLLMAdapter()

    async def test_system_message_extracted_as_instruction(self):
        """Initial system message is extracted as system_instruction."""
        messages: list[LLMStandardMessage] = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(context)

        self.assertEqual(params["system_instruction"], "You are helpful.")
        self.assertEqual(len(params["messages"]), 1)

    async def test_developer_message_becomes_a_system_item(self):
        """A developer message opening the context is an item, not the system instruction."""
        messages: list[LLMStandardMessage] = [
            {"role": "developer", "content": "Extra context."},
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(context)

        self.assertIsNone(params["system_instruction"])
        self.assertEqual([item.role for item in params["messages"]], ["system", "user"])

    async def test_subsequent_developer_message_becomes_a_system_item(self):
        """A developer message after the system instruction is a system item."""
        messages: list[LLMStandardMessage] = [
            {"role": "system", "content": "You are helpful."},
            {"role": "developer", "content": "Extra context."},
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(context)

        self.assertEqual(params["system_instruction"], "You are helpful.")
        self.assertEqual([item.role for item in params["messages"]], ["system"])

    async def test_empty_messages(self):
        """Empty messages list returns empty."""
        context = LLMContext(messages=[])
        params = await self.adapter.get_llm_invocation_params(context)

        self.assertEqual(params["messages"], [])
        self.assertIsNone(params["system_instruction"])

    async def test_both_system_instruction_and_system_message_warns(self):
        """system_instruction + initial system message warns and uses system_instruction."""
        messages: list[LLMStandardMessage] = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)

        with patch("pipecat.adapters.llm.base_llm_adapter.logger") as mock_logger:
            params = await self.adapter.get_llm_invocation_params(
                context, system_instruction="Be concise."
            )
            mock_logger.warning.assert_called_once()

        self.assertEqual(params["system_instruction"], "Be concise.")

    async def test_both_system_instruction_and_developer_message_no_warning(self):
        """system_instruction + initial developer message: no warning."""
        messages: list[LLMStandardMessage] = [
            {"role": "developer", "content": "Extra context."},
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)

        with patch("pipecat.adapters.llm.base_llm_adapter.logger") as mock_logger:
            params = await self.adapter.get_llm_invocation_params(
                context, system_instruction="Be concise."
            )
            mock_logger.warning.assert_not_called()

        self.assertEqual(params["system_instruction"], "Be concise.")

    async def test_system_instruction_only(self):
        """system_instruction without context system message returns system_instruction."""
        messages: list[LLMStandardMessage] = [
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(
            context, system_instruction="Be concise."
        )

        self.assertEqual(params["system_instruction"], "Be concise.")


class TestRealtimeSetUpItemPerMessage(unittest.IsolatedAsyncioTestCase):
    """An adapter sets a conversation up with an item for each message."""

    # Each adapter, with the content type of an assistant item's text.
    adapters = {
        OpenAIRealtimeLLMAdapter: "output_text",
        InworldRealtimeLLMAdapter: "output_text",
        AzureVoiceLiveLLMAdapter: "text",
        GrokRealtimeLLMAdapter: "output_text",
    }
    # The adapters that make a "user" item for a system or a developer message. With a
    # Gemini model, Inworld fails on a conversation that holds only "system" items, and
    # Grok doesn't answer a "system" item that a conversation ends on.
    system_messages_as_user = (InworldRealtimeLLMAdapter, GrokRealtimeLLMAdapter)

    async def test_each_message_gets_an_item_in_the_role_the_adapter_gives_it(self):
        for cls in self.adapters:
            with self.subTest(adapter=cls.__name__):
                system_role = "user" if cls in self.system_messages_as_user else "system"
                messages: list[LLMStandardMessage] = [
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "Hi there."},
                    {"role": "system", "content": "The caller is a Platinum member."},
                    {"role": "developer", "content": "Keep it short."},
                ]
                params = await cls().get_llm_invocation_params(LLMContext(messages=messages))

                items = params["messages"]
                self.assertEqual(
                    [(item.type, item.role, item.content[0].text) for item in items],
                    [
                        ("message", "user", "Hello"),
                        ("message", "assistant", "Hi there."),
                        ("message", system_role, "The caller is a Platinum member."),
                        ("message", system_role, "Keep it short."),
                    ],
                )
                self.assertEqual(
                    [item.content[0].type for item in items],
                    ["input_text", self.adapters[cls], "input_text", "input_text"],
                )
                for item_message, message in zip(params["item_messages"], messages, strict=True):
                    self.assertIs(item_message, message)

    async def test_a_function_call_and_its_result_get_an_item_each(self):
        for cls in self.adapters:
            with self.subTest(adapter=cls.__name__):
                call: LLMStandardMessage = {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city": "Lisbon"}'},
                        }
                    ],
                }
                result: LLMStandardMessage = {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "content": "sunny",
                }
                params = await cls().get_llm_invocation_params(
                    LLMContext(messages=[{"role": "user", "content": "Weather?"}, call, result])
                )

                _, call_item, output_item = params["messages"]
                self.assertEqual(
                    (call_item.type, call_item.call_id, call_item.name, call_item.arguments),
                    ("function_call", "call_1", "get_weather", '{"city": "Lisbon"}'),
                )
                self.assertEqual(
                    (output_item.type, output_item.call_id, output_item.output),
                    ("function_call_output", "call_1", "sunny"),
                )
                self.assertIs(params["item_messages"][1], call)
                self.assertIs(params["item_messages"][2], result)

    async def test_a_function_call_with_no_result_yet_gets_no_output_item(self):
        for cls in self.adapters:
            with self.subTest(adapter=cls.__name__):
                messages: list[LLMStandardMessage] = [
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": "{}"},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_1", "content": "IN_PROGRESS"},
                ]
                params = await cls().get_llm_invocation_params(LLMContext(messages=messages))

                self.assertEqual([item.type for item in params["messages"]], ["function_call"])

    async def test_a_message_with_no_text_gets_no_item(self):
        for cls in self.adapters:
            with self.subTest(adapter=cls.__name__):
                adapter = cls()
                messages = [
                    {"role": "assistant", "content": ""},
                    adapter.create_llm_specific_message({"anything": "opaque"}),
                    {"role": "user", "content": "Hello"},
                ]
                params = await adapter.get_llm_invocation_params(LLMContext(messages=messages))

                self.assertEqual([item.role for item in params["messages"]], ["user"])


class TestGrokRealtimeGetLLMInvocationParams(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.adapter = GrokRealtimeLLMAdapter()

    async def test_system_message_extracted_as_instruction(self):
        """Initial system message is extracted as system_instruction."""
        messages: list[LLMStandardMessage] = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(context)

        self.assertEqual(params["system_instruction"], "You are helpful.")
        self.assertEqual(len(params["messages"]), 1)

    async def test_developer_message_becomes_a_user_item(self):
        """A developer message opening the context is an item, not the system instruction."""
        messages: list[LLMStandardMessage] = [
            {"role": "developer", "content": "Extra context."},
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(context)

        self.assertIsNone(params["system_instruction"])
        self.assertEqual([item.role for item in params["messages"]], ["user", "user"])

    async def test_subsequent_developer_message_becomes_a_user_item(self):
        """A developer message after the system instruction is a user item."""
        messages: list[LLMStandardMessage] = [
            {"role": "system", "content": "You are helpful."},
            {"role": "developer", "content": "Extra context."},
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(context)

        self.assertEqual(params["system_instruction"], "You are helpful.")
        self.assertEqual([item.role for item in params["messages"]], ["user"])

    async def test_empty_messages(self):
        """Empty messages list returns empty."""
        context = LLMContext(messages=[])
        params = await self.adapter.get_llm_invocation_params(context)

        self.assertEqual(params["messages"], [])
        self.assertIsNone(params["system_instruction"])

    async def test_both_system_instruction_and_system_message_warns(self):
        """system_instruction + initial system message warns and uses system_instruction."""
        messages: list[LLMStandardMessage] = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)

        with patch("pipecat.adapters.llm.base_llm_adapter.logger") as mock_logger:
            params = await self.adapter.get_llm_invocation_params(
                context, system_instruction="Be concise."
            )
            mock_logger.warning.assert_called_once()

        self.assertEqual(params["system_instruction"], "Be concise.")

    async def test_both_system_instruction_and_developer_message_no_warning(self):
        """system_instruction + initial developer message: no warning."""
        messages: list[LLMStandardMessage] = [
            {"role": "developer", "content": "Extra context."},
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)

        with patch("pipecat.adapters.llm.base_llm_adapter.logger") as mock_logger:
            params = await self.adapter.get_llm_invocation_params(
                context, system_instruction="Be concise."
            )
            mock_logger.warning.assert_not_called()

        self.assertEqual(params["system_instruction"], "Be concise.")

    async def test_system_instruction_only(self):
        """system_instruction without context system message returns system_instruction."""
        messages: list[LLMStandardMessage] = [
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(
            context, system_instruction="Be concise."
        )

        self.assertEqual(params["system_instruction"], "Be concise.")


class TestAWSNovaSonicGetLLMInvocationParams(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.adapter = AWSNovaSonicLLMAdapter()

    async def test_system_message_extracted_as_instruction(self):
        """Initial system message is extracted as system_instruction."""
        messages: list[LLMStandardMessage] = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(context)

        self.assertEqual(params["system_instruction"], "You are helpful.")
        self.assertEqual(len(params["messages"]), 1)

    async def test_developer_message_becomes_user(self):
        """Developer message is converted to user, not extracted as system instruction."""
        messages: list[LLMStandardMessage] = [
            {"role": "developer", "content": "Extra context."},
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(context)

        self.assertIsNone(params["system_instruction"])
        # Both messages should be present (developer as user, plus the real user)
        self.assertEqual(len(params["messages"]), 2)

    async def test_subsequent_developer_message_becomes_user(self):
        """Non-initial developer message is converted to user."""
        messages: list[LLMStandardMessage] = [
            {"role": "system", "content": "You are helpful."},
            {"role": "developer", "content": "Extra context."},
            {"role": "assistant", "content": "Hi"},
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(context)

        self.assertEqual(params["system_instruction"], "You are helpful.")
        # Developer becomes user, plus assistant
        self.assertEqual(len(params["messages"]), 2)

    async def test_both_system_instruction_and_system_message_warns(self):
        """system_instruction + initial system message warns and uses system_instruction."""
        messages: list[LLMStandardMessage] = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)

        with patch("pipecat.adapters.llm.base_llm_adapter.logger") as mock_logger:
            params = await self.adapter.get_llm_invocation_params(
                context, system_instruction="Be concise."
            )
            mock_logger.warning.assert_called_once()

        self.assertEqual(params["system_instruction"], "Be concise.")

    async def test_both_system_instruction_and_developer_message_no_warning(self):
        """system_instruction + initial developer message: no warning, developer becomes user."""
        messages: list[LLMStandardMessage] = [
            {"role": "developer", "content": "Extra context."},
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)

        with patch("pipecat.adapters.llm.base_llm_adapter.logger") as mock_logger:
            params = await self.adapter.get_llm_invocation_params(
                context, system_instruction="Be concise."
            )
            mock_logger.warning.assert_not_called()

        self.assertEqual(params["system_instruction"], "Be concise.")

    async def test_system_instruction_only(self):
        """system_instruction without context system message returns system_instruction."""
        messages: list[LLMStandardMessage] = [
            {"role": "user", "content": "Hello"},
        ]
        context = LLMContext(messages=messages)
        params = await self.adapter.get_llm_invocation_params(
            context, system_instruction="Be concise."
        )

        self.assertEqual(params["system_instruction"], "Be concise.")


class TestInitialSystemMessage(unittest.IsolatedAsyncioTestCase):
    """How an initial context system message and ``system_instruction`` combine.

    Anthropic takes the system prompt as a separate parameter, so the context's
    initial system message is extracted from the messages. OpenAI keeps it in
    the messages.
    """

    async def _anthropic(self, messages, system_instruction=None):
        return await AnthropicLLMAdapter().get_llm_invocation_params(
            LLMContext(messages=messages),
            system_instruction=system_instruction,
            enable_prompt_caching=False,
        )

    async def _openai(self, messages, system_instruction=None):
        return await OpenAILLMAdapter().get_llm_invocation_params(
            LLMContext(messages=messages),
            system_instruction=system_instruction,
            convert_developer_to_user=False,
        )

    async def test_extract_system_message(self):
        """System message is extracted from messages[0]."""
        params = await self._anthropic(
            [
                {"role": "system", "content": "Be helpful."},
                {"role": "user", "content": "Hello"},
            ]
        )

        self.assertEqual(params["system"], "Be helpful.")
        self.assertEqual(params["messages"], [{"role": "user", "content": "Hello"}])

    async def test_extract_developer_not_extracted(self):
        """Developer message is not extracted; it is sent as user content."""
        params = await self._anthropic(
            [
                {"role": "developer", "content": "Context."},
                {"role": "user", "content": "Hello"},
            ]
        )

        self.assertIs(params["system"], ANTHROPIC_NOT_GIVEN)
        self.assertEqual(params["messages"][0]["role"], "user")
        self.assertEqual(params["messages"][0]["content"][0]["text"], "Context.")

    async def test_developer_with_system_instruction_not_extracted(self):
        """Developer message with system_instruction stays in the messages."""
        params = await self._anthropic(
            [
                {"role": "developer", "content": "Context."},
                {"role": "user", "content": "Hello"},
            ],
            system_instruction="Be helpful.",
        )

        self.assertEqual(params["system"], "Be helpful.")
        self.assertEqual(params["messages"][0]["content"][0]["text"], "Context.")

    async def test_single_system_message_becomes_user(self):
        """Single system message is converted to user instead of extracting (empty prevention)."""
        params = await self._anthropic([{"role": "system", "content": "Be helpful."}])

        self.assertIs(params["system"], ANTHROPIC_NOT_GIVEN)
        self.assertEqual(params["messages"], [{"role": "user", "content": "Be helpful."}])

    async def test_single_system_message_with_system_instruction_warns(self):
        """Single system message + system_instruction still warns even though content isn't extracted."""
        with patch("pipecat.adapters.llm.base_llm_adapter.logger") as mock_logger:
            params = await self._anthropic(
                [{"role": "system", "content": "Be helpful."}], system_instruction="Be concise."
            )
            mock_logger.warning.assert_called_once()

        self.assertEqual(params["system"], "Be concise.")
        self.assertEqual(params["messages"], [{"role": "user", "content": "Be helpful."}])

    async def test_non_system_message_ignored(self):
        """Non-system/developer first message is ignored."""
        params = await self._anthropic([{"role": "user", "content": "Hello"}])

        self.assertIs(params["system"], ANTHROPIC_NOT_GIVEN)
        self.assertEqual(params["messages"], [{"role": "user", "content": "Hello"}])

    async def test_empty_messages(self):
        """Empty messages give no system prompt."""
        params = await self._anthropic([])

        self.assertIs(params["system"], ANTHROPIC_NOT_GIVEN)
        self.assertEqual(params["messages"], [])

    async def test_resolve_both_system_discard(self):
        """A separate system prompt: system_instruction wins, warns."""
        with patch("pipecat.adapters.llm.base_llm_adapter.logger") as mock_logger:
            params = await self._anthropic(
                [
                    {"role": "system", "content": "from context"},
                    {"role": "user", "content": "Hello"},
                ],
                system_instruction="from settings",
            )
            mock_logger.warning.assert_called_once()
            self.assertIn("is not sent to the model", mock_logger.warning.call_args[0][0])

        self.assertEqual(params["system"], "from settings")

    async def test_resolve_both_system_keep(self):
        """An inline system prompt: warns but keeps both, system_instruction first."""
        with patch("pipecat.adapters.llm.base_llm_adapter.logger") as mock_logger:
            params = await self._openai(
                [
                    {"role": "system", "content": "from context"},
                    {"role": "user", "content": "Hello"},
                ],
                system_instruction="from settings",
            )
            mock_logger.warning.assert_called_once()

        self.assertEqual(
            params["messages"][:2],
            [
                {"role": "system", "content": "from settings"},
                {"role": "system", "content": "from context"},
            ],
        )

    async def test_resolve_only_system_instruction(self):
        """Only system_instruction: it is used, no warning."""
        with patch("pipecat.adapters.llm.base_llm_adapter.logger") as mock_logger:
            params = await self._anthropic(
                [{"role": "user", "content": "Hello"}], system_instruction="from settings"
            )
            mock_logger.warning.assert_not_called()

        self.assertEqual(params["system"], "from settings")

    async def test_resolve_only_context_system_discard(self):
        """Only context system, sent separately: it becomes the system prompt."""
        params = await self._anthropic(
            [
                {"role": "system", "content": "from context"},
                {"role": "user", "content": "Hello"},
            ]
        )

        self.assertEqual(params["system"], "from context")

    async def test_resolve_only_context_system_keep(self):
        """Only context system, sent inline: nothing is prepended (already in messages)."""
        params = await self._openai(
            [
                {"role": "system", "content": "from context"},
                {"role": "user", "content": "Hello"},
            ]
        )

        self.assertEqual(
            params["messages"],
            [
                {"role": "system", "content": "from context"},
                {"role": "user", "content": "Hello"},
            ],
        )


class TestTrailingUserMessageInjection(unittest.IsolatedAsyncioTestCase):
    """Model gating for the no-prefill trailing-user-message injection.

    Claude 4.6+ models reject requests whose message list ends with an
    assistant message. Injection must default to ON for any model not known
    to support prefill (so future models are covered) and stay OFF for the
    frozen legacy set that still supports prefill.
    """

    def _context(self):
        """A context ending with an assistant message."""
        return LLMContext(
            messages=[
                {"role": "user", "content": "Hold on a second."},
                {"role": "assistant", "content": "◐"},
            ]
        )

    async def _anthropic_request(self, context=None, *, service_class=None, **settings) -> list:
        """The messages an Anthropic service sends for `context`, by default `_context()`."""
        from pipecat.services.anthropic.llm import AnthropicLLMService

        service_class = service_class or AnthropicLLMService
        client = AsyncMock()
        client.beta.messages.create.return_value = MagicMock(content=[])
        service = service_class(
            api_key="test-key", client=client, settings=service_class.Settings(**settings)
        )
        await service.run_inference(context or self._context())
        return client.beta.messages.create.call_args.kwargs["messages"]

    async def _bedrock_request(self, **settings) -> list:
        """The messages a Bedrock service sends for `_context()`."""
        from pipecat.services.aws.llm import AWSBedrockLLMService

        client = AsyncMock()
        client.converse.return_value = {"output": {"message": {"content": []}}}
        session = MagicMock()
        session.create_client.return_value.__aenter__.return_value = client
        with patch("aiobotocore.session.get_session", return_value=session):
            service = AWSBedrockLLMService(
                aws_region="us-east-1", settings=AWSBedrockLLMService.Settings(**settings)
            )
        await service.run_inference(self._context())
        return client.converse.call_args.kwargs["messages"]

    async def _google_request(self, context=None, **settings) -> list:
        """The contents a Google service sends for `context`, by default `_context()`."""
        from pipecat.services.google.llm import GoogleLLMService

        client = AsyncMock()
        client.aio.models.generate_content.return_value = MagicMock(candidates=[])
        with patch("google.genai.Client", return_value=client):
            service = GoogleLLMService(
                api_key="test-key", settings=GoogleLLMService.Settings(**settings)
            )
        await service.run_inference(context or self._context())
        return client.aio.models.generate_content.call_args.kwargs["contents"]

    async def test_anthropic_no_prefill_models_inject(self):
        """Models without prefill support — including unknown future ones — inject."""
        for model in (
            "claude-sonnet-4-6",
            "claude-opus-4-6",
            "claude-opus-4-8",
            "claude-sonnet-5",  # hypothetical future model: must default to inject
        ):
            messages = await self._anthropic_request(model=model)
            self.assertEqual(messages[-1]["role"], "user", model)

    async def test_anthropic_legacy_prefill_models_do_not_inject(self):
        """Models known to support prefill are left untouched."""
        for model in (
            "claude-haiku-4-5-20251001",
            "claude-sonnet-4-5",
            "claude-opus-4-1",
            "claude-3-7-sonnet-latest",
        ):
            messages = await self._anthropic_request(model=model)
            self.assertEqual(messages[-1]["role"], "assistant", model)

    async def test_prefill_patterns_overridable_by_subclass(self):
        """Deployments with exotic model naming can override the pattern set."""
        from pipecat.services.anthropic.llm import AnthropicLLMService

        class CustomService(AnthropicLLMService):
            _PREFILL_SUPPORTED_PATTERNS = ("my-claude-proxy",)

        messages = await self._anthropic_request(
            service_class=CustomService, model="my-claude-proxy-v2"
        )
        self.assertEqual(messages[-1]["role"], "assistant")

    async def test_anthropic_invocation_params_append_trailing_user(self):
        """A trailing assistant message gets a user message appended, request-only."""
        context = self._context()
        messages = await self._anthropic_request(context, model="claude-sonnet-4-6")

        self.assertEqual(messages[-1]["role"], "user")
        self.assertEqual(messages[-1]["content"], [{"type": "text", "text": "."}])
        # The stored context is never mutated — the fix applies to the request only.
        self.assertEqual(context.messages[-1]["role"], "assistant")

    async def test_anthropic_invocation_params_untouched_when_prefill_supported(self):
        """Legacy prefill-supporting models keep the trailing assistant message."""
        messages = await self._anthropic_request(model="claude-haiku-4-5")

        self.assertEqual(messages[-1]["role"], "assistant")

    async def test_bedrock_gate_by_model(self):
        """Bedrock IDs match by substring; non-Claude models never inject."""
        cases = {
            "us.anthropic.claude-sonnet-4-6-v1:0": True,
            "anthropic.claude-opus-4-8-v1:0": True,
            "us.anthropic.claude-haiku-4-5-v1:0": False,
            "anthropic.claude-3-7-sonnet-20250219-v1:0": False,
            "amazon.nova-pro-v1:0": False,
        }
        for model, expected in cases.items():
            messages = await self._bedrock_request(model=model)
            self.assertEqual(messages[-1]["role"] == "user", expected, model)

    async def test_google_gate_by_model(self):
        """Gemini models not known to continue a trailing model turn, including future ones, inject."""
        cases = {
            "gemini-3.6-flash": True,
            "gemini-3.8-flash": True,
            "gemini-3.5-flash-lite": True,
            "gemini-flash-latest": True,
            "gemini-flash-lite-latest": True,
            "gemini-4-pro": True,  # hypothetical future model: must default to inject
            "gemini-2.0-flash": False,
            "gemini-2.5-flash": True,  # rerouted to gemini-3.5-flash-lite
            "gemini-2.5-flash-lite": False,
            "gemini-2.5-pro": True,  # rerouted to gemini-3.8-flash
            "models/gemini-2.5-pro": True,
            "gemini-3-flash-preview": False,
            "models/gemini-3-flash-preview": False,
            "gemini-3.1-pro-preview": False,
            "gemini-3.5-flash": True,
            "gemini-pro-latest": False,
        }
        for model, expected in cases.items():
            contents = await self._google_request(model=model)
            self.assertEqual(contents[-1].role == "user", expected, model)

    async def test_google_stream_params_append_trailing_user(self):
        """A trailing model turn gets a user turn appended, request-only."""
        context = self._context()
        contents = await self._google_request(context, model="gemini-3.6-flash")

        self.assertEqual(contents[-1].role, "user")
        self.assertEqual(contents[-1].parts[0].text, ".")
        self.assertEqual(context.messages[-1]["role"], "assistant")


def _context_with_system_message():
    return LLMContext(
        messages=[
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
        ]
    )


async def _invoke_with_context_system_message(adapter, system_instruction):
    if isinstance(adapter, OpenAILLMAdapter):
        return await adapter.get_llm_invocation_params(
            _context_with_system_message(),
            system_instruction=system_instruction,
            convert_developer_to_user=False,
        )
    if isinstance(adapter, AnthropicLLMAdapter):
        return await adapter.get_llm_invocation_params(
            _context_with_system_message(),
            system_instruction=system_instruction,
            enable_prompt_caching=False,
        )
    return await adapter.get_llm_invocation_params(
        _context_with_system_message(), system_instruction=system_instruction
    )


# Every adapter warns from the same line, so each runs as its own test, which
# starts from an empty record of warned sites.
@pytest.mark.asyncio
@pytest.mark.parametrize("system_instruction", [None, "Be concise."])
@pytest.mark.parametrize(
    "adapter_class",
    [
        OpenAILLMAdapter,
        OpenAIResponsesLLMAdapter,
        AnthropicLLMAdapter,
        GeminiLLMAdapter,
        GeminiLiveLLMAdapter,
        AWSBedrockLLMAdapter,
        AWSNovaSonicLLMAdapter,
        OpenAIRealtimeLLMAdapter,
        GrokRealtimeLLMAdapter,
    ],
)
async def test_every_adapter_warns_about_a_context_system_message(
    adapter_class, system_instruction
):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        await _invoke_with_context_system_message(adapter_class(), system_instruction)
    messages = [str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)]
    assert messages, "expected a DeprecationWarning"
    assert "system_instruction" in messages[0]


class TestContextSystemMessageDeprecation(unittest.IsolatedAsyncioTestCase):
    """Every adapter warns when the system prompt is carried in the context."""

    async def test_warns_once_per_adapter(self):
        adapter = OpenAILLMAdapter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            await _invoke_with_context_system_message(adapter, None)
            await _invoke_with_context_system_message(adapter, None)
        deprecations = [w for w in caught if issubclass(w.category, DeprecationWarning)]
        self.assertEqual(len(deprecations), 1)

    def test_warns_through_an_ignore_filter(self):
        """The warning reaches a bot whose interpreter ignores the category.

        Every caller is inside an LLM service, so the default
        ``ignore::DeprecationWarning`` would hide it. Run in a subprocess to get
        an interpreter whose filters ignore the category.
        """
        script = (
            "import asyncio\n"
            "from pipecat.adapters.llm.services.open_ai_adapter import OpenAILLMAdapter\n"
            "from pipecat.processors.aggregators.llm_context import LLMContext\n"
            "ctx = LLMContext(messages=["
            "{'role': 'system', 'content': 'Be helpful.'},"
            "{'role': 'user', 'content': 'hi'}])\n"
            "asyncio.run(OpenAILLMAdapter().get_llm_invocation_params("
            "ctx, system_instruction=None, convert_developer_to_user=False))\n"
        )
        result = subprocess.run(
            [sys.executable, "-W", "ignore::DeprecationWarning", "-c", script],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("is deprecated since 1.9.0", result.stderr)

    async def test_no_warning_without_a_context_system_message(self):
        context = LLMContext(messages=[{"role": "user", "content": "Hello"}])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            await OpenAILLMAdapter().get_llm_invocation_params(
                context, system_instruction="Be concise.", convert_developer_to_user=False
            )
        self.assertFalse([w for w in caught if issubclass(w.category, DeprecationWarning)])


class TestSyncGetLLMInvocationParamsOverride(unittest.TestCase):
    def test_sync_override_warns_at_class_definition(self):
        """The warning survives the default DeprecationWarning filter and names the subclass's file."""
        with warnings.catch_warnings(record=True) as caught:
            # Python's default filter for a module other than __main__.
            warnings.simplefilter("ignore", DeprecationWarning)

            class SyncAdapter(OpenAILLMAdapter):
                def get_llm_invocation_params(self, context, **kwargs):  # type: ignore[override]
                    return {}

        self.assertEqual(len(caught), 1)
        self.assertIs(caught[0].category, DeprecationWarning)
        self.assertIn("SyncAdapter", str(caught[0].message))
        self.assertEqual(caught[0].filename, __file__)

    def test_async_override_does_not_warn(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")

            class AsyncAdapter(OpenAILLMAdapter):
                async def get_llm_invocation_params(self, context, **kwargs):  # type: ignore[override]
                    return await super().get_llm_invocation_params(context, **kwargs)

        self.assertEqual(caught, [])


if __name__ == "__main__":
    unittest.main()
