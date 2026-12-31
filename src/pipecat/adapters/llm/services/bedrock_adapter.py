#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""AWS Bedrock LLM adapter for Pipecat."""

import base64
import copy
import json
import re
from dataclasses import dataclass
from typing import Any, TypedDict, cast

from loguru import logger

from pipecat.adapters.llm.base_llm_adapter import BaseLLMAdapter, LLMContextConversionError
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.processors.aggregators.llm_context import (
    LLMContext,
    LLMContextMessage,
    LLMContextToolChoice,
    LLMSpecificMessage,
    LLMStandardMessage,
)

_MIME_TO_BEDROCK_FORMAT: dict[str, str] = {
    "application/pdf": "pdf",
    "text/csv": "csv",
    "application/msword": "doc",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
    "application/vnd.ms-excel": "xls",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "xlsx",
    "text/html": "html",
    "text/plain": "txt",
    "text/markdown": "md",
}

_MIME_TO_BEDROCK_IMAGE_FORMAT: dict[str, str] = {
    "image/png": "png",
    "image/jpeg": "jpeg",
    "image/gif": "gif",
    "image/webp": "webp",
}

_MIME_TO_BEDROCK_VIDEO_FORMAT: dict[str, str] = {
    "video/x-flv": "flv",
    "video/x-matroska": "mkv",
    "video/quicktime": "mov",
    "video/mpeg": "mpeg",
    "video/mp4": "mp4",
    "video/3gpp": "three_gp",
    "video/webm": "webm",
    "video/x-ms-wmv": "wmv",
}


def _bedrock_video_format(mime_type: str, filename: str | None) -> str | None:
    """Map a video MIME type to Bedrock's video format.

    ``video/mpeg`` covers both the ``mpeg`` and ``mpg`` Bedrock formats, which
    aren't distinguishable by MIME type alone, so fall back to the filename
    extension to disambiguate.
    """
    if mime_type == "video/mpeg" and filename and filename.lower().endswith(".mpg"):
        return "mpg"
    return _MIME_TO_BEDROCK_VIDEO_FORMAT.get(mime_type)


# Bedrock's API reference documents an AudioBlock content type
# (https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_AudioBlock.html),
# but in practice ConverseStream rejects it outright ("ContentBlock object
# ... must set one of the following keys: text, image, toolUse, toolResult,
# document, video, cachePoint, searchResult") regardless of model, unlike
# unsupported image/video/document blocks, which are rejected per-model with
# a specific "this model doesn't support the X content block" error. So
# audio files aren't handled as a distinct content block below; treat this
# as unsupported until the live API actually accepts it.

# Bedrock's document name only allows alphanumerics, whitespace, hyphens,
# parentheses, and square brackets, with no consecutive whitespace — notably
# no ".", so an ordinary filename like "notes.pdf" is rejected as-is.
_BEDROCK_DOCUMENT_NAME_DISALLOWED = re.compile(r"[^A-Za-z0-9\s\-()\[\]]")
_BEDROCK_DOCUMENT_NAME_WHITESPACE = re.compile(r"\s+")


def _sanitize_bedrock_document_name(name: str) -> str:
    """Rewrite `name` to satisfy Bedrock's document name restrictions."""
    sanitized = _BEDROCK_DOCUMENT_NAME_DISALLOWED.sub(" ", name)
    sanitized = _BEDROCK_DOCUMENT_NAME_WHITESPACE.sub(" ", sanitized).strip()
    return sanitized or "document"


class AWSBedrockLLMInvocationParams(TypedDict):
    """Context-based parameters for invoking AWS Bedrock's LLM API."""

    system: list[dict[str, Any]] | None  # [{"text": "system message"}]
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    tool_choice: LLMContextToolChoice


class AWSBedrockLLMAdapter(BaseLLMAdapter[AWSBedrockLLMInvocationParams]):
    """Adapter for AWS Bedrock LLM integration with Pipecat.

    Provides conversion utilities for transforming Pipecat function schemas
    into AWS Bedrock's expected tool format for function calling capabilities.
    """

    @property
    def id_for_llm_specific_messages(self) -> str:
        """Get the identifier used in LLMSpecificMessage instances for AWS Bedrock."""
        return "aws"

    async def get_llm_invocation_params(
        self,
        context: LLMContext,
        *,
        system_instruction: str | None = None,
        ensure_last_message_is_user: bool = False,
    ) -> AWSBedrockLLMInvocationParams:
        """Get AWS Bedrock-specific LLM invocation parameters from a universal LLM context.

        Args:
            context: The LLM context containing messages, tools, etc.
            system_instruction: Optional system instruction from service settings
                or ``run_inference``.
            ensure_last_message_is_user: Whether to append a minimal user message
                when the converted message list ends with an assistant message.
                Required by models without assistant-prefill support, which
                reject requests ending with an assistant message.

        Returns:
            Dictionary of parameters for invoking AWS Bedrock's LLM API.
        """
        await self.prepare_file_content(context)
        converted = self._from_universal_context_messages(
            self.get_messages(context), system_instruction=system_instruction
        )
        if ensure_last_message_is_user:
            self._ensure_last_message_is_user(converted.messages)
        effective_system = self._resolve_system_instruction(
            converted.system,
            system_instruction,
            discard_context_system=True,
        )
        return cast(
            AWSBedrockLLMInvocationParams,
            {
                "system": [{"text": effective_system}] if effective_system else None,
                "messages": converted.messages,
                # NOTE: LLMContext's tools are guaranteed to be a ToolsSchema (or NOT_GIVEN)
                "tools": self.from_standard_tools(context.tools) or [],
                # To avoid refactoring in AWSBedrockLLMService, we just pass through tool_choice.
                # Eventually (when we don't have to maintain the non-LLMContext code path) we should do
                # the conversion to Bedrock's expected format here rather than in AWSBedrockLLMService.
                "tool_choice": context.tool_choice,
            },
        )

    def get_messages_for_logging(self, context) -> list[dict[str, Any]]:
        """Get messages from a universal LLM context in a format ready for logging about AWS Bedrock.

        Removes or truncates sensitive data like image content for safe logging.

        Args:
            context: The LLM context containing messages.

        Returns:
            List of messages in a format ready for logging about AWS Bedrock.
        """
        # Get messages in Anthropic's format
        messages = self._from_universal_context_messages(self.get_messages(context)).messages

        # Sanitize messages for logging
        messages_for_logging = []
        for message in messages:
            msg = copy.deepcopy(message)
            if "content" in msg:
                if isinstance(msg["content"], list):
                    for item in msg["content"]:
                        if item.get("image"):
                            item["image"]["source"]["bytes"] = "..."
                        if item.get("document"):
                            item["document"]["source"]["bytes"] = "..."
                        if item.get("video"):
                            item["video"]["source"]["bytes"] = "..."
                        reasoning_text = item.get("reasoningContent", {}).get("reasoningText")
                        if reasoning_text and reasoning_text.get("signature"):
                            reasoning_text["signature"] = "..."
            messages_for_logging.append(msg)
        return messages_for_logging

    # Bedrock's Converse API takes raw bytes for inline content.
    prefers_raw_file_bytes = True

    def supports_file_url(self, url: str, mime_type: str) -> bool:
        """Bedrock resolves ``s3://`` URIs through AWS IAM; other URLs must be inlined."""
        return url.startswith("s3://")

    @dataclass
    class ConvertedMessages:
        """Container for Bedrock-formatted messages converted from universal context."""

        messages: list[dict[str, Any]]
        system: str | None

    def _from_universal_context_messages(
        self,
        universal_context_messages: list[LLMContextMessage],
        *,
        system_instruction: str | None = None,
    ) -> ConvertedMessages:
        system = None

        # Extract initial system message from universal messages BEFORE conversion,
        # so the helper works with standard message format (not provider-specific).
        remaining = list(universal_context_messages)
        if remaining and not isinstance(remaining[0], LLMSpecificMessage):
            system = self._extract_initial_system(remaining, system_instruction=system_instruction)

        # Convert remaining messages to Bedrock format. A conversion failure
        # (e.g. a malformed message) is wrapped so it surfaces with its
        # underlying cause.
        try:
            messages = [
                converted
                for m in remaining
                if (converted := self._from_universal_context_message(m)) is not None
            ]
        except Exception as e:
            raise LLMContextConversionError(e) from e

        # Convert any subsequent "system"/"developer"-role messages to "user"-role
        # messages, as AWS Bedrock doesn't support system or developer input messages.
        for message in messages:
            if message["role"] in ("system", "developer"):
                message["role"] = "user"

        # Merge consecutive messages with the same role.
        i = 0
        while i < len(messages) - 1:
            current_message = messages[i]
            next_message = messages[i + 1]
            if current_message["role"] == next_message["role"]:
                # Convert content to list of dictionaries if it's a string
                if isinstance(current_message["content"], str):
                    current_message["content"] = [
                        {"type": "text", "text": current_message["content"]}
                    ]
                if isinstance(next_message["content"], str):
                    next_message["content"] = [{"type": "text", "text": next_message["content"]}]
                # Concatenate the content
                current_message["content"].extend(next_message["content"])
                # Remove the next message from the list
                messages.pop(i + 1)
            else:
                i += 1

        # Avoid empty content in messages
        for message in messages:
            if isinstance(message["content"], str) and message["content"] == "":
                message["content"] = "(empty)"
            elif isinstance(message["content"], list) and len(message["content"]) == 0:
                message["content"] = [{"type": "text", "text": "(empty)"}]

        return self.ConvertedMessages(messages=messages, system=system)

    @staticmethod
    def _ensure_last_message_is_user(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Ensure the message list does not end with an assistant message.

        Models without assistant-prefill support reject requests ending with
        an assistant message. When the last message has ``role="assistant"``,
        a minimal user message is appended so that the Converse API request is
        accepted. "." represents a language-neutral no-op user turn.

        Args:
            messages: The converted message list (may be mutated in-place).

        Returns:
            The same list, possibly with an appended user message.
        """
        if messages and messages[-1]["role"] == "assistant":
            messages.append({"role": "user", "content": [{"text": "."}]})
        return messages

    def _inline_file_item(
        self, raw_bytes: bytes, filename: str | None, mime_type: str
    ) -> dict[str, Any]:
        """Build the Converse content block for an inline file's bytes."""
        image_format = _MIME_TO_BEDROCK_IMAGE_FORMAT.get(mime_type)
        if image_format is not None:
            return {"image": {"format": image_format, "source": {"bytes": raw_bytes}}}
        video_format = _bedrock_video_format(mime_type, filename)
        if video_format is not None:
            return {"video": {"format": video_format, "source": {"bytes": raw_bytes}}}
        bedrock_format = _MIME_TO_BEDROCK_FORMAT.get(mime_type)
        if bedrock_format is None:
            # Wrapped as LLMContextConversionError by the caller in
            # _from_universal_context_messages.
            raise ValueError(f"Unsupported 'file' MIME type for Bedrock: {mime_type}")
        return {
            "document": {
                "name": _sanitize_bedrock_document_name(filename or "document"),
                "format": bedrock_format,
                "source": {"bytes": raw_bytes},
            }
        }

    def _s3_file_item(self, url: str, filename: str | None, mime_type: str) -> dict[str, Any]:
        """Build the Converse content block for a file Bedrock reads from S3 itself."""
        image_format = _MIME_TO_BEDROCK_IMAGE_FORMAT.get(mime_type)
        if image_format is not None:
            return {"image": {"format": image_format, "source": {"s3Location": {"uri": url}}}}
        video_format = _bedrock_video_format(mime_type, filename)
        if video_format is not None:
            return {"video": {"format": video_format, "source": {"s3Location": {"uri": url}}}}
        bedrock_format = _MIME_TO_BEDROCK_FORMAT.get(mime_type)
        if bedrock_format is None:
            # Wrapped as LLMContextConversionError by the caller in
            # _from_universal_context_messages.
            raise ValueError(f"Unsupported MIME type for Bedrock S3 URI: {mime_type}")
        return {
            "document": {
                "name": _sanitize_bedrock_document_name(filename or "document"),
                "format": bedrock_format,
                "source": {"s3Location": {"uri": url}},
            }
        }

    def _from_universal_context_message(self, message: LLMContextMessage) -> dict[str, Any] | None:
        if isinstance(message, LLMSpecificMessage):
            return self._from_bedrock_specific_message(message)
        return self._from_standard_message(message)

    def _from_bedrock_specific_message(self, message: LLMSpecificMessage) -> dict[str, Any] | None:
        """Convert an LLMSpecificMessage to AWS Bedrock format.

        Bedrock-specific messages are either thought messages, which become
        ``reasoningContent`` blocks, or messages already in Bedrock format.

        Args:
            message: AWS Bedrock-specific message.

        Returns:
            The message in Bedrock format, or None for a thought that can't be
            passed back to the model.
        """
        # A thought becomes a standalone assistant message, which is merged into
        # the assistant response that follows it.
        if isinstance(message.message, dict) and message.message.get("type") == "thought":
            # Reasoning is passed back only with its signature, which models
            # such as Claude use to verify it.
            signature = message.message.get("signature")
            if not signature:
                return None
            return {
                "role": "assistant",
                "content": [
                    {
                        "reasoningContent": {
                            "reasoningText": {
                                "text": message.message.get("text") or "",
                                "signature": signature,
                            }
                        }
                    }
                ],
            }

        return copy.deepcopy(message.message)

    def _from_standard_message(self, message: LLMStandardMessage) -> dict[str, Any]:
        """Convert standard format message to AWS Bedrock format.

        Handles conversion of text content, tool calls, and tool results.
        Empty text content is converted to "(empty)".

        Args:
            message: Message in standard format.

        Returns:
            Message in AWS Bedrock format.

        Examples:
            Standard format input::

                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "123",
                            "function": {"name": "search", "arguments": '{"q": "test"}'}
                        }
                    ]
                }

            AWS Bedrock format output::

                {
                    "role": "assistant",
                    "content": [
                        {
                            "toolUse": {
                                "toolUseId": "123",
                                "name": "search",
                                "input": {"q": "test"}
                            }
                        }
                    ]
                }
        """
        # ChatCompletionMessageParam (input) and the dict shape Bedrock expects
        # are different — work with the deepcopied message as a plain dict for
        # the transformations below.
        msg = cast(dict[str, Any], copy.deepcopy(message))
        if msg["role"] == "tool":
            # Try to parse the content as JSON if it looks like JSON
            try:
                if msg["content"].strip().startswith("{") and msg["content"].strip().endswith("}"):
                    content_json = json.loads(msg["content"])
                    tool_result_content = [{"json": content_json}]
                else:
                    tool_result_content = [{"text": msg["content"]}]
            except (json.JSONDecodeError, ValueError, AttributeError):
                tool_result_content = [{"text": msg["content"]}]

            return {
                "role": "user",
                "content": [
                    {
                        "toolResult": {
                            "toolUseId": msg["tool_call_id"],
                            "content": tool_result_content,
                        },
                    },
                ],
            }

        # Convert content (text/media) and/or tool calls
        has_tool_calls = bool(msg.get("tool_calls"))
        role = "assistant" if has_tool_calls else msg["role"]
        new_content: list[dict[str, Any]] | None = None

        content = msg.get("content")
        if isinstance(content, str):
            if content != "":
                new_content = [{"text": content}]
            elif not has_tool_calls:
                new_content = [{"text": "(empty)"}]
            else:
                new_content = []
        elif isinstance(content, list):
            new_content = []
            for item in content:
                # fix empty text
                if item.get("type", "") == "text":
                    if item["text"] != "" or not has_tool_calls:
                        text_content = item["text"] if item["text"] != "" else "(empty)"
                        new_content.append({"text": text_content})
                # handle image_url -> image conversion
                if item["type"] == "image_url":
                    if item["image_url"]["url"].startswith("data:"):
                        # Extract format from data URL (format: "data:image/jpeg;base64,...")
                        url = item["image_url"]["url"]
                        mime_type = url.split(":")[1].split(";")[0]
                        # Bedrock expects format like "jpeg", "png" etc., not "image/jpeg"
                        image_format = mime_type.split("/")[1]
                        new_item = {
                            "image": {
                                "format": image_format,
                                "source": {"bytes": base64.b64decode(url.split(",")[1])},
                            }
                        }
                        new_content.append(new_item)
                    else:
                        url = item["image_url"]["url"]
                        logger.warning(f"Unsupported 'image_url': {url}")
                elif item["type"] == "file_base64":
                    f_data = item["file"]
                    new_content.append(
                        self._inline_file_item(
                            self.decoded_file_bytes(f_data),
                            f_data["filename"],
                            f_data["mime_type"],
                        )
                    )
                elif item["type"] == "file_url":
                    f_data = item["file"]
                    # Raises for a URL the provider can't consume with nothing
                    # resolved (wrapped as LLMContextConversionError by the
                    # caller in _from_universal_context_messages).
                    resolved = self.inlined_file_content(f_data)
                    if resolved is None:
                        # Pass-through: supports_file_url admits only s3:// URIs.
                        new_content.append(
                            self._s3_file_item(
                                f_data["url"], f_data.get("filename"), f_data["mime_type"]
                            )
                        )
                    else:
                        # Raw-bytes adapters always cache the decoded form.
                        new_content.append(
                            self._inline_file_item(
                                cast(bytes, resolved),
                                f_data.get("filename"),
                                f_data["mime_type"],
                            )
                        )
            # In the case where there's a single image, document, or video in
            # the list (like what would result from a UserImageRawFrame),
            # ensure it comes before text
            for key in ("image", "document", "video"):
                media_indices = [i for i, item in enumerate(new_content) if key in item]
                text_indices = [i for i, item in enumerate(new_content) if "text" in item]
                if len(media_indices) == 1 and text_indices:
                    media_idx = media_indices[0]
                    first_txt_idx = text_indices[0]
                    if media_idx > first_txt_idx:
                        # Move the media item before the first text
                        media_item = new_content.pop(media_idx)
                        new_content.insert(first_txt_idx, media_item)
        if has_tool_calls:
            if new_content is None:
                new_content = []
            for tool_call in msg["tool_calls"]:
                function = tool_call["function"]
                arguments = json.loads(function["arguments"])
                new_tool_use = {
                    "toolUse": {
                        "toolUseId": tool_call["id"],
                        "name": function["name"],
                        "input": arguments,
                    }
                }
                new_content.append(new_tool_use)
            return {"role": role, "content": new_content}

        if new_content is not None:
            return {"role": role, "content": new_content}

        return msg

    @staticmethod
    def _to_bedrock_function_format(function: FunctionSchema) -> dict[str, Any]:
        """Convert a function schema to Bedrock's tool format.

        Args:
            function: The function schema to convert.

        Returns:
            Dictionary formatted for Bedrock's tool specification.
        """
        return {
            "toolSpec": {
                "name": function.name,
                "description": function.description,
                "inputSchema": {
                    "json": {
                        "type": "object",
                        "properties": function.properties,
                        "required": function.required,
                    },
                },
            }
        }

    def to_provider_tools_format(self, tools_schema: ToolsSchema) -> list[dict[str, Any]]:
        """Convert function schemas to Bedrock's function-calling format.

        Args:
            tools_schema: The tools schema containing functions to convert.

        Returns:
            List of Bedrock formatted function call definitions.
        """
        functions_schema = tools_schema.standard_tools
        return [self._to_bedrock_function_format(func) for func in functions_schema]
