#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Soniox Omnio LLM adapter: turns a Pipecat context into an Omnio ``create``."""

import json
from typing import Any, TypedDict, cast

from loguru import logger

from pipecat.adapters.llm.base_llm_adapter import BaseLLMAdapter
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.adapters.llm.services.open_ai_responses_adapter import OpenAIResponsesLLMAdapter
from pipecat.processors.aggregators import async_tool_messages
from pipecat.processors.aggregators.llm_context import (
    LLMContext,
    LLMContextMessage,
    LLMSpecificMessage,
)

MAX_HISTORY_ITEMS = 500
MAX_HISTORY_CHARS = 50_000

# The fields of a history item that count toward MAX_HISTORY_CHARS.
_HISTORY_TEXT_FIELDS = ("text", "content", "arguments", "output")

_FUNCTION_TOOL_FIELDS = ("type", "name", "description", "parameters")


class SonioxOmnioLLMInvocationParams(TypedDict):
    """The parts of ``create`` that come from the context.

    Parameters:
        instructions: The leading system message.
        history: The rest of the conversation, in Omnio's transcript form.
        tools: Function tool definitions.
    """

    instructions: str | None
    history: list[dict[str, Any]]
    tools: list[dict[str, Any]]


class SonioxOmnioLLMAdapter(BaseLLMAdapter[SonioxOmnioLLMInvocationParams]):
    """Converts Pipecat contexts and tools to Omnio's formats."""

    def __init__(self):
        """Initialize the adapter."""
        super().__init__()
        self._responses_adapter = OpenAIResponsesLLMAdapter()
        self._warned_history_truncated = False

    @property
    def id_for_llm_specific_messages(self) -> str:
        """Identifier for Omnio-specific messages in a context."""
        return "soniox-omnio"

    async def get_llm_invocation_params(
        self, context: LLMContext, *, system_instruction: str | None = None
    ) -> SonioxOmnioLLMInvocationParams:
        """Split the context into instructions, history and tools.

        A leading ``system`` message becomes the instructions
        (``system_instruction`` from the service settings wins if both are
        set). The remaining messages become the history, and an Omnio-specific
        message goes into it as is, as one history item.

        Args:
            context: The LLM context containing messages and tools.
            system_instruction: System instruction from the service settings.

        Returns:
            The instructions, history and tools for ``create``.
        """
        messages = self.get_messages(context)

        system_from_context = None
        first = messages[0] if messages else None
        if isinstance(first, dict) and first.get("role") == "system":
            system_from_context = self._text_content(cast(dict[str, Any], first))
            messages = messages[1:]
        instructions = self._resolve_system_instruction(
            system_from_context, system_instruction, discard_context_system=True
        )

        return {
            "instructions": instructions,
            "history": self._to_history(messages),
            # NOTE: LLMContext's tools are guaranteed to be a ToolsSchema (or NOT_GIVEN)
            "tools": self.from_standard_tools(context.tools) or [],
        }

    def get_messages_for_logging(self, context: LLMContext) -> list[dict[str, Any]]:
        """Return the context's messages for logging.

        Binary data (images, audio) is replaced with short placeholders.

        Args:
            context: The LLM context containing messages.

        Returns:
            List of messages in a format ready for logging.
        """
        return cast(list[dict[str, Any]], self.get_messages(context, truncate_large_values=True))

    def to_provider_tools_format(self, tools_schema: ToolsSchema) -> list[dict[str, Any]]:
        """Convert tools to Omnio function tool definitions.

        Only ``function`` tools are kept, with the fields Omnio's function
        tool accepts.

        Args:
            tools_schema: The tools schema containing functions to convert.

        Returns:
            List of function tool definitions.
        """
        tools = []
        for tool in self._responses_adapter.to_provider_tools_format(tools_schema):
            tool = dict(tool)
            if tool.get("type") == "function":
                tools.append({key: tool[key] for key in _FUNCTION_TOOL_FIELDS if key in tool})
        return tools

    def _to_history(self, messages: list[LLMContextMessage]) -> list[dict[str, Any]]:
        """Convert context messages to ``create.history`` items.

        Messages with no history form (images, placeholder results of tool
        calls still running, async-tool messages) are skipped. The most recent
        items within :data:`MAX_HISTORY_ITEMS` and :data:`MAX_HISTORY_CHARS`
        are kept, minus any tool result whose call was dropped.
        """
        items: list[dict[str, Any]] = []
        for message in messages:
            if isinstance(message, LLMSpecificMessage):
                items.append(message.message)
                continue
            if async_tool_messages.parse_message(message) is not None:
                continue
            message = cast(dict[str, Any], message)
            role = message.get("role")
            text = self._text_content(message)
            if role == "user" and text:
                items.append({"type": "user_input", "text": text})
            elif role == "assistant":
                if text:
                    items.append({"type": "agent_output", "text": text})
                for tool_call in message.get("tool_calls") or []:
                    items.append(
                        {
                            "type": "tool_call",
                            "call_id": tool_call["id"],
                            "name": tool_call["function"]["name"],
                            "arguments": tool_call["function"]["arguments"],
                        }
                    )
            elif role == "tool":
                items.extend(self._to_tool_result(message))
            elif role in ("system", "developer") and text:
                items.append({"type": "event", "source": "system", "content": text})
            else:
                logger.debug(f"Skipping context message with no history form: role={role!r}")

        kept: list[dict[str, Any]] = []
        chars = 0
        for item in reversed(items):
            chars += sum(len(item.get(field) or "") for field in _HISTORY_TEXT_FIELDS)
            if len(kept) == MAX_HISTORY_ITEMS or chars > MAX_HISTORY_CHARS:
                break
            kept.append(item)
        kept.reverse()

        if len(kept) < len(items):
            call_ids = {item["call_id"] for item in kept if item.get("type") == "tool_call"}
            kept = [
                item
                for item in kept
                if item.get("type") != "tool_result" or item.get("call_id") in call_ids
            ]
            if not self._warned_history_truncated:
                self._warned_history_truncated = True
                logger.warning(
                    f"Context has {len(items)} history items but Omnio accepts at most "
                    f"{MAX_HISTORY_ITEMS} items and {MAX_HISTORY_CHARS} characters; "
                    f"keeping the most recent {len(kept)}."
                )
        return kept

    @staticmethod
    def _to_tool_result(message: dict[str, Any]) -> list[dict[str, Any]]:
        """Convert a ``tool`` message to a ``tool_result`` item, or none for a running call.

        A call without a result reads to Omnio as cancelled.
        """
        content = message.get("content")
        if content == "IN_PROGRESS":
            return []
        item = {"type": "tool_result", "call_id": message.get("tool_call_id")}
        if content == "CANCELLED":
            return [{**item, "output": "", "status": "cancelled"}]
        output = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
        return [{**item, "output": output, "status": "ok"}]

    @staticmethod
    def _text_content(message: dict[str, Any]) -> str:
        """Return a message's text content, joining text parts of list content."""
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return " ".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and part.get("type") == "text" and part.get("text")
            )
        return ""
