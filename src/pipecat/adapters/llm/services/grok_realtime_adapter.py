#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Grok Realtime LLM adapter for Pipecat.

Converts Pipecat's tool schemas and context into the format required by
Grok's Voice Agent API.
"""

from dataclasses import dataclass, field
from typing import Any, TypedDict, cast

from pipecat.adapters.llm.base_llm_adapter import BaseLLMAdapter
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.processors.aggregators.llm_context import (
    LLMContext,
    LLMContextMessage,
    LLMSpecificMessage,
    standard_message_text,
)
from pipecat.services.xai.realtime import events


class GrokRealtimeLLMInvocationParams(TypedDict):
    """Context-based parameters for invoking Grok Realtime API.

    Parameters:
        system_instruction: System prompt/instructions for the session.
        messages: List of conversation items formatted for Grok Realtime.
        item_messages: For each item of ``messages``, the context message it
            was made from.
        tools: List of tool definitions (function, web_search, x_search, file_search).
    """

    system_instruction: str | None
    messages: list[events.ConversationItem]
    item_messages: list[LLMContextMessage]
    tools: list[dict[str, Any]]


class GrokRealtimeLLMAdapter(BaseLLMAdapter):
    """LLM adapter for Grok Voice Agent API.

    Converts Pipecat's universal context and tool schemas into the specific
    format required by Grok's Voice Agent Realtime API.
    """

    @property
    def id_for_llm_specific_messages(self) -> str:
        """Get the identifier used in LLMSpecificMessage instances for Grok Realtime."""
        return "grok-realtime"

    async def get_llm_invocation_params(
        self,
        context: LLMContext,
        *,
        system_instruction: str | None = None,
        service_tools: Any = None,
    ) -> GrokRealtimeLLMInvocationParams:
        """Get Grok Realtime-specific LLM invocation parameters from a universal LLM context.

        The ``tools`` returned are the set the session should carry: the
        context's own when it has any, else the init-provided ones. Built-in
        tools ride along with whichever set is in use, and are the set when
        there is neither.

        Args:
            context: The LLM context containing messages, tools, etc.
            system_instruction: Optional system instruction from service settings.
            service_tools: The service's init-provided tools, as
                ``_service_tools()`` returns them: a ``ToolsSchema`` or a
                provider-native tool list, or ``None``.

        Returns:
            Dictionary of parameters for invoking Grok's Voice Agent API.
        """
        messages = self._from_universal_context_messages(self.get_messages(context))
        effective_system = self._resolve_system_instruction(
            messages.system_instruction,
            system_instruction,
            discard_context_system=True,
        )
        return {
            "system_instruction": effective_system,
            "messages": messages.messages,
            "item_messages": messages.item_messages,
            "tools": self._realtime_session_tools(context.tools, service_tools) or [],
        }

    def get_messages_for_logging(self, context) -> list[dict[str, Any]]:
        """Get messages from context in a format safe for logging.

        Binary data (images, audio) is replaced with short placeholders.

        Args:
            context: The LLM context containing messages.

        Returns:
            List of messages with sensitive data redacted.
        """
        return cast(
            list[dict[str, Any]],
            self.get_messages(context, truncate_large_values=True),
        )

    @dataclass
    class ConvertedMessages:
        """Container for Grok-formatted messages converted from universal context."""

        messages: list[events.ConversationItem]
        system_instruction: str | None = None
        # For each item of `messages`, the context message it was made from.
        item_messages: list[LLMContextMessage] = field(default_factory=list)

    def _from_universal_context_messages(
        self, universal_context_messages: list[LLMContextMessage]
    ) -> ConvertedMessages:
        messages = list(universal_context_messages)
        system_instruction = None

        # A "system" message that opens the context becomes the session's
        # "instructions".
        first = messages[0] if messages else None
        if isinstance(first, dict) and first.get("role") == "system":
            self._warn_context_system_message()
            messages.pop(0)
            content = first.get("content")
            if isinstance(content, str):
                system_instruction = content
            elif isinstance(content, list):
                system_instruction = standard_message_text(first)

        items: list[events.ConversationItem] = []
        item_messages: list[LLMContextMessage] = []
        for message in messages:
            for item in self.to_conversation_items(message):
                items.append(item)
                item_messages.append(message)
        return self.ConvertedMessages(
            messages=items, system_instruction=system_instruction, item_messages=item_messages
        )

    def to_conversation_items(self, message: LLMContextMessage) -> list[events.ConversationItem]:
        """Convert a context message to the conversation items that carry it.

        A message's text becomes a message item (see :meth:`message_item`),
        each function call of an assistant message a ``function_call`` item,
        and a function call's result a ``function_call_output`` item. A result
        that has yet to arrive gets no item, and neither does an
        ``LLMSpecificMessage``.

        Args:
            message: The context message.

        Returns:
            The items, in the order they go into the conversation.
        """
        if isinstance(message, LLMSpecificMessage):
            return []
        msg = cast(dict[str, Any], message)
        text = standard_message_text(message)
        if msg.get("role") == "tool":
            if text == "IN_PROGRESS":
                return []
            return [
                events.ConversationItem(
                    type="function_call_output", call_id=msg["tool_call_id"], output=text
                )
            ]
        items = [self.message_item(text, msg.get("role"))] if text else []
        items.extend(
            events.ConversationItem(
                type="function_call",
                call_id=tool_call["id"],
                name=tool_call["function"]["name"],
                arguments=tool_call["function"]["arguments"],
            )
            for tool_call in msg.get("tool_calls") or []
        )
        return items

    def message_item(self, text: str, role: str | None) -> events.ConversationItem:
        """Build the message item that carries a context message's text.

        An "assistant" message keeps its role. Any other becomes a "user"
        item. The model doesn't answer a "system" item that a conversation
        ends on: when a developer message such as "Tell the user their
        package has arrived." goes in as one and a response is requested,
        the model answers the user's last turn again.

        Args:
            text: The text of the item.
            role: The role of the context message the text comes from.

        Returns:
            The message item.
        """
        item_role = "assistant" if role == "assistant" else "user"
        # An assistant message's text is output_text. Any other message's is
        # input_text.
        content_type = "output_text" if item_role == "assistant" else "input_text"
        return events.ConversationItem(
            type="message",
            role=item_role,
            content=[events.ItemContent(type=content_type, text=text)],
        )

    @staticmethod
    def _to_grok_function_format(function: FunctionSchema) -> dict[str, Any]:
        """Convert a function schema to Grok Realtime function format.

        Args:
            function: The function schema to convert.

        Returns:
            Dictionary in Grok Realtime function format.
        """
        return {
            "type": "function",
            "name": function.name,
            "description": function.description,
            "parameters": {
                "type": "object",
                "properties": function.properties,
                "required": function.required,
            },
        }

    def to_provider_tools_format(self, tools_schema: ToolsSchema) -> list[dict[str, Any]]:
        """Convert tool schemas to Grok Realtime format.

        Supports both standard function tools and Grok-specific tools
        (web_search, x_search, file_search).

        Args:
            tools_schema: The tools schema containing functions to convert.

        Returns:
            List of tool definitions in Grok Realtime format.
        """
        # Convert standard function tools
        functions_schema = tools_schema.standard_tools
        return [self._to_grok_function_format(func) for func in functions_schema]
