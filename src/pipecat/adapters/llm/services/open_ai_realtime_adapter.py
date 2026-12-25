#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""OpenAI Realtime LLM adapter for Pipecat."""

from dataclasses import dataclass, field
from typing import Any, TypedDict, cast

from pipecat.adapters.llm.base_llm_adapter import BaseLLMAdapter
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import AdapterType, ToolsSchema
from pipecat.processors.aggregators.llm_context import (
    LLMContext,
    LLMContextMessage,
    LLMSpecificMessage,
    standard_message_text,
)
from pipecat.services.openai.realtime import events


class OpenAIRealtimeLLMInvocationParams(TypedDict):
    """Context-based parameters for invoking OpenAI Realtime API.

    This is a placeholder until support for universal LLMContext machinery is added for OpenAI Realtime.
    """

    system_instruction: str | None
    messages: list[events.ConversationItem]
    # For each item of `messages`, the context message it was made from.
    item_messages: list[LLMContextMessage]
    tools: list[dict[str, Any]]


class OpenAIRealtimeLLMAdapter(BaseLLMAdapter):
    """LLM adapter for OpenAI Realtime API function calling.

    Converts Pipecat's tool schemas into the specific format required by
    OpenAI's Realtime API for function calling capabilities.
    """

    @property
    def id_for_llm_specific_messages(self) -> str:
        """Get the identifier used in LLMSpecificMessage instances for OpenAI Realtime."""
        return "openai-realtime"

    async def get_llm_invocation_params(
        self,
        context: LLMContext,
        *,
        system_instruction: str | None = None,
        service_tools: Any = None,
    ) -> OpenAIRealtimeLLMInvocationParams:
        """Get OpenAI Realtime-specific LLM invocation parameters from a universal LLM context.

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
            Dictionary of parameters for invoking OpenAI Realtime's API.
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
        """Get messages from a universal LLM context in a format ready for logging about OpenAI Realtime.

        Binary data (images, audio) is replaced with short placeholders.

        This is a placeholder until support for universal LLMContext machinery is added for OpenAI Realtime.

        Args:
            context: The LLM context containing messages.

        Returns:
            List of messages in a format ready for logging about OpenAI Realtime.
        """
        return cast(list[dict[str, Any]], self.get_messages(context, truncate_large_values=True))

    @dataclass
    class ConvertedMessages:
        """Container for OpenAI-formatted messages converted from universal context."""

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
        """Build the message item that carries text in a context message's role.

        A "user" or an "assistant" message keeps its role. Any other becomes a
        "system" item, since the API has no "developer" item.

        Args:
            text: The text of the item.
            role: The role of the context message the text comes from.

        Returns:
            The message item.
        """
        item_role = role if role in ("user", "assistant") else "system"
        # An assistant message's text is output_text. Any other message's is
        # input_text.
        content_type = "output_text" if item_role == "assistant" else "input_text"
        return events.ConversationItem(
            type="message",
            role=item_role,  # type: ignore[arg-type]
            content=[events.ItemContent(type=content_type, text=text)],
        )

    @staticmethod
    def _to_openai_realtime_function_format(function: FunctionSchema) -> dict[str, Any]:
        """Convert a function schema to OpenAI Realtime format.

        Args:
            function: The function schema to convert.

        Returns:
            Dictionary in OpenAI Realtime function format.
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
        """Convert tool schemas to OpenAI Realtime function-calling format.

        Args:
            tools_schema: The tools schema containing functions to convert.

        Returns:
            List of function definitions in OpenAI Realtime format.
        """
        functions_schema = tools_schema.standard_tools
        formatted_standard_tools = [
            self._to_openai_realtime_function_format(func) for func in functions_schema
        ]
        custom_openai_tools = []
        if tools_schema.custom_tools:
            custom_openai_tools = tools_schema.custom_tools.get(AdapterType.OPENAI, [])
        return formatted_standard_tools + custom_openai_tools
