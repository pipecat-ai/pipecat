#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Meta Muse Realtime Voice LLM adapter for Pipecat."""

from typing import Any, TypedDict, cast

from loguru import logger

from pipecat.adapters.llm.base_llm_adapter import BaseLLMAdapter
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.processors.aggregators import async_tool_messages
from pipecat.processors.aggregators.llm_context import (
    LLMContext,
    LLMStandardMessage,
    standard_message_text,
)
from pipecat.services.meta.realtime import events


class MetaRealtimeLLMInvocationParams(TypedDict):
    """Session configuration derived from a universal ``LLMContext``.

    Parameters:
        system_instruction: Instructions for the voice model, or ``None``.
        preseeded_history: The context's text turns, oldest first.
        tools: Function tools in the server's format, for the delegation backend.
    """

    system_instruction: str | None
    preseeded_history: list[events.HistoryEntry]
    tools: list[dict[str, Any]]


class MetaRealtimeLLMAdapter(BaseLLMAdapter[MetaRealtimeLLMInvocationParams]):
    """Converts a universal ``LLMContext`` into a Muse Realtime Voice session configuration.

    A Muse Realtime Voice session starts with instructions and a text-only
    conversation history; its functions belong to the delegation backend, in
    the server's tool format.
    """

    def __init__(self):
        """Initialize the adapter."""
        super().__init__()
        self._warned_history_trimmed = False

    @property
    def id_for_llm_specific_messages(self) -> str:
        """Get the identifier used in LLMSpecificMessage instances for Muse Realtime Voice."""
        return "meta-realtime"

    async def get_llm_invocation_params(
        self,
        context: LLMContext,
        *,
        system_instruction: str | None = None,
        service_tools: Any = None,
    ) -> MetaRealtimeLLMInvocationParams:
        """Derive a session configuration from a universal LLM context.

        A leading ``system`` message becomes the instructions, unless
        ``system_instruction`` is set. The other text messages become the
        preseeded history: ``system`` and ``developer`` messages as developer
        turns, and user and assistant messages as theirs. Function calls,
        their results and async-tool progress messages are left out, and only
        the most recent turns that fit the session's history limit are kept.

        Args:
            context: The LLM context containing messages, tools, etc.
            system_instruction: System instruction from the service settings.
            service_tools: The service's init-provided tools, as
                ``_service_tools()`` returns them, or ``None``.

        Returns:
            The session configuration values.
        """
        # LLMSpecificMessages are opaque provider payloads with no place in a
        # text-only history.
        messages = [
            cast(LLMStandardMessage, m) for m in self.get_messages(context) if isinstance(m, dict)
        ]

        system_from_context = None
        if messages and messages[0].get("role") == "system":
            self._warn_context_system_message()
            system_from_context = standard_message_text(messages.pop(0)) or None
        instructions = self._resolve_system_instruction(
            system_from_context, system_instruction, discard_context_system=True
        )

        return {
            "system_instruction": instructions,
            "preseeded_history": self._to_history(messages),
            "tools": self._realtime_session_tools(context.tools, service_tools) or [],
        }

    def get_messages_for_logging(self, context: LLMContext) -> list[dict[str, Any]]:
        """Get messages from a universal LLM context in a format ready for logging.

        Binary data (images, audio) is replaced with short placeholders.

        Args:
            context: The LLM context containing messages.

        Returns:
            List of messages in a format ready for logging.
        """
        return cast(list[dict[str, Any]], self.get_messages(context, truncate_large_values=True))

    def to_provider_tools_format(self, tools_schema: ToolsSchema) -> list[dict[str, Any]]:
        """Convert tool schemas to the server's function format.

        The parameter schemas go as given: Meta's Model API, where the
        delegation backend runs, validates them.

        Args:
            tools_schema: The tools schema containing functions to convert.

        Returns:
            List of function definitions.
        """
        return [self._to_muse_function(function) for function in tools_schema.standard_tools]

    @staticmethod
    def _to_muse_function(function: FunctionSchema) -> dict[str, Any]:
        tool: dict[str, Any] = {"type": "function", "name": function.name}
        if function.description:
            tool["description"] = function.description
        if function.properties:
            parameters: dict[str, Any] = {"type": "object", "properties": function.properties}
            if function.required:
                parameters["required"] = function.required
            tool["parameters"] = parameters
        return tool

    def _to_history(self, messages: list[LLMStandardMessage]) -> list[events.HistoryEntry]:
        history: list[events.HistoryEntry] = []
        for message in messages:
            role = message.get("role")
            if role == "tool" or message.get("tool_calls"):
                continue
            if async_tool_messages.parse_message(message) is not None:
                continue
            text = standard_message_text(message)
            if not text:
                continue
            if role in ("system", "developer"):
                history.append(events.HistoryEntry(role="developer", text=text))
            elif role == "user":
                history.append(events.HistoryEntry(role="user", text=text))
            elif role == "assistant":
                history.append(events.HistoryEntry(role="assistant", text=text))
        return self._trim_history(history)

    def _trim_history(self, history: list[events.HistoryEntry]) -> list[events.HistoryEntry]:
        """Keep the most recent turns that fit the session's history limit."""
        kept: list[events.HistoryEntry] = []
        total = 0
        for entry in reversed(history):
            total += len(entry.text)
            if total > events.MAX_HISTORY_CHARS:
                break
            kept.append(entry)
        if len(kept) < len(history) and not self._warned_history_trimmed:
            self._warned_history_trimmed = True
            logger.warning(
                f"The context's turns hold more than the {events.MAX_HISTORY_CHARS} characters "
                "of history a Muse Realtime Voice session starts with; keeping the most recent."
            )
        kept.reverse()
        return kept
