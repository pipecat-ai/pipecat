#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Universal LLM context management for LLM services in Pipecat.

Context contents are represented in a universal format (based on OpenAI)
that supports a union of known Pipecat LLM service functionality.

Whenever an LLM service needs to access context, it does a just-in-time
translation from this universal context into whatever format it needs, using a
service-specific adapter.
"""

import asyncio
import base64
import copy
from collections.abc import Callable
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    TypeAlias,
    cast,
    overload,
)

from loguru import logger

from pipecat.adapters.llm.schemas.direct_function import DirectFunction
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.audio.utils import pcm_to_wav
from pipecat.frames.frames import AudioRawFrame, FileSourceType
from pipecat.utils.image import encode_image

# The sentinel is part of LLMContext's public surface — tools and tool_choice
# default to it — so it is re-exported here for callers. The redundant aliases
# mark that intent; a plain import would look unused and be stripped.
from pipecat.utils.types import NOT_GIVEN as NOT_GIVEN
from pipecat.utils.types import NotGiven as NotGiven
from pipecat.utils.types import is_given as is_given

# "Re-export" types from OpenAI that we're using as universal context types.
# NOTE: these are aliased to OpenAI's for type checking, but callers should
# treat them as LLMContext's own types — independent definitions that happen to
# coincide with OpenAI's as an implementation detail. If universal context types
# need to someday diverge from OpenAI's, we should consider managing our own
# definitions (but with care, since OpenAI's types are somewhat of a standard
# and we want to continue supporting them). In the meantime, code at the
# LLMContext/OpenAI boundary should use explicit casts rather than rely on
# the aliasing.
#
# The aliases resolve under type checking only. Every LLM service reaches this
# module, so importing the OpenAI SDK here would put its load on the startup
# path of pipelines that never talk to OpenAI. At runtime both are structurally
# dicts or strings, which is all the annotations need them to be.
if TYPE_CHECKING:
    from pipecat.processors.aggregators.llm_context_realtime_patch import LLMContextRealtimePatch

if TYPE_CHECKING:
    from openai.types.chat import (
        ChatCompletionMessageParam,
        ChatCompletionToolChoiceOptionParam,
    )

    LLMStandardMessage: TypeAlias = ChatCompletionMessageParam
    LLMContextToolChoice: TypeAlias = ChatCompletionToolChoiceOptionParam
else:
    LLMStandardMessage: TypeAlias = Any
    LLMContextToolChoice: TypeAlias = Any


@dataclass
class LLMSpecificMessage:
    """A container for a context message that is specific to a particular LLM service.

    Enables the use of service-specific message types while maintaining
    compatibility with the universal LLM context format.
    """

    llm: str
    message: Any


LLMContextMessage: TypeAlias = LLMStandardMessage | LLMSpecificMessage


def standard_message_text(message: LLMContextMessage) -> str:
    """Return the text of a standard context message, joining the text parts of list content.

    Args:
        message: A context message.

    Returns:
        The text, or ``""`` for a message in a service's own format or one
        that carries no text.
    """
    if isinstance(message, LLMSpecificMessage):
        return ""
    content = message.get("content")  # type: ignore[attr-defined]
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text" and part.get("text")
        )
    return ""


class LLMContext:
    """Manages conversation context for LLM interactions.

    Handles message history, tool definitions, tool choices, and multimedia
    content for LLM conversations. Provides methods for message manipulation,
    and content formatting.
    """

    def __init__(
        self,
        messages: list[LLMContextMessage] | None = None,
        tools: ToolsSchema | list[FunctionSchema | DirectFunction] | NotGiven = NOT_GIVEN,
        tool_choice: LLMContextToolChoice | NotGiven = NOT_GIVEN,
    ):
        """Initialize the LLM context.

        Args:
            messages: Initial list of conversation messages.
            tools: Available tools for the LLM to use. May be a ``ToolsSchema``
                or a plain list of direct functions and/or ``FunctionSchema``
                objects (normalized to a ``ToolsSchema`` internally). Any tool
                that carries a handler — a direct function, or a
                ``FunctionSchema`` with its ``handler`` set — is registered with
                the LLM service automatically, so no separate
                ``register_function`` call is needed.
            tool_choice: Tool selection strategy for the LLM.
        """
        self._messages: list[LLMContextMessage] = messages if messages else []
        self._tools: ToolsSchema | NotGiven = LLMContext._normalize_and_validate_tools(tools)
        self._tool_choice: LLMContextToolChoice | NotGiven = tool_choice
        # The ids of the realtime patches apply_realtime_patch() has applied.
        self._applied_realtime_patch_ids: set[int] = set()

    @staticmethod
    def create_image_url_message(
        *,
        role: str = "user",
        url: str,
        text: str | None = None,
    ) -> LLMContextMessage:
        """Create a context message containing an image URL.

        Args:
            role: The role of this message (defaults to "user").
            url: The URL of the image.
            text: Optional text to include with the image.
        """
        # TODO: Deprecate support for a non-data `url` here now that `create_file_url_message`
        #       exists — a URL-referenced image and a URL-referenced file should go through the
        #       same path instead of two.
        content: list[dict[str, Any]] = []
        if text:
            content.append({"type": "text", "text": text})

        content.append({"type": "image_url", "image_url": {"url": url}})

        return cast(LLMContextMessage, {"role": role, "content": content})

    @staticmethod
    async def create_image_message(
        *,
        role: str = "user",
        format: str,
        size: tuple[int, int],
        image: bytes,
        text: str | None = None,
    ) -> LLMContextMessage:
        """Create a context message containing an image.

        Args:
            role: The role of this message (defaults to "user").
            format: Image format (e.g., 'RGB', 'RGBA', or, if already encoded,
                the MIME type like 'image/jpeg').
            size: Image dimensions as (width, height) tuple.
            image: Raw image bytes.
            text: Optional text to include with the image.
        """
        data, content_type = await encode_image(image, size, format)
        encoded_image = base64.b64encode(data).decode("utf-8")

        url = f"data:{content_type};base64,{encoded_image}"

        return LLMContext.create_image_url_message(role=role, url=url, text=text)

    @staticmethod
    async def create_file_message(
        *,
        role: str = "user",
        type: FileSourceType,
        format: str,
        file: str,
        name: str | None = None,
        text: str | None = None,
    ) -> LLMContextMessage:
        """Create a context message containing a file.

        Args:
            role: The role of this message (defaults to "user").
            type: The type of the file.
            format: MIME type of the file (e.g., "application/pdf").
            file: Base64 data URL (``data:<mime>;base64,...``) or plain URL string.
            name: Optional name of the file.
            text: Optional text to include with the file.
        """
        # The URL is stored unresolved; at completion time the LLM service
        # either passes it to the provider to fetch itself or downloads it via
        # its FileResolver, depending on what the provider can consume.
        if type == "url":
            return LLMContext.create_file_url_message(
                role=role, format=format, url=file, filename=name, text=text
            )

        content: list[dict[str, Any]] = []
        if text:
            content.append({"type": "text", "text": text})

        file_m = {"file_data": file, "filename": name if name else "", "mime_type": format}
        content.append({"type": "file_base64", "file": file_m})

        return cast(LLMContextMessage, {"role": role, "content": content})

    @staticmethod
    def create_file_url_message(
        *,
        role: str = "user",
        format: str,
        url: str,
        filename: str | None = None,
        text: str | None = None,
    ) -> LLMContextMessage:
        """Create a context message containing a image or file URL.

        Args:
            role: The role of this message (defaults to "user").
            format: The MIME type of the file (e.g., 'application/pdf').
            url: The URL of the image or file.
            filename: Optional name of the file.
            text: Optional text to include with the image or file.
        """
        content: list[dict[str, Any]] = []
        if text:
            content.append({"type": "text", "text": text})

        file_m = {"url": url, "filename": filename if filename else "", "mime_type": format}
        content.append({"type": "file_url", "file": file_m})

        return cast(LLMContextMessage, {"role": role, "content": content})

    @staticmethod
    async def create_audio_message(
        *, role: str = "user", audio_frames: list[AudioRawFrame], text: str = "Audio follows"
    ) -> LLMContextMessage:
        """Create a context message containing audio.

        Args:
            role: The role of this message (defaults to "user").
            audio_frames: List of audio frame objects to include.
            text: Optional text to include with the audio.
        """
        content: list[dict[str, Any]] = [{"type": "text", "text": text}]

        def encode_audio():
            sample_rate = audio_frames[0].sample_rate
            num_channels = audio_frames[0].num_channels

            data = b"".join(frame.audio for frame in audio_frames)

            wav = pcm_to_wav(data, sample_rate, num_channels)
            return base64.b64encode(wav).decode("utf-8")

        encoded_audio = await asyncio.to_thread(encode_audio)

        content.append(
            {
                "type": "input_audio",
                "input_audio": {"data": encoded_audio, "format": "wav"},
            }
        )

        return cast(LLMContextMessage, {"role": role, "content": content})

    @property
    def messages(self) -> list[LLMContextMessage]:
        """Get the current messages list.

        NOTE: This is equivalent to calling `get_messages()` with no filter. If
        you want to filter out LLM-specific messages that don't pertain to your
        LLM, use `get_messages()` directly.

        Returns:
            List of conversation messages.
        """
        return self.get_messages()

    def get_messages(
        self,
        llm_specific_filter: str | None = None,
        *,
        truncate_large_values: bool = False,
    ) -> list[LLMContextMessage]:
        """Get the current messages list.

        Args:
            llm_specific_filter: Optional filter to return LLM-specific
                messages for the given LLM, in addition to the standard
                messages. If messages end up being filtered, an error will be
                logged; this is intended to catch accidental use of
                incompatible LLM-specific messages.
            truncate_large_values: If True, return deep copies of messages with
                large values shortened. For standard messages, known binary
                data (base64-encoded images, audio) is replaced with short
                placeholders. For LLM-specific messages, long string values
                are truncated.

        Returns:
            List of conversation messages.
        """
        if llm_specific_filter is None:
            messages = self._messages
        else:
            messages = [
                msg
                for msg in self._messages
                if not isinstance(msg, LLMSpecificMessage) or msg.llm == llm_specific_filter
            ]
            if len(messages) < len(self._messages):
                logger.error(
                    f"Attempted to use incompatible LLMSpecificMessages with LLM '{llm_specific_filter}'."
                )

        if truncate_large_values:
            messages = LLMContext._truncate_large_values_from_messages(messages)

        return messages

    @staticmethod
    def _truncate_large_values_from_messages(
        messages: list[LLMContextMessage],
    ) -> list[LLMContextMessage]:
        """Return deep copies of messages with large values replaced by placeholders.

        For standard (universal-format) messages, the following known binary
        patterns are replaced with short placeholders:

        - ``image_url`` items with ``data:image/...`` base64 URLs
        - ``input_audio`` items with ``input_audio.data`` or ``audio`` fields
        - ``audio`` items with an ``audio`` field
        - Top-level messages with a ``mime_type`` starting with ``image/``

        For ``LLMSpecificMessage`` instances, long string values are truncated
        since the internal structure is provider-specific.
        """
        result = []
        for message in messages:
            if isinstance(message, LLMSpecificMessage):
                msg_copy = copy.deepcopy(message)
                msg_copy.message = LLMContext._truncate_long_strings(msg_copy.message)
                result.append(msg_copy)
                continue

            # The standard message variant is a union of TypedDicts; the
            # mutations below operate on plain dicts at runtime. Treat as
            # such for the duration of the redaction loop.
            msg: dict[str, Any] = cast(dict[str, Any], copy.deepcopy(message))
            content = msg.get("content")
            if isinstance(content, list):
                for item in content:
                    item_type = item.get("type")
                    if item_type == "image_url":
                        url = item.get("image_url", {}).get("url", "")
                        if url.startswith("data:image/"):
                            item["image_url"]["url"] = "data:image/..."
                    elif item_type == "input_audio":
                        if "input_audio" in item:
                            item["input_audio"]["data"] = "..."
                        if "audio" in item:
                            item["audio"] = "..."
                    elif item_type == "audio":
                        if "audio" in item:
                            item["audio"] = "..."
                    elif item_type == "file_base64":
                        if "file" in item:
                            item["file"]["file_data"] = "..."
                            item["file"].pop("_raw_bytes", None)

            if msg.get("mime_type", "").startswith("image/"):
                msg["data"] = "..."

            result.append(msg)
        return result

    @staticmethod
    def _truncate_long_strings(value: Any, *, max_length: int = 100) -> Any:
        """Recursively truncate long strings in a nested structure.

        Preserves the structure of dicts and lists while truncating any string
        values that exceed ``max_length``.

        Args:
            value: The value to process (dict, list, str, or other).
            max_length: Strings longer than this are truncated.

        Returns:
            A copy of the structure with long strings truncated.
        """
        if isinstance(value, str):
            if len(value) > max_length:
                return f"{value[:max_length]}...({len(value)} chars)"
            return value
        elif isinstance(value, dict):
            return {
                k: LLMContext._truncate_long_strings(v, max_length=max_length)
                for k, v in value.items()
            }
        elif isinstance(value, list):
            return [
                LLMContext._truncate_long_strings(item, max_length=max_length) for item in value
            ]
        return value

    @property
    def tools(self) -> ToolsSchema | NotGiven:
        """Get the tools list.

        Returns:
            Tools list.
        """
        return self._tools

    @property
    def tool_choice(self) -> LLMContextToolChoice | NotGiven:
        """Get the current tool choice setting.

        Returns:
            The tool choice configuration.
        """
        return self._tool_choice

    def add_message(self, message: LLMContextMessage):
        """Add a single message to the context.

        Args:
            message: The message to add to the conversation history.
        """
        self._messages.append(message)

    def add_messages(self, messages: list[LLMContextMessage]):
        """Add multiple messages to the context.

        Args:
            messages: List of messages to add to the conversation history.
        """
        self._messages.extend(messages)

    def set_messages(self, messages: list[LLMContextMessage]):
        """Replace all messages in the context.

        Args:
            messages: New list of messages to replace the current history.
        """
        self._messages[:] = messages

    def transform_messages(
        self, transform: Callable[[list[LLMContextMessage]], list[LLMContextMessage]]
    ):
        """Transform the current messages using the provided function.

        Args:
            transform: A function that takes the current list of messages and returns
                a modified list of messages to set in the context.
        """
        self.set_messages(transform(self._messages))

    def apply_realtime_patch(self, patch: "LLMContextRealtimePatch"):
        """Apply a realtime patch to the context's messages, and record that the context applied it.

        A realtime patch is a change a realtime LLM service has already
        handled. See
        :class:`~pipecat.processors.aggregators.llm_context_realtime_patch.LLMContextRealtimePatch`.

        Args:
            patch: The patch to apply.
        """
        patch.apply(self._messages)
        self._applied_realtime_patch_ids.add(patch.id)

    def has_applied_realtime_patch(self, patch: "LLMContextRealtimePatch") -> bool:
        """Report whether the context has applied a realtime patch.

        This is the paper trail a realtime service reads to tell how far the
        context has caught up with the changes the service has already handled.

        Args:
            patch: The patch to look for.

        Returns:
            True if :meth:`apply_realtime_patch` has applied the patch to this context.
        """
        return patch.id in self._applied_realtime_patch_ids

    def set_tools(
        self,
        tools: ToolsSchema | list[FunctionSchema | DirectFunction] | NotGiven = NOT_GIVEN,
    ):
        """Set the available tools for the LLM.

        Args:
            tools: A ToolsSchema, a plain list of direct functions and/or
                ``FunctionSchema`` objects, or NOT_GIVEN to disable tools.
        """
        self._tools = LLMContext._normalize_and_validate_tools(tools)

    def set_tool_choice(self, tool_choice: LLMContextToolChoice | NotGiven):
        """Set the tool choice configuration.

        Args:
            tool_choice: Tool selection strategy for the LLM.
        """
        self._tool_choice = tool_choice

    async def add_image_frame_message(
        self,
        *,
        format: str,
        size: tuple[int, int],
        image: bytes,
        text: str | None = None,
        role: str = "user",
    ):
        """Add a message containing an image frame.

        Args:
            format: Image format (e.g., 'RGB', 'RGBA', or, if already encoded,
                the MIME type like 'image/jpeg').
            size: Image dimensions as (width, height) tuple.
            image: Raw image bytes.
            text: Optional text to include with the image.
            role: The role of this message (defaults to "user").
        """
        message = await LLMContext.create_image_message(
            role=role, format=format, size=size, image=image, text=text
        )
        self.add_message(message)

    async def add_file_frame_message(
        self,
        *,
        type: FileSourceType,
        format: str,
        file: str,
        text: str | None = None,
        name: str | None = None,
        role: str = "user",
    ):
        """Add a message containing a file frame.

        Args:
            type: File source type.
            format: MIME type of the file (e.g., 'application/pdf').
            file: Base64 data URL (``data:<mime>;base64,...``) or plain URL string.
                URL fetching for providers that require bytes is handled by the
                provider adapter during message conversion.
            text: Optional text to accompany the file.
            name: Optional file name.
            role: Message role (defaults to 'user').
        """
        message = await LLMContext.create_file_message(
            role=role, type=type, format=format, file=file, name=name, text=text
        )
        self.add_message(message)

    async def add_audio_frames_message(
        self, *, audio_frames: list[AudioRawFrame], text: str = "Audio follows"
    ):
        """Add a message containing audio frames.

        Args:
            audio_frames: List of audio frame objects to include.
            text: Optional text to include with the audio.
        """
        message = await LLMContext.create_audio_message(audio_frames=audio_frames, text=text)
        self.add_message(message)

    def remove_invalid_file_message(self) -> bool:
        """Remove the oldest file or image message added since the model's last successful reply.

        Best-effort cleanup for an LLM service to call once it's determined
        (from a provider-specific error) that a request was rejected due to
        unsupported or malformed file content — e.g. an unsupported MIME type,
        corrupt bytes, or an image whose bytes don't match its declared media
        type. Removing it prevents the context from getting permanently stuck
        retrying the same failure. Images count as files here: both are
        discrete client-supplied attachments a provider can reject the same
        way. Audio content deliberately doesn't — audio-in-context flows
        append audio as ordinary conversation every turn, so removing the
        oldest audio message on an unrelated rejection would discard real
        conversation rather than a bad attachment.

        Providers don't say which message or content item triggered the
        rejection, so there's no way to identify the exact culprit — this is
        a heuristic, not a precise fix. An assistant message proves
        everything before it was already accepted by a prior successful
        completion (assistant messages are only ever appended after a
        completion succeeds), so only file messages added since the last one
        are candidates — a file from an earlier, already-successful turn is
        never at risk. If several files are candidates (e.g. sent in quick
        succession before either went through a completion), only the oldest
        is removed: if it wasn't the actual culprit, the next retry fails
        again and removes the next-oldest, converging on the bad file within
        a few retries without ever knowing which one the provider meant.

        Returns:
            True if a file or image message was found and removed.
        """
        since_index = 0
        for i in range(len(self._messages) - 1, -1, -1):
            message = self._messages[i]
            if not isinstance(message, LLMSpecificMessage) and message.get("role") == "assistant":
                since_index = i + 1
                break

        for i in range(since_index, len(self._messages)):
            message = self._messages[i]
            if isinstance(message, LLMSpecificMessage):
                continue
            content = message.get("content")
            if isinstance(content, list) and any(
                isinstance(item, dict)
                and item.get("type") in ("file_base64", "file_url", "image_url")
                for item in content
            ):
                logger.warning(
                    "Removing message with file or image content from context due to "
                    "invalid response."
                )
                self._messages.pop(i)
                return True
        return False

    @overload
    @staticmethod
    def _normalize_and_validate_tools(
        tools: ToolsSchema | list[FunctionSchema | DirectFunction] | NotGiven,
        *,
        allow_provider_tools: Literal[False] = False,
    ) -> ToolsSchema | NotGiven: ...

    @overload
    @staticmethod
    def _normalize_and_validate_tools(
        tools: ToolsSchema | list[Any] | NotGiven,
        *,
        allow_provider_tools: Literal[True],
    ) -> ToolsSchema | list[Any] | NotGiven: ...

    @staticmethod
    def _normalize_and_validate_tools(
        tools: ToolsSchema | list[Any] | NotGiven,
        *,
        allow_provider_tools: bool = False,
    ) -> ToolsSchema | list[Any] | NotGiven:
        """Normalize and validate the given tools.

        A plain list of direct functions and/or ``FunctionSchema`` objects is
        wrapped in a ``ToolsSchema``.

        Args:
            tools: The tools to normalize: a ``ToolsSchema``, a list of direct
                functions and/or ``FunctionSchema`` objects, or ``NOT_GIVEN``.
            allow_provider_tools: If True, a list that isn't entirely standard
                tools (direct functions / ``FunctionSchema`` objects) is taken to
                be already-formatted, provider-native tools and returned
                unchanged rather than raising. For callers whose tools parameter
                accepts provider-native tools alongside standard ones.

        Raises:
            TypeError: If tools aren't a ``ToolsSchema``, list, or ``NOT_GIVEN`` —
                or, unless ``allow_provider_tools`` is set, if a list contains
                anything other than standard tools.
        """
        if isinstance(tools, list):
            if allow_provider_tools and not all(
                isinstance(t, FunctionSchema) or callable(t) for t in tools
            ):
                # Already-formatted, provider-native tools; pass through unchanged.
                return tools
            tools = ToolsSchema(standard_tools=tools)
        if isinstance(tools, ToolsSchema):
            if not tools.standard_tools and not tools.custom_tools:
                return NOT_GIVEN
            return tools
        elif tools is NOT_GIVEN:
            return NOT_GIVEN
        else:
            raise TypeError(
                "In LLMContext, tools must be a ToolsSchema, a list of direct functions / "
                f"FunctionSchema objects, or NOT_GIVEN. Got type: {type(tools)}",
            )
