#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""OpenAI Responses API LLM service implementations (WebSocket and HTTP)."""

import asyncio
import hashlib
import json
import os
import re
import time
from collections.abc import Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Literal

from loguru import logger
from openai import NOT_GIVEN as OPENAI_NOT_GIVEN
from openai import (
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    AsyncStream,
    BadRequestError,
    DefaultAsyncHttpxClient,
    UnprocessableEntityError,
)
from openai._types import NotGiven as OpenAINotGiven
from openai.types.responses import (
    ResponseCompletedEvent,
    ResponseErrorEvent,
    ResponseFailedEvent,
    ResponseFunctionCallArgumentsDeltaEvent,
    ResponseFunctionCallArgumentsDoneEvent,
    ResponseFunctionToolCall,
    ResponseIncompleteEvent,
    ResponseOutputItemAddedEvent,
    ResponseOutputItemDoneEvent,
    ResponseReasoningItem,
    ResponseReasoningSummaryTextDeltaEvent,
    ResponseStreamEvent,
    ResponseTextDeltaEvent,
    ResponseUsage,
)
from pydantic import BaseModel

from pipecat.adapters.llm.base_llm_adapter import LLMContextConversionError
from pipecat.adapters.llm.services.open_ai_responses_adapter import (
    OpenAIResponsesLLMAdapter,
    OpenAIResponsesLLMInvocationParams,
)
from pipecat.frames.frames import (
    Frame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
    LLMThoughtEndFrame,
    LLMThoughtStartFrame,
    LLMThoughtTextFrame,
)
from pipecat.metrics.metrics import LLMTokenUsage
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import (
    FunctionCallFromLLM,
    LLMService,
    WebsocketLLMService,
    WebsocketReconnectedError,
)
from pipecat.services.openai._errors import classify_openai_error
from pipecat.services.openai.base_llm import OPENAI_MODEL_WITHOUT_RESPONSE_SCHEMA
from pipecat.services.settings import LLMSettings
from pipecat.utils.errors import ErrorCategory
from pipecat.utils.http import TIMEOUT_EXCEPTIONS, connection_limits
from pipecat.utils.tracing.service_decorators import traced_llm
from pipecat.utils.types import NOT_GIVEN, NotGiven, assert_given

# ---------------------------------------------------------------------------
# Private retry exception classes
# ---------------------------------------------------------------------------


class _RetryableError(Exception):
    """Base for errors that should trigger a retry in _process_context."""

    pass


class _PreviousResponseNotFoundError(_RetryableError):
    """Server could not find the previous response (connection-local cache miss)."""

    pass


class _ConnectionLimitReachedError(_RetryableError):
    """WebSocket connection hit the 60-minute server-side limit."""

    pass


class _ResponseTimeoutError(_RetryableError):
    """Response did not begin producing output within the retry timeout."""

    pass


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


class OpenAIResponsesReasoningConfig(BaseModel):
    """Reasoning configuration for reasoning-capable OpenAI Responses models.

    Only reasoning-capable models use this — the mainline gpt series from gpt-5
    onward and the o-series. The service's default model, ``gpt-4.1``, does not
    reason, so this config has no effect there; select a reasoning-capable model
    to use it. See OpenAI's reasoning guide
    (https://platform.openai.com/docs/guides/reasoning) and model list
    (https://platform.openai.com/docs/models) to choose one and to check which
    effort levels it accepts.

    Reasoning models use internal reasoning tokens before producing a response.
    This controls how much reasoning they do and whether a human-readable summary
    of it is returned.

    Parameters:
        effort: How much reasoning effort the model applies. ``None`` (the
            default) leaves the field unset, so the model's own default applies;
            ``"none"`` disables reasoning for latency-sensitive use and
            ``"max"`` applies the model's deepest reasoning. At lower efforts
            (e.g. ``"low"``) the model reasons only when a turn calls for it, so
            simple prompts may produce no summary at all.
        summary: Verbosity of the reasoning summary to return. ``None`` (the
            default) requests no summary. Any summary is surfaced via thought
            frames (the ``on_assistant_thought`` event); the encrypted reasoning
            itself is preserved across turns regardless of this setting.
        mode: Reasoning mode for models that offer one, such as the gpt-5.6
            series: ``"standard"`` or the slower, more thorough ``"pro"``.
            ``None`` (the default) leaves the field unset, so the model's own
            default applies. ``effort`` selects the reasoning intensity within
            the chosen mode.
    """

    # ``| str`` for forward compatibility: if OpenAI adds new levels, users can
    # pass the new string without waiting for a Pipecat release.
    effort: Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"] | str | None = None
    summary: Literal["auto", "concise", "detailed"] | str | None = None
    mode: Literal["standard", "pro"] | str | None = None


@dataclass
class OpenAIResponsesLLMSettings(LLMSettings):
    """Settings for OpenAI Responses API LLM services.

    Parameters:
        max_completion_tokens: Maximum completion tokens to generate.
        reasoning: Reasoning configuration for reasoning-capable models. ``None``
            (the default) leaves reasoning unconfigured: the service then sends
            the lowest effort OpenAI documents for the model, for the fastest
            responses, and logs what it sent. Models Pipecat doesn't list, and
            any model when ``use_provider_thinking_default`` is set, run at
            OpenAI's default. The default model, ``gpt-4.1``, does not reason.
    """

    # Override inherited LLMSettings fields to also accept the OpenAI SDK's
    # sentinel, which the service stores here so these fields can be passed
    # through unchanged to the AsyncOpenAI client.
    temperature: float | None | NotGiven | OpenAINotGiven = field(default_factory=lambda: NOT_GIVEN)
    top_p: float | None | NotGiven | OpenAINotGiven = field(default_factory=lambda: NOT_GIVEN)
    max_completion_tokens: int | NotGiven | OpenAINotGiven = field(
        default_factory=lambda: NOT_GIVEN
    )
    reasoning: OpenAIResponsesReasoningConfig | None | NotGiven = field(
        default_factory=lambda: NOT_GIVEN
    )


# ---------------------------------------------------------------------------
# Model classification
# ---------------------------------------------------------------------------


def _is_o_series(model: str) -> bool:
    """Whether the model is an o-series reasoning model (o3, o3-pro, ...)."""
    return bool(re.match(r"o\d", model.lower()))


# The lowest reasoning effort OpenAI documents for each model, sent when the
# caller doesn't configure ``reasoning``, keyed by model name. The pro models
# accept nothing below "medium". A healthcare configuration accepts the same
# efforts as the model it pairs with.
_THINKING_DEFAULTS: dict[str, str] = {
    "gpt-5.1": "none",
    "gpt-5.2": "none",
    "gpt-5.2-pro": "medium",
    "gpt-5.4": "none",
    "gpt-5.4-mini": "none",
    "gpt-5.4-nano": "none",
    "gpt-5.4-pro": "medium",
    "gpt-5.5": "none",
    "gpt-5.5-pro": "medium",
    "gpt-5.6-luna": "none",
    "gpt-5.6-sol": "none",
    "gpt-5.6-terra": "none",
    "gpt-6-astra": "low",
    "gpt-6-astra-healthcare": "low",
    "gpt-6-luna": "none",
    "gpt-6-luna-healthcare": "none",
    "gpt-6-sol": "none",
    "gpt-6.1-sol": "low",
    "gpt-6.1-sol-healthcare": "low",
    "gpt-6.1-terra": "none",
    "gpt-6.1-terra-healthcare": "none",
    "gpt-6.2-astra": "low",
    "gpt-6.2-astra-healthcare": "low",
    "gpt-6.2-sol": "low",
    "gpt-6.2-sol-healthcare": "low",
    "gpt-6.3-astra": "low",
    "gpt-6.3-astra-healthcare": "low",
}


def _model_name(model: str) -> str:
    """The name a model id refers to, the key it's looked up by in ``_THINKING_DEFAULTS``.

    A dated snapshot (``gpt-5.4-2026-03-05``) gets its model's entry.
    """
    return re.sub(r"-\d{4}-\d{2}-\d{2}$", "", model.lower())


def _model_supports_reasoning(model: str) -> bool | None:
    """Classify whether an OpenAI model supports reasoning.

    Assumes that future (beyond gpt-5.x) mainline gpt series models will also
    support reasoning. This can be revisited if OpenAI changes their model lineup
    or reasoning support in the future.

    Args:
        model: The model name (e.g. ``"gpt-5.4"``, ``"o3"``, ``"gpt-4.1"``).

    Returns:
        ``True`` for reasoning-capable models — the o-series and the mainline gpt
        series from gpt-5 onward. ``False`` for models known *not* to reason:
        gpt-4.x and earlier, and the ``gpt-5-chat`` non-reasoning variant.
        ``None`` when the model is unrecognized and we can't tell either way.
    """
    model = model.lower()
    if _is_o_series(model):
        return True
    # Mainline gpt series: reasons from gpt-5 onward. ``gpt-5-chat`` is the
    # non-reasoning variant of the series.
    match = re.match(r"gpt-(\d+)", model)
    if match:
        return int(match.group(1)) >= 5 and "chat" not in model
    return None


# ---------------------------------------------------------------------------
# Shared base class (private)
# ---------------------------------------------------------------------------


class _BaseOpenAIResponsesLLMService(LLMService[OpenAIResponsesLLMAdapter]):
    """Shared base for HTTP and WebSocket OpenAI Responses API services.

    Contains settings, adapter reference, HTTP client creation, parameter
    building, ``run_inference``, and metrics support. Subclasses implement
    ``process_frame`` and ``_process_context`` for their transport.
    """

    Settings = OpenAIResponsesLLMSettings
    _settings: Settings

    ReasoningConfig = OpenAIResponsesReasoningConfig

    adapter_class = OpenAIResponsesLLMAdapter

    supports_response_schema: bool = True

    def __init__(
        self,
        *,
        api_key=None,
        base_url=None,
        organization=None,
        project=None,
        default_headers: Mapping[str, str] | None = None,
        service_tier: str | None = None,
        settings: Settings | None = None,
        retry_timeout_secs: float | None = 5.0,
        retry_on_timeout: bool | None = False,
        **kwargs,
    ):
        """Initialize the OpenAI Responses API LLM service.

        Args:
            api_key: OpenAI API key. If None, uses environment variable.
            base_url: Custom base URL for OpenAI API. If None, uses default.
            organization: OpenAI organization ID.
            project: OpenAI project ID.
            default_headers: Additional HTTP headers to include in requests.
            service_tier: Service tier to use: "auto", "default", "flex",
                "scale", "fast", "priority" or "ultrafast". "fast" is OpenAI's
                low-latency tier, the name that replaced "priority"; both values
                are accepted. "ultrafast" is the access-controlled Ultrafast
                Processing tier, which shortens the time between output tokens
                on the models that offer it.
            settings: Runtime-updatable settings.
            retry_timeout_secs: How long an inference may go without producing
                output before it is abandoned and re-issued, when
                ``retry_on_timeout`` is set. Defaults to 5.0 seconds.
            retry_on_timeout: Whether to re-issue the request once if the first
                attempt produces no output within ``retry_timeout_secs``. The
                retry is unbounded.
            **kwargs: Additional arguments passed to the parent LLMService.
        """
        default_settings = self.Settings(
            model="gpt-4.1",
            system_instruction=None,
            frequency_penalty=None,
            presence_penalty=None,
            seed=None,
            temperature=OPENAI_NOT_GIVEN,
            top_p=OPENAI_NOT_GIVEN,
            top_k=None,
            max_tokens=None,
            max_completion_tokens=OPENAI_NOT_GIVEN,
            reasoning=None,
            filter_incomplete_user_turns=False,
            user_turn_completion_config=None,
            extra={},
        )

        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            settings=default_settings,
            **kwargs,
        )

        # Resolve the API key from the environment if not provided. The
        # AsyncOpenAI HTTP client does this automatically, but the WebSocket
        # variant connects via raw websockets and needs the key explicitly.
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self._service_tier = service_tier
        self._retry_timeout_secs = retry_timeout_secs
        self._retry_on_timeout = retry_on_timeout
        # Tracks the model we've already warned about (reasoning configured on a
        # non-reasoning model) so we log it once per model rather than per turn.
        self._reasoning_unsupported_warned_for: str | None = None
        self._client = self._create_client(
            api_key=api_key,
            base_url=base_url,
            organization=organization,
            project=project,
            default_headers=default_headers,
        )

        if self._settings.system_instruction:
            logger.debug(f"{self}: Using system instruction: {self._settings.system_instruction}")

    async def cleanup(self):
        """Release service resources and close the Responses API client."""
        await super().cleanup()
        await self._client.close()

    def _create_client(
        self,
        api_key=None,
        base_url=None,
        organization=None,
        project=None,
        default_headers=None,
    ) -> AsyncOpenAI:
        """Create an AsyncOpenAI client instance.

        Args:
            api_key: OpenAI API key.
            base_url: Custom base URL for the API.
            organization: OpenAI organization ID.
            project: OpenAI project ID.
            default_headers: Additional HTTP headers.

        Returns:
            Configured AsyncOpenAI client instance.
        """
        return AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            organization=organization,
            project=project,
            http_client=DefaultAsyncHttpxClient(
                limits=connection_limits(
                    max_keepalive_connections=100, max_connections=1000, keepalive_expiry=None
                )
            ),
            default_headers=default_headers,
        )

    def can_generate_metrics(self) -> bool:
        """Check if this service can generate processing metrics."""
        return True

    def _classify_error(self, exception: Exception) -> ErrorCategory | None:
        """Classify a content-filter rejection as ``ErrorCategory.CONTENT_FILTERED``.

        Args:
            exception: The exception to classify.

        Returns:
            The category, or None to fall back to the status code.
        """
        return classify_openai_error(exception)

    def _build_response_params(self, invocation_params: OpenAIResponsesLLMInvocationParams) -> dict:
        """Build parameters for a Responses API call.

        Args:
            invocation_params: Parameters derived from the LLM context.

        Returns:
            Dictionary of parameters for the Responses API call.
        """
        params: dict[str, Any] = {
            "model": self._settings.model,
            "stream": True,
            # store=False avoids OpenAI-side 30-day conversation storage.
            # The WebSocket variant's previous_response_id optimization
            # still works with store=False because it uses a connection-local
            # in-memory cache. See the class docstrings for details.
            "store": False,
            "input": invocation_params["input"],
        }

        # instructions (set by the adapter when input is non-empty)
        if "instructions" in invocation_params:
            params["instructions"] = invocation_params["instructions"]

        # Optional parameters - only include if given
        if isinstance(self._settings.temperature, (int, float)):
            params["temperature"] = self._settings.temperature

        if isinstance(self._settings.top_p, (int, float)):
            params["top_p"] = self._settings.top_p

        if isinstance(self._settings.max_completion_tokens, int):
            params["max_output_tokens"] = self._settings.max_completion_tokens

        if self._service_tier is not None:
            params["service_tier"] = self._service_tier

        # Tools
        tools = invocation_params.get("tools")
        if tools is not None and not isinstance(tools, type(OPENAI_NOT_GIVEN)):
            params["tools"] = tools

        # Reasoning
        reasoning = assert_given(self._settings.reasoning)
        reasoning_params = reasoning.model_dump(exclude_none=True) if reasoning else {}
        if reasoning_params:
            params["reasoning"] = reasoning_params
            # Ask for the encrypted reasoning so it can be sent back on later
            # turns, preserving reasoning context across the conversation.
            params["include"] = ["reasoning.encrypted_content"]
            self._warn_if_reasoning_unsupported()

        # Extra settings
        params.update(self._settings.extra)

        # Applied last, so reasoning configured in the settings or in extra wins
        # over the low-latency default.
        self._maybe_apply_thinking_default(params)

        return params

    @staticmethod
    def model_supports_response_schema(model: str) -> bool:
        """Whether a model can enforce a response schema.

        OpenAI models before gpt-4o-mini and gpt-4o-2024-08-06 cannot.

        Args:
            model: The model name.
        """
        return not OPENAI_MODEL_WITHOUT_RESPONSE_SCHEMA.match(model)

    async def run_inference(
        self,
        context: LLMContext,
        max_tokens: int | None = None,
        system_instruction: str | None = None,
        response_schema: dict[str, Any] | None = None,
    ) -> str | None:
        """Run a one-shot, out-of-band inference with the given LLM context.

        Always uses the HTTP client regardless of transport variant.

        Args:
            context: The LLM context containing conversation history.
            max_tokens: Optional maximum number of tokens to generate.
            system_instruction: Optional system instruction for this inference.
            response_schema: Optional JSON schema the reply must follow. The
                service asks the provider to enforce it, so the reply is JSON
                text matching the schema.

        Returns:
            The LLM's response as a string, or None if no response is generated.
        """
        adapter = self.get_llm_adapter()
        effective_instruction = system_instruction or assert_given(
            self._settings.system_instruction
        )
        invocation_params = await adapter.get_llm_invocation_params(
            context,
            system_instruction=effective_instruction,
        )

        params = self._build_response_params(invocation_params)

        # Override for non-streaming
        params["stream"] = False

        if max_tokens is not None:
            params["max_output_tokens"] = max_tokens

        response_schema = self._check_response_schema(response_schema)
        if response_schema is not None:
            params["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": "response",
                    "schema": response_schema,
                    "strict": True,
                }
            }

        response = await self._client.responses.create(**params)

        return response.output_text

    def _process_function_calls(
        self,
        context: LLMContext,
        function_calls: dict[str, dict[str, str]],
    ) -> list[FunctionCallFromLLM]:
        """Convert accumulated function call data into FunctionCallFromLLM list.

        Args:
            context: The LLM context for the current inference.
            function_calls: Map of item_id to {name, call_id, arguments}.

        Returns:
            List of parsed function call objects.
        """
        fc_list: list[FunctionCallFromLLM] = []
        for item_id, fc in function_calls.items():
            try:
                arguments = json.loads(fc["arguments"]) if fc["arguments"] else {}
            except json.JSONDecodeError:
                logger.warning(
                    f"{self}: Failed to parse function call arguments: {fc['arguments']}"
                )
                arguments = {}
            fc_list.append(
                FunctionCallFromLLM(
                    context=context,
                    tool_call_id=fc["call_id"],
                    function_name=fc["name"],
                    arguments=arguments,
                )
            )
        return fc_list

    # -- reasoning ------------------------------------------------------------

    def _maybe_apply_thinking_default(self, params: dict):
        """Send the model's lowest reasoning effort when no reasoning is configured.

        Applies the model's entry in ``_THINKING_DEFAULTS``, if it has one. A
        request that already sets ``reasoning``, from the settings or from
        ``extra``, is left as it is. So is every request when
        ``use_provider_thinking_default`` is set. The first request for each model
        logs the effort sent, or that the model runs at OpenAI's default,
        warning for an unlisted reasoning model.

        Args:
            params: The response params dict (modified in place).
        """
        if "reasoning" in params:
            return
        model = assert_given(self._settings.model) or ""
        effort = _THINKING_DEFAULTS.get(_model_name(model))
        self._apply_thinking_default(
            params,
            model,
            {"reasoning": {"effort": effort}} if effort is not None else None,
            can_think=bool(_model_supports_reasoning(model)),
            provider="OpenAI",
            settings_fields="`reasoning`",
        )

    def _warn_if_reasoning_unsupported(self):
        """Log a clear error when reasoning is configured on a model that can't use it.

        The raw API error in this case ("Encrypted content is not supported with
        this model") is cryptic, so surface an actionable one instead. Only fires
        for models *known* not to reason; unrecognized models are left alone.
        Logs once per model rather than on every turn.
        """
        model = assert_given(self._settings.model)
        if not model or _model_supports_reasoning(model) is not False:
            # No model, reasoning-capable, or unrecognized — say nothing.
            return
        if model == self._reasoning_unsupported_warned_for:
            return
        self._reasoning_unsupported_warned_for = model
        logger.error(
            f"{self}: `reasoning` is configured but model '{model}' does not support "
            "reasoning, so requests will fail. Reasoning is supported only by "
            "reasoning-capable models — the mainline gpt series from gpt-5 onward "
            "and the o-series; see "
            "OpenAI's reasoning guide (https://platform.openai.com/docs/guides/reasoning). "
            "Remove the `reasoning` setting or select a reasoning-capable model."
        )

    async def _append_reasoning_message(
        self, item_id: str | None, summary: list[dict], encrypted_content: str | None
    ):
        """Persist a reasoning item so it round-trips on the next request.

        The encrypted reasoning is sent back on later requests to preserve
        reasoning context. Store it as an LLM-specific message the adapter
        re-emits as a Responses reasoning input item — positioned, by append
        order, before the assistant message or function call it produced.

        Args:
            item_id: The reasoning item id.
            summary: The reasoning summary parts (``summary_text`` dicts).
            encrypted_content: The encrypted reasoning payload.
        """
        if not encrypted_content:
            # Nothing to round-trip (e.g. reasoning disabled / effort="none").
            return
        message = {
            "type": "reasoning",
            "id": item_id,
            "summary": summary,
            "encrypted_content": encrypted_content,
        }
        await self.push_frame(
            LLMMessagesAppendFrame([self.get_llm_adapter().create_llm_specific_message(message)])
        )

    async def _report_empty_response(
        self,
        response_id: str | None,
        output: list[dict],
        *,
        incremental: bool | None = None,
    ):
        """Report a completed response that produced no text and no function call.

        Nothing reaches the TTS for such a response, so the bot stays silent
        until the user speaks again. The warning lists the response's output
        items (a message with its content types, e.g. ``message[refusal]``) to
        show why, and the non-fatal error lets the application react.

        Args:
            response_id: The response id.
            output: The response's ``output`` items, as dicts.
            incremental: Whether the request sent only the new input items via
                ``previous_response_id``. None for a transport that always sends
                the full context.
        """
        items = []
        for item in output:
            item_type = item.get("type", "unknown")
            if item_type == "message":
                content_types = ",".join(
                    c.get("type", "unknown") for c in item.get("content") or []
                )
                item_type = f"message[{content_types}]"
            items.append(item_type)
        details = f"output: {items}"
        if incremental is not None:
            details += f", incremental: {incremental}"
        logger.warning(
            f"{self}: Response {response_id} completed with no text or function call ({details})"
        )
        await self.push_error(
            error_msg=f"LLM response {response_id} completed with no text or function call"
        )


# ---------------------------------------------------------------------------
# WebSocket variant (default / recommended)
# ---------------------------------------------------------------------------

# Lanes the WebSocket service's responses go on. A connection runs at most 16
# responses at once, abandoned ones included.
_LANE_COUNT = 16

# The events that end a response on its lane: it completed, failed or was cut
# short, or its request got an error.
_RESPONSE_END_EVENT_TYPES = (
    "response.completed",
    "response.failed",
    "response.incomplete",
    "error",
)


class OpenAIResponsesLLMService(
    _BaseOpenAIResponsesLLMService, WebsocketLLMService[OpenAIResponsesLLMAdapter]
):
    """OpenAI Responses API LLM service using WebSocket transport.

    Maintains a persistent WebSocket connection to ``wss://api.openai.com/v1/responses``
    for lower-latency inference, especially beneficial for tool-call-heavy workflows.
    Automatically uses ``previous_response_id`` to send only incremental context when
    possible, and falls back to full context on reconnection or cache miss.

    The ``previous_response_id`` optimization works with ``store=False`` (the default)
    because WebSocket mode uses a connection-local in-memory cache — no conversations
    are stored on OpenAI's servers.  This is why the HTTP variant
    (``OpenAIResponsesHttpLLMService``) does not offer this optimization by default
    (or at all, yet): over HTTP, ``previous_response_id`` requires ``store=True``,
    which enables OpenAI-side 30-day conversation storage.

    This is the recommended variant for real-time / conversational use.

    Example::

        llm = OpenAIResponsesLLMService(
            api_key=os.getenv("OPENAI_API_KEY"),
            settings=OpenAIResponsesLLMService.Settings(
                system_instruction="You are a helpful assistant.",
            ),
        )
    """

    def __init__(
        self,
        *,
        ws_url: str = "wss://api.openai.com/v1/responses",
        **kwargs,
    ):
        """Initialize the WebSocket-based OpenAI Responses API LLM service.

        Args:
            ws_url: WebSocket endpoint URL.
                Defaults to ``wss://api.openai.com/v1/responses``.
            **kwargs: Additional arguments passed to the base class (api_key,
                base_url, organization, project, default_headers, service_tier,
                settings, etc.).
        """
        super().__init__(**kwargs)

        self._ws_url = ws_url

        # State for previous_response_id optimization
        self._previous_response_id: str | None = None
        self._previous_input_hash: str | None = None
        self._previous_input_length: int | None = None
        self._previous_response_output: list | None = None
        self._previous_response_lane: str | None = None

        # Response lanes (see _choose_next_response_lane): the lane of the
        # response in flight, from its response.create until its last event,
        # and the lanes still draining an abandoned response.
        self._current_response_lane: str | None = None
        self._draining_lanes: set[str] = set()

    # -- WebsocketLLMService interface ----------------------------------------

    async def _connect_websocket(self):
        """Establish the WebSocket connection."""
        try:
            if self._websocket:
                return
            self._websocket = await self._websocket_connect(
                uri=self._ws_url,
                additional_headers={
                    "Authorization": f"Bearer {self._api_key}",
                },
            )
        except Exception as e:
            self._websocket = None
            await self.push_error(error_msg=f"Error connecting to WebSocket: {e}", exception=e)

    async def _disconnect_websocket(self):
        """Close the WebSocket connection and clear state."""
        try:
            await self.stop_all_metrics()
            if self._websocket:
                await self._websocket.close()
        except Exception as e:
            await self.push_error(error_msg=f"Error disconnecting from WebSocket: {e}", exception=e)
        finally:
            self._websocket = None
            self._clear_previous_response_state()
            self._clear_lane_state()

    async def cleanup(self):
        """Release resources at teardown."""
        await super().cleanup()
        await self._disconnect()

    # -- previous_response_id optimization ------------------------------------

    @staticmethod
    def _hash_input_items(items: list) -> str:
        """Compute a deterministic hash of input items for comparison.

        Args:
            items: List of Responses API input items.

        Returns:
            Hex digest of the SHA-256 hash.
        """
        return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()

    def _apply_previous_response_optimization(self, params: dict, full_input: list) -> dict:
        """Try to use previous_response_id to send only new input items.

        If the prefix of ``full_input`` matches the stored hash from the
        previous inference call, only new items are sent along with
        ``previous_response_id``. Otherwise the full input is sent.

        Args:
            params: The response params dict (modified in place).
            full_input: The complete input items list from the adapter.

        Returns:
            The (possibly modified) params dict.
        """
        if self._previous_response_id is None:
            logger.debug(f"{self}: Sending full context ({len(full_input)} items)")
            logger.trace(f"{self}: Reason: no previous response")
            return params

        if (
            self._previous_input_length is None
            or self._previous_input_hash is None
            or len(full_input) <= self._previous_input_length
        ):
            logger.debug(f"{self}: Sending full context ({len(full_input)} items)")
            logger.trace(
                f"{self}: Reason: input not longer than previous ({self._previous_input_length})"
            )
            return params

        prefix = full_input[: self._previous_input_length]
        prefix_hash = self._hash_input_items(prefix)
        if prefix_hash != self._previous_input_hash:
            logger.debug(f"{self}: Sending full context ({len(full_input)} items)")
            logger.trace(
                f"{self}: Reason: input prefix hash mismatch "
                f"(previous input: {json.dumps(prefix, indent=2, default=str)}, "
                f"expected hash: {self._previous_input_hash}, "
                f"actual hash: {prefix_hash})"
            )
            return params

        items_after_prefix = full_input[self._previous_input_length :]
        response_output = self._previous_response_output or []

        if not self._starts_with_response_output(items_after_prefix, response_output):
            logger.debug(f"{self}: Sending full context ({len(full_input)} items)")
            logger.trace(
                f"{self}: Reason: response output mismatch after prefix "
                f"(previous response output: {json.dumps(response_output, indent=2, default=str)}, "
                f"items after prefix: {json.dumps(items_after_prefix, indent=2, default=str)})"
            )
            return params

        # The server already knows its own output — skip those items
        items_to_send = items_after_prefix[len(response_output) :]
        cached = self._previous_input_length + len(response_output)
        params["input"] = items_to_send
        params["previous_response_id"] = self._previous_response_id
        logger.debug(
            f"{self}: Sending incremental context via previous_response_id "
            f"({len(items_to_send)} new items, {cached} cached)"
        )
        return params

    @staticmethod
    def _starts_with_response_output(items: list, response_output: list) -> bool:
        """Check whether ``items`` begins with entries that match ``response_output``.

        When using ``previous_response_id``, the server already knows its own
        output.  After confirming that the input prefix matches what we
        previously sent, this method checks whether the items immediately
        following that prefix correspond to the server's response output.
        If they do, those items can be skipped so we send only the truly
        new items (user messages, tool results, etc.).

        For messages, the comparison checks role and text content (extracting
        text from the output's ``output_text`` content parts and comparing
        against the input's content).  For function calls, it matches by
        ``call_id``.  This avoids requiring exact format equality while
        still confirming the items represent the same data.  If the match
        fails for any reason, the caller falls back to sending the full
        context.

        Args:
            items: The input items following the matched prefix.
            response_output: Raw ``output`` array from the previous
                ``response.completed`` event.

        Returns:
            True if the leading items correspond to the response output.
        """
        if len(items) < len(response_output):
            return False

        for output_item, input_item in zip(response_output, items):
            output_type = output_item.get("type")
            if output_type == "message":
                if input_item.get("role") != output_item.get("role", "assistant"):
                    return False
                # Extract text from the output's content array and compare
                # against the input's content (which the adapter stores as
                # a plain string for simple text responses).
                output_content = output_item.get("content", [])
                if isinstance(output_content, list):
                    output_text = "".join(
                        p.get("text", "") for p in output_content if p.get("type") == "output_text"
                    )
                else:
                    output_text = str(output_content)
                input_content = input_item.get("content", "")
                if isinstance(input_content, list):
                    # Adapter may produce multimodal content parts
                    input_text = "".join(
                        p.get("text", "") for p in input_content if p.get("type") == "input_text"
                    )
                else:
                    input_text = str(input_content)
                if output_text != input_text:
                    return False
            elif output_type == "function_call":
                if input_item.get("type") != "function_call" or input_item.get(
                    "call_id"
                ) != output_item.get("call_id"):
                    return False
            elif output_type == "reasoning":
                # Reasoning items round-trip via an LLMSpecificMessage; match by
                # the server-assigned id so the optimization can skip them too.
                if input_item.get("type") != "reasoning" or input_item.get("id") != output_item.get(
                    "id"
                ):
                    return False
            else:
                # Unknown output type — can't confirm match
                return False

        return True

    def _store_previous_response_state(
        self, response_id: str, full_input: list, response_output: list
    ):
        """Store state for the next call's previous_response_id optimization.

        Args:
            response_id: The response ID returned by the server.
            full_input: The complete input items list that was sent.
            response_output: Raw ``output`` array from the ``response.completed``
                event, stored for loose comparison on the next call.
        """
        self._previous_response_id = response_id
        self._previous_input_length = len(full_input)
        self._previous_input_hash = self._hash_input_items(full_input)
        self._previous_response_output = response_output

    def _clear_previous_response_state(self):
        """Clear stored previous_response_id state."""
        self._previous_response_id = None
        self._previous_input_length = None
        self._previous_input_hash = None
        self._previous_response_output = None
        self._previous_response_lane = None

    # -- response lanes -------------------------------------------------------

    def _clear_lane_state(self):
        """Clear response lane tracking state."""
        self._current_response_lane = None
        self._draining_lanes.clear()

    async def _choose_next_response_lane(self) -> str:
        """Choose the lane for the next response.

        Every response goes on a named lane of the connection (the API's
        ``stream_id``), so each of its events says which lane it came from.
        That lets a cancelled response be abandoned rather than waited for:
        WebSocket mode can't stop a response (it ignores ``response.cancel``),
        so an abandoned response drains from its lane while the next one runs
        on another, and its events are discarded as they arrive. The lane is
        free again once the response ends.

        The lane chosen isn't draining, since a lane runs its responses one at
        a time, and isn't the previous response's lane. Each lane caches only
        its latest response, so an abandoned response on the previous
        response's lane would evict the previous response when it ended, and
        the next request couldn't continue from it. Continuing from another
        lane's response (a fork) costs no more than continuing on the same
        lane.

        If every lane is taken, the connection is closed, which ends the
        abandoned responses; the next send opens a new one.

        Returns:
            The lane, as its ``stream_id``.
        """
        for i in range(_LANE_COUNT):
            lane = f"lane-{i}"
            if lane != self._previous_response_lane and lane not in self._draining_lanes:
                return lane
        logger.debug(
            f"{self}: Every lane is draining or holds the previous response — reconnecting"
        )
        await self._disconnect_websocket()
        return "lane-0"

    # -- frame processing -----------------------------------------------------

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process frames for LLM completion requests.

        Args:
            frame: The frame to process.
            direction: The direction of frame processing.
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMContextFrame):
            try:
                await self.push_frame(LLMFullResponseStartFrame())
                await self.start_processing_metrics()
                await self._process_context(frame.context)
            except asyncio.CancelledError:
                # The pipeline cancelled us (e.g. due to an interruption).
                # The response drains from its lane, and the next one goes on
                # another (see _choose_next_response_lane).
                if self._current_response_lane:
                    logger.debug(
                        f"{self}: Abandoning the response on {self._current_response_lane}"
                    )
                    self._draining_lanes.add(self._current_response_lane)
                    self._current_response_lane = None
                raise
            except LLMContextConversionError as e:
                await self.push_error(error_msg=f"Error during inference: {e}", exception=e)
                frame.context.remove_invalid_file_message()
            except Exception as e:
                await self.push_error(error_msg=f"Error during inference: {e}", exception=e)
            finally:
                await self.stop_processing_metrics()
                await self.push_frame(LLMFullResponseEndFrame())
        else:
            await self.push_frame(frame, direction)

    # -- core inference -------------------------------------------------------

    @traced_llm
    async def _process_context(self, context: LLMContext):
        """Run inference over WebSocket with retry and previous_response_id.

        Tries once with the ``previous_response_id`` optimization.  On a
        retriable error (cache miss, connection limit, connection drop, or —
        when ``retry_on_timeout`` is set — a response that produces no output
        in time), clears state and retries once with the full context and no
        timeout.  Transport-level
        ``ConnectionClosed`` errors are handled transparently by
        ``_ws_send``/``_ws_recv`` (auto-reconnect → ``WebsocketReconnectedError``).

        Args:
            context: The LLM context containing conversation history.
        """
        lane = await self._choose_next_response_lane()

        adapter = self.get_llm_adapter()
        self._log_llm_response(context)

        invocation_params = await adapter.get_llm_invocation_params(
            context,
            system_instruction=assert_given(self._settings.system_instruction),
        )

        full_input = invocation_params["input"]

        def build_params(*, apply_optimization: bool) -> dict:
            params = self._build_response_params(invocation_params)
            # WebSocket mode does not use the "stream" parameter.
            params.pop("stream", None)
            if apply_optimization:
                params = self._apply_previous_response_optimization(params, full_input)
            return params

        async def send_and_receive(params: dict, output_timeout_secs: float | None = None):
            await self._ensure_connected()
            await self.start_ttfb_metrics()
            # Set before sending: a cancellation during the send may still let
            # the response go out, and its lane must then count as draining.
            self._current_response_lane = lane
            await self._ws_send({"type": "response.create", "stream_id": lane, **params})
            await self._receive_response_events(
                context,
                full_input,
                output_timeout_secs,
                incremental="previous_response_id" in params,
            )

        async def cleanup():
            self._clear_previous_response_state()
            await self.stop_ttfb_metrics()

        # -- first attempt (with previous_response_id optimization) -----------

        try:
            await send_and_receive(
                build_params(apply_optimization=True),
                output_timeout_secs=self._retry_timeout_secs if self._retry_on_timeout else None,
            )
            return  # Success
        except _ResponseTimeoutError:
            # Dropping the connection also ends the response that produced
            # nothing, so the retry starts on a clean socket.
            logger.warning(
                f"{self}: No output within {self._retry_timeout_secs}s — reconnecting "
                f"and retrying with full context ({len(full_input)} items)"
            )
            await cleanup()
            await self._try_reconnect(report_error=self._report_error)
        except _PreviousResponseNotFoundError:
            logger.warning(
                f"{self}: previous_response_not_found — "
                f"retrying with full context ({len(full_input)} items)"
            )
            await cleanup()
        except _ConnectionLimitReachedError:
            logger.warning(
                f"{self}: WebSocket connection limit reached — "
                f"reconnecting and retrying with full context ({len(full_input)} items)"
            )
            await cleanup()
            await self._try_reconnect(report_error=self._report_error)
        except WebsocketReconnectedError:
            # ConnectionClosed was handled by the base class — connection is
            # fresh, so any connection-local server state is gone.
            logger.warning(
                f"{self}: Connection lost and recovered — "
                f"retrying with full context ({len(full_input)} items)"
            )
            await cleanup()
        except Exception:
            await cleanup()
            raise

        # -- retry with full context (no optimization) ------------------------

        try:
            await send_and_receive(build_params(apply_optimization=False))
        except Exception:
            await cleanup()
            raise

    async def _report_event_usage(self, usage: dict | None):
        """Report the token usage of a response received over the WebSocket."""
        if not usage:
            return
        input_details = usage.get("input_tokens_details") or {}
        output_details = usage.get("output_tokens_details") or {}
        tokens = LLMTokenUsage(
            prompt_tokens=usage.get("input_tokens", 0),
            completion_tokens=usage.get("output_tokens", 0),
            total_tokens=usage.get("total_tokens", 0),
            cache_read_input_tokens=input_details.get("cached_tokens", 0),
            cache_creation_input_tokens=input_details.get("cache_write_tokens", 0),
            reasoning_tokens=output_details.get("reasoning_tokens", 0),
        )
        await self.start_llm_usage_metrics(tokens)

    async def _receive_response_events(
        self,
        context: LLMContext,
        full_input: list,
        output_timeout_secs: float | None = None,
        *,
        incremental: bool = False,
    ):
        """Receive and process WebSocket events until the response completes.

        Args:
            context: The LLM context for the current inference.
            full_input: The complete input items list (for storing state on success).
            output_timeout_secs: How long to wait for the response to start
                producing output before raising ``_ResponseTimeoutError``. Once
                the first output event arrives the wait becomes unbounded, since
                by then content is already on its way downstream and re-issuing
                would duplicate it. None waits indefinitely throughout.
            incremental: Whether the request sent only the new input items via
                ``previous_response_id``.

        Raises:
            _PreviousResponseNotFoundError: Server couldn't find previous response.
            _ConnectionLimitReachedError: 60-minute connection limit reached.
            _ResponseTimeoutError: Response produced no output in time.
            WebsocketReconnectedError: Connection was lost and auto-recovered.
            ConnectionClosed: Connection was lost and could not be recovered.
        """
        function_calls: dict[str, dict[str, str]] = {}
        current_arguments: dict[str, str] = {}
        reasoning_summary_open = False
        has_text = False
        lane = self._current_response_lane

        deadline = time.monotonic() + output_timeout_secs if output_timeout_secs else None

        while True:
            if deadline is None:
                event = await self._ws_recv()
            else:
                try:
                    event = await asyncio.wait_for(
                        self._ws_recv(), timeout=max(deadline - time.monotonic(), 0)
                    )
                except TimeoutError:
                    raise _ResponseTimeoutError(
                        f"No output within {output_timeout_secs}s"
                    ) from None

            event_type = event.get("type")

            # An event on another lane is a draining lane's, from an abandoned
            # response; the lane is free again once that response ends. Events
            # with no stream_id concern the connection, and so the response in
            # flight.
            event_lane = event.get("stream_id")
            if event_lane is not None and event_lane != lane:
                if event_type in _RESPONSE_END_EVENT_TYPES:
                    self._draining_lanes.discard(event_lane)
                continue

            if event_type in _RESPONSE_END_EVENT_TYPES:
                self._current_response_lane = None

            if event_type == "response.created":
                response_id = event.get("response", {}).get("id")
                logger.debug(f"{self}: Response started: {response_id}")
                continue

            # Anything past response.created means the response is under way, so
            # the window for abandoning and re-issuing it has closed.
            deadline = None

            if event_type == "response.output_text.delta":
                await self.stop_ttfb_metrics()
                delta = event.get("delta", "")
                has_text = has_text or bool(delta.strip())
                await self._push_llm_text(delta)

            elif event_type == "response.reasoning_summary_text.delta":
                await self.stop_ttfb_metrics()
                if not reasoning_summary_open:
                    await self.push_frame(LLMThoughtStartFrame())
                    reasoning_summary_open = True
                await self.push_frame(LLMThoughtTextFrame(text=event.get("delta", "")))

            elif event_type == "response.output_item.added":
                await self.stop_ttfb_metrics()
                item = event.get("item", {})
                if item.get("type") == "function_call":
                    # A turn that only calls tools produces no answer text, so the
                    # call itself is what the caller gets and TTFAT ends here
                    # rather than going unmeasured.
                    await self.stop_ttfat_metrics()
                    item_id = item.get("id", "")
                    function_calls[item_id] = {
                        "name": item.get("name", ""),
                        "call_id": item.get("call_id", ""),
                        "arguments": "",
                    }
                    current_arguments[item_id] = ""

            elif event_type == "response.function_call_arguments.delta":
                item_id = event.get("item_id", "")
                if item_id in current_arguments:
                    current_arguments[item_id] += event.get("delta", "")

            elif event_type == "response.function_call_arguments.done":
                item_id = event.get("item_id", "")
                if item_id in function_calls:
                    function_calls[item_id]["arguments"] = event.get("arguments", "")

            elif event_type == "response.output_item.done":
                item = event.get("item", {})
                if item.get("type") == "function_call":
                    item_id = item.get("id", "")
                    if item_id in function_calls:
                        function_calls[item_id]["name"] = item.get("name", "")
                        function_calls[item_id]["call_id"] = item.get("call_id", "")
                        function_calls[item_id]["arguments"] = item.get("arguments", "")
                elif item.get("type") == "reasoning":
                    if reasoning_summary_open:
                        await self.push_frame(LLMThoughtEndFrame())
                        reasoning_summary_open = False
                    await self._append_reasoning_message(
                        item.get("id"),
                        [
                            {"type": "summary_text", "text": s.get("text", "")}
                            for s in (item.get("summary") or [])
                        ],
                        item.get("encrypted_content"),
                    )

            elif event_type == "response.completed":
                response = event.get("response", {})
                await self._report_event_usage(response.get("usage"))

                self._full_model_name = response.get("model")

                # Store state for next call's previous_response_id optimization.
                # Include the response output so the hash covers the assistant's
                # reply — the server already knows it, so we won't resend it.
                response_id = response.get("id")
                response_output = response.get("output") or []
                if response_id:
                    self._store_previous_response_state(response_id, full_input, response_output)
                    self._previous_response_lane = lane

                if not has_text and not function_calls:
                    await self._report_empty_response(
                        response_id, response_output, incremental=incremental
                    )

                break  # Response complete

            elif event_type in ("response.failed", "response.incomplete"):
                response = event.get("response", {})
                # A response cut short or failed is still billed for its tokens.
                await self._report_event_usage(response.get("usage"))
                error_msg = (
                    (response.get("error") or {}).get("message")
                    or (response.get("incomplete_details") or {}).get("reason")
                    or f"Response {event_type.split('.')[-1]}"
                )
                await self.push_error(error_msg=f"LLM response error: {error_msg}")
                break

            elif event_type == "error":
                error = event.get("error", {})
                code = error.get("code", "")
                message = error.get("message", "Unknown error")

                if code == "previous_response_not_found":
                    raise _PreviousResponseNotFoundError(message)
                elif code == "websocket_connection_limit_reached":
                    raise _ConnectionLimitReachedError(message)
                else:
                    await self.push_error(error_msg=f"WebSocket API error: {message}")
                    break

        # Process any function calls
        if function_calls:
            fc_list = self._process_function_calls(context, function_calls)
            await self.run_function_calls(fc_list)


# ---------------------------------------------------------------------------
# HTTP variant
# ---------------------------------------------------------------------------


class OpenAIResponsesHttpLLMService(_BaseOpenAIResponsesLLMService):
    """OpenAI Responses API LLM service using HTTP streaming transport.

    Uses server-sent events (SSE) via the OpenAI Python SDK for streaming
    inference. Each ``_process_context`` call opens a new HTTP connection.

    Unlike the WebSocket variant, this service does not use
    ``previous_response_id`` for incremental context delivery by default
    (or at all, yet).  Over HTTP, ``previous_response_id`` requires
    ``store=True``, which enables OpenAI-side 30-day conversation storage
    — a privacy/compliance tradeoff that many users won't want.  The
    WebSocket variant avoids this because its ``previous_response_id``
    uses a connection-local in-memory cache that works with
    ``store=False`` (nothing is stored long-term).

    Example::

        llm = OpenAIResponsesHttpLLMService(
            api_key=os.getenv("OPENAI_API_KEY"),
            settings=OpenAIResponsesHttpLLMService.Settings(
                system_instruction="You are a helpful assistant.",
            ),
        )
    """

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process frames for LLM completion requests.

        Args:
            frame: The frame to process.
            direction: The direction of frame processing.
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMContextFrame):
            try:
                await self.push_frame(LLMFullResponseStartFrame())
                await self.start_processing_metrics()
                await self._process_context(frame.context)
            except TIMEOUT_EXCEPTIONS as e:
                await self._call_event_handler("on_completion_timeout")
                await self.push_error(error_msg="LLM completion timeout", exception=e)
            except LLMContextConversionError as e:
                await self.push_error(error_msg=f"Error during inference: {e}", exception=e)
                frame.context.remove_invalid_file_message()
            except Exception as e:
                removed = (
                    isinstance(e, (BadRequestError, UnprocessableEntityError))
                    or (isinstance(e, APIStatusError) and e.status_code == 413)
                ) and frame.context.remove_invalid_file_message()
                await self.push_error(
                    error_msg=f"Error during inference: {e}",
                    exception=e,
                    category=classify_openai_error(e)
                    or (ErrorCategory.APPLICATION if removed else None),
                )
            finally:
                await self.stop_processing_metrics()
                await self.push_frame(LLMFullResponseEndFrame())
        else:
            await self.push_frame(frame, direction)

    async def _report_usage(self, usage: ResponseUsage | None):
        """Report a response's token usage, if it carries any."""
        if not usage:
            return
        await self.start_llm_usage_metrics(self._token_usage(usage))

    async def _create_stream(self, params: dict) -> AsyncStream[ResponseStreamEvent]:
        """Open a streaming Responses API request, retrying once on timeout.

        Args:
            params: Parameters for the Responses API call.

        Returns:
            Async stream of response events.
        """
        if not self._retry_on_timeout:
            return await self._client.responses.create(**params)

        try:
            return await asyncio.wait_for(
                self._client.responses.create(**params), timeout=self._retry_timeout_secs
            )
        except (TimeoutError, APITimeoutError):
            # Retry, this time without a timeout so we get a response
            logger.debug(f"{self}: Retrying response creation due to timeout")
            return await self._client.responses.create(**params)

    def _token_usage(self, usage: ResponseUsage) -> LLMTokenUsage:
        """Convert a response's usage into Pipecat's token usage.

        Subclasses for servers that report usage fields OpenAI doesn't override
        this.

        Args:
            usage: The usage reported with the response.

        Returns:
            The token usage to report.
        """
        # Third-party Responses API servers may omit fields the OpenAI SDK treats
        # as required. The SDK's lenient streaming decoder leaves anything omitted
        # as None — at the top level (token counts), as a missing detail
        # sub-object, or as a missing field inside one. Coalesce each to 0 so a
        # partial usage payload can't raise or leak None into metrics.
        input_details = usage.input_tokens_details
        output_details = usage.output_tokens_details
        return LLMTokenUsage(
            prompt_tokens=usage.input_tokens or 0,
            completion_tokens=usage.output_tokens or 0,
            total_tokens=usage.total_tokens or 0,
            cache_read_input_tokens=(input_details.cached_tokens or 0) if input_details else 0,
            cache_creation_input_tokens=(getattr(input_details, "cache_write_tokens", None) or 0)
            if input_details
            else 0,
            reasoning_tokens=(output_details.reasoning_tokens or 0) if output_details else 0,
        )

    @traced_llm
    async def _process_context(self, context: LLMContext):
        adapter = self.get_llm_adapter()
        self._log_llm_response(context)

        invocation_params = await adapter.get_llm_invocation_params(
            context,
            system_instruction=assert_given(self._settings.system_instruction),
        )

        params = self._build_response_params(invocation_params)

        await self.start_ttfb_metrics()

        stream: AsyncStream[ResponseStreamEvent] = await self._create_stream(params)

        # Track function calls across stream events
        function_calls: dict[str, dict[str, str]] = {}  # item_id -> {name, call_id, arguments}
        current_arguments: dict[str, str] = {}  # item_id -> accumulated arguments
        reasoning_summary_open = False
        stream_errored = False
        has_text = False

        # Ensure stream and its async iterator are closed on cancellation/exception
        # to prevent socket leaks and uvloop crashes. Closing the iterator first
        # cascades cleanup through nested async generators (httpx/httpcore internals),
        # preventing uvloop's broken asyncgen finalizer from firing on Python 3.12+
        # (MagicStack/uvloop#699).
        @asynccontextmanager
        async def _closing(stream):
            chunk_iter = stream.__aiter__()
            try:
                yield chunk_iter
            finally:
                # Close the iterator first to cascade cleanup through
                # nested async generators (httpx/httpcore internals).
                if hasattr(chunk_iter, "aclose"):
                    await chunk_iter.aclose()
                # Then close the stream to release HTTP resources.
                if hasattr(stream, "close"):
                    await stream.close()
                elif hasattr(stream, "aclose"):
                    await stream.aclose()

        async with _closing(stream) as event_iter:
            async for event in event_iter:
                if isinstance(event, ResponseTextDeltaEvent):
                    await self.stop_ttfb_metrics()
                    has_text = has_text or bool(event.delta.strip())
                    await self._push_llm_text(event.delta)

                elif isinstance(event, ResponseReasoningSummaryTextDeltaEvent):
                    await self.stop_ttfb_metrics()
                    if not reasoning_summary_open:
                        await self.push_frame(LLMThoughtStartFrame())
                        reasoning_summary_open = True
                    await self.push_frame(LLMThoughtTextFrame(text=event.delta))

                elif isinstance(event, ResponseOutputItemAddedEvent):
                    await self.stop_ttfb_metrics()
                    item = event.item
                    if isinstance(item, ResponseFunctionToolCall):
                        # A turn that only calls tools produces no answer text, so
                        # the call itself is what the caller gets and TTFAT ends
                        # here rather than going unmeasured.
                        await self.stop_ttfat_metrics()
                        item_id = item.id or ""
                        function_calls[item_id] = {
                            "name": item.name,
                            "call_id": item.call_id,
                            "arguments": "",
                        }
                        current_arguments[item_id] = ""

                elif isinstance(event, ResponseFunctionCallArgumentsDeltaEvent):
                    item_id = event.item_id
                    if item_id in current_arguments:
                        current_arguments[item_id] += event.delta

                elif isinstance(event, ResponseFunctionCallArgumentsDoneEvent):
                    item_id = event.item_id
                    if item_id in function_calls:
                        function_calls[item_id]["arguments"] = event.arguments

                elif isinstance(event, ResponseOutputItemDoneEvent):
                    item = event.item
                    if isinstance(item, ResponseFunctionToolCall):
                        item_id = item.id or ""
                        if item_id in function_calls:
                            function_calls[item_id]["name"] = item.name
                            function_calls[item_id]["call_id"] = item.call_id
                            function_calls[item_id]["arguments"] = item.arguments
                    elif isinstance(item, ResponseReasoningItem):
                        if reasoning_summary_open:
                            await self.push_frame(LLMThoughtEndFrame())
                            reasoning_summary_open = False
                        await self._append_reasoning_message(
                            item.id,
                            [
                                {"type": "summary_text", "text": s.text}
                                for s in (item.summary or [])
                            ],
                            item.encrypted_content,
                        )

                elif isinstance(event, ResponseCompletedEvent):
                    response = event.response
                    await self._report_usage(response.usage)

                    # This field is used by @traced_llm for more detailed
                    # model name in tracing spans
                    self._full_model_name = response.model

                    if not has_text and not function_calls:
                        await self._report_empty_response(
                            response.id, [item.model_dump() for item in response.output]
                        )

                elif isinstance(event, ResponseFailedEvent):
                    await self._report_usage(event.response.usage)
                    # As with usage, the detail objects and their fields
                    # are only as reliable as the server; coalesce to a generic
                    # message so a sparse payload still reports something.
                    error = event.response.error
                    message = error.message if error else None
                    await self.push_error(
                        error_msg=f"LLM response error: {message or 'Response failed'}"
                    )
                    stream_errored = True
                    break

                elif isinstance(event, ResponseIncompleteEvent):
                    await self._report_usage(event.response.usage)
                    details = event.response.incomplete_details
                    reason = details.reason if details else None
                    await self.push_error(
                        error_msg=f"LLM response error: {reason or 'Response incomplete'}"
                    )
                    stream_errored = True
                    break

                elif isinstance(event, ResponseErrorEvent):
                    await self.push_error(error_msg=f"Responses API error: {event.message}")
                    stream_errored = True
                    break

        # A stream that ended in a terminal error may have announced a function
        # call whose arguments never finished streaming — drop those rather than
        # run them with fabricated empty arguments. `arguments` is only written
        # by the Done events, so a non-empty string means the call completed
        # (e.g. parallel tool calls finished before a later item was truncated)
        # and it still runs.
        if stream_errored:
            function_calls = {
                item_id: call for item_id, call in function_calls.items() if call["arguments"]
            }

        # Process any function calls
        if function_calls:
            fc_list = self._process_function_calls(context, function_calls)
            await self.run_function_calls(fc_list)


__all__ = [
    "OpenAIResponsesLLMService",
    "OpenAIResponsesHttpLLMService",
    "OpenAIResponsesLLMSettings",
    "OpenAIResponsesReasoningConfig",
]
