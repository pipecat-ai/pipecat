#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Sarvam LLM service implementation using OpenAI-compatible interface."""

import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, cast

from loguru import logger
from openai import NOT_GIVEN as OPENAI_NOT_GIVEN

from pipecat.adapters.llm.services.open_ai_adapter import OpenAILLMInvocationParams, openai_is_given
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.openai.base_llm import OpenAILLMSettings
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.sarvam._sdk import sdk_headers
from pipecat.services.settings import LLMSettings
from pipecat.utils.types import NOT_GIVEN, NotGiven, assert_given, is_given

_SESSION_AFFINITY_HEADER = "x-session-affinity"


@dataclass
class SarvamLLMSettings(OpenAILLMSettings):
    """Settings for SarvamLLMService.

    Parameters:
        wiki_grounding: Sarvam wiki grounding toggle.
        reasoning_effort: Reasoning effort level. ``"none"`` turns reasoning off
            on the models that allow it (``sarvam-105b``, ``gemma4``, the
            ``deepseekv4.1-flash`` models and ``qwen38-27b``); ``glm5.3`` and
            ``glm5.3-flash`` always reason, and accept ``"low"``, ``"high"``
            and ``"max"``. Left unset, every ``/v2`` model other than
            ``sarvam-105b`` is sent its lowest setting (see
            ``use_provider_thinking_default``), while ``sarvam-105b`` keeps
            Sarvam's default and reasons. ``"none"`` makes ``sarvam-105b``
            reply sooner, but it then calls tools less reliably on some Hindi
            and Hinglish requests, answering in text instead.
        session_affinity: Value of the ``x-session-affinity`` header, which has
            Sarvam route the requests of one conversation together, so each
            turn can reuse the prompt cache the earlier turns filled. Use an
            opaque value with no personal data, and a fresh one per
            conversation. Defaults to a random ID per service instance, or to
            the header in ``default_headers`` when that sets one. ``None``
            turns the default off.
        repetition_penalty: Penalty for repeating tokens. Values above 1
            discourage repetition. Sarvam's ``/v1`` API, which serves
            ``sarvam-105b-conversations``, accepts it and ``top_k`` but applies
            neither.
    """

    wiki_grounding: bool | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    reasoning_effort: Literal["none", "low", "medium", "high", "max"] | None | NotGiven = field(
        default_factory=lambda: NOT_GIVEN
    )
    session_affinity: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    repetition_penalty: float | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)


# The lowest reasoning setting each model takes on Sarvam's /v2 API, sent when
# the caller configures no reasoning, keyed by model name. "none" turns
# thinking off; the glm5.3 models always reason, and reject anything below
# "low". sarvam-105b is left out: without reasoning it skips some tool calls on
# Hindi and Hinglish requests, so it keeps Sarvam's default unless configured.
_THINKING_DEFAULTS: dict[str, str] = {
    "deepseekv4.1-flash": "none",
    "deepseekv4.1-flash-1017": "none",
    "deepseekv4.1-flash-1017-interactive": "none",
    "deepseekv4.1-flash-1214": "none",
    "gemma4": "none",
    "glm5.3": "low",
    "glm5.3-flash": "low",
    "qwen38-27b": "none",
}


class SarvamLLMService(OpenAILLMService):
    """A service for interacting with Sarvam's API using the OpenAI-compatible interface.

    This service extends OpenAILLMService to connect to Sarvam's API endpoint while
    maintaining full compatibility with OpenAI's interface and functionality.
    """

    # Sarvam doesn't support the "developer" message role.
    # This value is used by BaseOpenAILLMService when calling the adapter.
    supports_developer_role = False

    _SUPPORTED_MODELS = frozenset(
        {
            "deepseekv4.1-flash",
            "deepseekv4.1-flash-1017",
            "deepseekv4.1-flash-1017-interactive",
            "deepseekv4.1-flash-1214",
            "gemma4",
            "glm5.3",
            "glm5.3-flash",
            "qwen38-27b",
            "sarvam-105b",
            "sarvam-105b-conversations",
        }
    )
    _VISION_MODELS = frozenset({"gemma4", "qwen38-27b"})
    _REASONING_MODELS = frozenset(
        {
            "deepseekv4.1-flash",
            "deepseekv4.1-flash-1017",
            "deepseekv4.1-flash-1017-interactive",
            "deepseekv4.1-flash-1214",
            "gemma4",
            "glm5.3",
            "glm5.3-flash",
            "qwen38-27b",
            "sarvam-105b",
        }
    )
    _WIKI_GROUNDING_MODELS = frozenset({"gemma4", "sarvam-105b"})
    _V1_MODELS = frozenset({"sarvam-105b-conversations"})
    Settings = SarvamLLMSettings
    _settings: Settings
    _requires_api_key = True

    _DEFAULT_BASE_URL = "https://api.sarvam.ai"

    @classmethod
    def _resolve_base_url(cls, model: str) -> str:
        api_version = "v1" if model in cls._V1_MODELS else "v2"
        return f"{cls._DEFAULT_BASE_URL}/{api_version}"

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str | None = None,
        settings: Settings | None = None,
        default_headers: Mapping[str, str] | None = None,
        **kwargs,
    ):
        """Initialize Sarvam LLM service.

        Args:
            api_key: Sarvam API key used for both OpenAI auth and Sarvam subscription header.
            base_url: Sarvam OpenAI-compatible base URL. When ``None``, resolved
                from the model: ``/v1`` for ``sarvam-105b-conversations``,
                ``/v2`` for all other models.
            settings: Runtime-updatable settings.
            default_headers: Additional HTTP headers to include in requests.
            **kwargs: Additional keyword arguments passed to ``OpenAILLMService``.
        """
        default_headers = self._canonical_affinity_header(default_headers or {})

        # Initialize only Sarvam-specific defaults; inherited defaults are
        # provided by the OpenAI base service initialization.
        default_settings = self.Settings(
            model="sarvam-105b",
            wiki_grounding=None,
            reasoning_effort=None,
            session_affinity=None
            if _SESSION_AFFINITY_HEADER in default_headers
            else str(uuid.uuid4()),
            repetition_penalty=None,
        )

        # Apply settings delta (canonical API, always wins)
        if settings is not None:
            default_settings.apply_update(settings)

        model = default_settings.model
        if not isinstance(model, str):
            raise ValueError("Sarvam LLM requires a non-empty model string.")
        self._validate_model(model)

        self._has_custom_base_url = base_url is not None
        if base_url is None:
            base_url = self._resolve_base_url(model)

        super().__init__(
            api_key=api_key,
            base_url=base_url,
            settings=default_settings,
            default_headers=default_headers,
            **kwargs,
        )
        # The /v2 defaults don't apply on /v1, which accepts only low/medium/high.
        self._uses_v1_api = base_url.rstrip("/").endswith("/v1")

    async def _update_settings(self, delta: LLMSettings) -> dict[str, Any]:
        """Apply a settings delta, validating the model and syncing the API version.

        Args:
            delta: An LLM settings delta.

        Returns:
            Dict mapping changed field names to their previous values.

        Raises:
            ValueError: If the delta names a missing or unsupported model.
        """
        # Validate before applying so a rejected delta leaves settings and client untouched.
        if is_given(delta.model):
            if not isinstance(delta.model, str):
                raise ValueError("Sarvam LLM requires a non-empty model string.")
            self._validate_model(delta.model)

        previous_model = self._settings.model
        try:
            return await super()._update_settings(delta)
        finally:
            if not self._has_custom_base_url and self._settings.model != previous_model:
                new_base_url = self._resolve_base_url(cast(str, self._settings.model))
                self._client.base_url = new_base_url
                self._uses_v1_api = new_base_url.rstrip("/").endswith("/v1")

    def create_client(
        self,
        api_key=None,
        base_url=None,
        organization=None,
        project=None,
        default_headers=None,
        **kwargs,
    ):
        """Create OpenAI-compatible client for Sarvam API endpoint.

        Ensures Sarvam auth and SDK identification headers are always attached.
        """
        merged_headers = dict(default_headers or {})
        # sdk_headers() carries Pipecat User-Agent and should override caller-provided value.
        merged_headers.update(sdk_headers())
        if api_key:
            merged_headers["api-subscription-key"] = api_key

        logger.debug(f"Creating Sarvam client with API {base_url}")
        return super().create_client(
            api_key=api_key,
            base_url=base_url,
            organization=organization,
            project=project,
            default_headers=merged_headers,
            **kwargs,
        )

    async def _process_context(self, context: LLMContext):
        """Process a context, pushing an error frame on misconfiguration.

        Validates tool parameters, vision support, and capability support
        before delegating to the base class. Validation failures are pushed as
        non-fatal error frames rather than raised, so an ``LLMSwitcher`` can
        fall back to another service at runtime.
        """
        error = self._validate_request(await self._invocation_params(context))
        if error:
            await self.push_error(error)
            return

        await super()._process_context(context)

    async def run_inference(
        self,
        context: LLMContext,
        max_tokens: int | None = None,
        system_instruction: str | None = None,
        response_schema: dict[str, Any] | None = None,
    ) -> str | None:
        """Run inference, pushing an error frame on misconfiguration.

        Validates tool parameters, vision support, and capability support
        before delegating to the base class. Validation failures are pushed as
        non-fatal error frames rather than raised, so an ``LLMSwitcher`` can
        fall back to another service at runtime.

        Args:
            context: The LLM context containing conversation history.
            max_tokens: Optional maximum number of tokens to generate.
            system_instruction: Optional system instruction for this inference.
            response_schema: Optional JSON schema the reply must follow.

        Returns:
            The LLM's response, or None if the request is invalid or produced
            no response.
        """
        error = self._validate_request(
            await self._invocation_params(context, system_instruction=system_instruction)
        )
        if error:
            await self.push_error(error)
            return None

        return await super().run_inference(
            context,
            max_tokens=max_tokens,
            system_instruction=system_instruction,
            response_schema=response_schema,
        )

    async def _invocation_params(
        self, context: LLMContext, system_instruction: str | None = None
    ) -> OpenAILLMInvocationParams:
        """Derive the invocation params the request will be built from."""
        adapter = self.get_llm_adapter()
        return await adapter.get_llm_invocation_params(
            context,
            system_instruction=system_instruction
            or assert_given(self._settings.system_instruction),
            convert_developer_to_user=not self.supports_developer_role,
        )

    def build_chat_completion_params(self, params_from_context: OpenAILLMInvocationParams) -> dict:
        """Build parameters for Sarvam chat completion request.

        Starts from OpenAI-compatible defaults, then removes unsupported
        request fields and applies Sarvam-specific options.
        """
        params = super().build_chat_completion_params(params_from_context)
        params.pop("stream_options", None)
        params.pop("service_tier", None)

        # Sarvam documents only `max_tokens`, so `max_completion_tokens` is sent
        # under that name. An explicit `max_tokens` wins.
        max_completion_tokens = params.pop("max_completion_tokens", None)
        if isinstance(max_completion_tokens, int) and not isinstance(params.get("max_tokens"), int):
            params["max_tokens"] = max_completion_tokens

        self._merge_extra_body(
            params,
            {
                "top_k": self._settings.top_k,
                "repetition_penalty": self._settings.repetition_penalty,
            },
        )

        model = self._settings.model

        if model in self._WIKI_GROUNDING_MODELS:
            self._merge_extra_body(params, {"wiki_grounding": self._settings.wiki_grounding})

        if (
            model in self._REASONING_MODELS
            and is_given(self._settings.reasoning_effort)
            and self._settings.reasoning_effort is not None
        ):
            params["reasoning_effort"] = self._settings.reasoning_effort

        self._maybe_apply_thinking_default(params)

        extra_headers = self._canonical_affinity_header(params.get("extra_headers") or {})
        session_affinity = assert_given(self._settings.session_affinity)
        if session_affinity is not None:
            extra_headers.setdefault(_SESSION_AFFINITY_HEADER, session_affinity)
        if extra_headers:
            params["extra_headers"] = extra_headers

        return params

    @staticmethod
    def _canonical_affinity_header(headers: Mapping[str, str]) -> dict[str, str]:
        """Copy headers, spelling the session affinity header the way this service does.

        Header names are case-insensitive but the OpenAI client merges headers by
        exact name, so two spellings would send two values.
        """
        return {
            _SESSION_AFFINITY_HEADER if name.lower() == _SESSION_AFFINITY_HEADER else name: value
            for name, value in headers.items()
        }

    def _maybe_apply_thinking_default(self, params: dict[str, Any]):
        """Send the model's lowest reasoning setting when no reasoning is configured.

        Applies the model's entry in ``_THINKING_DEFAULTS``, if it has one. A
        request that already sets ``reasoning_effort``, from the settings or from
        ``extra``, is left as it is. So is every request when
        ``use_provider_thinking_default`` is set. No default is sent to Sarvam's
        ``/v1`` API, which accepts only ``low``, ``medium`` and ``high``. The first
        request for each model logs the setting sent, or that the model runs at
        Sarvam's default.

        Args:
            params: The chat completion params dict (modified in place).
        """
        if "reasoning_effort" in params or "reasoning_effort" in params.get("extra_body", {}):
            return
        model = assert_given(self._settings.model) or ""
        default: dict[str, dict[str, Any]] | None = None
        if not self._uses_v1_api and (effort := _THINKING_DEFAULTS.get(model)) is not None:
            default = {"extra_body": {"reasoning_effort": effort}}
        self._apply_thinking_default(
            params,
            model,
            default,
            can_think=model in self._REASONING_MODELS,
            provider="Sarvam",
            settings_fields="`reasoning_effort`",
        )

    def _validate_request(self, params_from_context: OpenAILLMInvocationParams) -> str | None:
        """Run all pre-request validations, returning an error message or None.

        Returns a human-readable error string when the current configuration
        is incompatible with the selected model (e.g. image input on a
        non-vision model, or ``reasoning_effort`` on a model that doesn't
        support it). Returns ``None`` when the request is valid.
        """
        error = self._check_tool_parameters(params_from_context)
        if error:
            return error

        error = self._check_vision_support(params_from_context)
        if error:
            return error

        return self._check_capability_support()

    def _validate_model(self, model: str):
        if model not in self._SUPPORTED_MODELS:
            allowed = ", ".join(sorted(self._SUPPORTED_MODELS))
            raise ValueError(f"Unsupported Sarvam LLM model '{model}'. Allowed values: {allowed}.")

    def _check_tool_parameters(self, params_from_context: OpenAILLMInvocationParams) -> str | None:
        tools = params_from_context.get("tools", OPENAI_NOT_GIVEN)
        tool_choice = params_from_context.get("tool_choice", OPENAI_NOT_GIVEN)

        has_tools = (
            openai_is_given(tools)
            and tools is not None
            and (not isinstance(tools, list) or len(tools) > 0)
        )
        has_tool_choice = openai_is_given(tool_choice) and tool_choice is not None

        if has_tool_choice and not has_tools:
            return "Sarvam requires non-empty `tools` when `tool_choice` is provided."
        return None

    def _check_vision_support(self, params_from_context: OpenAILLMInvocationParams) -> str | None:
        model = self._settings.model
        if model in self._VISION_MODELS:
            return None

        messages = params_from_context.get("messages", [])
        for message in messages:
            if not isinstance(message, dict):
                continue
            content = message.get("content")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        return (
                            f"Model '{model}' does not support image input. "
                            f"Use a vision-capable model instead."
                        )
        return None

    def _check_capability_support(self) -> str | None:
        """Check whether configured capabilities are supported by the current model.

        Returns an error message when ``reasoning_effort`` or ``wiki_grounding``
        is configured for a model that doesn't support it, so the user gets a
        clear error instead of the setting being silently dropped.
        """
        model = self._settings.model

        if (
            is_given(self._settings.reasoning_effort)
            and self._settings.reasoning_effort is not None
            and model not in self._REASONING_MODELS
        ):
            return (
                f"Model '{model}' does not support reasoning_effort. "
                f"Use a reasoning-capable model instead."
            )

        if (
            is_given(self._settings.wiki_grounding)
            and self._settings.wiki_grounding is not None
            and model not in self._WIKI_GROUNDING_MODELS
        ):
            return (
                f"Model '{model}' does not support wiki_grounding. "
                f"Use a model that supports it instead."
            )

        return None
