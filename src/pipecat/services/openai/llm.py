#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""OpenAI LLM service implementation with context aggregators."""

import re
from typing import Any

from openai import NOT_GIVEN as OPENAI_NOT_GIVEN

from pipecat.adapters.llm.services.open_ai_adapter import (
    OpenAILLMInvocationParams,
    openai_is_given,
)
from pipecat.services.openai.base_llm import BaseOpenAILLMService

# The default model and its dated snapshots. Chat Completions accepts tools for
# it only with ``reasoning_effort="none"``, and OpenAI's own default is "medium".
_DEFAULT_MODEL = "gpt-6-luna"
_DEFAULT_MODEL_NAME = re.compile(rf"^{re.escape(_DEFAULT_MODEL)}(-\d{{4}}-\d{{2}}-\d{{2}})?$")


class OpenAILLMService(BaseOpenAILLMService):
    """OpenAI LLM service implementation.

    Provides a complete OpenAI LLM service with context aggregation support.
    Uses the BaseOpenAILLMService for core functionality and adds OpenAI-specific
    context aggregator creation.
    """

    Settings = BaseOpenAILLMService.Settings

    # Subclasses set this to False when ``model`` is a name the user chose, which
    # says nothing about the model behind it.
    _model_is_openai_name = True

    def __init__(
        self,
        *,
        model: str | None = None,
        service_tier: str | None = None,
        params: BaseOpenAILLMService.InputParams | None = None,
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize OpenAI LLM service.

        Args:
            model: The OpenAI model name to use. Defaults to "gpt-6-luna".

                .. deprecated:: 0.0.105
                    Use ``settings=OpenAILLMService.Settings(model=...)`` instead.
                    Will be removed in 2.0.0.

            service_tier: Service tier to use (e.g., "auto", "flex", "priority").
            params: Input parameters for model configuration.

                .. deprecated:: 0.0.105
                    Use ``settings=OpenAILLMService.Settings(...)`` instead.
                    Will be removed in 2.0.0.

            settings: Runtime-updatable settings. When provided alongside deprecated
                parameters, ``settings`` values take precedence.
            **kwargs: Additional arguments passed to the parent BaseOpenAILLMService.
        """
        # 1. Initialize default_settings with hardcoded defaults
        default_settings = self.Settings(
            model=_DEFAULT_MODEL,
            system_instruction=None,
            frequency_penalty=OPENAI_NOT_GIVEN,
            presence_penalty=OPENAI_NOT_GIVEN,
            seed=OPENAI_NOT_GIVEN,
            temperature=OPENAI_NOT_GIVEN,
            top_p=OPENAI_NOT_GIVEN,
            top_k=None,
            max_tokens=OPENAI_NOT_GIVEN,
            max_completion_tokens=OPENAI_NOT_GIVEN,
            filter_incomplete_user_turns=False,
            user_turn_completion_config=None,
            extra={},
        )

        # 2. Apply direct init arg overrides (deprecated)
        if model is not None:
            self._warn_init_param_moved_to_settings("model", "model")
            default_settings.model = model

        # Handle service_tier from deprecated params
        if params is not None and not settings and openai_is_given(params.service_tier):
            service_tier = service_tier or params.service_tier

        # 3. Apply params overrides — only if settings not provided
        if params is not None:
            self._warn_init_param_moved_to_settings("params")
            if not settings:
                default_settings.frequency_penalty = params.frequency_penalty
                default_settings.presence_penalty = params.presence_penalty
                default_settings.seed = params.seed
                default_settings.temperature = params.temperature
                default_settings.top_p = params.top_p
                default_settings.max_tokens = params.max_tokens
                default_settings.max_completion_tokens = params.max_completion_tokens
                if isinstance(params.extra, dict):
                    default_settings.extra = params.extra

        # 4. Apply settings delta (canonical API, always wins)
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(service_tier=service_tier, settings=default_settings, **kwargs)

    def build_chat_completion_params(
        self, params_from_context: OpenAILLMInvocationParams
    ) -> dict[str, Any]:
        """Build parameters for chat completion request.

        Turns reasoning off for ``gpt-6-luna``, the default model. A
        ``reasoning_effort`` in ``extra`` is left as it is, and nothing is sent
        when ``use_provider_thinking_default`` is set.

        Args:
            params_from_context: Parameters, derived from the LLM context, to
                use for the chat completion. Contains messages, tools, and tool
                choice.

        Returns:
            Dictionary of parameters for the chat completion request.
        """
        params = super().build_chat_completion_params(params_from_context)
        # ``extra`` can replace the model, or set ``extra_body`` to None.
        model = params.get("model") or ""
        if params.get("extra_body") is None:
            params.pop("extra_body", None)
        configured = "reasoning_effort" in params or "reasoning_effort" in params.get(
            "extra_body", {}
        )
        is_default_model = self._model_is_openai_name and _DEFAULT_MODEL_NAME.match(model)
        if not configured and is_default_model:
            self._apply_thinking_default(
                params,
                model,
                {"extra_body": {"reasoning_effort": "none"}},
                can_think=True,
                provider="OpenAI",
                settings_fields='`extra={"reasoning_effort": ...}`',
            )
        return params
