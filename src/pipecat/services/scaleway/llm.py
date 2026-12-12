#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Scaleway Generative APIs LLM service implementation using OpenAI-compatible interface."""

from dataclasses import dataclass, field

from loguru import logger

from pipecat.adapters.llm.services.open_ai_adapter import OpenAILLMInvocationParams
from pipecat.services.openai.base_llm import BaseOpenAILLMService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.utils.types import NOT_GIVEN, NotGiven, is_given

SCALEWAY_API_URL = "https://api.scaleway.ai"


@dataclass
class ScalewayLLMSettings(BaseOpenAILLMService.Settings):
    """Settings for ScalewayLLMService.

    Parameters:
        reasoning_effort: How much the model reasons before answering. "none"
            turns reasoning off, which lowers response latency, and most models
            accept it; ``gpt-oss-120b`` accepts "low", "medium" and "high" but
            not "none". When unset, Scaleway's per-model default applies, which
            is reasoning on.
    """

    reasoning_effort: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)


class ScalewayLLMService(OpenAILLMService):
    """A service for interacting with Scaleway Generative APIs.

    This service extends OpenAILLMService to connect to Scaleway's OpenAI-compatible
    API endpoint while maintaining full compatibility with OpenAI's interface and
    functionality.

    The endpoint is chosen as follows:

    - Neither ``project_id`` nor ``base_url``: the shared Generative APIs
      endpoint, billed to the API key's default project.
    - ``project_id``: the shared endpoint, billed to that project.
    - ``base_url``: any other endpoint, such as a Generative APIs Dedicated
      Deployment (``https://<deployment-id>.ifr.fr-par.scaleway.com/v1``) or
      its endpoint on a Private Network.
    """

    Settings = ScalewayLLMSettings
    _settings: Settings
    _requires_api_key = True

    # Not every model on Scaleway accepts the "developer" message role.
    # This value is used by BaseOpenAILLMService when calling the adapter.
    supports_developer_role = False

    def __init__(
        self,
        *,
        api_key: str,
        project_id: str | None = None,
        base_url: str | None = None,
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize the Scaleway LLM service.

        Args:
            api_key: The Scaleway API secret key.
            project_id: The Scaleway Project to bill on the shared Generative APIs
                endpoint. Defaults to the API key's default project. Cannot be
                combined with ``base_url``.
            base_url: The base URL of another endpoint, such as a Dedicated
                Deployment. Defaults to the shared Generative APIs endpoint.
                Cannot be combined with ``project_id``.
            settings: Runtime-updatable settings. When provided alongside deprecated
                parameters, ``settings`` values take precedence.
            **kwargs: Additional keyword arguments passed to OpenAILLMService.

        Raises:
            ValueError: If both ``project_id`` and ``base_url`` are given.
        """
        if project_id and base_url:
            raise ValueError(
                "ScalewayLLMService: pass either project_id or base_url, not both. "
                "project_id selects the project on the shared endpoint; base_url "
                "points to another endpoint, such as a Dedicated Deployment."
            )
        if base_url is None:
            base_url = (
                f"{SCALEWAY_API_URL}/{project_id}/v1" if project_id else f"{SCALEWAY_API_URL}/v1"
            )

        # Initialize default_settings with hardcoded defaults
        default_settings = self.Settings(
            model="qwen3.6-35b-a3b",
            reasoning_effort=None,
        )

        # Apply settings delta (canonical API, always wins)
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(api_key=api_key, base_url=base_url, settings=default_settings, **kwargs)

    def create_client(self, api_key=None, base_url=None, **kwargs):
        """Create OpenAI-compatible client for the Scaleway API endpoint.

        Args:
            api_key: The API key for authentication. If None, uses instance default.
            base_url: The base URL for the API. If None, uses instance default.
            **kwargs: Additional keyword arguments for client configuration.

        Returns:
            An OpenAI-compatible client configured for Scaleway's API.
        """
        logger.debug(f"Creating Scaleway client with api {base_url}")
        return super().create_client(api_key, base_url, **kwargs)

    def build_chat_completion_params(self, params_from_context: OpenAILLMInvocationParams) -> dict:
        """Build parameters for a Scaleway chat completion request.

        Extends the base OpenAI parameters with Scaleway's reasoning effort control.

        Args:
            params_from_context: Parameters, derived from the LLM context, to
                use for the chat completion. Contains messages, tools, and tool
                choice.

        Returns:
            Dictionary of parameters for the chat completion request.
        """
        params = super().build_chat_completion_params(params_from_context)

        reasoning_effort = self._settings.reasoning_effort
        if is_given(reasoning_effort) and reasoning_effort is not None:
            params.setdefault("reasoning_effort", reasoning_effort)

        return params
