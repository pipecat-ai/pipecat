#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Inference.net LLM service implementation using OpenAI-compatible interface."""

from dataclasses import dataclass

from loguru import logger

from pipecat.services.openai.base_llm import BaseOpenAILLMService
from pipecat.services.openai.llm import OpenAILLMService


@dataclass
class InferenceNetLLMSettings(BaseOpenAILLMService.Settings):
    """Settings for InferenceNetLLMService."""

    pass


class InferenceNetLLMService(OpenAILLMService):
    """A service for interacting with Inference.net's API using the OpenAI-compatible interface.

    This service extends OpenAILLMService to connect to Inference.net's API endpoint while
    maintaining full compatibility with OpenAI's interface and functionality. Live model IDs
    and pricing are published at https://inference.net/models.json.
    """

    Settings = InferenceNetLLMSettings
    _settings: Settings
    _requires_api_key = True

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://api.inference.net/v1",
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize Inference.net LLM service.

        Args:
            api_key: The API key for accessing Inference.net's API.
            base_url: The base URL for Inference.net's OpenAI-compatible API. Defaults to
                ``"https://api.inference.net/v1"``.
            settings: Runtime-updatable settings. When provided alongside deprecated
                parameters, ``settings`` values take precedence.
            **kwargs: Additional keyword arguments passed to OpenAILLMService.
        """
        default_settings = self.Settings(
            model="deepseek-v4.1-flash",
        )

        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            api_key=api_key,
            base_url=base_url,
            settings=default_settings,
            **kwargs,
        )

    def create_client(self, api_key=None, base_url=None, **kwargs):
        """Create OpenAI-compatible client for Inference.net API endpoint.

        Args:
            api_key: The API key to use for the client. If None, uses instance api_key.
            base_url: The base URL for the API. If None, uses instance base_url.
            **kwargs: Additional keyword arguments passed to the parent create_client method.

        Returns:
            An OpenAI-compatible client configured for Inference.net's API.
        """
        logger.debug(f"Creating Inference.net client with api {base_url}")
        return super().create_client(api_key, base_url, **kwargs)
