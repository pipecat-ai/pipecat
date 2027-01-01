#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""BetterToken LLM service implementation using OpenAI-compatible interface."""

import os
from dataclasses import dataclass

from loguru import logger

from pipecat.services.openai.base_llm import BaseOpenAILLMService
from pipecat.services.openai.llm import OpenAILLMService


@dataclass
class BetterTokenLLMSettings(BaseOpenAILLMService.Settings):
    """Settings for BetterTokenLLMService."""


class BetterTokenLLMService(OpenAILLMService):
    """A service for interacting with BetterToken's OpenAI-compatible API gateway.

    This service extends OpenAILLMService to connect to BetterToken's paid AI API
    gateway (https://bettertoken.ai/en/) while maintaining compatibility with
    OpenAI's chat completions interface.
    """

    Settings = BetterTokenLLMSettings
    _settings: Settings
    _requires_api_key = True
    supports_developer_role = False

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = "https://bettertoken.ai/v1",
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize the BetterToken LLM service.

        Args:
            api_key: The API key for accessing BetterToken's API. Defaults to the
                ``BETTERTOKEN_API_KEY`` environment variable.
            base_url: The base URL for BetterToken's OpenAI-compatible API.
                Defaults to ``"https://bettertoken.ai/v1"``.
            settings: Runtime-updatable settings. Defaults to model
                ``"deepseek-pro"``.
            **kwargs: Additional keyword arguments passed to OpenAILLMService.
        """
        if not api_key:
            api_key = os.environ.get("BETTERTOKEN_API_KEY")

        default_settings = self.Settings(model="deepseek-pro")
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            api_key=api_key,
            base_url=base_url,
            settings=default_settings,
            **kwargs,
        )

    def create_client(self, api_key=None, base_url=None, **kwargs):
        """Create an OpenAI-compatible client for BetterToken.

        Args:
            api_key: The API key for authentication. If None, uses instance default.
            base_url: The base URL for the API. If None, uses instance default.
            **kwargs: Additional keyword arguments for client configuration.

        Returns:
            An OpenAI-compatible client configured for BetterToken.
        """
        logger.debug(f"Creating BetterToken client with api {base_url}")
        return super().create_client(api_key, base_url, **kwargs)
