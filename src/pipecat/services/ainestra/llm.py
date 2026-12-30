#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Ainestra Cloud LLM service implementation using OpenAI-compatible interface."""

from dataclasses import dataclass

from loguru import logger

from pipecat.services.openai.base_llm import BaseOpenAILLMService
from pipecat.services.openai.llm import OpenAILLMService


@dataclass
class AinestraLLMSettings(BaseOpenAILLMService.Settings):
    """Settings for AinestraLLMService."""


class AinestraLLMService(OpenAILLMService):
    """A service for interacting with Ainestra Cloud's API using the OpenAI-compatible interface.

    This service extends OpenAILLMService to connect to Ainestra Cloud's
    OpenAI-compatible gateway while maintaining full compatibility with OpenAI's
    interface and functionality. Both single-group model IDs (for example
    ``"deepseek-v4.1-flash"`` or ``"gpt-6.3-astra"``) and multi-group aggregate
    key identifiers (``"<route_slug>/<model>"``, for example
    ``"chatgpt-plus/gpt-6.3-astra"``) are passed through unchanged.
    """

    Settings = AinestraLLMSettings
    _settings: Settings
    _requires_api_key = True
    supports_developer_role = False

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://api.ainestracloud.com/v1",
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize Ainestra Cloud LLM service.

        Args:
            api_key: The API key for accessing Ainestra Cloud's API.
            base_url: The base URL for Ainestra Cloud API.
                Defaults to ``"https://api.ainestracloud.com/v1"``.
            settings: Runtime-updatable settings. Defaults to
                ``model="deepseek-v4.1-flash"``. Multi-group aggregate keys can
                supply ``"<route_slug>/<model>"`` identifiers directly.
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
        """Create OpenAI-compatible client for Ainestra Cloud API endpoint.

        Args:
            api_key: The API key to use for the client. If None, uses instance api_key.
            base_url: The base URL for the API. If None, uses instance base_url.
            **kwargs: Additional keyword arguments passed to the parent client creation method.

        Returns:
            An OpenAI-compatible client configured for Ainestra Cloud's API.
        """
        logger.debug(f"Creating Ainestra Cloud client with api {base_url}")
        return super().create_client(api_key, base_url, **kwargs)
