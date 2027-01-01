#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for BetterToken LLM service."""

from unittest.mock import patch

import pytest

from pipecat.services.bettertoken.llm import BetterTokenLLMService


@pytest.fixture
def service_factory(monkeypatch):
    """Build a BetterTokenLLMService without opening a network client."""

    def _build(env=None, **kwargs):
        monkeypatch.delenv("BETTERTOKEN_API_KEY", raising=False)
        for var, value in (env or {}).items():
            monkeypatch.setenv(var, value)
        with patch.object(BetterTokenLLMService, "create_client") as mock_create_client:
            service = BetterTokenLLMService(**kwargs)
        return service, mock_create_client

    return _build


def test_missing_api_key_raises(service_factory):
    """Construction fails when neither api_key nor BETTERTOKEN_API_KEY is provided."""
    with pytest.raises(ValueError, match="requires an api_key"):
        service_factory()


def test_api_key_argument_wins_over_env(service_factory):
    """An explicit api_key argument takes precedence over BETTERTOKEN_API_KEY."""
    _, mock_create_client = service_factory(
        env={"BETTERTOKEN_API_KEY": "env-key"},
        api_key="arg-key",
    )

    assert mock_create_client.call_args.kwargs["api_key"] == "arg-key"
    assert mock_create_client.call_args.kwargs["base_url"] == "https://bettertoken.ai/v1"


def test_api_key_env_fallback_and_defaults(service_factory):
    """BETTERTOKEN_API_KEY is used when api_key is omitted, with expected defaults."""
    service, mock_create_client = service_factory(
        env={"BETTERTOKEN_API_KEY": "env-key"},
    )

    assert mock_create_client.call_args.kwargs["api_key"] == "env-key"
    assert mock_create_client.call_args.kwargs["base_url"] == "https://bettertoken.ai/v1"
    assert service._settings.model == "deepseek-pro"
    assert service.supports_developer_role is False


def test_custom_settings_and_base_url(service_factory):
    """Custom model settings and base_url override the defaults."""
    service, mock_create_client = service_factory(
        api_key="arg-key",
        base_url="https://custom.bettertoken.ai/v1",
        settings=BetterTokenLLMService.Settings(model="claude-sonnet-5-5"),
    )

    assert mock_create_client.call_args.kwargs["base_url"] == "https://custom.bettertoken.ai/v1"
    assert service._settings.model == "claude-sonnet-5-5"
