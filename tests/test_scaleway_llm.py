#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for ScalewayLLMService: the endpoint it connects to and reasoning effort."""

from unittest.mock import patch

import pytest

from pipecat.services.scaleway.llm import ScalewayLLMService


def test_default_endpoint():
    service = ScalewayLLMService(api_key="scaleway-key")
    assert str(service._client.base_url) == "https://api.scaleway.ai/v1/"


def test_project_id_selects_the_project_endpoint():
    service = ScalewayLLMService(api_key="scaleway-key", project_id="my-project")
    assert str(service._client.base_url) == "https://api.scaleway.ai/my-project/v1/"


def test_base_url_points_to_a_dedicated_deployment():
    url = "https://my-deployment.ifr.fr-par.scaleway.com/v1"
    service = ScalewayLLMService(api_key="scaleway-key", base_url=url)
    assert str(service._client.base_url) == url + "/"


def test_project_id_and_base_url_together_are_rejected():
    with pytest.raises(ValueError, match="either project_id or base_url"):
        ScalewayLLMService(
            api_key="scaleway-key",
            project_id="my-project",
            base_url="https://my-deployment.ifr.fr-par.scaleway.com/v1",
        )


def _service(**settings_kwargs):
    with patch.object(ScalewayLLMService, "create_client"):
        return ScalewayLLMService(
            api_key="scaleway-key",
            settings=ScalewayLLMService.Settings(**settings_kwargs),
        )


def test_reasoning_effort_reaches_the_request():
    params = _service(reasoning_effort="none").build_chat_completion_params({})
    assert params["reasoning_effort"] == "none"


def test_reasoning_effort_is_omitted_when_unset():
    params = _service().build_chat_completion_params({})
    assert "reasoning_effort" not in params


def test_extra_reasoning_effort_wins():
    service = _service(reasoning_effort="none", extra={"reasoning_effort": "low"})
    params = service.build_chat_completion_params({})
    assert params["reasoning_effort"] == "low"
