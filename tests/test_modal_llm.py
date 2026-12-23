#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for Modal LLM service."""

import json
from unittest.mock import patch

import pytest

from pipecat.frames.frames import LLMContextFrame, MetricsFrame
from pipecat.metrics.metrics import LLMUsageMetricsData
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.modal.llm import ModalLLMService
from pipecat.tests.utils import run_test
from tests.openai_http_helpers import answered_by, http

MODEL = "my-endpoint.us-west.modal.direct"
MODAL_ENV_VARS = (
    "MODAL_PROXY_TOKEN",
    "MODAL_PROXY_TOKEN_ID",
    "MODAL_PROXY_TOKEN_SECRET",
)


@pytest.fixture
def service_factory(monkeypatch):
    """Build a ModalLLMService without opening a client connection."""

    def _build(env=None, **kwargs):
        for var in MODAL_ENV_VARS:
            monkeypatch.delenv(var, raising=False)
        for var, value in (env or {}).items():
            monkeypatch.setenv(var, value)
        with patch.object(ModalLLMService, "create_client") as mock_create_client:
            service = ModalLLMService(**kwargs)
        return service, mock_create_client

    return _build


def _settings(**kwargs):
    return ModalLLMService.Settings(**kwargs)


def test_missing_model_raises(service_factory):
    """Modal endpoints are per-user, so the service can't default the model."""
    with pytest.raises(ValueError, match="requires a model"):
        service_factory(api_key="test-key")


def test_empty_model_raises(service_factory):
    """An empty model string is rejected like a missing one."""
    with pytest.raises(ValueError, match="requires a model"):
        service_factory(api_key="test-key", settings=_settings(model=""))


def test_missing_api_key_raises(service_factory):
    """Without a token argument or either env var form, construction fails."""
    with pytest.raises(ValueError, match="requires an api_key"):
        service_factory(settings=_settings(model=MODEL))


def test_api_key_argument_is_used(service_factory):
    """An explicit proxy token wins over the environment."""
    _, mock_create_client = service_factory(
        env={"MODAL_PROXY_TOKEN": "env-token"},
        api_key="test-key",
        settings=_settings(model=MODEL),
    )

    assert mock_create_client.call_args.kwargs["api_key"] == "test-key"


def test_proxy_token_env_var_is_used(service_factory):
    """MODAL_PROXY_TOKEN is the combined token used as the API key."""
    _, mock_create_client = service_factory(
        env={"MODAL_PROXY_TOKEN": "env-token"},
        settings=_settings(model=MODEL),
    )

    assert mock_create_client.call_args.kwargs["api_key"] == "env-token"


def test_token_id_secret_pair_is_combined(service_factory):
    """The ID/secret pair joins with a dot, matching Modal's proxy token format."""
    _, mock_create_client = service_factory(
        env={"MODAL_PROXY_TOKEN_ID": "wk-id", "MODAL_PROXY_TOKEN_SECRET": "ws-secret"},
        settings=_settings(model=MODEL),
    )

    assert mock_create_client.call_args.kwargs["api_key"] == "wk-id.ws-secret"


def test_proxy_token_wins_over_id_secret_pair(service_factory):
    """The combined token takes precedence over the pair, as documented."""
    _, mock_create_client = service_factory(
        env={
            "MODAL_PROXY_TOKEN": "env-token",
            "MODAL_PROXY_TOKEN_ID": "wk-id",
            "MODAL_PROXY_TOKEN_SECRET": "ws-secret",
        },
        settings=_settings(model=MODEL),
    )

    assert mock_create_client.call_args.kwargs["api_key"] == "env-token"


def test_blank_api_key_falls_back_to_env(service_factory):
    """An empty api_key argument doesn't shadow the environment."""
    _, mock_create_client = service_factory(
        env={"MODAL_PROXY_TOKEN": "env-token"},
        api_key="",
        settings=_settings(model=MODEL),
    )

    assert mock_create_client.call_args.kwargs["api_key"] == "env-token"


def test_base_url_derives_region_from_endpoint_hostname(service_factory):
    """The gateway region comes from the endpoint hostname's region segment."""
    _, mock_create_client = service_factory(
        api_key="test-key",
        settings=_settings(model="my-endpoint.eu-west.modal.direct"),
    )

    assert (
        mock_create_client.call_args.kwargs["base_url"]
        == "https://inference.eu-west.modal.direct/v1"
    )


def test_base_url_region_with_multi_part_hostname(service_factory):
    """Workspace-prefixed hostnames still expose the region as the segment before modal.direct."""
    _, mock_create_client = service_factory(
        api_key="test-key",
        settings=_settings(model="workspace-env--my-endpoint.us-east.modal.direct"),
    )

    assert (
        mock_create_client.call_args.kwargs["base_url"]
        == "https://inference.us-east.modal.direct/v1"
    )


def test_base_url_falls_back_to_us_west_without_region_segment(service_factory):
    """A hostname too short to carry a region doesn't leak a segment into the gateway URL."""
    _, mock_create_client = service_factory(
        api_key="test-key",
        settings=_settings(model="foo.modal.direct"),
    )

    assert (
        mock_create_client.call_args.kwargs["base_url"]
        == "https://inference.us-west.modal.direct/v1"
    )


def test_base_url_falls_back_to_us_west_for_non_hostname_model(service_factory):
    """A model that isn't a .modal.direct hostname uses the default region."""
    _, mock_create_client = service_factory(
        api_key="test-key",
        settings=_settings(model="my-endpoint"),
    )

    assert (
        mock_create_client.call_args.kwargs["base_url"]
        == "https://inference.us-west.modal.direct/v1"
    )


def test_explicit_base_url_wins(service_factory):
    """A dedicated Endpoint or self-hosted URL bypasses the shared gateway."""
    _, mock_create_client = service_factory(
        api_key="test-key",
        base_url="https://dedicated.example.com/v1",
        settings=_settings(model="my-endpoint.eu-west.modal.direct"),
    )

    assert mock_create_client.call_args.kwargs["base_url"] == "https://dedicated.example.com/v1"


def test_model_reaches_the_request(service_factory):
    """The endpoint hostname is sent as the model."""
    service, _ = service_factory(api_key="test-key", settings=_settings(model=MODEL))

    params = service.build_chat_completion_params({})

    assert params["model"] == MODEL


def test_affinity_key_defaults_to_an_id_per_service(service_factory):
    """Each service instance routes its conversation with its own key."""
    keys = []
    for _ in range(2):
        _, mock_create_client = service_factory(api_key="test-key", settings=_settings(model=MODEL))
        headers = mock_create_client.call_args.kwargs["default_headers"]
        keys.append(headers["Modal-Routing-Affinity-Key"])

    assert all(keys)
    assert keys[0] != keys[1]


def test_default_headers_override_the_affinity_key(service_factory):
    """The caller's headers are kept, and win over the random key."""
    headers = {"X-Custom": "kept", "Modal-Routing-Affinity-Key": "conversation"}
    _, mock_create_client = service_factory(
        api_key="test-key", settings=_settings(model=MODEL), default_headers=headers
    )

    assert mock_create_client.call_args.kwargs["default_headers"] == headers


async def _reported_usage(**usage):
    """The token usage a service reports for a completion that Modal answers with `usage`."""

    def handler(request):
        chunk = {
            "id": "1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": MODEL,
            "choices": [],
            "usage": usage,
        }
        return http.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode(),
        )

    with answered_by("pipecat.services.openai.base_llm", handler):
        service = ModalLLMService(api_key="test-key", settings=_settings(model=MODEL))

    context = LLMContext(messages=[{"role": "user", "content": "Hello"}])
    down_frames, _ = await run_test(
        service,
        frames_to_send=[LLMContextFrame(context)],
        pipeline_params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
    )
    (tokens,) = [
        data.value
        for frame in down_frames
        if isinstance(frame, MetricsFrame)
        for data in frame.data
        if isinstance(data, LLMUsageMetricsData)
    ]
    return tokens


@pytest.mark.asyncio
async def test_reasoning_tokens_read_from_top_level_usage():
    """Modal reports reasoning as a top-level usage field, which the service reads."""
    tokens = await _reported_usage(
        completion_tokens=45, prompt_tokens=24, total_tokens=69, reasoning_tokens=43
    )

    assert tokens.reasoning_tokens == 43
    assert tokens.completion_tokens == 45


@pytest.mark.asyncio
async def test_reasoning_tokens_unreported_when_absent():
    """Usage without the field reads as not reported rather than zero."""
    tokens = await _reported_usage(completion_tokens=2, prompt_tokens=24, total_tokens=26)

    assert tokens.reasoning_tokens is None


@pytest.mark.asyncio
async def test_developer_messages_are_converted_to_user(service_factory):
    """Modal's serving stack doesn't support the "developer" role, so it's sent as "user"."""
    service, _ = service_factory(api_key="test-key", settings=_settings(model=MODEL))
    context = LLMContext(
        messages=[
            {"role": "developer", "content": "Be terse."},
            {"role": "user", "content": "Hello"},
        ]
    )

    params = await service.get_llm_adapter().get_llm_invocation_params(
        context, convert_developer_to_user=not service.supports_developer_role
    )

    assert params["messages"][0]["role"] == "user"
