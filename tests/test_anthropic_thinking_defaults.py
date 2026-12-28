#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the lowest-thinking default and effort setting in AnthropicLLMService."""

import io
from typing import Any

import pytest
from loguru import logger

from pipecat.frames.frames import LLMContextFrame, LLMUpdateSettingsFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.anthropic.llm import AnthropicLLMService
from pipecat.tests.utils import run_test
from tests.anthropic_llm_helpers import FakeAnthropicClient


def _context() -> LLMContext:
    return LLMContext(messages=[{"role": "user", "content": "hi"}])


async def _request(settings: AnthropicLLMService.Settings, **kwargs) -> dict[str, Any]:
    """Return the request params run_inference sends for a service with these settings."""
    client = FakeAnthropicClient()
    service = AnthropicLLMService(api_key="test-key", settings=settings, client=client)

    await service.run_inference(_context(), **kwargs)

    return client.requests[0]


def _reasoning(request: dict[str, Any]) -> dict[str, Any]:
    """Return the request fields that decide how much the model thinks."""
    return {name: request[name] for name in ("thinking", "output_config") if name in request}


async def _applied_default(model: str, **kwargs) -> dict[str, Any]:
    """Return the reasoning fields the service sends for a model with nothing configured."""
    return _reasoning(await _request(AnthropicLLMService.Settings(model=model), **kwargs))


async def _stream(
    *models: str, level: str = "INFO", **settings: Any
) -> tuple[list[dict[str, Any]], list[str]]:
    """Stream two responses per model in turn, switching models with a settings update.

    Returns:
        The streaming requests sent, and the thinking-default log lines at
        ``level`` and above.
    """
    client = FakeAnthropicClient()
    service = AnthropicLLMService(
        api_key="test-key",
        settings=AnthropicLLMService.Settings(model=models[0], **settings),
        client=client,
    )
    frames = []
    for model in models:
        frames += [
            LLMUpdateSettingsFrame(delta=AnthropicLLMService.Settings(model=model)),
            LLMContextFrame(_context()),
            LLMContextFrame(_context()),
        ]
    sink = io.StringIO()
    handler_id = logger.add(
        sink,
        level=level,
        format="{level} {message}",
        filter=lambda record: "thinking" in record["message"],
    )
    try:
        await run_test(service, frames_to_send=frames)
    finally:
        logger.remove(handler_id)
    return client.requests, sink.getvalue().splitlines()


# --- default thinking config per model --------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model",
    [
        "claude-opus-5",
        "claude-sonnet-5",
        "claude-opus-4-8",
        "claude-sonnet-4-6",
        "claude-haiku-4-5",
    ],
)
async def test_models_that_allow_it_get_thinking_disabled(model):
    """Turning thinking off is the lowest setting wherever a model allows it."""
    assert await _applied_default(model) == {"thinking": {"type": "disabled"}}


@pytest.mark.asyncio
async def test_sonnet_5_5_gets_between_tools():
    """Sonnet 5.5 rejects "disabled"; "between_tools" is its lowest setting."""
    assert await _applied_default("claude-sonnet-5-5") == {"thinking": {"type": "between_tools"}}


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["claude-opus-5-5", "claude-fable-5-1", "claude-fable-5"])
async def test_models_that_always_think_get_low_effort(model):
    """Models whose thinking can't be turned off get the lowest effort instead."""
    assert await _applied_default(model) == {"output_config": {"effort": "low"}}


@pytest.mark.asyncio
async def test_haiku_5_5_gets_low_effort():
    """Haiku 5.5 speaks its reasoning with thinking disabled, so it gets low effort."""
    assert await _applied_default("claude-haiku-5-5") == {"output_config": {"effort": "low"}}


@pytest.mark.asyncio
async def test_low_effort_joins_a_response_schema_in_output_config():
    """The effort default doesn't displace a response schema already in output_config."""
    schema = {"type": "object"}

    reasoning = await _applied_default("claude-opus-5-5", response_schema=schema)

    assert reasoning["output_config"] == {
        "format": {"type": "json_schema", "schema": schema},
        "effort": "low",
    }


@pytest.mark.asyncio
async def test_every_id_form_of_a_model_is_recognized():
    """Bedrock prefixes, Vertex versions and dated snapshots name the same model."""
    for model in (
        "anthropic.claude-sonnet-5",
        "us.anthropic.claude-sonnet-5",
        "claude-sonnet-5@20260630",
        "claude-sonnet-5-20260630",
        "claude-haiku-4-5-20251001",
        "anthropic.claude-haiku-4-5-20251001-v1:0",
    ):
        assert await _applied_default(model) == {"thinking": {"type": "disabled"}}, model


@pytest.mark.asyncio
async def test_unlisted_models_run_at_anthropics_default():
    """Only listed models get a thinking default, so a new model is never guessed at."""
    for model in ("claude-sonnet-6", "claude-mythos-5", "claude-3-5-sonnet-20241022"):
        assert await _applied_default(model) == {}, model


# --- explicit configuration wins --------------------------------------------


@pytest.mark.asyncio
async def test_a_configured_thinking_config_is_left_alone():
    """An explicit thinking config wins over the low-latency default."""
    request = await _request(
        AnthropicLLMService.Settings(
            model="claude-sonnet-5",
            thinking=AnthropicLLMService.ThinkingConfig(type="adaptive", display="summarized"),
        )
    )

    assert request["thinking"] == {"type": "adaptive", "display": "summarized"}


@pytest.mark.asyncio
async def test_thinking_passed_through_extra_is_left_alone():
    """A thinking config in extra wins too."""
    request = await _request(
        AnthropicLLMService.Settings(
            model="claude-sonnet-5", extra={"thinking": {"type": "adaptive"}}
        )
    )

    assert request["thinking"] == {"type": "adaptive"}


@pytest.mark.asyncio
async def test_a_configured_effort_replaces_the_thinking_default():
    """Effort and thinking together decide how much the model thinks, so either one wins."""
    request = await _request(AnthropicLLMService.Settings(model="claude-sonnet-5", effort="low"))

    assert "thinking" not in request
    assert request["output_config"] == {"effort": "low"}


@pytest.mark.asyncio
async def test_effort_passed_through_extra_replaces_the_thinking_default():
    """An effort in extra wins too."""
    request = await _request(
        AnthropicLLMService.Settings(
            model="claude-sonnet-5", extra={"output_config": {"effort": "low"}}
        )
    )

    assert "thinking" not in request
    assert request["output_config"] == {"effort": "low"}


# --- effort setting ------------------------------------------------------------


@pytest.mark.asyncio
async def test_effort_is_omitted_when_unset():
    """Without an effort setting, only a default can add one."""
    request = await _request(AnthropicLLMService.Settings(model="claude-sonnet-5"))

    assert "output_config" not in request


@pytest.mark.asyncio
async def test_effort_and_response_schema_share_output_config():
    """A response schema doesn't displace the effort setting, nor the reverse."""
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}

    request = await _request(
        AnthropicLLMService.Settings(model="claude-opus-5-5", effort="medium"),
        response_schema=schema,
    )

    assert request["output_config"] == {
        "effort": "medium",
        "format": {"type": "json_schema", "schema": schema},
    }


# --- logging -------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_applied_default_is_logged_once_per_model():
    """The developer learns what Pipecat sent, and when to change it, once per model."""
    _, lines = await _stream("claude-sonnet-5", "claude-sonnet-5-20260630", "claude-opus-5-5")

    assert len(lines) == 3
    assert all(line.startswith("INFO") for line in lines)
    assert "thinking={'type': 'disabled'} to claude-sonnet-5," in lines[0]
    assert "multistep reasoning" in lines[0]
    assert "set `thinking` or `effort`" in lines[0]
    assert "to claude-sonnet-5-20260630," in lines[1]
    assert "output_config={'effort': 'low'} to claude-opus-5-5," in lines[2]


@pytest.mark.asyncio
async def test_an_unlisted_claude_model_is_warned_about_once():
    """A Claude model without a default may think before replying, so the developer hears."""
    _, lines = await _stream("claude-sonnet-6")

    assert len(lines) == 1
    assert lines[0].startswith("WARNING")
    assert "no thinking default for claude-sonnet-6" in lines[0]


@pytest.mark.asyncio
async def test_nothing_is_logged_for_a_model_id_that_names_no_claude_model():
    """A Bedrock inference profile ARN doesn't say which model it runs."""
    profile = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123"
    _, lines = await _stream(profile)

    assert lines == []


@pytest.mark.asyncio
async def test_nothing_is_logged_when_reasoning_is_configured():
    """An explicit setting is the developer's choice, and needs no comment."""
    thinking = AnthropicLLMService.ThinkingConfig(type="adaptive")
    _, thinking_lines = await _stream("claude-sonnet-6", thinking=thinking)
    _, effort_lines = await _stream("claude-sonnet-6", effort="low")

    assert thinking_lines == []
    assert effort_lines == []


# --- use_provider_thinking_default -------------------------------------------


@pytest.mark.asyncio
async def test_use_provider_thinking_default_runs_at_anthropics_default():
    """The setting sends no default and logs the reason at DEBUG."""
    requests, lines = await _stream(
        "claude-opus-5-5", level="DEBUG", use_provider_thinking_default=True
    )

    assert [_reasoning(request) for request in requests] == [{}, {}]
    assert len(lines) == 1
    assert lines[0].startswith("DEBUG")
    assert "use_provider_thinking_default is set, so claude-opus-5-5 runs" in lines[0]


# --- every inference path ----------------------------------------------------


@pytest.mark.asyncio
async def test_run_inference_applies_the_thinking_default():
    """Out-of-band inference gets the same default as the in-pipeline path."""
    request = await _request(AnthropicLLMService.Settings(model="claude-sonnet-5"))

    assert request["thinking"] == {"type": "disabled"}


@pytest.mark.asyncio
async def test_streaming_applies_the_thinking_default_and_effort():
    """The in-pipeline request carries the default, and the effort setting when set."""
    default_requests, _ = await _stream("claude-sonnet-5")
    effort_requests, _ = await _stream("claude-sonnet-5-5", effort="low")

    assert default_requests[0]["thinking"] == {"type": "disabled"}
    assert "output_config" not in default_requests[0]
    assert "thinking" not in effort_requests[0]
    assert effort_requests[0]["output_config"] == {"effort": "low"}
