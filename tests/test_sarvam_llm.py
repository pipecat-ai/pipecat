#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import json
import platform
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from openai._types import NOT_GIVEN as OPENAI_NOT_GIVEN

from pipecat import version as pipecat_version
from pipecat.adapters.llm.services.open_ai_adapter import OpenAILLMInvocationParams
from pipecat.frames.frames import (
    ErrorFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMUpdateSettingsFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.base_llm_extension import BaseLLMExtension
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.sarvam.llm import SarvamLLMService
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.utils.types import NotGiven
from tests.openai_http_helpers import answered_by, http

PIPECAT_USER_AGENT = f"Pipecat/{pipecat_version()} Python/{platform.python_version()}"

IMAGE_MESSAGE = {
    "role": "user",
    "content": [
        {"type": "text", "text": "Describe this image."},
        {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,iVBORw0KGgo...", "detail": "auto"},
        },
    ],
}


def _service(**kwargs) -> tuple[SarvamLLMService, AsyncMock]:
    """A service and the mock OpenAI client it sends its requests to."""
    client = AsyncMock()
    with patch("pipecat.services.openai.base_llm.AsyncOpenAI", return_value=client):
        service = SarvamLLMService(api_key="test-key", **kwargs)
    return service, client


def _completion(text: str) -> MagicMock:
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = text
    return response


def _hello() -> LLMContext:
    return LLMContext(messages=[{"role": "user", "content": "Hello"}])


async def _errors(service: SarvamLLMService, context: LLMContext) -> list[str]:
    """The errors the service reports while answering a context in a pipeline."""
    _, up = await run_test(service, frames_to_send=[LLMContextFrame(context)])
    return [frame.error for frame in up if isinstance(frame, ErrorFrame)]


class HangingStream:
    """A chunk stream that sends one empty chunk and then waits forever, recording its close."""

    def __init__(self):
        self.closed = False

    async def __aiter__(self):
        yield SimpleNamespace(usage=None, model=None, choices=[])
        await asyncio.Event().wait()

    async def close(self):
        self.closed = True


class _FakeSarvamError(Exception):
    def __init__(self, body):
        super().__init__("Request failed")
        self.body = body


class _FakeSarvamResponseError(Exception):
    pass


def _contains_pipecat_not_given(value) -> bool:
    if isinstance(value, NotGiven):
        return True
    if isinstance(value, dict):
        return any(_contains_pipecat_not_given(v) for v in value.values())
    if isinstance(value, (list, tuple, set)):
        return any(_contains_pipecat_not_given(v) for v in value)
    return False


def test_sarvam_llm_constructor_rejects_unsupported_model():
    with pytest.raises(ValueError, match="Unsupported Sarvam LLM model"):
        SarvamLLMService(
            api_key="test-key",
            settings=SarvamLLMService.Settings(model="sarvam-100b"),
        )


@pytest.mark.parametrize(
    "model",
    [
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
    ],
)
def test_sarvam_llm_constructor_accepts_supported_models(model):
    with patch.object(SarvamLLMService, "create_client"):
        service = SarvamLLMService(
            api_key="test-key",
            settings=SarvamLLMService.Settings(model=model),
        )
    assert service.settings.model == model


def test_sarvam_llm_default_model_is_sarvam_105b():
    with patch.object(SarvamLLMService, "create_client"):
        service = SarvamLLMService(api_key="test-key")
    assert service.settings.model == "sarvam-105b"


@pytest.mark.parametrize(
    "model, expected_base_url",
    [
        ("sarvam-105b", "https://api.sarvam.ai/v2"),
        ("deepseekv4.1-flash", "https://api.sarvam.ai/v2"),
        ("deepseekv4.1-flash-1017", "https://api.sarvam.ai/v2"),
        ("deepseekv4.1-flash-1017-interactive", "https://api.sarvam.ai/v2"),
        ("deepseekv4.1-flash-1214", "https://api.sarvam.ai/v2"),
        ("gemma4", "https://api.sarvam.ai/v2"),
        ("glm5.3", "https://api.sarvam.ai/v2"),
        ("glm5.3-flash", "https://api.sarvam.ai/v2"),
        ("qwen38-27b", "https://api.sarvam.ai/v2"),
        ("sarvam-105b-conversations", "https://api.sarvam.ai/v1"),
    ],
)
def test_sarvam_llm_default_base_url_resolved_per_model(model, expected_base_url):
    with patch.object(
        OpenAILLMService,
        "create_client",
        return_value=AsyncMock(),
    ) as create_mock:
        SarvamLLMService(
            api_key="test-key",
            settings=SarvamLLMService.Settings(model=model),
        )
    assert create_mock.call_args.kwargs["base_url"] == expected_base_url


def test_sarvam_llm_explicit_base_url_overrides_model_default():
    with patch.object(
        OpenAILLMService,
        "create_client",
        return_value=AsyncMock(),
    ) as create_mock:
        SarvamLLMService(
            api_key="test-key",
            base_url="https://custom.example.com/v3",
            settings=SarvamLLMService.Settings(model="sarvam-105b-conversations"),
        )
    assert create_mock.call_args.kwargs["base_url"] == "https://custom.example.com/v3"


def test_sarvam_llm_create_client_injects_required_headers():
    with patch.object(
        OpenAILLMService,
        "create_client",
        return_value=AsyncMock(),
    ) as create_mock:
        SarvamLLMService(
            api_key="test-key",
            settings=SarvamLLMService.Settings(model="sarvam-105b"),
        )

    kwargs = create_mock.call_args.kwargs
    headers = kwargs["default_headers"]
    assert headers["api-subscription-key"] == "test-key"
    assert headers["User-Agent"] == PIPECAT_USER_AGENT


@pytest.mark.parametrize("reasoning_effort", ["none", "low", "medium", "high", "max"])
def test_sarvam_llm_reasoning_effort_passed_to_request(reasoning_effort):
    with patch.object(SarvamLLMService, "create_client"):
        settings = SarvamLLMService.Settings(
            model="sarvam-105b",
            reasoning_effort=reasoning_effort,
        )
        service = SarvamLLMService(
            api_key="test-key",
            settings=settings,
        )

    invocation = OpenAILLMInvocationParams(
        messages=[{"role": "user", "content": "Hello"}],
        tools=OPENAI_NOT_GIVEN,
        tool_choice=OPENAI_NOT_GIVEN,
    )
    built_params = service.build_chat_completion_params(invocation)
    assert built_params["reasoning_effort"] == reasoning_effort


def test_sarvam_llm_create_client_merges_default_headers():
    with patch.object(
        OpenAILLMService,
        "create_client",
        return_value=AsyncMock(),
    ) as create_mock:
        SarvamLLMService(
            api_key="test-key",
            settings=SarvamLLMService.Settings(model="sarvam-105b"),
            default_headers={
                "X-Test-Header": "enabled",
                "User-Agent": "custom-agent",
            },
        )

    kwargs = create_mock.call_args.kwargs
    headers = kwargs["default_headers"]
    assert headers["X-Test-Header"] == "enabled"
    assert headers["api-subscription-key"] == "test-key"
    assert headers["User-Agent"] == PIPECAT_USER_AGENT


def test_sarvam_llm_build_params_excludes_pipecat_not_given_sentinel():
    with patch.object(SarvamLLMService, "create_client"):
        service = SarvamLLMService(
            api_key="test-key",
            settings=SarvamLLMService.Settings(model="sarvam-105b"),
        )

    invocation = OpenAILLMInvocationParams(
        messages=[{"role": "user", "content": "Hello"}],
        tools=OPENAI_NOT_GIVEN,
        tool_choice=OPENAI_NOT_GIVEN,
    )
    built_params = service.build_chat_completion_params(invocation)

    assert not _contains_pipecat_not_given(built_params)


def test_sarvam_llm_omits_optional_sarvam_fields_when_unset():
    with patch.object(SarvamLLMService, "create_client"):
        service = SarvamLLMService(
            api_key="test-key",
            settings=SarvamLLMService.Settings(model="sarvam-105b"),
        )

    invocation = OpenAILLMInvocationParams(
        messages=[{"role": "user", "content": "Hello"}],
        tools=OPENAI_NOT_GIVEN,
        tool_choice=OPENAI_NOT_GIVEN,
    )
    built_params = service.build_chat_completion_params(invocation)

    assert "wiki_grounding" not in built_params
    assert "reasoning_effort" not in built_params


def test_sarvam_llm_wiki_grounding_passed_via_extra_body():
    with patch.object(SarvamLLMService, "create_client"):
        service = SarvamLLMService(
            api_key="test-key",
            settings=SarvamLLMService.Settings(
                model="sarvam-105b",
                wiki_grounding=True,
            ),
        )

    invocation = OpenAILLMInvocationParams(
        messages=[{"role": "user", "content": "Hello"}],
        tools=OPENAI_NOT_GIVEN,
        tool_choice=OPENAI_NOT_GIVEN,
    )
    built_params = service.build_chat_completion_params(invocation)

    assert "wiki_grounding" not in built_params
    assert built_params["extra_body"]["wiki_grounding"] is True


def test_sarvam_llm_build_chat_completion_params_filters_unsupported_fields():
    with patch.object(SarvamLLMService, "create_client"):
        settings = SarvamLLMService.Settings(
            model="sarvam-105b",
            temperature=0.7,
            max_tokens=128,
            wiki_grounding=False,
            reasoning_effort="medium",
        )
        service = SarvamLLMService(
            api_key="test-key",
            settings=settings,
        )

        invocation = OpenAILLMInvocationParams(
            messages=[{"role": "user", "content": "Hello"}],
            tools=OPENAI_NOT_GIVEN,
            tool_choice=OPENAI_NOT_GIVEN,
        )
        built_params = service.build_chat_completion_params(invocation)

    assert "stream_options" not in built_params
    assert "max_completion_tokens" not in built_params
    assert "service_tier" not in built_params
    assert "wiki_grounding" not in built_params
    assert built_params["extra_body"]["wiki_grounding"] is False
    assert built_params["reasoning_effort"] == "medium"


def test_sarvam_llm_build_params_forward_core_and_extra_fields():
    with patch.object(SarvamLLMService, "create_client"):
        settings = SarvamLLMService.Settings(
            model="sarvam-105b",
            temperature=0.9,
            top_p=0.8,
            frequency_penalty=0.1,
            presence_penalty=0.2,
            seed=11,
            max_tokens=222,
            extra={"n": 2},
        )
        service = SarvamLLMService(
            api_key="test-key",
            settings=settings,
        )

    invocation = OpenAILLMInvocationParams(
        messages=[{"role": "user", "content": "Hello"}],
        tools=OPENAI_NOT_GIVEN,
        tool_choice=OPENAI_NOT_GIVEN,
    )
    built_params = service.build_chat_completion_params(invocation)

    assert built_params["temperature"] == 0.9
    assert built_params["top_p"] == 0.8
    assert built_params["frequency_penalty"] == 0.1
    assert built_params["presence_penalty"] == 0.2
    assert built_params["seed"] == 11
    assert built_params["max_tokens"] == 222
    assert built_params["n"] == 2


@pytest.mark.parametrize(
    "settings_kwargs, expected_max_tokens",
    [
        ({"max_completion_tokens": 64}, 64),
        ({"extra": {"max_completion_tokens": 48}}, 48),
        ({"max_tokens": 32, "max_completion_tokens": 64}, 32),
        ({"max_tokens": None, "max_completion_tokens": 64}, 64),
        ({"max_completion_tokens": None}, OPENAI_NOT_GIVEN),
        ({}, OPENAI_NOT_GIVEN),
    ],
)
def test_sarvam_llm_max_completion_tokens_sent_as_max_tokens(settings_kwargs, expected_max_tokens):
    with patch.object(SarvamLLMService, "create_client"):
        service = SarvamLLMService(
            api_key="test-key",
            settings=SarvamLLMService.Settings(model="sarvam-105b", **settings_kwargs),
        )

    invocation = OpenAILLMInvocationParams(
        messages=[{"role": "user", "content": "Hello"}],
        tools=OPENAI_NOT_GIVEN,
        tool_choice=OPENAI_NOT_GIVEN,
    )
    built_params = service.build_chat_completion_params(invocation)

    assert built_params["max_tokens"] == expected_max_tokens
    assert "max_completion_tokens" not in built_params


def test_sarvam_llm_extra_body_merges_with_user_extra():
    with patch.object(SarvamLLMService, "create_client"):
        settings = SarvamLLMService.Settings(
            model="sarvam-105b",
            wiki_grounding=True,
            extra={"extra_body": {"user_field": 1}},
        )
        service = SarvamLLMService(
            api_key="test-key",
            settings=settings,
        )

    invocation = OpenAILLMInvocationParams(
        messages=[{"role": "user", "content": "Hello"}],
        tools=OPENAI_NOT_GIVEN,
        tool_choice=OPENAI_NOT_GIVEN,
    )
    built_params = service.build_chat_completion_params(invocation)

    assert built_params["extra_body"]["user_field"] == 1
    assert built_params["extra_body"]["wiki_grounding"] is True


@pytest.mark.asyncio
async def test_sarvam_llm_tool_choice_requires_non_empty_tools():
    service, client = _service(settings=SarvamLLMService.Settings(model="sarvam-105b"))

    errors = await _errors(
        service, LLMContext(messages=[{"role": "user", "content": "Hello"}], tool_choice="required")
    )

    assert len(errors) == 1
    client.chat.completions.create.assert_not_called()
    assert "requires non-empty `tools`" in errors[0]


def test_sarvam_llm_tool_choice_with_tools_is_allowed():
    with patch.object(SarvamLLMService, "create_client"):
        service = SarvamLLMService(
            api_key="test-key",
            settings=SarvamLLMService.Settings(model="sarvam-105b"),
        )

    invocation = OpenAILLMInvocationParams(
        messages=[{"role": "user", "content": "Hello"}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "lookup_weather",
                    "description": "Lookup weather",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                        },
                        "required": ["city"],
                    },
                },
            }
        ],
        tool_choice="required",
    )

    built_params = service.build_chat_completion_params(invocation)
    assert built_params["tool_choice"] == "required"
    assert built_params["tools"][0]["function"]["name"] == "lookup_weather"


@pytest.mark.asyncio
async def test_sarvam_llm_rejects_image_input_on_non_vision_model():
    service, client = _service(settings=SarvamLLMService.Settings(model="sarvam-105b"))

    errors = await _errors(service, LLMContext(messages=[IMAGE_MESSAGE]))

    assert len(errors) == 1
    client.chat.completions.create.assert_not_called()
    assert "does not support image input" in errors[0]


@pytest.mark.parametrize("model", ["gemma4", "qwen38-27b"])
def test_sarvam_llm_accepts_image_input_on_vision_models(model):
    with patch.object(SarvamLLMService, "create_client"):
        service = SarvamLLMService(
            api_key="test-key",
            settings=SarvamLLMService.Settings(model=model),
        )

    invocation = OpenAILLMInvocationParams(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this image."},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,iVBORw0KGgo...",
                            "detail": "auto",
                        },
                    },
                ],
            }
        ],
        tools=OPENAI_NOT_GIVEN,
        tool_choice=OPENAI_NOT_GIVEN,
    )
    built_params = service.build_chat_completion_params(invocation)
    assert built_params["model"] == model


@pytest.mark.asyncio
async def test_sarvam_llm_conversations_rejects_reasoning_effort():
    service, client = _service(
        settings=SarvamLLMService.Settings(
            model="sarvam-105b-conversations", reasoning_effort="high"
        )
    )

    errors = await _errors(service, _hello())

    assert len(errors) == 1
    client.chat.completions.create.assert_not_called()
    assert "does not support reasoning_effort" in errors[0]


@pytest.mark.asyncio
async def test_sarvam_llm_conversations_rejects_wiki_grounding():
    service, client = _service(
        settings=SarvamLLMService.Settings(model="sarvam-105b-conversations", wiki_grounding=True)
    )

    errors = await _errors(service, _hello())

    assert len(errors) == 1
    client.chat.completions.create.assert_not_called()
    assert "does not support wiki_grounding" in errors[0]


@pytest.mark.asyncio
async def test_sarvam_llm_conversations_rejects_image_input():
    service, client = _service(
        settings=SarvamLLMService.Settings(model="sarvam-105b-conversations")
    )

    errors = await _errors(service, LLMContext(messages=[IMAGE_MESSAGE]))

    assert len(errors) == 1
    client.chat.completions.create.assert_not_called()
    assert "does not support image input" in errors[0]


def test_sarvam_llm_conversations_supports_tool_calling():
    with patch.object(SarvamLLMService, "create_client"):
        service = SarvamLLMService(
            api_key="test-key",
            settings=SarvamLLMService.Settings(model="sarvam-105b-conversations"),
        )

    invocation = OpenAILLMInvocationParams(
        messages=[{"role": "user", "content": "Weather in Delhi?"}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather for a city",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ],
        tool_choice="auto",
    )
    built_params = service.build_chat_completion_params(invocation)
    assert built_params["tool_choice"] == "auto"
    assert built_params["tools"][0]["function"]["name"] == "get_weather"


def test_sarvam_llm_glm53_supports_reasoning_effort():
    with patch.object(SarvamLLMService, "create_client"):
        service = SarvamLLMService(
            api_key="test-key",
            settings=SarvamLLMService.Settings(
                model="glm5.3",
                reasoning_effort="high",
            ),
        )

    invocation = OpenAILLMInvocationParams(
        messages=[{"role": "user", "content": "Hello"}],
        tools=OPENAI_NOT_GIVEN,
        tool_choice=OPENAI_NOT_GIVEN,
    )
    built_params = service.build_chat_completion_params(invocation)
    assert built_params["reasoning_effort"] == "high"


@pytest.mark.asyncio
async def test_sarvam_llm_glm53_rejects_wiki_grounding():
    service, client = _service(
        settings=SarvamLLMService.Settings(model="glm5.3", wiki_grounding=True)
    )

    errors = await _errors(service, _hello())

    assert len(errors) == 1
    client.chat.completions.create.assert_not_called()
    assert "does not support wiki_grounding" in errors[0]


@pytest.mark.asyncio
async def test_sarvam_llm_glm53_rejects_image_input():
    service, client = _service(settings=SarvamLLMService.Settings(model="glm5.3"))

    errors = await _errors(service, LLMContext(messages=[IMAGE_MESSAGE]))

    assert len(errors) == 1
    client.chat.completions.create.assert_not_called()
    assert "does not support image input" in errors[0]


@pytest.mark.asyncio
async def test_sarvam_llm_update_settings_applies_runtime_sarvam_fields():
    service, _ = _service(settings=SarvamLLMService.Settings(model="sarvam-105b"))

    _, up = await run_test(
        service,
        frames_to_send=[
            LLMUpdateSettingsFrame(
                delta=SarvamLLMService.Settings(wiki_grounding=True, reasoning_effort="low")
            )
        ],
    )

    invocation = OpenAILLMInvocationParams(
        messages=[{"role": "user", "content": "Hello"}],
        tools=OPENAI_NOT_GIVEN,
        tool_choice=OPENAI_NOT_GIVEN,
    )
    built_params = service.build_chat_completion_params(invocation)

    assert not any(isinstance(frame, ErrorFrame) for frame in up)
    assert built_params["extra_body"]["wiki_grounding"] is True
    assert built_params["reasoning_effort"] == "low"


@pytest.mark.asyncio
async def test_sarvam_llm_vision_validation_skips_non_dict_messages():
    service, client = _service(settings=SarvamLLMService.Settings(model="sarvam-105b"))
    client.chat.completions.create.return_value = _completion("Hi")

    # Non-dict entries should be skipped by vision validation, not cause an error
    adapter = MagicMock()
    adapter.get_llm_invocation_params = AsyncMock(
        return_value=OpenAILLMInvocationParams(
            messages=["not a dict", None, {"role": "user", "content": "Hello"}],
            tools=OPENAI_NOT_GIVEN,
            tool_choice=OPENAI_NOT_GIVEN,
        )
    )
    service.get_llm_adapter = MagicMock(return_value=adapter)

    result = await service.run_inference(LLMContext())

    assert result == "Hi"
    client.chat.completions.create.assert_awaited_once()


@pytest.mark.asyncio
async def test_sarvam_llm_run_inference_with_llm_context():
    settings = SarvamLLMService.Settings(
        model="sarvam-105b",
        temperature=0.7,
        max_tokens=100,
        frequency_penalty=0.5,
        seed=42,
        wiki_grounding=True,
        reasoning_effort="high",
        system_instruction="You are a helpful assistant",
    )
    service, client = _service(settings=settings)
    client.chat.completions.create.return_value = _completion("Hello! How can I help you today?")
    context = LLMContext(messages=[{"role": "user", "content": "Hello, world!"}])

    result = await service.run_inference(context)

    assert result == "Hello! How can I help you today?"
    call_kwargs = client.chat.completions.create.call_args.kwargs
    assert call_kwargs["stream"] is False
    assert "stream_options" not in call_kwargs
    assert "max_completion_tokens" not in call_kwargs
    assert "service_tier" not in call_kwargs
    assert "wiki_grounding" not in call_kwargs
    assert call_kwargs["extra_body"]["wiki_grounding"] is True
    assert call_kwargs["reasoning_effort"] == "high"


@pytest.mark.asyncio
async def test_sarvam_llm_run_inference_with_llm_context_object():
    service, client = _service(
        settings=SarvamLLMService.Settings(model="sarvam-105b", wiki_grounding=True)
    )
    client.chat.completions.create.return_value = _completion("Hello from LLM context")

    result = await service.run_inference(_hello())

    assert result == "Hello from LLM context"
    call_kwargs = client.chat.completions.create.call_args.kwargs
    assert "wiki_grounding" not in call_kwargs
    assert call_kwargs["extra_body"]["wiki_grounding"] is True


@pytest.mark.asyncio
async def test_sarvam_llm_run_inference_max_tokens_override():
    service, client = _service(
        settings=SarvamLLMService.Settings(model="sarvam-105b", max_tokens=100)
    )
    client.chat.completions.create.return_value = _completion("token override")

    await service.run_inference(_hello(), max_tokens=23)

    call_kwargs = client.chat.completions.create.call_args.kwargs
    assert call_kwargs["max_tokens"] == 23
    assert "max_completion_tokens" not in call_kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize("override, expected_max_tokens", [(None, 100), (23, 23)])
async def test_sarvam_llm_run_inference_max_completion_tokens(override, expected_max_tokens):
    service, client = _service(
        settings=SarvamLLMService.Settings(model="sarvam-105b", max_completion_tokens=100)
    )
    client.chat.completions.create.return_value = _completion("token limit")

    await service.run_inference(_hello(), max_tokens=override)

    call_kwargs = client.chat.completions.create.call_args.kwargs
    assert call_kwargs["max_tokens"] == expected_max_tokens
    assert "max_completion_tokens" not in call_kwargs


@pytest.mark.asyncio
async def test_sarvam_llm_run_inference_forwards_system_instruction():
    service, client = _service(settings=SarvamLLMService.Settings(model="sarvam-105b"))
    client.chat.completions.create.return_value = _completion("instruction override")

    await service.run_inference(_hello(), system_instruction="You are a concise assistant.")

    messages = client.chat.completions.create.call_args.kwargs["messages"]
    assert messages[0] == {"role": "system", "content": "You are a concise assistant."}


@pytest.mark.asyncio
async def test_sarvam_llm_timeout_errors_are_not_wrapped():
    service, client = _service(settings=SarvamLLMService.Settings(model="sarvam-105b"))
    client.chat.completions.create.side_effect = TimeoutError()

    with pytest.raises(asyncio.TimeoutError):
        await service.run_inference(_hello())


@pytest.mark.asyncio
async def test_sarvam_llm_run_inference_surfaces_raw_server_error():
    service, client = _service(settings=SarvamLLMService.Settings(model="sarvam-105b"))
    client.chat.completions.create.side_effect = _FakeSarvamError(
        {"error": {"message": "model is not available for this account"}}
    )

    with pytest.raises(_FakeSarvamError) as exc_info:
        await service.run_inference(_hello())

    assert exc_info.value.body["error"]["message"] == "model is not available for this account"


@pytest.mark.asyncio
async def test_sarvam_llm_get_chat_completions_propagates_response_error():
    service, client = _service(settings=SarvamLLMService.Settings(model="sarvam-105b"))
    client.chat.completions.create.side_effect = _FakeSarvamResponseError("invalid request format")

    with pytest.raises(_FakeSarvamResponseError, match="invalid request format"):
        await service.get_chat_completions(_hello())


@pytest.mark.asyncio
async def test_sarvam_llm_process_frame_surfaces_raw_server_error():
    service, client = _service(settings=SarvamLLMService.Settings(model="sarvam-105b"))
    client.chat.completions.create.side_effect = _FakeSarvamError(
        {"error": {"message": "tool schema is invalid"}}
    )

    _, up = await run_test(service, frames_to_send=[LLMContextFrame(_hello())])

    (error,) = [frame for frame in up if isinstance(frame, ErrorFrame)]
    assert "Error during completion: Request failed" in error.error
    assert isinstance(error.exception, _FakeSarvamError)
    assert error.exception.body["error"]["message"] == "tool schema is invalid"


@pytest.mark.asyncio
async def test_sarvam_llm_stream_closed_on_interruption():
    service, client = _service(settings=SarvamLLMService.Settings(model="sarvam-105b"))
    stream = HangingStream()
    client.chat.completions.create.return_value = stream

    await run_test(
        service,
        frames_to_send=[LLMContextFrame(_hello()), SleepFrame(sleep=0.2), InterruptionFrame()],
    )

    client.chat.completions.create.assert_awaited_once()
    assert stream.closed


def _thinking_params(service: SarvamLLMService) -> dict:
    return service.build_chat_completion_params(
        OpenAILLMInvocationParams(
            messages=[{"role": "user", "content": "Hello"}],
            tools=OPENAI_NOT_GIVEN,
            tool_choice=OPENAI_NOT_GIVEN,
        )
    )


def _thinking_service(base_url: str | None = None, **settings) -> SarvamLLMService:
    with patch.object(SarvamLLMService, "create_client"):
        return SarvamLLMService(
            api_key="test-key", base_url=base_url, settings=SarvamLLMService.Settings(**settings)
        )


@pytest.mark.parametrize(
    "model,effort",
    [
        ("gemma4", "none"),
        ("deepseekv4.1-flash", "none"),
        ("deepseekv4.1-flash-1017", "none"),
        ("deepseekv4.1-flash-1017-interactive", "none"),
        ("deepseekv4.1-flash-1214", "none"),
        ("glm5.3", "low"),
        ("glm5.3-flash", "low"),
        ("qwen38-27b", "none"),
    ],
)
def test_sarvam_llm_sends_the_lowest_reasoning_setting_by_default(model, effort):
    """A voice agent needs a fast first reply, so reasoning is off unless configured."""
    service = _thinking_service(model=model)
    with patch("pipecat.services.llm_service.logger") as mock_logger:
        params = _thinking_params(service)
        _thinking_params(service)
    assert params["extra_body"]["reasoning_effort"] == effort
    assert "reasoning_effort" not in params
    mock_logger.info.assert_called_once()
    message = mock_logger.info.call_args.args[0]
    assert f"sending extra_body={{'reasoning_effort': '{effort}'}} to {model}" in message
    assert "set `reasoning_effort` in SarvamLLMService.Settings" in message
    mock_logger.warning.assert_not_called()


def test_sarvam_llm_configured_reasoning_effort_wins_over_the_default():
    service = _thinking_service(model="glm5.3", reasoning_effort="high")
    with patch("pipecat.services.llm_service.logger") as mock_logger:
        params = _thinking_params(service)
    assert params["reasoning_effort"] == "high"
    assert "reasoning_effort" not in params.get("extra_body", {})
    mock_logger.info.assert_not_called()
    mock_logger.warning.assert_not_called()


@pytest.mark.parametrize(
    "extra",
    [{"reasoning_effort": "low"}, {"extra_body": {"reasoning_effort": "low"}}],
)
def test_sarvam_llm_reasoning_effort_in_extra_wins_over_the_default(extra):
    service = _thinking_service(model="glm5.3", extra=extra)
    params = _thinking_params(service)
    sent = params.get("reasoning_effort") or params["extra_body"]["reasoning_effort"]
    assert sent == "low"


def test_sarvam_llm_use_provider_thinking_default_sends_no_default():
    service = _thinking_service(model="glm5.3", use_provider_thinking_default=True)
    with patch("pipecat.services.llm_service.logger") as mock_logger:
        params = _thinking_params(service)
    assert "reasoning_effort" not in params.get("extra_body", {})
    mock_logger.debug.assert_called_once()
    assert "runs at Sarvam's default" in mock_logger.debug.call_args.args[0]


@pytest.mark.parametrize("base_url", [None, "https://api.sarvam.ai/v1"])
def test_sarvam_llm_105b_keeps_sarvams_reasoning_default(base_url):
    """sarvam-105b skips some tool calls without reasoning, so it gets no default."""
    service = _thinking_service(base_url=base_url, model="sarvam-105b")
    with patch("pipecat.services.llm_service.logger") as mock_logger:
        params = _thinking_params(service)
        _thinking_params(service)
    assert "reasoning_effort" not in params
    assert "reasoning_effort" not in params.get("extra_body", {})
    mock_logger.info.assert_not_called()
    mock_logger.warning.assert_called_once()
    assert "no thinking default for sarvam-105b" in mock_logger.warning.call_args.args[0]


def test_sarvam_llm_105b_accepts_none_when_configured():
    service = _thinking_service(model="sarvam-105b", reasoning_effort="none")
    params = _thinking_params(service)
    assert params["reasoning_effort"] == "none"


def test_sarvam_llm_v1_api_sends_no_v2_values():
    """A /v2 default like glm5.3's "low" isn't sent to an explicit /v1 base_url."""
    service = _thinking_service(base_url="https://api.sarvam.ai/v1/", model="glm5.3")
    params = _thinking_params(service)
    assert "reasoning_effort" not in params.get("extra_body", {})


def test_sarvam_llm_model_without_reasoning_gets_no_default_and_no_log():
    service = _thinking_service(model="sarvam-105b-conversations")
    with patch("pipecat.services.llm_service.logger") as mock_logger:
        params = _thinking_params(service)
    assert "reasoning_effort" not in params.get("extra_body", {})
    mock_logger.info.assert_not_called()
    mock_logger.warning.assert_not_called()


async def _sent_session_affinity(*updates: SarvamLLMService.Settings, **kwargs) -> list[list[str]]:
    """The ``x-session-affinity`` values on each request a service puts on the wire.

    Sends one request, then one more after each settings update.
    """
    requests = []

    def handler(request):
        requests.append(request)
        chunk = (
            '{"id": "1", "object": "chat.completion.chunk", "created": 0, "model": "m",'
            ' "choices": [{"index": 0, "delta": {"content": "Hi"}, "finish_reason": "stop"}]}'
        )
        return http.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=f"data: {chunk}\n\ndata: [DONE]\n\n".encode(),
        )

    with answered_by("pipecat.services.openai.base_llm", handler):
        service = SarvamLLMService(api_key="test-key", **kwargs)

    frames = [LLMContextFrame(_hello())]
    for update in updates:
        frames += [LLMUpdateSettingsFrame(delta=update), LLMContextFrame(_hello())]
    await run_test(service, frames_to_send=frames)

    assert len(requests) == len(updates) + 1
    return [request.headers.get_list("x-session-affinity") for request in requests]


@pytest.mark.asyncio
async def test_sarvam_llm_session_affinity_defaults_to_an_id_per_service():
    first, after_model_change = await _sent_session_affinity(
        SarvamLLMService.Settings(model="gemma4")
    )
    (other,) = await _sent_session_affinity()

    assert len(first) == len(other) == 1
    assert uuid.UUID(first[0]) != uuid.UUID(other[0])
    assert after_model_change == first


@pytest.mark.asyncio
@pytest.mark.parametrize("header", ["x-session-affinity", "X-Session-Affinity"])
@pytest.mark.parametrize(
    "setting, default_header, extra_header, expected",
    [
        ({"session_affinity": "setting"}, None, None, ["setting"]),
        ({"session_affinity": None}, None, None, []),
        ({}, "default", None, ["default"]),
        ({}, None, "extra", ["extra"]),
        ({"session_affinity": "setting"}, "default", None, ["setting"]),
        ({"session_affinity": "setting"}, "default", "extra", ["extra"]),
        ({"session_affinity": None}, "default", None, ["default"]),
        ({}, "default", "extra", ["extra"]),
    ],
)
async def test_sarvam_llm_session_affinity_precedence(
    header, setting, default_header, extra_header, expected
):
    extra = {"extra_headers": {header: extra_header}} if extra_header else {}
    sent = await _sent_session_affinity(
        settings=SarvamLLMService.Settings(**setting, extra=extra),
        default_headers={header: default_header} if default_header else None,
    )
    assert sent == [expected]


@pytest.mark.asyncio
async def test_sarvam_llm_session_affinity_changes_at_runtime():
    sent = await _sent_session_affinity(
        SarvamLLMService.Settings(session_affinity="second"),
        SarvamLLMService.Settings(session_affinity=None),
        settings=SarvamLLMService.Settings(session_affinity="first"),
    )
    assert sent == [["first"], ["second"], []]


def test_sarvam_llm_session_affinity_keeps_the_callers_extra_headers():
    extra = {"extra_headers": {"X-Custom": "kept"}}
    service, _ = _service(
        settings=SarvamLLMService.Settings(session_affinity="conversation", extra=extra)
    )
    params = service.build_chat_completion_params(
        OpenAILLMInvocationParams(
            messages=[{"role": "user", "content": "Hello"}],
            tools=OPENAI_NOT_GIVEN,
            tool_choice=OPENAI_NOT_GIVEN,
        )
    )
    assert params["extra_headers"] == {"X-Custom": "kept", "x-session-affinity": "conversation"}
    assert extra == {"extra_headers": {"X-Custom": "kept"}}


async def _sent_sampling_fields(
    settings: SarvamLLMService.Settings, *updates: SarvamLLMService.Settings
) -> list[dict]:
    """The sampling fields in each request body a service puts on the wire.

    Sends one request, then one more after each settings update.
    """
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        chunk = (
            '{"id": "1", "object": "chat.completion.chunk", "created": 0, "model": "m",'
            ' "choices": [{"index": 0, "delta": {"content": "Hi"}, "finish_reason": "stop"}]}'
        )
        return http.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=f"data: {chunk}\n\ndata: [DONE]\n\n".encode(),
        )

    with answered_by("pipecat.services.openai.base_llm", handler):
        service = SarvamLLMService(api_key="test-key", settings=settings)

    frames = [LLMContextFrame(_hello())]
    for update in updates:
        frames += [LLMUpdateSettingsFrame(delta=update), LLMContextFrame(_hello())]
    await run_test(service, frames_to_send=frames)

    assert len(bodies) == len(updates) + 1
    fields = ("top_k", "repetition_penalty")
    return [{name: body[name] for name in fields if name in body} for body in bodies]


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["gemma4", "sarvam-105b-conversations"])
@pytest.mark.parametrize(
    "settings, expected",
    [
        ({"top_k": 20, "repetition_penalty": 1.1}, {"top_k": 20, "repetition_penalty": 1.1}),
        ({"top_k": 20, "extra": {"extra_body": {"top_k": 5}}}, {"top_k": 5}),
        ({}, {}),
        ({"top_k": None, "repetition_penalty": None}, {}),
    ],
)
async def test_sarvam_llm_sampling_fields_are_sent(model, settings, expected):
    sent = await _sent_sampling_fields(SarvamLLMService.Settings(model=model, **settings))
    assert sent == [expected]


@pytest.mark.asyncio
async def test_sarvam_llm_sampling_fields_change_at_runtime():
    sent = await _sent_sampling_fields(
        SarvamLLMService.Settings(model="gemma4", top_k=20),
        SarvamLLMService.Settings(top_k=5, repetition_penalty=1.1),
        SarvamLLMService.Settings(top_k=None),
    )
    assert sent == [
        {"top_k": 20},
        {"top_k": 5, "repetition_penalty": 1.1},
        {"repetition_penalty": 1.1},
    ]


async def _sent_requests(
    settings: SarvamLLMService.Settings,
    *updates: SarvamLLMService.Settings,
    base_url: str | None = None,
) -> tuple[SarvamLLMService, list]:
    """Send one request before and one after each settings update, capturing requests."""
    requests = []

    def handler(request):
        requests.append(request)
        chunk = (
            '{"id": "1", "object": "chat.completion.chunk", "created": 0, "model": "m",'
            ' "choices": [{"index": 0, "delta": {"content": "Hi"}, "finish_reason": "stop"}]}'
        )
        return http.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=f"data: {chunk}\n\ndata: [DONE]\n\n".encode(),
        )

    with answered_by("pipecat.services.openai.base_llm", handler):
        service = SarvamLLMService(api_key="test-key", base_url=base_url, settings=settings)

    frames = [LLMContextFrame(_hello())]
    for update in updates:
        frames += [LLMUpdateSettingsFrame(delta=update), LLMContextFrame(_hello())]
    await run_test(service, frames_to_send=frames)
    assert len(requests) == len(updates) + 1
    return service, requests


@pytest.mark.asyncio
async def test_sarvam_llm_runtime_model_switch_to_v1_updates_base_url_and_preserves_headers():
    _, requests = await _sent_requests(
        SarvamLLMService.Settings(model="sarvam-105b"),
        SarvamLLMService.Settings(model="sarvam-105b-conversations"),
    )

    assert str(requests[0].url) == "https://api.sarvam.ai/v2/chat/completions"
    assert str(requests[1].url) == "https://api.sarvam.ai/v1/chat/completions"
    body = json.loads(requests[1].content)
    assert body["model"] == "sarvam-105b-conversations"
    assert "reasoning_effort" not in body
    assert requests[1].headers["api-subscription-key"] == "test-key"
    assert requests[1].headers["user-agent"] == PIPECAT_USER_AGENT


@pytest.mark.asyncio
async def test_sarvam_llm_runtime_model_switch_to_v2_updates_base_url_and_thinking_defaults():
    _, requests = await _sent_requests(
        SarvamLLMService.Settings(model="sarvam-105b-conversations"),
        SarvamLLMService.Settings(model="gemma4"),
    )

    assert str(requests[0].url) == "https://api.sarvam.ai/v1/chat/completions"
    assert str(requests[1].url) == "https://api.sarvam.ai/v2/chat/completions"
    body = json.loads(requests[1].content)
    assert body["model"] == "gemma4"
    assert body["reasoning_effort"] == "none"


@pytest.mark.asyncio
async def test_sarvam_llm_runtime_model_switch_round_trips_v2_v1_v2():
    _, requests = await _sent_requests(
        SarvamLLMService.Settings(model="sarvam-105b"),
        SarvamLLMService.Settings(model="sarvam-105b-conversations"),
        SarvamLLMService.Settings(model="gemma4"),
    )

    assert [str(r.url) for r in requests] == [
        "https://api.sarvam.ai/v2/chat/completions",
        "https://api.sarvam.ai/v1/chat/completions",
        "https://api.sarvam.ai/v2/chat/completions",
    ]
    assert json.loads(requests[2].content)["reasoning_effort"] == "none"


@pytest.mark.asyncio
async def test_sarvam_llm_runtime_model_switch_preserves_custom_base_url():
    custom_url = "https://proxy.internal/v1/"
    _, requests = await _sent_requests(
        SarvamLLMService.Settings(model="sarvam-105b-conversations"),
        SarvamLLMService.Settings(model="gemma4"),
        base_url=custom_url,
    )

    assert str(requests[0].url) == "https://proxy.internal/v1/chat/completions"
    assert str(requests[1].url) == "https://proxy.internal/v1/chat/completions"
    assert "reasoning_effort" not in json.loads(requests[1].content)


def _streaming_ok_handler(requests: list):
    def handler(request):
        requests.append(request)
        chunk = (
            '{"id": "1", "object": "chat.completion.chunk", "created": 0, "model": "m",'
            ' "choices": [{"index": 0, "delta": {"content": "Hi"}, "finish_reason": "stop"}]}'
        )
        return http.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=f"data: {chunk}\n\ndata: [DONE]\n\n".encode(),
        )

    return handler


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_model", ["nonexistent-model", "", None])
async def test_sarvam_llm_runtime_update_rejects_invalid_model_atomically(bad_model):
    requests = []
    with answered_by("pipecat.services.openai.base_llm", _streaming_ok_handler(requests)):
        service = SarvamLLMService(
            api_key="test-key", settings=SarvamLLMService.Settings(model="sarvam-105b")
        )

    _, up = await run_test(
        service,
        frames_to_send=[
            LLMUpdateSettingsFrame(
                delta=SarvamLLMService.Settings(model=bad_model, wiki_grounding=True)
            ),
            LLMContextFrame(_hello()),
        ],
    )

    assert any(isinstance(frame, ErrorFrame) for frame in up)
    assert service.settings.model == "sarvam-105b"
    assert service.settings.wiki_grounding is None
    assert len(requests) == 1
    assert str(requests[0].url) == "https://api.sarvam.ai/v2/chat/completions"
    assert json.loads(requests[0].content)["model"] == "sarvam-105b"


@pytest.mark.asyncio
async def test_sarvam_llm_syncs_base_url_when_super_update_raises_after_applying_model():
    requests = []
    with answered_by("pipecat.services.openai.base_llm", _streaming_ok_handler(requests)):
        service = SarvamLLMService(
            api_key="test-key", settings=SarvamLLMService.Settings(model="sarvam-105b")
        )

    _, up = await run_test(
        service,
        frames_to_send=[
            LLMUpdateSettingsFrame(
                delta=SarvamLLMService.Settings(
                    model="sarvam-105b-conversations",
                    extensions=[BaseLLMExtension(), BaseLLMExtension()],
                )
            ),
            LLMContextFrame(_hello()),
        ],
    )

    assert any(isinstance(frame, ErrorFrame) for frame in up)
    assert service.settings.model == "sarvam-105b-conversations"
    assert len(requests) == 1
    assert str(requests[0].url) == "https://api.sarvam.ai/v1/chat/completions"
    assert json.loads(requests[0].content)["model"] == "sarvam-105b-conversations"
