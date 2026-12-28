#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for the Mistral LLM service's request parameters and function calls."""

import json
from unittest.mock import patch

import pytest
from openai._types import NOT_GIVEN as OPENAI_NOT_GIVEN

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.services.open_ai_adapter import OpenAILLMInvocationParams
from pipecat.frames.frames import FunctionCallResultFrame, LLMContextFrame
from pipecat.processors.aggregators.llm_context import LLMContext, LLMSpecificMessage
from pipecat.services.mistral.llm import MistralLLMService
from pipecat.tests.utils import WaitUntilFrame, run_test
from tests.openai_http_helpers import answered_by, http


def _build_params(settings=None):
    with patch.object(MistralLLMService, "create_client"):
        service = MistralLLMService(api_key="test-key", settings=settings)
    invocation = OpenAILLMInvocationParams(
        messages=[{"role": "user", "content": "Hello"}],
        tools=OPENAI_NOT_GIVEN,
        tool_choice=OPENAI_NOT_GIVEN,
    )
    return service.build_chat_completion_params(invocation)


@pytest.mark.parametrize("seed", [0, 42])
def test_seed_is_sent_as_random_seed(seed):
    params = _build_params(MistralLLMService.Settings(seed=seed))

    assert params["extra_body"]["random_seed"] == seed
    assert "random_seed" not in params


def test_unset_seed_is_not_sent():
    params = _build_params()

    assert "random_seed" not in params
    assert "random_seed" not in params.get("extra_body", {})


def test_seed_and_prompt_cache_key_keep_user_extra_body():
    user_extra_body = {"safe_prompt": True}
    params = _build_params(
        MistralLLMService.Settings(
            seed=42, prompt_cache_key="call-1", extra={"extra_body": user_extra_body}
        )
    )

    assert params["extra_body"] == {
        "random_seed": 42,
        "prompt_cache_key": "call-1",
        "safe_prompt": True,
    }
    assert user_extra_body == {"safe_prompt": True}


def test_user_extra_body_wins():
    params = _build_params(
        MistralLLMService.Settings(seed=42, extra={"extra_body": {"random_seed": 7}})
    )

    assert params["extra_body"] == {"random_seed": 7}


def _tool_call_response(*tool_call_ids: str) -> str:
    """The body of a streamed reply that calls ``get_weather`` once per ID."""
    tool_calls = [
        {
            "index": index,
            "id": tool_call_id,
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
        }
        for index, tool_call_id in enumerate(tool_call_ids)
    ]
    # One tool call per chunk.
    chunks = [
        {
            "id": "1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "mistral-small-latest",
            "choices": [{"index": 0, "delta": {"tool_calls": [tool_call]}}],
        }
        for tool_call in tool_calls
    ]
    return "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"


async def _called_tools(messages, *tool_call_ids: str) -> list[str]:
    """Run the service on a context, and return the IDs of the calls whose tool ran.

    Mistral answers with one ``get_weather`` call per ID. The last must be a new
    call, since the test waits for it.
    """
    called = []

    async def get_weather(params):
        called.append(params.tool_call_id)
        await params.result_callback({"weather": "sunny"})

    def respond(request):
        return http.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=_tool_call_response(*tool_call_ids),
        )

    tool = FunctionSchema(
        name="get_weather",
        description="Get the weather in a city.",
        properties={"city": {"type": "string"}},
        required=["city"],
        handler=get_weather,
    )
    with answered_by("pipecat.services.openai.base_llm", respond):
        service = MistralLLMService(api_key="test-key")
    down, _ = await run_test(
        service,
        frames_to_send=[
            LLMContextFrame(LLMContext(messages=messages, tools=[tool])),
            WaitUntilFrame(condition=lambda: tool_call_ids[-1] in called),
        ],
    )
    results = [frame.tool_call_id for frame in down if isinstance(frame, FunctionCallResultFrame)]
    assert sorted(results) == sorted(called)
    return called


@pytest.mark.asyncio
async def test_function_call_runs_with_another_services_messages_in_context():
    messages = [
        {"role": "user", "content": "Hi"},
        LLMSpecificMessage(
            llm="google",
            message={
                "type": "thought_signature",
                "signature": b"signature",
                "bookmark": {"text": "Hello!"},
            },
        ),
        {"role": "assistant", "content": "Hello!"},
        {"role": "user", "content": "What's the weather in Paris?"},
    ]

    assert await _called_tools(messages, "new") == ["new"]


@pytest.mark.asyncio
async def test_function_call_with_a_result_in_context_does_not_run_again():
    messages = [
        {"role": "user", "content": "What's the weather in Paris?"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "done",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                }
            ],
        },
        LLMSpecificMessage(llm="google", message={"type": "thought_signature"}),
        {"role": "tool", "tool_call_id": "done", "content": '{"weather": "sunny"}'},
        {"role": "user", "content": "And now?"},
    ]

    assert await _called_tools(messages, "done", "new") == ["new"]
