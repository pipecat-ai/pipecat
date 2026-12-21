#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Token usage reported by ``run_inference()``.

``run_inference()`` makes a one-shot request outside the pipeline's normal
turn, for example to summarize the context. Its tokens are billed like any
other, so each service reports them through the ``on_inference_usage`` event
and, inside a pipeline with usage metrics on, as an ``LLMUsageMetricsData``
metric, counted by the same rules as the service's streamed turns.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from google.genai.types import (
    Candidate,
    Content,
    FinishReason,
    GenerateContentResponse,
    GenerateContentResponseUsageMetadata,
    Part,
)
from openai.types import CompletionUsage
from openai.types.completion_usage import CompletionTokensDetails, PromptTokensDetails
from openai.types.responses import ResponseUsage
from openai.types.responses.response_usage import InputTokensDetails, OutputTokensDetails

from pipecat.frames.frames import Frame, MetricsFrame, TextFrame
from pipecat.metrics.metrics import LLMTokenUsage, LLMUsageMetricsData
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.anthropic.llm import AnthropicLLMService
from pipecat.services.aws.llm import AWSBedrockLLMService
from pipecat.services.google.llm import GoogleLLMService
from pipecat.services.llm_service import LLMService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.openai.responses.llm import OpenAIResponsesLLMService
from pipecat.tests.utils import run_test


def _context() -> LLMContext:
    return LLMContext(messages=[{"role": "user", "content": "Summarize the call."}])


def _record_usage(service: LLMService) -> list[LLMTokenUsage]:
    """Collect what the service reports through ``on_inference_usage``."""
    reported: list[LLMTokenUsage] = []

    @service.event_handler("on_inference_usage")
    async def on_inference_usage(service, usage: LLMTokenUsage):
        reported.append(usage)

    return reported


def _openai_service(client) -> OpenAILLMService:
    with patch.object(OpenAILLMService, "create_client", return_value=client):
        return OpenAILLMService(
            api_key="test-key",
            settings=OpenAILLMService.Settings(model="gpt-4.1", system_instruction="Be brief."),
        )


def _openai_response(usage: CompletionUsage | None):
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = "Summary."
    response.usage = usage
    return response


# --- OpenAI Chat Completions ---


@pytest.mark.asyncio
async def test_openai_run_inference_reports_usage():
    """The completion's usage is reported, cached and reasoning tokens included."""
    client = AsyncMock()
    client.chat.completions.create.return_value = _openai_response(
        CompletionUsage(
            prompt_tokens=120,
            completion_tokens=30,
            total_tokens=150,
            prompt_tokens_details=PromptTokensDetails(cached_tokens=100),
            completion_tokens_details=CompletionTokensDetails(reasoning_tokens=10),
        )
    )
    service = _openai_service(client)
    reported = _record_usage(service)

    result = await service.run_inference(_context())

    assert result == "Summary."
    assert reported == [
        LLMTokenUsage(
            prompt_tokens=120,
            completion_tokens=30,
            total_tokens=150,
            cache_read_input_tokens=100,
            reasoning_tokens=10,
        )
    ]


@pytest.mark.asyncio
async def test_openai_run_inference_without_usage_reports_nothing():
    """A response that carries no usage reports none."""
    client = AsyncMock()
    client.chat.completions.create.return_value = _openai_response(None)
    service = _openai_service(client)
    reported = _record_usage(service)

    assert await service.run_inference(_context()) == "Summary."
    assert reported == []


@pytest.mark.asyncio
async def test_unreadable_usage_still_returns_the_reply():
    """Usage a server reports in an unexpected shape doesn't fail the inference."""
    client = AsyncMock()
    response = _openai_response(None)
    # An OpenAI-compatible server that leaves the counts out.
    response.usage = SimpleNamespace(
        prompt_tokens=None,
        completion_tokens=None,
        total_tokens=None,
        prompt_tokens_details=None,
        completion_tokens_details=None,
    )
    client.chat.completions.create.return_value = response
    service = _openai_service(client)
    reported = _record_usage(service)

    assert await service.run_inference(_context()) == "Summary."
    assert reported == []


@pytest.mark.asyncio
async def test_usage_is_reported_before_run_inference_returns():
    """The event handler has run by the time the caller gets the reply."""
    client = AsyncMock()
    client.chat.completions.create.return_value = _openai_response(
        CompletionUsage(prompt_tokens=5, completion_tokens=2, total_tokens=7)
    )
    service = _openai_service(client)
    reported = _record_usage(service)

    await service.run_inference(_context())

    assert [usage.total_tokens for usage in reported] == [7]


# --- OpenAI Responses ---


@pytest.mark.asyncio
async def test_openai_responses_run_inference_reports_usage():
    client = AsyncMock()
    with patch("pipecat.services.openai.responses.llm.AsyncOpenAI", return_value=client):
        service = OpenAIResponsesLLMService(
            api_key="test-key",
            settings=OpenAIResponsesLLMService.Settings(
                model="gpt-4.1", system_instruction="Be brief."
            ),
        )
    response = MagicMock()
    response.output_text = "Summary."
    response.usage = ResponseUsage(
        input_tokens=200,
        input_tokens_details=InputTokensDetails(cached_tokens=150, cache_write_tokens=20),
        output_tokens=40,
        output_tokens_details=OutputTokensDetails(reasoning_tokens=12),
        total_tokens=240,
    )
    client.responses.create = AsyncMock(return_value=response)
    reported = _record_usage(service)

    assert await service.run_inference(_context()) == "Summary."
    assert reported == [
        LLMTokenUsage(
            prompt_tokens=200,
            completion_tokens=40,
            total_tokens=240,
            cache_read_input_tokens=150,
            cache_creation_input_tokens=20,
            reasoning_tokens=12,
        )
    ]


# --- Anthropic ---


def _anthropic_service(usage) -> AnthropicLLMService:
    client = AsyncMock()
    response = MagicMock()
    response.stop_reason = "end_turn"
    response.content = [SimpleNamespace(type="text", text="Summary.")]
    response.usage = usage
    client.beta.messages.create.return_value = response
    return AnthropicLLMService(
        client=client,
        api_key="test-key",
        settings=AnthropicLLMService.Settings(
            model="claude-sonnet-4-5", system_instruction="Be brief."
        ),
    )


@pytest.mark.asyncio
async def test_anthropic_run_inference_reports_usage_with_gross_total():
    """Anthropic reports input net of the cache; the total adds the cache back."""
    service = _anthropic_service(
        SimpleNamespace(
            input_tokens=20,
            output_tokens=30,
            cache_creation_input_tokens=500,
            cache_read_input_tokens=1000,
            output_tokens_details=SimpleNamespace(thinking_tokens=8),
        )
    )
    reported = _record_usage(service)

    assert await service.run_inference(_context()) == "Summary."
    assert reported == [
        LLMTokenUsage(
            prompt_tokens=20,
            completion_tokens=30,
            total_tokens=1550,
            cache_creation_input_tokens=500,
            cache_read_input_tokens=1000,
            reasoning_tokens=8,
        )
    ]


@pytest.mark.asyncio
async def test_anthropic_run_inference_without_cache_fields():
    """Cache fields left unset by the provider count as zero."""
    service = _anthropic_service(
        SimpleNamespace(
            input_tokens=20,
            output_tokens=30,
            cache_creation_input_tokens=None,
            cache_read_input_tokens=None,
            output_tokens_details=None,
        )
    )
    reported = _record_usage(service)

    await service.run_inference(_context())

    assert reported == [
        LLMTokenUsage(
            prompt_tokens=20,
            completion_tokens=30,
            total_tokens=50,
            cache_creation_input_tokens=0,
            cache_read_input_tokens=0,
        )
    ]


# --- Google Gemini ---


@pytest.mark.asyncio
async def test_google_run_inference_reports_usage():
    """Tool-use prompt tokens count as input and thinking tokens as output, as when streaming."""
    client = MagicMock()
    client.aio.models.generate_content = AsyncMock(
        return_value=GenerateContentResponse(
            candidates=[
                Candidate(
                    content=Content(role="model", parts=[Part(text="Summary.")]),
                    finish_reason=FinishReason.STOP,
                )
            ],
            usage_metadata=GenerateContentResponseUsageMetadata(
                prompt_token_count=100,
                tool_use_prompt_token_count=15,
                candidates_token_count=25,
                thoughts_token_count=40,
                cached_content_token_count=60,
                total_token_count=180,
            ),
        )
    )
    with patch("google.genai.Client", return_value=client):
        service = GoogleLLMService(
            api_key="test-key",
            settings=GoogleLLMService.Settings(
                model="gemini-2.5-flash", system_instruction="Be brief."
            ),
        )
    reported = _record_usage(service)

    assert await service.run_inference(_context()) == "Summary."
    assert reported == [
        LLMTokenUsage(
            prompt_tokens=115,
            completion_tokens=65,
            total_tokens=180,
            cache_read_input_tokens=60,
            reasoning_tokens=40,
        )
    ]


# --- Google Interactions ---


@pytest.mark.asyncio
async def test_google_interactions_run_inference_reports_usage():
    from pipecat.services.google.interactions.llm import GoogleInteractionsLLMService

    interaction = SimpleNamespace(
        status="completed",
        steps=[SimpleNamespace(type="model_output", content=[SimpleNamespace(text="Summary.")])],
        usage=SimpleNamespace(
            total_input_tokens=100,
            total_tool_use_tokens=10,
            total_output_tokens=20,
            total_thought_tokens=30,
            total_cached_tokens=50,
        ),
    )
    create = AsyncMock(return_value=interaction)
    client = SimpleNamespace(
        aio=SimpleNamespace(interactions=SimpleNamespace(create=create), aclose=AsyncMock())
    )
    with patch("google.genai.Client", return_value=client):
        service = GoogleInteractionsLLMService(
            api_key="test-key",
            settings=GoogleInteractionsLLMService.Settings(system_instruction="Be brief."),
        )
    reported = _record_usage(service)

    assert await service.run_inference(_context()) == "Summary."
    assert reported == [
        LLMTokenUsage(
            prompt_tokens=110,
            completion_tokens=50,
            total_tokens=160,
            cache_read_input_tokens=50,
            reasoning_tokens=30,
        )
    ]


# --- AWS Bedrock ---


def _bedrock_service(response: dict) -> AWSBedrockLLMService:
    client = AsyncMock()
    client.converse.return_value = response
    session = MagicMock()
    session.create_client.return_value.__aenter__.return_value = client
    with patch("aiobotocore.session.get_session", return_value=session):
        return AWSBedrockLLMService(
            settings=AWSBedrockLLMService.Settings(
                model="anthropic.claude-sonnet-4-5", system_instruction="Be brief."
            ),
        )


@pytest.mark.asyncio
async def test_aws_bedrock_run_inference_reports_usage_with_gross_total():
    """Bedrock reports input net of the cache; the total adds the cache back."""
    service = _bedrock_service(
        {
            "output": {"message": {"content": [{"text": "Summary."}]}},
            "usage": {
                "inputTokens": 20,
                "outputTokens": 30,
                "totalTokens": 1550,
                "cacheReadInputTokens": 1000,
                "cacheWriteInputTokens": 500,
            },
        }
    )
    reported = _record_usage(service)

    assert await service.run_inference(_context()) == "Summary."
    assert reported == [
        LLMTokenUsage(
            prompt_tokens=20,
            completion_tokens=30,
            total_tokens=1550,
            cache_read_input_tokens=1000,
            cache_creation_input_tokens=500,
        )
    ]


@pytest.mark.asyncio
async def test_aws_bedrock_run_inference_without_usage_reports_nothing():
    service = _bedrock_service({"output": {"message": {"content": [{"text": "Summary."}]}}})
    reported = _record_usage(service)

    assert await service.run_inference(_context()) == "Summary."
    assert reported == []


# --- Inside a pipeline ---


class _RunInferenceOnText(FrameProcessor):
    """Calls ``run_inference`` on an LLM for each text frame, as a summarizer would."""

    def __init__(self, llm: LLMService):
        super().__init__()
        self._llm = llm

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TextFrame):
            await self._llm.run_inference(_context())
        await self.push_frame(frame, direction)


@pytest.mark.asyncio
async def test_run_inference_in_pipeline_pushes_usage_metric():
    """In a pipeline with usage metrics on, the usage also goes out as a metric."""
    client = AsyncMock()
    client.chat.completions.create.return_value = _openai_response(
        CompletionUsage(prompt_tokens=120, completion_tokens=30, total_tokens=150)
    )
    llm = _openai_service(client)
    reported = _record_usage(llm)

    down_frames, _ = await run_test(
        Pipeline([_RunInferenceOnText(llm), llm]),
        frames_to_send=[TextFrame(text="end of call")],
        pipeline_params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
    )

    usage_metrics = [
        data
        for frame in down_frames
        if isinstance(frame, MetricsFrame)
        for data in frame.data
        if isinstance(data, LLMUsageMetricsData)
    ]
    assert [data.value for data in usage_metrics] == reported
    assert [usage.total_tokens for usage in reported] == [150]
