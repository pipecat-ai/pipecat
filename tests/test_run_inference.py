#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from google.genai.types import Candidate, Content, FinishReason, GenerateContentResponse, Part
from openai import NotGiven
from openai._types import NOT_GIVEN as OPENAI_NOT_GIVEN

from pipecat.adapters.llm.services.anthropic_adapter import AnthropicLLMInvocationParams
from pipecat.adapters.llm.services.bedrock_adapter import AWSBedrockLLMInvocationParams
from pipecat.adapters.llm.services.gemini_adapter import GeminiLLMInvocationParams
from pipecat.adapters.llm.services.open_ai_adapter import OpenAILLMInvocationParams
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.anthropic.llm import AnthropicLLMService
from pipecat.services.aws.llm import AWSBedrockLLMService
from pipecat.services.deepseek.llm import DeepSeekLLMService
from pipecat.services.google.llm import GoogleLLMService, GoogleThinkingConfig
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.openai.responses.llm import (
    OpenAIResponsesHttpLLMService,
    OpenAIResponsesLLMService,
)
from pipecat.services.openrouter.llm import OpenRouterLLMService
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup


def _mock_adapter() -> MagicMock:
    """Adapter mock with an async get_llm_invocation_params."""
    adapter = MagicMock()
    adapter.get_llm_invocation_params = AsyncMock()
    return adapter


@pytest.mark.asyncio
async def test_openai_run_inference_with_llm_context():
    """Test run_inference with LLMContext returns expected response."""
    # Create service with mocked client and specific parameters
    with patch.object(OpenAILLMService, "create_client"):
        service = OpenAILLMService(
            settings=OpenAILLMService.Settings(
                model="gpt-4",
                temperature=0.7,
                max_tokens=100,
                frequency_penalty=0.5,
                seed=42,
            )
        )
        service._client = AsyncMock()

        # Setup mocks
        mock_context = MagicMock(spec=LLMContext)
        mock_adapter = _mock_adapter()
        test_messages = [
            {"role": "system", "content": "You are a helpful assistant"},
            {"role": "user", "content": "Hello, world!"},
        ]
        mock_adapter.get_llm_invocation_params.return_value = OpenAILLMInvocationParams(
            messages=test_messages, tools=OPENAI_NOT_GIVEN, tool_choice=OPENAI_NOT_GIVEN
        )
        service.get_llm_adapter = MagicMock(return_value=mock_adapter)

        # Mock response
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Hello! How can I help you today?"
        service._client.chat.completions.create.return_value = mock_response

        # Execute
        result = await service.run_inference(mock_context)

        # Verify
        assert result == "Hello! How can I help you today?"
        service.get_llm_adapter.assert_called_once()
        # convert_developer_to_user=False because OpenAILLMService.supports_developer_role is True
        mock_adapter.get_llm_invocation_params.assert_called_once_with(
            mock_context, system_instruction=None, convert_developer_to_user=False
        )
        service._client.chat.completions.create.assert_called_once_with(
            model="gpt-4",
            stream=False,
            frequency_penalty=0.5,
            presence_penalty=OPENAI_NOT_GIVEN,
            seed=42,
            temperature=0.7,
            top_p=OPENAI_NOT_GIVEN,
            max_tokens=100,
            max_completion_tokens=OPENAI_NOT_GIVEN,
            service_tier=OPENAI_NOT_GIVEN,
            messages=test_messages,
            tools=OPENAI_NOT_GIVEN,
            tool_choice=OPENAI_NOT_GIVEN,
        )


@pytest.mark.asyncio
async def test_openai_run_inference_client_exception():
    """Test that exceptions from the client are propagated."""
    with patch.object(OpenAILLMService, "create_client"):
        service = OpenAILLMService(settings=OpenAILLMService.Settings(model="gpt-4"))
        service._client = AsyncMock()

        mock_context = MagicMock(spec=LLMContext)
        mock_adapter = _mock_adapter()
        mock_adapter.get_llm_invocation_params.return_value = OpenAILLMInvocationParams(
            messages=[], tools=OPENAI_NOT_GIVEN, tool_choice=OPENAI_NOT_GIVEN
        )
        service.get_llm_adapter = MagicMock(return_value=mock_adapter)
        service._client.chat.completions.create.side_effect = Exception("API Error")

        with pytest.raises(Exception, match="API Error"):
            await service.run_inference(mock_context)


@pytest.mark.asyncio
async def test_openrouter_run_inference_converts_developer_messages_to_user():
    """Test OpenRouter requests convert developer messages for broad model compatibility."""
    with patch.object(OpenRouterLLMService, "create_client"):
        service = OpenRouterLLMService(
            api_key="test-key", settings=OpenRouterLLMService.Settings(model="gpt-4")
        )
        service._client = AsyncMock()

        mock_context = MagicMock(spec=LLMContext)
        mock_adapter = _mock_adapter()
        mock_adapter.get_llm_invocation_params.return_value = OpenAILLMInvocationParams(
            messages=[{"role": "user", "content": "Tool result"}],
            tools=OPENAI_NOT_GIVEN,
            tool_choice=OPENAI_NOT_GIVEN,
        )
        service.get_llm_adapter = MagicMock(return_value=mock_adapter)

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Done"
        service._client.chat.completions.create.return_value = mock_response

        result = await service.run_inference(mock_context)

        assert result == "Done"
        mock_adapter.get_llm_invocation_params.assert_called_once_with(
            mock_context, system_instruction=None, convert_developer_to_user=True
        )


@pytest.mark.asyncio
async def test_anthropic_run_inference_with_llm_context():
    """Test run_inference with LLMContext returns expected response for Anthropic."""
    # Create service with mocked client and specific parameters
    from pipecat.services.anthropic.llm import AnthropicLLMService

    service = AnthropicLLMService(
        api_key="test-key",
        settings=AnthropicLLMService.Settings(
            model="claude-3-sonnet-20240229",
            max_tokens=2048,
            temperature=0.6,
            top_k=50,
            top_p=0.95,
        ),
    )
    service._client = AsyncMock()

    # Setup mocks
    mock_context = MagicMock(spec=LLMContext)
    mock_adapter = _mock_adapter()
    test_messages = [{"role": "user", "content": "Hello, world!"}]
    test_system = "You are a helpful assistant"
    mock_adapter.get_llm_invocation_params.return_value = AnthropicLLMInvocationParams(
        messages=test_messages, system=test_system, tools=[]
    )
    service.get_llm_adapter = MagicMock(return_value=mock_adapter)

    # Mock response
    mock_response = MagicMock()
    mock_response.content = [MagicMock()]
    mock_response.content[0].text = "Hello! How can I help you today?"
    service._client.beta.messages.create.return_value = mock_response

    # Execute
    result = await service.run_inference(mock_context)

    # Verify
    assert result == "Hello! How can I help you today?"
    service.get_llm_adapter.assert_called_once()
    mock_adapter.get_llm_invocation_params.assert_called_once_with(
        mock_context,
        enable_prompt_caching=False,
        system_instruction=None,
        ensure_last_message_is_user=False,
        system_prompt_cache_ttl=None,
    )
    service._client.beta.messages.create.assert_called_once_with(
        model="claude-3-sonnet-20240229",
        max_tokens=2048,
        stream=False,
        messages=test_messages,
        system=test_system,
        tools=[],
        betas=["interleaved-thinking-2025-05-14"],
        extra_body={"temperature": 0.6, "top_k": 50, "top_p": 0.95},
    )


@pytest.mark.asyncio
async def test_anthropic_run_inference_client_exception():
    """Test that exceptions from the Anthropic client are propagated."""
    service = AnthropicLLMService(
        api_key="test-key", settings=AnthropicLLMService.Settings(model="claude-3-sonnet-20240229")
    )
    service._client = AsyncMock()

    mock_context = MagicMock(spec=LLMContext)
    mock_adapter = _mock_adapter()
    mock_adapter.get_llm_invocation_params.return_value = AnthropicLLMInvocationParams(
        messages=[], system="Test system", tools=[]
    )
    service.get_llm_adapter = MagicMock(return_value=mock_adapter)
    service._client.beta.messages.create.side_effect = Exception("Anthropic API Error")

    with pytest.raises(Exception, match="Anthropic API Error"):
        await service.run_inference(mock_context)


@pytest.mark.asyncio
async def test_google_run_inference_with_llm_context():
    """Test run_inference with LLMContext returns expected response for Google."""
    # Create service with mocked client
    service = GoogleLLMService(
        api_key="test-key", settings=GoogleLLMService.Settings(model="gemini-2.0-flash")
    )
    service._client = AsyncMock()

    # Setup mocks
    mock_context = MagicMock(spec=LLMContext)
    mock_adapter = _mock_adapter()
    test_messages = [{"role": "user", "content": "Hello, world!"}]
    test_system = "You are a helpful assistant"
    mock_adapter.get_llm_invocation_params.return_value = GeminiLLMInvocationParams(
        messages=test_messages, system_instruction=test_system, tools=NotGiven()
    )
    service.get_llm_adapter = MagicMock(return_value=mock_adapter)

    # Mock response
    mock_response = MagicMock()
    mock_response.candidates = [MagicMock()]
    mock_response.candidates[0].content = MagicMock()
    mock_response.candidates[0].content.parts = [Part(text="Hello! How can I help you today?")]
    service._client.aio = AsyncMock()
    service._client.aio.models = AsyncMock()
    service._client.aio.models.generate_content = AsyncMock(return_value=mock_response)

    # Execute
    result = await service.run_inference(mock_context)

    # Verify
    assert result == "Hello! How can I help you today?"
    service.get_llm_adapter.assert_called_once()
    mock_adapter.get_llm_invocation_params.assert_called_once_with(
        mock_context, system_instruction=None, ensure_last_message_is_user=False
    )
    service._client.aio.models.generate_content.assert_called_once()


@pytest.mark.asyncio
async def test_google_run_inference_client_exception():
    """Test that exceptions from the Google client are propagated."""
    service = GoogleLLMService(
        api_key="test-key", settings=GoogleLLMService.Settings(model="gemini-2.0-flash")
    )
    service._client = AsyncMock()

    mock_context = MagicMock(spec=LLMContext)
    mock_adapter = _mock_adapter()
    mock_adapter.get_llm_invocation_params.return_value = GeminiLLMInvocationParams(
        messages=[], system_instruction="Test system", tools=NotGiven()
    )
    service.get_llm_adapter = MagicMock(return_value=mock_adapter)
    service._client.aio = AsyncMock()
    service._client.aio.models = AsyncMock()
    service._client.aio.models.generate_content = AsyncMock(
        side_effect=Exception("Google API Error")
    )

    with pytest.raises(Exception, match="Google API Error"):
        await service.run_inference(mock_context)


def _google_thinking_service(*parts: Part) -> GoogleLLMService:
    """A GoogleLLMService with thought summaries on, whose client replies with `parts`."""
    service = GoogleLLMService(
        api_key="test-key",
        settings=GoogleLLMService.Settings(
            model="gemini-2.5-flash",
            thinking=GoogleThinkingConfig(thinking_budget=512, include_thoughts=True),
        ),
    )
    service._client = MagicMock()
    service._client.aio.models.generate_content = AsyncMock(
        return_value=GenerateContentResponse(
            candidates=[
                Candidate(
                    content=Content(role="model", parts=list(parts)),
                    finish_reason=FinishReason.STOP,
                )
            ]
        )
    )
    return service


@pytest.mark.asyncio
async def test_google_run_inference_skips_thought_parts():
    """With thought summaries on, the reply is the answer, not the thought summary before it."""
    service = _google_thinking_service(
        Part(text="**Summarizing the call**\nI'm weighing what the user asked...", thought=True),
        Part(text="The caller wants to reschedule to Friday at 3pm."),
    )

    result = await service.run_inference(
        LLMContext(messages=[{"role": "user", "content": "Summarize the call."}])
    )

    config = service._client.aio.models.generate_content.call_args.kwargs["config"]
    assert config.thinking_config.include_thoughts is True
    assert result == "The caller wants to reschedule to Friday at 3pm."


@pytest.mark.asyncio
async def test_google_run_inference_joins_answer_parts():
    """An answer split across several text parts comes back whole, thoughts left out."""
    service = _google_thinking_service(
        Part(text="Thinking it over.", thought=True),
        Part(text="Friday "),
        Part(text="at 3pm."),
    )

    result = await service.run_inference(
        LLMContext(messages=[{"role": "user", "content": "When?"}])
    )

    assert result == "Friday at 3pm."


@pytest.mark.asyncio
async def test_google_run_inference_only_thought_parts_returns_none():
    """A reply that holds only a thought summary has no answer text."""
    service = _google_thinking_service(Part(text="Thinking it over.", thought=True))

    result = await service.run_inference(
        LLMContext(messages=[{"role": "user", "content": "When?"}])
    )

    assert result is None


@pytest.mark.asyncio
async def test_aws_bedrock_run_inference_with_llm_context():
    """Test run_inference with LLMContext returns expected response for AWS Bedrock."""
    # Create service with specific parameters
    from pipecat.services.aws.llm import AWSBedrockLLMService

    service = AWSBedrockLLMService(
        settings=AWSBedrockLLMService.Settings(
            model="anthropic.claude-3-sonnet-20240229-v1:0",
            max_tokens=1024,
            temperature=0.5,
            top_p=0.85,
        )
    )

    # Setup mocks
    mock_context = MagicMock(spec=LLMContext)
    mock_adapter = _mock_adapter()
    test_messages = [{"role": "user", "content": [{"text": "Hello, world!"}]}]
    test_system = [{"text": "You are a helpful assistant"}]
    mock_adapter.get_llm_invocation_params.return_value = AWSBedrockLLMInvocationParams(
        messages=test_messages, system=test_system, tools=[], tool_choice=None
    )
    service.get_llm_adapter = MagicMock(return_value=mock_adapter)

    # Mock the client and response
    mock_client = AsyncMock()
    mock_response = {
        "output": {"message": {"content": [{"text": "Hello! How can I help you today?"}]}}
    }
    mock_client.converse.return_value = mock_response

    # Patch the _aws_session.create_client method to be an async context manager
    mock_context_manager = AsyncMock()
    mock_context_manager.__aenter__ = AsyncMock(return_value=mock_client)
    mock_context_manager.__aexit__ = AsyncMock(return_value=None)

    with patch.object(service._aws_session, "create_client", return_value=mock_context_manager):
        # Execute
        result = await service.run_inference(mock_context)

        # Verify
        assert result == "Hello! How can I help you today?"
        service.get_llm_adapter.assert_called_once()
        mock_adapter.get_llm_invocation_params.assert_called_once_with(
            mock_context, system_instruction=None, ensure_last_message_is_user=False
        )

        # Verify the call includes configured parameters
        call_kwargs = mock_client.converse.call_args.kwargs
        assert call_kwargs["modelId"] == "anthropic.claude-3-sonnet-20240229-v1:0"
        assert call_kwargs["messages"] == test_messages
        assert call_kwargs["system"] == test_system
        assert call_kwargs["additionalModelRequestFields"] == {}
        assert "inferenceConfig" in call_kwargs
        assert call_kwargs["inferenceConfig"]["maxTokens"] == 1024
        assert call_kwargs["inferenceConfig"]["temperature"] == 0.5
        assert call_kwargs["inferenceConfig"]["topP"] == 0.85


@pytest.mark.asyncio
async def test_aws_bedrock_run_inference_client_exception():
    """Test that exceptions from the AWS Bedrock client are propagated."""
    service = AWSBedrockLLMService(
        settings=AWSBedrockLLMService.Settings(model="anthropic.claude-3-sonnet-20240229-v1:0")
    )

    mock_context = MagicMock(spec=LLMContext)
    mock_adapter = _mock_adapter()
    mock_adapter.get_llm_invocation_params.return_value = AWSBedrockLLMInvocationParams(
        messages=[], system=[{"text": "Test system"}], tools=[], tool_choice=None
    )
    service.get_llm_adapter = MagicMock(return_value=mock_adapter)

    # Mock AWS client to raise exception
    mock_client = AsyncMock()
    mock_client.converse.side_effect = Exception("Bedrock API Error")

    # Patch the _aws_session.create_client method to be an async context manager
    mock_context_manager = AsyncMock()
    mock_context_manager.__aenter__ = AsyncMock(return_value=mock_client)
    mock_context_manager.__aexit__ = AsyncMock(return_value=None)

    with patch.object(service._aws_session, "create_client", return_value=mock_context_manager):
        with pytest.raises(Exception, match="Bedrock API Error"):
            await service.run_inference(mock_context)


@pytest.mark.asyncio
async def test_aws_bedrock_shares_one_client_once_set_up():
    """Test AWS Bedrock keeps nothing open before setup(), then shares one client."""
    service = AWSBedrockLLMService(
        aws_access_key="test", aws_secret_key="test", aws_region="us-east-1"
    )
    mock_adapter = _mock_adapter()
    mock_adapter.get_llm_invocation_params.return_value = AWSBedrockLLMInvocationParams(
        messages=[{"role": "user", "content": [{"text": "Hi"}]}],
        system=[],
        tools=[],
        tool_choice=None,
    )
    service.get_llm_adapter = MagicMock(return_value=mock_adapter)

    mock_client = AsyncMock()
    mock_client.converse.return_value = {"output": {"message": {"content": [{"text": "Hello"}]}}}
    mock_context_manager = AsyncMock()
    mock_context_manager.__aenter__ = AsyncMock(return_value=mock_client)
    mock_context_manager.__aexit__ = AsyncMock(return_value=None)

    with patch.object(
        service._aws_session, "create_client", return_value=mock_context_manager
    ) as create:
        # Outside a pipeline nothing would close a kept client: one per request.
        await service.run_inference(MagicMock(spec=LLMContext))
        await service.run_inference(MagicMock(spec=LLMContext))
        assert create.call_count == 2

        await service.setup(frame_processor_setup(TaskManager()))
        await service.run_inference(MagicMock(spec=LLMContext))
        await service.run_inference(MagicMock(spec=LLMContext))
        assert create.call_count == 3
        assert create.call_args.kwargs["config"].connector_args["keepalive_timeout"] == 3600

        await service.cleanup()
        assert mock_context_manager.__aexit__.await_count == 3


@pytest.mark.asyncio
async def test_aws_bedrock_closes_an_interrupted_stream_and_keeps_the_client():
    """Test AWS Bedrock closes a stream cut short and answers again on the same client."""
    service = AWSBedrockLLMService(
        settings=AWSBedrockLLMService.Settings(model="anthropic.claude-3-sonnet-20240229-v1:0")
    )
    mock_adapter = _mock_adapter()
    mock_adapter.get_llm_invocation_params.return_value = AWSBedrockLLMInvocationParams(
        messages=[{"role": "user", "content": [{"text": "Hi"}]}],
        system=[],
        tools=[],
        tool_choice=None,
    )
    mock_adapter.get_messages_for_logging.return_value = []
    service.get_llm_adapter = MagicMock(return_value=mock_adapter)
    service.push_error = AsyncMock()
    service._push_llm_text = AsyncMock()

    interrupted = MagicMock()
    interrupted.__aiter__.return_value = [
        {"contentBlockStart": {"contentBlockIndex": 0, "start": {}}}
    ]
    answered = MagicMock()
    answered.__aiter__.return_value = [
        {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "Hello"}}}
    ]
    mock_client = AsyncMock()
    mock_client.converse_stream.side_effect = [{"stream": interrupted}, {"stream": answered}]
    mock_context_manager = AsyncMock()
    mock_context_manager.__aenter__ = AsyncMock(return_value=mock_client)
    mock_context_manager.__aexit__ = AsyncMock(return_value=None)

    with patch.object(
        service._aws_session, "create_client", return_value=mock_context_manager
    ) as create:
        await service.setup(frame_processor_setup(TaskManager()))
        # An interruption cancels the task while the first event is handled.
        service.stop_ttfb_metrics = AsyncMock(side_effect=asyncio.CancelledError)
        with pytest.raises(asyncio.CancelledError):
            await service._process_context(MagicMock(spec=LLMContext))
        interrupted.close.assert_called_once()

        service.stop_ttfb_metrics = AsyncMock()
        await service._process_context(MagicMock(spec=LLMContext))

    service._push_llm_text.assert_awaited_once_with("Hello")
    service.push_error.assert_not_called()
    assert mock_client.converse_stream.await_count == 2
    assert create.call_count == 1


@pytest.mark.asyncio
async def test_aws_bedrock_streaming_captures_all_tool_calls():
    """Test AWS Bedrock streaming captures every parallel tool call, not just the last."""
    service = AWSBedrockLLMService(
        settings=AWSBedrockLLMService.Settings(model="anthropic.claude-3-sonnet-20240229-v1:0")
    )

    mock_context = MagicMock(spec=LLMContext)
    mock_adapter = _mock_adapter()
    mock_adapter.get_llm_invocation_params.return_value = AWSBedrockLLMInvocationParams(
        messages=[{"role": "user", "content": [{"text": "What's the weather?"}]}],
        system=[],
        tools=[{"toolSpec": {"name": "get_weather"}}],
        tool_choice=None,
    )
    mock_adapter.get_messages_for_logging.return_value = []
    service.get_llm_adapter = MagicMock(return_value=mock_adapter)

    # Two tool calls in one streamed response, each its own content block keyed
    # by contentBlockIndex, finalized with contentBlockStop before messageStop.
    stream_events = [
        {
            "contentBlockStart": {
                "contentBlockIndex": 0,
                "start": {"toolUse": {"toolUseId": "id-0", "name": "get_weather"}},
            }
        },
        {
            "contentBlockDelta": {
                "contentBlockIndex": 0,
                "delta": {"toolUse": {"input": '{"city": "SF"}'}},
            }
        },
        {"contentBlockStop": {"contentBlockIndex": 0}},
        {
            "contentBlockStart": {
                "contentBlockIndex": 1,
                "start": {"toolUse": {"toolUseId": "id-1", "name": "get_weather"}},
            }
        },
        {
            "contentBlockDelta": {
                "contentBlockIndex": 1,
                "delta": {"toolUse": {"input": '{"city": "NY"}'}},
            }
        },
        {"contentBlockStop": {"contentBlockIndex": 1}},
        {"messageStop": {"stopReason": "tool_use"}},
    ]

    stream = MagicMock()
    stream.__aiter__.return_value = stream_events

    mock_client = AsyncMock()
    mock_context_manager = AsyncMock()
    mock_context_manager.__aenter__ = AsyncMock(return_value=mock_client)
    mock_context_manager.__aexit__ = AsyncMock(return_value=None)

    captured = []
    service.run_function_calls = AsyncMock(side_effect=lambda calls: captured.extend(calls))

    with (
        patch.object(service._aws_session, "create_client", return_value=mock_context_manager),
        patch.object(service, "_create_converse_stream", return_value={"stream": stream}),
    ):
        await service._process_context(mock_context)

    assert len(captured) == 2
    assert sorted(c.arguments["city"] for c in captured) == ["NY", "SF"]
    assert sorted(c.tool_call_id for c in captured) == ["id-0", "id-1"]


# --- system_instruction parameter tests ---


@pytest.mark.asyncio
async def test_openai_run_inference_system_instruction_overrides_context():
    """Test that system_instruction overrides the system message from context."""
    with patch.object(OpenAILLMService, "create_client"):
        service = OpenAILLMService(settings=OpenAILLMService.Settings(model="gpt-4"))
        service._client = AsyncMock()

        mock_context = MagicMock(spec=LLMContext)
        mock_adapter = _mock_adapter()
        test_messages = [
            {"role": "system", "content": "Original system message"},
            {"role": "user", "content": "Hello"},
        ]
        mock_adapter.get_llm_invocation_params.return_value = OpenAILLMInvocationParams(
            messages=test_messages, tools=OPENAI_NOT_GIVEN, tool_choice=OPENAI_NOT_GIVEN
        )
        service.get_llm_adapter = MagicMock(return_value=mock_adapter)

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Response"
        service._client.chat.completions.create.return_value = mock_response

        result = await service.run_inference(
            mock_context, system_instruction="New system instruction"
        )

        assert result == "Response"
        # Verify the adapter was called with the correct system_instruction.
        # convert_developer_to_user=False because OpenAILLMService.supports_developer_role is True.
        mock_adapter.get_llm_invocation_params.assert_called_once_with(
            mock_context,
            system_instruction="New system instruction",
            convert_developer_to_user=False,
        )


@pytest.mark.asyncio
async def test_openai_run_inference_system_instruction_none_unchanged():
    """Test that when system_instruction is None, behavior is unchanged."""
    with patch.object(OpenAILLMService, "create_client"):
        service = OpenAILLMService(settings=OpenAILLMService.Settings(model="gpt-4"))
        service._client = AsyncMock()

        mock_context = MagicMock(spec=LLMContext)
        mock_adapter = _mock_adapter()
        test_messages = [
            {"role": "system", "content": "Original system message"},
            {"role": "user", "content": "Hello"},
        ]
        mock_adapter.get_llm_invocation_params.return_value = OpenAILLMInvocationParams(
            messages=test_messages, tools=OPENAI_NOT_GIVEN, tool_choice=OPENAI_NOT_GIVEN
        )
        service.get_llm_adapter = MagicMock(return_value=mock_adapter)

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Response"
        service._client.chat.completions.create.return_value = mock_response

        result = await service.run_inference(mock_context)

        assert result == "Response"
        call_kwargs = service._client.chat.completions.create.call_args.kwargs
        messages = call_kwargs["messages"]
        assert messages[0] == {"role": "system", "content": "Original system message"}
        assert messages[1] == {"role": "user", "content": "Hello"}


@pytest.mark.asyncio
async def test_anthropic_run_inference_system_instruction_overrides_context():
    """Test that system_instruction overrides the system message for Anthropic."""
    service = AnthropicLLMService(
        api_key="test-key", settings=AnthropicLLMService.Settings(model="claude-3-sonnet-20240229")
    )
    service._client = AsyncMock()

    mock_context = MagicMock(spec=LLMContext)
    mock_adapter = _mock_adapter()
    test_messages = [{"role": "user", "content": "Hello"}]
    mock_adapter.get_llm_invocation_params.return_value = AnthropicLLMInvocationParams(
        messages=test_messages, system="Original system", tools=[]
    )
    service.get_llm_adapter = MagicMock(return_value=mock_adapter)

    mock_response = MagicMock()
    mock_response.content = [MagicMock()]
    mock_response.content[0].text = "Response"
    service._client.beta.messages.create.return_value = mock_response

    result = await service.run_inference(mock_context, system_instruction="New system instruction")

    assert result == "Response"
    # Verify the adapter was called with the correct system_instruction
    mock_adapter.get_llm_invocation_params.assert_called_once_with(
        mock_context,
        enable_prompt_caching=False,
        system_instruction="New system instruction",
        ensure_last_message_is_user=False,
        system_prompt_cache_ttl=None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("ttl", [None, "1h"])
async def test_anthropic_run_inference_system_prompt_cache_ttl(ttl):
    """The system_prompt_cache_ttl setting reaches the system prompt sent to Anthropic."""
    service = AnthropicLLMService(
        api_key="test-key",
        settings=AnthropicLLMService.Settings(
            model="claude-3-sonnet-20240229",
            enable_prompt_caching=True,
            system_prompt_cache_ttl=ttl,
        ),
    )
    service._client = AsyncMock()
    service._client.beta.messages.create.return_value = MagicMock(content=[])

    await service.run_inference(
        LLMContext(messages=[{"role": "user", "content": "Hello"}]),
        system_instruction="Be helpful.",
    )

    [system_block] = service._client.beta.messages.create.call_args.kwargs["system"]
    assert system_block["cache_control"].get("ttl") == ttl


@pytest.mark.asyncio
async def test_anthropic_run_inference_system_instruction_none_unchanged():
    """Test that when system_instruction is None, Anthropic behavior is unchanged."""
    service = AnthropicLLMService(
        api_key="test-key", settings=AnthropicLLMService.Settings(model="claude-3-sonnet-20240229")
    )
    service._client = AsyncMock()

    mock_context = MagicMock(spec=LLMContext)
    mock_adapter = _mock_adapter()
    test_messages = [{"role": "user", "content": "Hello"}]
    mock_adapter.get_llm_invocation_params.return_value = AnthropicLLMInvocationParams(
        messages=test_messages, system="Original system", tools=[]
    )
    service.get_llm_adapter = MagicMock(return_value=mock_adapter)

    mock_response = MagicMock()
    mock_response.content = [MagicMock()]
    mock_response.content[0].text = "Response"
    service._client.beta.messages.create.return_value = mock_response

    result = await service.run_inference(mock_context)

    assert result == "Response"
    call_kwargs = service._client.beta.messages.create.call_args.kwargs
    assert call_kwargs["system"] == "Original system"


@pytest.mark.asyncio
async def test_google_run_inference_system_instruction_overrides_context():
    """Test that system_instruction overrides the system message for Google."""
    service = GoogleLLMService(
        api_key="test-key", settings=GoogleLLMService.Settings(model="gemini-2.0-flash")
    )
    service._client = AsyncMock()

    mock_context = MagicMock(spec=LLMContext)
    mock_adapter = _mock_adapter()
    test_messages = [{"role": "user", "content": "Hello"}]
    mock_adapter.get_llm_invocation_params.return_value = GeminiLLMInvocationParams(
        messages=test_messages, system_instruction="Original system", tools=NotGiven()
    )
    service.get_llm_adapter = MagicMock(return_value=mock_adapter)

    mock_response = MagicMock()
    mock_response.candidates = [MagicMock()]
    mock_response.candidates[0].content = MagicMock()
    mock_response.candidates[0].content.parts = [Part(text="Response")]
    service._client.aio = AsyncMock()
    service._client.aio.models = AsyncMock()
    service._client.aio.models.generate_content = AsyncMock(return_value=mock_response)

    result = await service.run_inference(mock_context, system_instruction="New system instruction")

    assert result == "Response"
    # Verify the adapter was called with the correct system_instruction
    mock_adapter.get_llm_invocation_params.assert_called_once_with(
        mock_context, system_instruction="New system instruction", ensure_last_message_is_user=False
    )


@pytest.mark.asyncio
async def test_google_run_inference_system_instruction_none_unchanged():
    """Test that when system_instruction is None, Google behavior is unchanged."""
    service = GoogleLLMService(
        api_key="test-key", settings=GoogleLLMService.Settings(model="gemini-2.0-flash")
    )
    service._client = AsyncMock()

    mock_context = MagicMock(spec=LLMContext)
    mock_adapter = _mock_adapter()
    test_messages = [{"role": "user", "content": "Hello"}]
    mock_adapter.get_llm_invocation_params.return_value = GeminiLLMInvocationParams(
        messages=test_messages, system_instruction="Original system", tools=NotGiven()
    )
    service.get_llm_adapter = MagicMock(return_value=mock_adapter)

    mock_response = MagicMock()
    mock_response.candidates = [MagicMock()]
    mock_response.candidates[0].content = MagicMock()
    mock_response.candidates[0].content.parts = [Part(text="Response")]
    service._client.aio = AsyncMock()
    service._client.aio.models = AsyncMock()
    service._client.aio.models.generate_content = AsyncMock(return_value=mock_response)

    result = await service.run_inference(mock_context)

    assert result == "Response"
    call_kwargs = service._client.aio.models.generate_content.call_args.kwargs
    config = call_kwargs["config"]
    assert config.system_instruction == "Original system"


@pytest.mark.asyncio
async def test_aws_bedrock_run_inference_system_instruction_overrides_context():
    """Test that system_instruction overrides the system message for AWS Bedrock."""
    service = AWSBedrockLLMService(
        settings=AWSBedrockLLMService.Settings(model="anthropic.claude-3-sonnet-20240229-v1:0")
    )

    mock_context = MagicMock(spec=LLMContext)
    mock_adapter = _mock_adapter()
    test_messages = [{"role": "user", "content": [{"text": "Hello"}]}]
    mock_adapter.get_llm_invocation_params.return_value = AWSBedrockLLMInvocationParams(
        messages=test_messages,
        system=[{"text": "Original system"}],
        tools=[],
        tool_choice=None,
    )
    service.get_llm_adapter = MagicMock(return_value=mock_adapter)

    mock_client = AsyncMock()
    mock_response = {"output": {"message": {"content": [{"text": "Response"}]}}}
    mock_client.converse.return_value = mock_response

    mock_context_manager = AsyncMock()
    mock_context_manager.__aenter__ = AsyncMock(return_value=mock_client)
    mock_context_manager.__aexit__ = AsyncMock(return_value=None)

    with patch.object(service._aws_session, "create_client", return_value=mock_context_manager):
        result = await service.run_inference(
            mock_context, system_instruction="New system instruction"
        )

        assert result == "Response"
        # Verify the adapter was called with the correct system_instruction
        mock_adapter.get_llm_invocation_params.assert_called_once_with(
            mock_context,
            system_instruction="New system instruction",
            ensure_last_message_is_user=False,
        )


@pytest.mark.asyncio
async def test_aws_bedrock_run_inference_system_instruction_none_unchanged():
    """Test that when system_instruction is None, AWS Bedrock behavior is unchanged."""
    service = AWSBedrockLLMService(
        settings=AWSBedrockLLMService.Settings(model="anthropic.claude-3-sonnet-20240229-v1:0")
    )

    mock_context = MagicMock(spec=LLMContext)
    mock_adapter = _mock_adapter()
    test_messages = [{"role": "user", "content": [{"text": "Hello"}]}]
    mock_adapter.get_llm_invocation_params.return_value = AWSBedrockLLMInvocationParams(
        messages=test_messages,
        system=[{"text": "Original system"}],
        tools=[],
        tool_choice=None,
    )
    service.get_llm_adapter = MagicMock(return_value=mock_adapter)

    mock_client = AsyncMock()
    mock_response = {"output": {"message": {"content": [{"text": "Response"}]}}}
    mock_client.converse.return_value = mock_response

    mock_context_manager = AsyncMock()
    mock_context_manager.__aenter__ = AsyncMock(return_value=mock_client)
    mock_context_manager.__aexit__ = AsyncMock(return_value=None)

    with patch.object(service._aws_session, "create_client", return_value=mock_context_manager):
        result = await service.run_inference(mock_context)

        assert result == "Response"
        call_kwargs = mock_client.converse.call_args.kwargs
        assert call_kwargs["system"] == [{"text": "Original system"}]


# --- OpenAI Responses API tests ---


@pytest.mark.asyncio
async def test_openai_responses_run_inference_with_llm_context():
    """Test run_inference with LLMContext returns expected response."""
    with patch.object(OpenAIResponsesLLMService, "_create_client"):
        service = OpenAIResponsesLLMService(
            settings=OpenAIResponsesLLMService.Settings(
                model="gpt-4.1",
                system_instruction="You are a helpful assistant",
                temperature=0.7,
                max_completion_tokens=100,
            ),
        )
        service._client = AsyncMock()

        context = LLMContext(
            messages=[
                {"role": "user", "content": "Hello, world!"},
            ]
        )

        mock_response = MagicMock()
        mock_response.output_text = "Hello! How can I help you today?"
        service._client.responses.create = AsyncMock(return_value=mock_response)

        result = await service.run_inference(context)

        assert result == "Hello! How can I help you today?"
        call_kwargs = service._client.responses.create.call_args.kwargs
        assert call_kwargs["model"] == "gpt-4.1"
        assert call_kwargs["stream"] is False
        assert call_kwargs["store"] is False
        assert call_kwargs["input"] == [{"role": "user", "content": "Hello, world!"}]
        assert call_kwargs["instructions"] == "You are a helpful assistant"
        assert call_kwargs["temperature"] == 0.7
        assert call_kwargs["max_output_tokens"] == 100


@pytest.mark.asyncio
async def test_openai_responses_run_inference_client_exception():
    """Test that exceptions from the client are propagated."""
    with patch.object(OpenAIResponsesLLMService, "_create_client"):
        service = OpenAIResponsesLLMService()
        service._client = AsyncMock()

        context = LLMContext(messages=[{"role": "user", "content": "Hello"}])
        service._client.responses.create = AsyncMock(side_effect=Exception("API Error"))

        with pytest.raises(Exception, match="API Error"):
            await service.run_inference(context)


@pytest.mark.asyncio
async def test_openai_responses_run_inference_system_instruction_overrides():
    """Test that system_instruction parameter overrides the settings instruction."""
    with patch.object(OpenAIResponsesLLMService, "_create_client"):
        service = OpenAIResponsesLLMService(
            settings=OpenAIResponsesLLMService.Settings(
                model="gpt-4.1",
                system_instruction="Original instruction",
            ),
        )
        service._client = AsyncMock()

        context = LLMContext(
            messages=[{"role": "user", "content": "Hello"}],
        )

        mock_response = MagicMock()
        mock_response.output_text = "Response"
        service._client.responses.create = AsyncMock(return_value=mock_response)

        result = await service.run_inference(context, system_instruction="New system instruction")

        assert result == "Response"
        call_kwargs = service._client.responses.create.call_args.kwargs
        assert call_kwargs["instructions"] == "New system instruction"
        assert call_kwargs["input"] == [{"role": "user", "content": "Hello"}]


@pytest.mark.asyncio
async def test_openai_responses_run_inference_empty_context_with_instruction():
    """Test that system_instruction becomes a developer message when context is empty."""
    with patch.object(OpenAIResponsesLLMService, "_create_client"):
        service = OpenAIResponsesLLMService(
            settings=OpenAIResponsesLLMService.Settings(
                model="gpt-4.1",
                system_instruction="You are helpful",
            ),
        )
        service._client = AsyncMock()

        context = LLMContext(messages=[])

        mock_response = MagicMock()
        mock_response.output_text = "Response"
        service._client.responses.create = AsyncMock(return_value=mock_response)

        result = await service.run_inference(context)

        assert result == "Response"
        call_kwargs = service._client.responses.create.call_args.kwargs
        # With empty context, instruction should become a developer message
        assert call_kwargs["input"] == [{"role": "developer", "content": "You are helpful"}]
        assert "instructions" not in call_kwargs


@pytest.mark.asyncio
async def test_openai_responses_run_inference_max_tokens_override():
    """Test that max_tokens parameter overrides max_output_tokens."""
    with patch.object(OpenAIResponsesLLMService, "_create_client"):
        service = OpenAIResponsesLLMService(
            settings=OpenAIResponsesLLMService.Settings(
                model="gpt-4.1",
                max_completion_tokens=500,
            ),
        )
        service._client = AsyncMock()

        context = LLMContext(
            messages=[{"role": "user", "content": "Summarize this"}],
        )

        mock_response = MagicMock()
        mock_response.output_text = "Summary"
        service._client.responses.create = AsyncMock(return_value=mock_response)

        result = await service.run_inference(context, max_tokens=200)

        assert result == "Summary"
        call_kwargs = service._client.responses.create.call_args.kwargs
        assert call_kwargs["max_output_tokens"] == 200


@pytest.mark.asyncio
async def test_openai_responses_run_inference_system_instruction_param_with_empty_context():
    """Test that system_instruction param becomes a developer message when context is empty.

    The Responses API rejects requests with instructions but no input items.
    When run_inference is called with an explicit system_instruction and an
    empty context, the instruction must become a developer message — not be
    sent as the instructions parameter.
    """
    with patch.object(OpenAIResponsesLLMService, "_create_client"):
        service = OpenAIResponsesLLMService(
            settings=OpenAIResponsesLLMService.Settings(model="gpt-4.1"),
        )
        service._client = AsyncMock()

        context = LLMContext(messages=[])

        mock_response = MagicMock()
        mock_response.output_text = "Response"
        service._client.responses.create = AsyncMock(return_value=mock_response)

        result = await service.run_inference(
            context, system_instruction="Summarize the conversation"
        )

        assert result == "Response"
        call_kwargs = service._client.responses.create.call_args.kwargs
        assert call_kwargs["input"] == [
            {"role": "developer", "content": "Summarize the conversation"}
        ]
        assert "instructions" not in call_kwargs


# --- OpenAI Responses HTTP API tests ---
# These mirror the WebSocket variant tests above, verifying that the HTTP
# variant's run_inference (inherited from the shared base class) works
# identically.


@pytest.mark.asyncio
async def test_openai_responses_http_run_inference_with_llm_context():
    """Test run_inference with LLMContext returns expected response (HTTP variant)."""
    with patch.object(OpenAIResponsesHttpLLMService, "_create_client"):
        service = OpenAIResponsesHttpLLMService(
            settings=OpenAIResponsesHttpLLMService.Settings(
                model="gpt-4.1",
                system_instruction="You are a helpful assistant",
                temperature=0.7,
                max_completion_tokens=100,
            ),
        )
        service._client = AsyncMock()

        context = LLMContext(
            messages=[
                {"role": "user", "content": "Hello, world!"},
            ]
        )

        mock_response = MagicMock()
        mock_response.output_text = "Hello! How can I help you today?"
        service._client.responses.create = AsyncMock(return_value=mock_response)

        result = await service.run_inference(context)

        assert result == "Hello! How can I help you today?"
        call_kwargs = service._client.responses.create.call_args.kwargs
        assert call_kwargs["model"] == "gpt-4.1"
        assert call_kwargs["stream"] is False
        assert call_kwargs["store"] is False
        assert call_kwargs["input"] == [{"role": "user", "content": "Hello, world!"}]
        assert call_kwargs["instructions"] == "You are a helpful assistant"
        assert call_kwargs["temperature"] == 0.7
        assert call_kwargs["max_output_tokens"] == 100


@pytest.mark.asyncio
async def test_openai_responses_http_run_inference_client_exception():
    """Test that exceptions from the client are propagated (HTTP variant)."""
    with patch.object(OpenAIResponsesHttpLLMService, "_create_client"):
        service = OpenAIResponsesHttpLLMService()
        service._client = AsyncMock()

        context = LLMContext(messages=[{"role": "user", "content": "Hello"}])
        service._client.responses.create = AsyncMock(side_effect=Exception("API Error"))

        with pytest.raises(Exception, match="API Error"):
            await service.run_inference(context)


@pytest.mark.asyncio
async def test_openai_responses_http_run_inference_system_instruction_overrides():
    """Test that system_instruction parameter overrides the settings instruction (HTTP variant)."""
    with patch.object(OpenAIResponsesHttpLLMService, "_create_client"):
        service = OpenAIResponsesHttpLLMService(
            settings=OpenAIResponsesHttpLLMService.Settings(
                model="gpt-4.1",
                system_instruction="Original instruction",
            ),
        )
        service._client = AsyncMock()

        context = LLMContext(
            messages=[{"role": "user", "content": "Hello"}],
        )

        mock_response = MagicMock()
        mock_response.output_text = "Response"
        service._client.responses.create = AsyncMock(return_value=mock_response)

        result = await service.run_inference(context, system_instruction="New system instruction")

        assert result == "Response"
        call_kwargs = service._client.responses.create.call_args.kwargs
        assert call_kwargs["instructions"] == "New system instruction"
        assert call_kwargs["input"] == [{"role": "user", "content": "Hello"}]


@pytest.mark.asyncio
async def test_openai_responses_http_run_inference_empty_context_with_instruction():
    """Test that system_instruction becomes a developer message when context is empty (HTTP)."""
    with patch.object(OpenAIResponsesHttpLLMService, "_create_client"):
        service = OpenAIResponsesHttpLLMService(
            settings=OpenAIResponsesHttpLLMService.Settings(
                model="gpt-4.1",
                system_instruction="You are helpful",
            ),
        )
        service._client = AsyncMock()

        context = LLMContext(messages=[])

        mock_response = MagicMock()
        mock_response.output_text = "Response"
        service._client.responses.create = AsyncMock(return_value=mock_response)

        result = await service.run_inference(context)

        assert result == "Response"
        call_kwargs = service._client.responses.create.call_args.kwargs
        assert call_kwargs["input"] == [{"role": "developer", "content": "You are helpful"}]
        assert "instructions" not in call_kwargs


@pytest.mark.asyncio
async def test_openai_responses_http_run_inference_max_tokens_override():
    """Test that max_tokens parameter overrides max_output_tokens (HTTP variant)."""
    with patch.object(OpenAIResponsesHttpLLMService, "_create_client"):
        service = OpenAIResponsesHttpLLMService(
            settings=OpenAIResponsesHttpLLMService.Settings(
                model="gpt-4.1",
                max_completion_tokens=500,
            ),
        )
        service._client = AsyncMock()

        context = LLMContext(
            messages=[{"role": "user", "content": "Summarize this"}],
        )

        mock_response = MagicMock()
        mock_response.output_text = "Summary"
        service._client.responses.create = AsyncMock(return_value=mock_response)

        result = await service.run_inference(context, max_tokens=200)

        assert result == "Summary"
        call_kwargs = service._client.responses.create.call_args.kwargs
        assert call_kwargs["max_output_tokens"] == 200


@pytest.mark.asyncio
async def test_openai_responses_http_run_inference_system_instruction_param_with_empty_context():
    """Test system_instruction param becomes developer message for empty context (HTTP)."""
    with patch.object(OpenAIResponsesHttpLLMService, "_create_client"):
        service = OpenAIResponsesHttpLLMService(
            settings=OpenAIResponsesHttpLLMService.Settings(model="gpt-4.1"),
        )
        service._client = AsyncMock()

        context = LLMContext(messages=[])

        mock_response = MagicMock()
        mock_response.output_text = "Response"
        service._client.responses.create = AsyncMock(return_value=mock_response)

        result = await service.run_inference(
            context, system_instruction="Summarize the conversation"
        )

        assert result == "Response"
        call_kwargs = service._client.responses.create.call_args.kwargs
        assert call_kwargs["input"] == [
            {"role": "developer", "content": "Summarize the conversation"}
        ]
        assert "instructions" not in call_kwargs


# A reply schema for the response_schema tests.
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string", "enum": ["yes", "no"]}},
    "required": ["answer"],
    "additionalProperties": False,
}


@pytest.mark.asyncio
async def test_openai_run_inference_response_schema():
    """A response schema goes to chat completions as a strict json_schema response format."""
    with patch.object(OpenAILLMService, "create_client"):
        service = OpenAILLMService(settings=OpenAILLMService.Settings(model="gpt-4o-mini"))
        service._client = AsyncMock()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = '{"answer": "yes"}'
        service._client.chat.completions.create.return_value = mock_response

        result = await service.run_inference(
            LLMContext(messages=[{"role": "user", "content": "Is water wet?"}]),
            response_schema=RESPONSE_SCHEMA,
        )

        assert result == '{"answer": "yes"}'
        call_kwargs = service._client.chat.completions.create.call_args.kwargs
        assert call_kwargs["response_format"] == {
            "type": "json_schema",
            "json_schema": {"name": "response", "schema": RESPONSE_SCHEMA, "strict": True},
        }


@pytest.mark.asyncio
async def test_openai_run_inference_without_response_schema_sends_no_format():
    with patch.object(OpenAILLMService, "create_client"):
        service = OpenAILLMService(settings=OpenAILLMService.Settings(model="gpt-4o-mini"))
        service._client = AsyncMock()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "yes"
        service._client.chat.completions.create.return_value = mock_response

        await service.run_inference(LLMContext(messages=[{"role": "user", "content": "?"}]))

        assert "response_format" not in service._client.chat.completions.create.call_args.kwargs


@pytest.mark.asyncio
async def test_openai_responses_run_inference_response_schema():
    """A response schema goes to the Responses API as a strict json_schema text format."""
    with patch.object(OpenAIResponsesLLMService, "_create_client"):
        service = OpenAIResponsesLLMService(
            settings=OpenAIResponsesLLMService.Settings(model="gpt-4.1")
        )
        service._client = AsyncMock()
        mock_response = MagicMock()
        mock_response.output_text = '{"answer": "no"}'
        service._client.responses.create = AsyncMock(return_value=mock_response)

        result = await service.run_inference(
            LLMContext(messages=[{"role": "user", "content": "Is fire cold?"}]),
            response_schema=RESPONSE_SCHEMA,
        )

        assert result == '{"answer": "no"}'
        call_kwargs = service._client.responses.create.call_args.kwargs
        assert call_kwargs["text"] == {
            "format": {
                "type": "json_schema",
                "name": "response",
                "schema": RESPONSE_SCHEMA,
                "strict": True,
            }
        }


@pytest.mark.asyncio
async def test_anthropic_run_inference_response_schema():
    """A response schema goes to Anthropic as a json_schema output format."""
    service = AnthropicLLMService(
        api_key="test-key", settings=AnthropicLLMService.Settings(model="claude-haiku-4-5")
    )
    service._client = AsyncMock()
    mock_adapter = _mock_adapter()
    mock_adapter.get_llm_invocation_params.return_value = AnthropicLLMInvocationParams(
        messages=[{"role": "user", "content": "Is water wet?"}], system="Answer.", tools=[]
    )
    service.get_llm_adapter = MagicMock(return_value=mock_adapter)
    mock_response = MagicMock()
    mock_response.content = [MagicMock()]
    mock_response.content[0].text = '{"answer": "yes"}'
    service._client.beta.messages.create.return_value = mock_response

    result = await service.run_inference(
        MagicMock(spec=LLMContext), response_schema=RESPONSE_SCHEMA
    )

    assert result == '{"answer": "yes"}'
    call_kwargs = service._client.beta.messages.create.call_args.kwargs
    assert call_kwargs["output_config"] == {
        "format": {"type": "json_schema", "schema": RESPONSE_SCHEMA}
    }


@pytest.mark.asyncio
async def test_google_run_inference_response_schema():
    """A response schema goes to Gemini as a JSON mime type and a response JSON schema."""
    service = GoogleLLMService(
        api_key="test-key", settings=GoogleLLMService.Settings(model="gemini-2.5-flash")
    )
    service._client = AsyncMock()
    mock_adapter = _mock_adapter()
    mock_adapter.get_llm_invocation_params.return_value = GeminiLLMInvocationParams(
        messages=[{"role": "user", "content": "Is water wet?"}],
        system_instruction="Answer.",
        tools=NotGiven(),
    )
    service.get_llm_adapter = MagicMock(return_value=mock_adapter)
    mock_response = MagicMock()
    mock_response.candidates = [MagicMock()]
    mock_response.candidates[0].content.parts = [Part(text='{"answer": "yes"}')]
    service._client.aio = AsyncMock()
    service._client.aio.models = AsyncMock()
    service._client.aio.models.generate_content = AsyncMock(return_value=mock_response)

    result = await service.run_inference(
        MagicMock(spec=LLMContext), response_schema=RESPONSE_SCHEMA
    )

    assert result == '{"answer": "yes"}'
    config = service._client.aio.models.generate_content.call_args.kwargs["config"]
    assert config.response_mime_type == "application/json"
    assert config.response_json_schema == RESPONSE_SCHEMA


@pytest.mark.asyncio
async def test_aws_bedrock_run_inference_ignores_response_schema():
    """Bedrock has no reply schema, so the request goes out without one."""
    service = AWSBedrockLLMService(
        settings=AWSBedrockLLMService.Settings(model="anthropic.claude-3-sonnet-20240229-v1:0")
    )
    mock_adapter = _mock_adapter()
    mock_adapter.get_llm_invocation_params.return_value = AWSBedrockLLMInvocationParams(
        messages=[{"role": "user", "content": [{"text": "Is water wet?"}]}],
        system=[{"text": "Answer."}],
        tools=[],
        tool_choice=None,
    )
    service.get_llm_adapter = MagicMock(return_value=mock_adapter)
    mock_client = AsyncMock()
    mock_client.converse.return_value = {"output": {"message": {"content": [{"text": "yes"}]}}}
    mock_context_manager = AsyncMock()
    mock_context_manager.__aenter__ = AsyncMock(return_value=mock_client)
    mock_context_manager.__aexit__ = AsyncMock(return_value=None)
    with patch.object(service._aws_session, "create_client", return_value=mock_context_manager):
        result = await service.run_inference(
            MagicMock(spec=LLMContext), response_schema=RESPONSE_SCHEMA
        )

    assert result == "yes"
    assert "toolConfig" not in mock_client.converse.call_args.kwargs


@pytest.mark.parametrize(
    "model, supported",
    [
        ("gpt-4o-mini", True),
        ("gpt-4o-2024-08-06", True),
        ("gpt-4.1", True),
        ("gpt-5-mini", True),
        ("o3", True),
        ("gpt-4o-2024-05-13", False),
        ("gpt-4-turbo", False),
        ("gpt-4", False),
        ("gpt-3.5-turbo", False),
        ("o1-mini", False),
    ],
)
def test_openai_supports_response_schema(model, supported):
    assert OpenAILLMService.supports_response_schema is True
    assert OpenAILLMService.model_supports_response_schema(model) is supported
    assert OpenAIResponsesLLMService.supports_response_schema is True
    assert OpenAIResponsesLLMService.model_supports_response_schema(model) is supported


@pytest.mark.parametrize(
    "model, supported",
    [
        ("claude-haiku-4-5", True),
        ("claude-sonnet-4-5-20250929", True),
        ("claude-opus-4-6", True),
        ("claude-fable-5-1", True),
        ("claude-mythos-preview", True),
        ("claude-opus-4-1-20250805", False),
        ("claude-sonnet-4-20250514", False),
        ("claude-3-7-sonnet-20250219", False),
        ("claude-3-5-haiku-20241022", False),
    ],
)
def test_anthropic_supports_response_schema(model, supported):
    assert AnthropicLLMService.supports_response_schema is True
    assert AnthropicLLMService.model_supports_response_schema(model) is supported


@pytest.mark.parametrize(
    "model, supported",
    [
        ("gemini-2.5-flash", True),
        ("gemini-3.6-flash", True),
        ("gemini-3.1-pro-preview", True),
        ("gemini-flash-latest", True),
        ("gemini-2.0-flash-001", False),
        ("gemini-1.5-pro", False),
    ],
)
def test_google_supports_response_schema(model, supported):
    assert GoogleLLMService.supports_response_schema is True
    assert GoogleLLMService.model_supports_response_schema(model) is supported


def test_services_without_response_schema():
    """Bedrock's Converse API and DeepSeek's chat API have no reply schema."""
    assert AWSBedrockLLMService.supports_response_schema is False
    assert DeepSeekLLMService.supports_response_schema is False


@pytest.mark.asyncio
async def test_openai_run_inference_response_schema_ignored_on_legacy_model():
    """A model without schema support gets no response format, and a warning says so."""
    from loguru import logger

    warnings_seen = []
    handler = logger.add(lambda message: warnings_seen.append(message), level="WARNING")
    try:
        with patch.object(OpenAILLMService, "create_client"):
            service = OpenAILLMService(settings=OpenAILLMService.Settings(model="gpt-4-turbo"))
            service._client = AsyncMock()
            mock_response = MagicMock()
            mock_response.choices = [MagicMock()]
            mock_response.choices[0].message.content = "yes"
            service._client.chat.completions.create.return_value = mock_response

            result = await service.run_inference(
                LLMContext(messages=[{"role": "user", "content": "?"}]),
                response_schema=RESPONSE_SCHEMA,
            )
    finally:
        logger.remove(handler)

    assert result == "yes"
    assert "response_format" not in service._client.chat.completions.create.call_args.kwargs
    assert any(
        "response_schema is not supported by model gpt-4-turbo" in str(m) for m in warnings_seen
    )


@pytest.mark.asyncio
async def test_anthropic_run_inference_response_schema_ignored_on_legacy_model():
    service = AnthropicLLMService(
        api_key="test-key", settings=AnthropicLLMService.Settings(model="claude-3-5-haiku-20241022")
    )
    service._client = AsyncMock()
    mock_adapter = _mock_adapter()
    mock_adapter.get_llm_invocation_params.return_value = AnthropicLLMInvocationParams(
        messages=[{"role": "user", "content": "Is water wet?"}], system="Answer.", tools=[]
    )
    service.get_llm_adapter = MagicMock(return_value=mock_adapter)
    mock_response = MagicMock()
    mock_response.content = [MagicMock()]
    mock_response.content[0].text = "yes"
    service._client.beta.messages.create.return_value = mock_response

    result = await service.run_inference(
        MagicMock(spec=LLMContext), response_schema=RESPONSE_SCHEMA
    )

    assert result == "yes"
    call_kwargs = service._client.beta.messages.create.call_args.kwargs
    assert "output_config" not in call_kwargs


@pytest.mark.asyncio
async def test_google_run_inference_response_schema_ignored_on_legacy_model():
    service = GoogleLLMService(
        api_key="test-key", settings=GoogleLLMService.Settings(model="gemini-2.0-flash")
    )
    service._client = AsyncMock()
    mock_adapter = _mock_adapter()
    mock_adapter.get_llm_invocation_params.return_value = GeminiLLMInvocationParams(
        messages=[{"role": "user", "content": "Is water wet?"}],
        system_instruction="Answer.",
        tools=NotGiven(),
    )
    service.get_llm_adapter = MagicMock(return_value=mock_adapter)
    mock_response = MagicMock()
    mock_response.candidates = [MagicMock()]
    mock_response.candidates[0].content.parts = [Part(text="yes")]
    service._client.aio = AsyncMock()
    service._client.aio.models = AsyncMock()
    service._client.aio.models.generate_content = AsyncMock(return_value=mock_response)

    result = await service.run_inference(
        MagicMock(spec=LLMContext), response_schema=RESPONSE_SCHEMA
    )

    assert result == "yes"
    config = service._client.aio.models.generate_content.call_args.kwargs["config"]
    assert config.response_mime_type is None
    assert config.response_json_schema is None


def _google_interactions_service(text: str = "Hello!", **kwargs):
    """A GoogleInteractionsLLMService whose client returns one interaction replying `text`."""
    from types import SimpleNamespace

    from pipecat.services.google.interactions.llm import GoogleInteractionsLLMService

    service = GoogleInteractionsLLMService(api_key="test-key", **kwargs)
    interaction = SimpleNamespace(
        status="completed",
        steps=[
            SimpleNamespace(type="thought", content=None),
            SimpleNamespace(type="model_output", content=[SimpleNamespace(text=text)]),
        ],
    )
    create = AsyncMock(return_value=interaction)
    service._client = SimpleNamespace(
        aio=SimpleNamespace(interactions=SimpleNamespace(create=create), aclose=AsyncMock())
    )
    return service, create


@pytest.mark.asyncio
async def test_google_interactions_run_inference_with_llm_context():
    """Test run_inference returning the interaction's text from a one-shot, unstored request."""
    service, create = _google_interactions_service("Hello! How can I help?")
    context = LLMContext(messages=[{"role": "user", "content": "Hello, world!"}])

    result = await service.run_inference(context)

    assert result == "Hello! How can I help?"
    request = create.call_args.kwargs
    assert "stream" not in request
    assert request["store"] is False
    assert request["input"] == [
        {"type": "user_input", "content": [{"type": "text", "text": "Hello, world!"}]}
    ]


@pytest.mark.asyncio
async def test_google_interactions_run_inference_client_exception():
    """Test that exceptions from the Interactions API client are propagated."""
    service, create = _google_interactions_service()
    create.side_effect = Exception("Interactions API Error")

    with pytest.raises(Exception, match="Interactions API Error"):
        await service.run_inference(LLMContext(messages=[{"role": "user", "content": "Hi"}]))


@pytest.mark.asyncio
async def test_google_interactions_run_inference_overrides():
    """Test system_instruction and max_tokens overriding the service's settings."""
    from pipecat.services.google.interactions.llm import GoogleInteractionsLLMService

    service, create = _google_interactions_service(
        settings=GoogleInteractionsLLMService.Settings(
            system_instruction="Original.", max_tokens=1000
        )
    )

    await service.run_inference(
        LLMContext(messages=[{"role": "user", "content": "Hi"}]),
        max_tokens=50,
        system_instruction="Summarize.",
    )

    request = create.call_args.kwargs
    assert request["system_instruction"] == "Summarize."
    assert request["generation_config"]["max_output_tokens"] == 50


@pytest.mark.asyncio
async def test_google_interactions_run_inference_response_schema():
    """Test a response schema being sent as a JSON response format."""
    service, create = _google_interactions_service('{"answer": "yes"}')
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}}

    result = await service.run_inference(
        LLMContext(messages=[{"role": "user", "content": "Yes?"}]), response_schema=schema
    )

    assert result == '{"answer": "yes"}'
    assert create.call_args.kwargs["response_format"] == {
        "type": "text",
        "mime_type": "application/json",
        "schema": schema,
    }
