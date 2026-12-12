#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""AWS Bedrock integration for Large Language Model services.

This module provides AWS Bedrock LLM service implementation with support for
Amazon Nova and Anthropic Claude models, including vision capabilities and
function calling.
"""

import asyncio
import json
import re
from dataclasses import dataclass, field
from typing import Any, Literal

from loguru import logger
from pydantic import BaseModel, Field

from pipecat.adapters.llm.base_llm_adapter import LLMContextConversionError
from pipecat.adapters.llm.services.bedrock_adapter import (
    AWSBedrockLLMAdapter,
    AWSBedrockLLMInvocationParams,
)
from pipecat.frames.frames import (
    Frame,
    FunctionCallFromLLM,
    LLMContextFrame,
    LLMEnablePromptCachingFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMThoughtEndFrame,
    LLMThoughtStartFrame,
    LLMThoughtTextFrame,
)
from pipecat.metrics.metrics import LLMTokenUsage
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.aws.utils import resolve_credentials
from pipecat.services.llm_service import LLMService
from pipecat.services.settings import LLMSettings
from pipecat.utils.deprecation import deprecated
from pipecat.utils.errors import ErrorCategory
from pipecat.utils.text.tagged_llm_text_parser import (
    TaggedLLMTextParsedOutputChunk,
    TaggedLLMTextParsedOutputChunkKind,
    TaggedLLMTextParser,
)
from pipecat.utils.tracing.service_decorators import traced_llm
from pipecat.utils.types import NOT_GIVEN, NotGiven, assert_given

try:
    import aiobotocore.session
    from botocore.config import Config
    from botocore.exceptions import ClientError, ReadTimeoutError
except ModuleNotFoundError as e:
    logger.error(f"Exception: {e}")
    logger.error(
        'In order to use AWS services, you need to `uv add "pipecat-ai[aws]"`. Also, remember to set `AWS_SECRET_ACCESS_KEY`, `AWS_ACCESS_KEY_ID`, and `AWS_REGION` environment variable.'
    )
    raise ImportError(f"Missing module: {e}") from e


def _bedrock_model_name(model: str) -> str:
    """The model name a Bedrock model id refers to.

    ``us.anthropic.claude-opus-5-5``, ``anthropic.claude-haiku-4-5-20251001-v1:0``
    and a foundation-model ARN ending in ``anthropic.claude-opus-5-5`` name
    ``claude-opus-5-5`` and ``claude-haiku-4-5``.
    """
    name = model.lower().rsplit("/", 1)[-1].rsplit(".", 1)[-1]
    name = re.sub(r"-v\d+(:\d+)?$", "", name)
    return re.sub(r"-\d{8}$", "", name)


@dataclass
class AWSBedrockLLMSettings(LLMSettings):
    """Settings for AWSBedrockLLMService.

    Parameters:
        stop_sequences: List of strings that stop generation.
        latency: Performance mode - "standard" or "optimized".
        effort: How much reasoning the model spends before answering — "low",
            "medium", "high", "xhigh" or "max". Sent as Converse's
            ``outputConfig.effort``; only reasoning models accept it, and a model
            that does not support it rejects the request. See:
            https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_OutputConfig.html
        service_tier: Which service tier serves the request — "reserved",
            "priority", "default" or "flex". Sent as Converse's ``serviceTier.type``;
            a model that does not offer the tier rejects the request, and omitting
            it serves the request on the standard tier. See:
            https://docs.aws.amazon.com/bedrock/latest/userguide/service-tiers-inference.html
        enable_prompt_caching: Whether to enable prompt caching by adding cachePoint
            markers to system prompts and tool definitions. Can reduce TTFT by up to
            85% for multi-turn conversations. See:
            https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html
        additional_model_request_fields: Additional model-specific parameters.
    """

    stop_sequences: list[str] | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    latency: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    effort: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    service_tier: Literal["reserved", "priority", "default", "flex"] | str | None | NotGiven = (
        field(default_factory=lambda: NOT_GIVEN)
    )
    enable_prompt_caching: bool | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    additional_model_request_fields: dict[str, Any] | NotGiven = field(
        default_factory=lambda: NOT_GIVEN
    )


class AWSBedrockLLMService(LLMService[AWSBedrockLLMAdapter]):
    """AWS Bedrock Large Language Model service implementation.

    Provides inference capabilities for AWS Bedrock models including Amazon Nova
    and Anthropic Claude. Supports streaming responses, function calling, and
    vision capabilities.
    """

    Settings = AWSBedrockLLMSettings
    _settings: Settings

    # Overriding the default adapter to use the Anthropic one.
    adapter_class = AWSBedrockLLMAdapter

    @deprecated(
        "`AWSBedrockLLMService.InputParams` is deprecated since 0.0.105 and will be removed in "
        "2.0.0. Use `AWSBedrockLLMService.Settings` instead."
    )
    class InputParams(BaseModel):
        """Input parameters for AWS Bedrock LLM service.

        .. deprecated:: 0.0.105
            Use ``AWSBedrockLLMService.Settings`` instead. Pass settings directly via the
            ``settings`` parameter of :class:`AWSBedrockLLMService`.
            Will be removed in 2.0.0.

        Parameters:
            max_tokens: Maximum number of tokens to generate.
            temperature: Sampling temperature between 0.0 and 1.0.
            top_p: Nucleus sampling parameter between 0.0 and 1.0.
            stop_sequences: List of strings that stop generation.
            latency: Performance mode - "standard" or "optimized".
            additional_model_request_fields: Additional model-specific parameters.
        """

        max_tokens: int | None = Field(default=None, ge=1)
        temperature: float | None = Field(default=None, ge=0.0, le=1.0)
        top_p: float | None = Field(default=None, ge=0.0, le=1.0)
        stop_sequences: list[str] | None = Field(default_factory=lambda: [])
        latency: str | None = Field(default=None)
        additional_model_request_fields: dict[str, Any] | None = Field(default_factory=dict)

    def __init__(
        self,
        *,
        model: str | None = None,
        aws_access_key: str | None = None,
        aws_secret_key: str | None = None,
        aws_session_token: str | None = None,
        aws_region: str | None = None,
        params: InputParams | None = None,
        settings: Settings | None = None,
        stop_sequences: list[str] | None = None,
        client_config: Config | None = None,
        retry_timeout_secs: float | None = 5.0,
        retry_on_timeout: bool | None = False,
        **kwargs,
    ):
        """Initialize the AWS Bedrock LLM service.

        Args:
            model: The AWS Bedrock model identifier to use.

                .. deprecated:: 0.0.105
                    Use ``settings=AWSBedrockLLMService.Settings(model=...)`` instead.
                    Will be removed in 2.0.0.

            aws_access_key: AWS access key ID. If None, falls back to
                environment variables and the default botocore credential chain
                (instance profiles, IRSA, ECS task roles, SSO, etc.).
            aws_secret_key: AWS secret access key. Same fallback behaviour as
                ``aws_access_key``.
            aws_session_token: AWS session token for temporary credentials.
            aws_region: AWS region for the Bedrock service.
            params: Model parameters and configuration.

                .. deprecated:: 0.0.105
                    Use ``settings=AWSBedrockLLMService.Settings(...)`` instead.
                    Will be removed in 2.0.0.

            settings: Runtime-updatable settings for this service.  When both
                deprecated parameters and *settings* are provided, *settings*
                values take precedence.
            stop_sequences: List of strings that stop generation.

                .. deprecated:: 0.0.105
                    Use ``settings=AWSBedrockLLMService.Settings(stop_sequences=...)`` instead.
                    Will be removed in 2.0.0.

            client_config: Custom botocore client configuration.
            retry_timeout_secs: Request timeout in seconds for retry logic.
            retry_on_timeout: Whether to retry the request once if it times out.
            **kwargs: Additional arguments passed to parent LLMService.
        """
        # 1. Initialize default_settings with hardcoded defaults
        default_settings = self.Settings(
            model="us.amazon.nova-lite-v1:0",
            system_instruction=None,
            max_tokens=None,
            temperature=None,
            top_p=None,
            top_k=None,
            frequency_penalty=None,
            presence_penalty=None,
            seed=None,
            filter_incomplete_user_turns=False,
            user_turn_completion_config=None,
            stop_sequences=None,
            latency=None,
            effort=None,
            service_tier=None,
            enable_prompt_caching=False,
            additional_model_request_fields={},
        )

        # 2. Apply direct init arg overrides (deprecated)
        if model is not None:
            self._warn_init_param_moved_to_settings("model", "model")
            default_settings.model = model
        if stop_sequences is not None:
            self._warn_init_param_moved_to_settings("stop_sequences", "stop_sequences")
            default_settings.stop_sequences = stop_sequences

        # 3. Apply params overrides — only if settings not provided
        if params is not None:
            self._warn_init_param_moved_to_settings("params")
            if not settings:
                default_settings.max_tokens = params.max_tokens
                default_settings.temperature = params.temperature
                default_settings.top_p = params.top_p
                if params.stop_sequences:
                    default_settings.stop_sequences = params.stop_sequences
                default_settings.latency = params.latency
                if isinstance(params.additional_model_request_fields, dict):
                    default_settings.additional_model_request_fields = (
                        params.additional_model_request_fields
                    )

        # 4. Apply settings delta (canonical API, always wins)
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(settings=default_settings, **kwargs)

        # Initialize the AWS Bedrock client
        if not client_config:
            client_config = Config(
                connect_timeout=300,  # 5 minutes
                read_timeout=300,  # 5 minutes
                retries={"max_attempts": 3},
            )

        self._aws_session = aiobotocore.session.get_session()

        # Explicit or environment keys. Without them, each client takes its
        # credentials from the session's default chain, which renews them.
        resolved = resolve_credentials(
            aws_access_key_id=aws_access_key,
            aws_secret_access_key=aws_secret_key,
            aws_session_token=aws_session_token,
            region=aws_region,
        )
        self._aws_params = {**resolved.to_boto_kwargs(), "config": client_config}

        self._retry_timeout_secs = retry_timeout_secs
        self._retry_on_timeout = retry_on_timeout
        self._warned_forced_tool_choice: set[str] = set()

        logger.info(f"Using AWS Bedrock model: {self._settings.model}")
        if self._settings.system_instruction:
            logger.debug(f"{self}: Using system instruction: {self._settings.system_instruction}")

    def can_generate_metrics(self) -> bool:
        """Check if the service can generate usage metrics.

        Returns:
            True if metrics generation is supported.
        """
        return True

    def _build_inference_config(self) -> dict[str, Any]:
        """Build inference config with only the parameters that are set.

        This prevents conflicts with models (e.g., Claude Sonnet 4.5) that don't
        allow certain parameter combinations like temperature and top_p together.

        Returns:
            Dictionary containing only the inference parameters that are not None.
        """
        inference_config = {}
        if self._settings.max_tokens is not None:
            inference_config["maxTokens"] = self._settings.max_tokens
        if self._settings.temperature is not None:
            inference_config["temperature"] = self._settings.temperature
        if self._settings.top_p is not None:
            inference_config["topP"] = self._settings.top_p
        if self._settings.stop_sequences:
            inference_config["stopSequences"] = self._settings.stop_sequences
        return inference_config

    async def run_inference(
        self,
        context: LLMContext,
        max_tokens: int | None = None,
        system_instruction: str | None = None,
        response_schema: dict[str, Any] | None = None,
    ) -> str | None:
        """Run a one-shot, out-of-band (i.e. out-of-pipeline) inference with the given LLM context.

        Args:
            context: The LLM context containing conversation history.
            max_tokens: Optional maximum number of tokens to generate. If provided,
                overrides the service's default max_tokens setting.
            system_instruction: Optional system instruction to use for this inference.
                If provided, overrides any system instruction in the context.
            response_schema: Accepted for interface compatibility. Bedrock's
                Converse API has no reply schema, so it is not enforced.

        Returns:
            The LLM's response as a string, or None if no response is generated.
        """
        self._check_response_schema(response_schema)
        messages = []
        system = []
        effective_instruction = system_instruction or assert_given(
            self._settings.system_instruction
        )
        adapter = self.get_llm_adapter()
        params = await adapter.get_llm_invocation_params(
            context,
            system_instruction=effective_instruction,
            ensure_last_message_is_user=self._should_inject_trailing_user_message(),
        )
        messages = params["messages"]
        system = params["system"]  # [{"text": "system message"}] or None

        # Prepare request parameters using the same method as streaming
        inference_config = self._build_inference_config()

        # Override maxTokens if provided
        if max_tokens is not None:
            inference_config["maxTokens"] = max_tokens

        request_params = {
            "modelId": self._settings.model,
            "messages": messages,
            "additionalModelRequestFields": self._settings.additional_model_request_fields,
        }

        if inference_config:
            request_params["inferenceConfig"] = inference_config

        if self._settings.effort:
            request_params["outputConfig"] = {"effort": self._settings.effort}

        if self._settings.service_tier:
            request_params["serviceTier"] = {"type": self._settings.service_tier}

        if system:
            request_params["system"] = system

        # The aiobotocore client is untyped; its methods are created dynamically.
        client: Any
        async with self._aws_session.create_client(
            service_name="bedrock-runtime", **self._aws_params
        ) as client:
            # Call Bedrock without streaming
            response = await client.converse(**request_params)

            # Extract the response text
            if (
                "output" in response
                and "message" in response["output"]
                and "content" in response["output"]["message"]
            ):
                content = response["output"]["message"]["content"]
                if isinstance(content, list):
                    for item in content:
                        if item.get("text"):
                            return item["text"]
                elif isinstance(content, str):
                    return content

            return None

    async def _create_converse_stream(self, client, request_params):
        """Create converse stream with optional timeout and retry.

        Args:
            client: The AWS Bedrock client instance.
            request_params: Parameters for the converse_stream call.

        Returns:
            Async stream of response events.
        """
        if self._retry_on_timeout:
            try:
                response = await asyncio.wait_for(
                    client.converse_stream(**request_params), timeout=self._retry_timeout_secs
                )
                return response
            except (TimeoutError, ReadTimeoutError):
                # Retry, this time without a timeout so we get a response
                logger.debug(f"{self}: Retrying converse_stream due to timeout")
                response = await client.converse_stream(**request_params)
                return response
        else:
            response = await client.converse_stream(**request_params)
            return response

    def _create_no_op_tool(self):
        """Create a no-operation tool for AWS Bedrock when tool content exists but no tools are defined.

        This is required because AWS Bedrock doesn't allow empty tool configurations after tools were
        previously set. Other LLM vendors allow NOT_GIVEN or empty tool configurations,
        but AWS Bedrock requires at least one tool to be defined.
        """
        return {
            "toolSpec": {
                "name": "no_operation",
                "description": "Internal placeholder function. Do not call this function.",
                "inputSchema": {"json": {"type": "object", "properties": {}, "required": []}},
            }
        }

    # Models that reject a forced tool choice: Converse's toolChoice "any" or
    # "tool" fails with 'tool_choice: type "tool" and "any" are not supported
    # for this model.' This is a property of the model, not of its thinking
    # settings. Listed by exact name, see:
    # https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools#forcing-tool-use
    _FORCED_TOOL_CHOICE_UNSUPPORTED_MODELS = frozenset(
        {
            "claude-fable-5-2",
            "claude-fable-5-1",
            "claude-mythos-5-2",
            "claude-mythos-5-1",
            "claude-opus-5-5",
            "claude-sonnet-5-5",
        }
    )

    def _converse_tool_choice(self, tool_choice: Any) -> dict[str, Any] | None:
        """Translate the context's ``tool_choice`` into Converse's ``toolChoice``.

        "required" becomes ``{"any": {}}`` and a named function becomes
        ``{"tool": {...}}``. A model in ``_FORCED_TOOL_CHOICE_UNSUPPORTED_MODELS``,
        or a request with extended thinking enabled in
        ``additional_model_request_fields``, gets ``{"auto": {}}`` instead, with
        a warning, since Bedrock would reject the request. "none" has no
        Converse equivalent and is handled by not offering the tools at all.

        Args:
            tool_choice: The context's tool choice.

        Returns:
            The ``toolChoice`` to send, or None to send none.
        """
        if tool_choice == "auto":
            return {"auto": {}}
        if tool_choice == "required":
            forced = {"any": {}}
        elif isinstance(tool_choice, dict) and "function" in tool_choice:
            forced = {"tool": {"name": tool_choice["function"]["name"]}}
        else:
            return None

        model = assert_given(self._settings.model) or ""
        if _bedrock_model_name(model) in self._FORCED_TOOL_CHOICE_UNSUPPORTED_MODELS:
            reason = f"{model} does not support a forced tool choice"
        elif self._thinking_enabled():
            # Claude rejects a forced tool choice while extended thinking is on:
            # "Thinking may not be enabled when tool_choice forces tool use."
            reason = (
                f"extended thinking is enabled for {model}, which rules out a forced tool choice"
            )
        else:
            return forced
        if reason not in self._warned_forced_tool_choice:
            self._warned_forced_tool_choice.add(reason)
            logger.warning(
                f"{self}: {reason}, so tool_choice={tool_choice!r} is sent as auto "
                "and the model may answer without calling a tool"
            )
        return {"auto": {}}

    def _thinking_enabled(self) -> bool:
        """Whether ``additional_model_request_fields`` turns on extended thinking."""
        fields = self._settings.additional_model_request_fields
        thinking = fields.get("thinking") if isinstance(fields, dict) else None
        return isinstance(thinking, dict) and thinking.get("type", "disabled") != "disabled"

    # Claude models known to support assistant message prefilling (a request
    # whose message list ends with an assistant message). Anthropic dropped
    # prefill support starting with the 4.6-generation models, so this is a
    # frozen legacy set: any Claude model NOT matching is assumed to reject
    # prefill and gets a trailing user message injected when needed.
    _PREFILL_SUPPORTED_PATTERNS = (
        "claude-2",
        "claude-instant",
        "claude-3",
        "claude-opus-4-0",
        "claude-opus-4-1",
        "claude-sonnet-4-0",
        "claude-sonnet-4-5",
        "claude-haiku-4-5",
    )

    def _should_inject_trailing_user_message(self) -> bool:
        """Whether to fix up requests whose message list ends with an assistant message.

        Claude models without assistant-prefill support reject such requests,
        so injection is on for any Claude model not known to support prefill.
        Non-Claude Bedrock models are left untouched. Subclasses with exotic
        model naming can override ``_PREFILL_SUPPORTED_PATTERNS``.

        Bedrock model identifiers typically look like
        ``us.anthropic.claude-sonnet-4-6-v1:0`` or
        ``anthropic.claude-opus-4-6-v1:0``, so patterns are matched as
        substrings.
        """
        model = assert_given(self._settings.model) or ""
        if "claude" not in model:
            return False
        return not any(p in model for p in self._PREFILL_SUPPORTED_PATTERNS)

    async def _get_llm_invocation_params(
        self, context: LLMContext
    ) -> AWSBedrockLLMInvocationParams:
        adapter = self.get_llm_adapter()
        params = await adapter.get_llm_invocation_params(
            context,
            system_instruction=assert_given(self._settings.system_instruction),
            ensure_last_message_is_user=self._should_inject_trailing_user_message(),
        )
        return params

    @traced_llm
    async def _process_context(self, context: LLMContext):
        # Usage tracking
        prompt_tokens = 0
        completion_tokens = 0
        completion_tokens_estimate = 0
        cache_read_input_tokens = 0
        cache_creation_input_tokens = 0
        use_completion_tokens_estimate = False

        using_noop_tool = False
        # Amazon Nova (v1) models write their reasoning into a text block,
        # wrapped in <thinking> tags, ahead of a tool call. A response can hold
        # several such blocks, so each text block is parsed on its own.
        thinking_parser = TaggedLLMTextParser("<thinking>", "</thinking>")
        text_index: int | None = None
        # The content block of the reasoning in progress, and its signature.
        reasoning_index: int | None = None
        reasoning_signature: str | None = None

        try:
            await self.push_frame(LLMFullResponseStartFrame())
            await self.start_processing_metrics()

            await self.start_ttfb_metrics()

            params_from_context = await self._get_llm_invocation_params(context)
            messages = params_from_context["messages"]
            system = params_from_context["system"]
            tools = params_from_context["tools"]
            tool_choice = params_from_context["tool_choice"]

            # Set up inference config - only include parameters that are set
            inference_config = self._build_inference_config()

            # Prepare request parameters
            request_params = {
                "modelId": self._settings.model,
                "messages": messages,
                "additionalModelRequestFields": self._settings.additional_model_request_fields,
            }

            # Only add inference config if it has parameters
            if inference_config:
                request_params["inferenceConfig"] = inference_config

            # Add system message
            if system:
                request_params["system"] = system

            # Check if messages contain tool use or tool result content blocks
            has_tool_content = False
            for message in messages:
                if isinstance(message.get("content"), list):
                    for content_item in message["content"]:
                        if "toolUse" in content_item or "toolResult" in content_item:
                            has_tool_content = True
                            break
                if has_tool_content:
                    break

            # Converse has no "none" tool choice, so "none" offers no tools.
            if tool_choice == "none":
                tools = []

            # Handle tools: use current tools, or no-op if tool content exists but no current tools
            if has_tool_content and not tools:
                tools = [self._create_no_op_tool()]
                using_noop_tool = True

            if tools:
                tool_config: dict[str, Any] = {"tools": tools}

                # Only add tool_choice if we have real tools (not just no-op)
                if not using_noop_tool and tool_choice:
                    converse_tool_choice = self._converse_tool_choice(tool_choice)
                    if converse_tool_choice:
                        tool_config["toolChoice"] = converse_tool_choice

                request_params["toolConfig"] = tool_config

            # Add performance config if latency is specified
            if self._settings.latency in ["standard", "optimized"]:
                request_params["performanceConfig"] = {"latency": self._settings.latency}

            if self._settings.effort:
                request_params["outputConfig"] = {"effort": self._settings.effort}

            if self._settings.service_tier:
                request_params["serviceTier"] = {"type": self._settings.service_tier}

            # Add cache checkpoints to system prompts and tool definitions.
            # This enables prompt caching for providers that support it (e.g.
            # Anthropic Claude on Bedrock), reducing TTFT by up to 85% on
            # multi-turn conversations where the system prompt stays constant.
            if self._settings.enable_prompt_caching:
                if "system" in request_params and request_params["system"]:
                    system_list = request_params["system"]
                    if not any("cachePoint" in item for item in system_list):
                        system_list.append({"cachePoint": {"type": "default"}})
                if (
                    "toolConfig" in request_params
                    and "tools" in request_params["toolConfig"]
                    and request_params["toolConfig"]["tools"]
                ):
                    tools_list = request_params["toolConfig"]["tools"]
                    if not any("cachePoint" in t for t in tools_list):
                        tools_list.append({"cachePoint": {"type": "default"}})

            self._log_llm_response(context)

            async with self._aws_session.create_client(
                service_name="bedrock-runtime", **self._aws_params
            ) as client:
                # Call AWS Bedrock with streaming
                response = await self._create_converse_stream(client, request_params)

                # Process the streaming response. Bedrock emits each tool call as
                # its own content block, identified by contentBlockIndex, so we key
                # accumulators by index to capture parallel tool calls instead of
                # only the last one.
                tool_use_blocks = {}
                json_accumulators = {}

                function_calls = []

                async for event in response["stream"]:
                    # The events that open the stream (messageStart) carry no
                    # model output, so TTFB ends at the first content block.
                    if "contentBlockStart" in event or "contentBlockDelta" in event:
                        await self.stop_ttfb_metrics()

                    # Handle text content
                    if "contentBlockDelta" in event:
                        block = event["contentBlockDelta"]
                        delta = block["delta"]
                        if "text" in delta:
                            text_index = block["contentBlockIndex"]
                            await self._push_thinking_chunks(
                                thinking_parser.parse_next_chunk(delta["text"])
                            )
                            completion_tokens_estimate += self._estimate_tokens(delta["text"])
                        elif "toolUse" in delta and "input" in delta["toolUse"]:
                            # Handle partial JSON for tool use
                            index = block["contentBlockIndex"]
                            json_accumulators[index] = (
                                json_accumulators.get(index, "") + delta["toolUse"]["input"]
                            )
                            completion_tokens_estimate += self._estimate_tokens(
                                delta["toolUse"]["input"]
                            )
                        elif "reasoningContent" in delta:
                            reasoning = delta["reasoningContent"]
                            if reasoning_index is None and (
                                "text" in reasoning or "signature" in reasoning
                            ):
                                reasoning_index = block["contentBlockIndex"]
                                await self.push_frame(
                                    LLMThoughtStartFrame(
                                        append_to_context=True,
                                        llm=self.get_llm_adapter().id_for_llm_specific_messages,
                                    )
                                )
                            if "text" in reasoning:
                                await self.push_frame(LLMThoughtTextFrame(reasoning["text"]))
                                completion_tokens_estimate += self._estimate_tokens(
                                    reasoning["text"]
                                )
                            elif "signature" in reasoning:
                                reasoning_signature = reasoning["signature"]

                    # Handle tool use start
                    elif "contentBlockStart" in event:
                        block = event["contentBlockStart"]
                        content_block_start = block["start"]
                        if "toolUse" in content_block_start:
                            # A turn that only calls tools produces no answer text,
                            # so the call itself is what the caller gets and TTFAT
                            # ends here rather than going unmeasured.
                            await self.stop_ttfat_metrics()
                            index = block["contentBlockIndex"]
                            tool_use_blocks[index] = {
                                "id": content_block_start["toolUse"].get("toolUseId", ""),
                                "name": content_block_start["toolUse"].get("name", ""),
                            }
                            json_accumulators[index] = ""

                    # Handle tool use completion
                    elif "contentBlockStop" in event:
                        index = event["contentBlockStop"]["contentBlockIndex"]
                        if index == text_index:
                            await self._push_thinking_chunks(thinking_parser.flush())
                            text_index = None
                        if index == reasoning_index:
                            await self.push_frame(LLMThoughtEndFrame(signature=reasoning_signature))
                            reasoning_index = None
                            reasoning_signature = None
                        tool_use_block = tool_use_blocks.pop(index, None)
                        if tool_use_block:
                            json_accumulator = json_accumulators.pop(index, "")
                            try:
                                arguments = json.loads(json_accumulator) if json_accumulator else {}

                                # Only call function if it's not the no_operation tool
                                if not using_noop_tool:
                                    function_calls.append(
                                        FunctionCallFromLLM(
                                            context=context,
                                            tool_call_id=tool_use_block["id"],
                                            function_name=tool_use_block["name"],
                                            arguments=arguments,
                                        )
                                    )
                                else:
                                    logger.debug("Ignoring no_operation tool call")
                            except json.JSONDecodeError:
                                logger.error(f"Failed to parse tool arguments: {json_accumulator}")

                    # Handle usage metrics if available
                    if "metadata" in event and "usage" in event["metadata"]:
                        usage = event["metadata"]["usage"]
                        prompt_tokens += usage.get("inputTokens", 0)
                        completion_tokens += usage.get("outputTokens", 0)
                        cache_read_input_tokens += usage.get("cacheReadInputTokens", 0)
                        cache_creation_input_tokens += usage.get("cacheWriteInputTokens", 0)

                await self._push_thinking_chunks(thinking_parser.flush())

            await self.run_function_calls(function_calls)
        except asyncio.CancelledError:
            # If we're interrupted, we won't get a complete usage report. So set our flag to use the
            # token estimate. The reraise the exception so all the processors running in this task
            # also get cancelled.
            use_completion_tokens_estimate = True
            raise
        except (TimeoutError, ReadTimeoutError):
            await self._call_event_handler("on_completion_timeout")
        except LLMContextConversionError as e:
            await self.push_error(error_msg=str(e), exception=e)
            # A conversion failure (e.g. an unsupported file MIME type, corrupt
            # base64 data) can't reach the API at all, but is just as much
            # evidence of an invalid file as a rejection from Bedrock itself, so
            # it gets the same best-effort cleanup.
            context.remove_invalid_file_message()
        except ClientError as e:
            # botocore uses a single exception class for the whole 4xx/5xx
            # range, so check the error code directly rather than the status
            # code: ValidationException (bad document name, unsupported
            # format, etc.) is grounds to remove a pending file message on a
            # best-effort basis, but AccessDeniedException, ThrottlingException,
            # and the rest say nothing about whether our request (or its
            # file) was bad, and removing the file there would discard it
            # for no benefit. When a message is removed as a result of this
            # error, the fault lay in application-supplied content and the
            # context is repaired, so the error is pushed as APPLICATION
            # instead of letting the rejection classify as permanent and cost
            # the service its usability.
            # Compared case-insensitively: an up-front request rejection
            # reports ValidationException, but a rejection arriving mid-stream
            # (an EventStreamError, e.g. the model refusing a file's content)
            # reports the event stream's modeled code, validationException.
            error_code = e.response.get("Error", {}).get("Code") or ""
            removed = (
                error_code.lower() == "validationexception"
                and context.remove_invalid_file_message()
            )
            await self.push_error(
                error_msg=f"Unknown error occurred: {e}",
                exception=e,
                category=ErrorCategory.APPLICATION if removed else None,
            )
        except Exception as e:
            await self.push_error(error_msg=f"Unknown error occurred: {e}", exception=e)
        finally:
            # Closes a thought left open by an interrupted or failed stream.
            await self._push_thinking_chunks(thinking_parser.reset())
            if reasoning_index is not None:
                await self.push_frame(LLMThoughtEndFrame())
            await self.stop_processing_metrics()
            await self.push_frame(LLMFullResponseEndFrame())
            comp_tokens = (
                completion_tokens
                if not use_completion_tokens_estimate
                else completion_tokens_estimate
            )
            await self._report_usage_metrics(
                prompt_tokens=prompt_tokens,
                completion_tokens=comp_tokens,
                cache_read_input_tokens=cache_read_input_tokens,
                cache_creation_input_tokens=cache_creation_input_tokens,
            )

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process incoming frames and handle LLM-specific frame types.

        Args:
            frame: The frame to process.
            direction: The direction of frame processing.
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMContextFrame):
            await self._process_context(frame.context)
        elif isinstance(frame, LLMEnablePromptCachingFrame):
            logger.debug(f"Setting enable prompt caching to: [{frame.enable}]")
            self._settings.enable_prompt_caching = frame.enable
        else:
            await self.push_frame(frame, direction)

    def _estimate_tokens(self, text: str) -> int:
        return int(len(re.split(r"[^\w]+", text)) * 1.3)

    async def _push_thinking_chunks(self, chunks: list[TaggedLLMTextParsedOutputChunk]):
        """Push text as LLM text and leading ``<thinking>`` content as thoughts."""
        for chunk in chunks:
            if chunk.kind == TaggedLLMTextParsedOutputChunkKind.TEXT:
                await self._push_llm_text(chunk.text)
            elif chunk.kind == TaggedLLMTextParsedOutputChunkKind.THOUGHT_START:
                await self.push_frame(LLMThoughtStartFrame())
            elif chunk.kind == TaggedLLMTextParsedOutputChunkKind.THOUGHT_TEXT:
                await self.push_frame(LLMThoughtTextFrame(chunk.text))
            elif chunk.kind == TaggedLLMTextParsedOutputChunkKind.THOUGHT_END:
                await self.push_frame(LLMThoughtEndFrame())

    async def _report_usage_metrics(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        cache_read_input_tokens: int,
        cache_creation_input_tokens: int,
    ):
        if (
            prompt_tokens
            or completion_tokens
            or cache_read_input_tokens
            or cache_creation_input_tokens
        ):
            tokens = LLMTokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                # Bedrock reports inputTokens net of the cache, so the cached
                # tokens are added back. The provider's own totalTokens is unused
                # because an interrupted turn reports an estimated completion
                # count, which the total has to agree with.
                total_tokens=(
                    prompt_tokens
                    + cache_creation_input_tokens
                    + cache_read_input_tokens
                    + completion_tokens
                ),
                cache_read_input_tokens=cache_read_input_tokens,
                cache_creation_input_tokens=cache_creation_input_tokens,
            )
            await self.start_llm_usage_metrics(tokens)
