#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Deepgram LLM service, backed by Deepgram's OpenAI-compatible ``/v1/think`` endpoint."""

from dataclasses import dataclass, field
from typing import Any, Literal

from loguru import logger
from openai import AsyncOpenAI, DefaultAsyncHttpxClient
from openai._types import NotGiven as OpenAINotGiven

from pipecat import version as pipecat_version
from pipecat.adapters.llm.services.open_ai_adapter import OpenAILLMInvocationParams
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.openai.base_llm import BaseOpenAILLMService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.utils.http import connection_limits
from pipecat.utils.types import NOT_GIVEN, NotGiven, is_given

USER_AGENT = f"pipecat/{pipecat_version()}"

# Settings with no ``/v1/think`` request field. The endpoint rejects any field it
# doesn't accept, so these are left out of the request.
_UNSUPPORTED_SETTINGS = (
    "frequency_penalty",
    "presence_penalty",
    "seed",
    "top_p",
    "max_tokens",
    "max_completion_tokens",
)


@dataclass
class DeepgramLLMSettings(BaseOpenAILLMService.Settings):
    """Settings for DeepgramLLMService.

    Parameters:
        reasoning_effort: How much the model reasons before answering. Values
            other than "none" add reasoning tokens and latency, so leave it
            unset or "none" for ``think-fast``. When unset, Deepgram's default
            applies.
    """

    reasoning_effort: Literal["none", "minimal", "low", "medium", "high"] | None | NotGiven = field(
        default_factory=lambda: NOT_GIVEN
    )


def _is_set(value: Any) -> bool:
    # The OpenAI settings defaults use the OpenAI client's own "not given" sentinel.
    return is_given(value) and value is not None and not isinstance(value, OpenAINotGiven)


async def _route_to_think(request: Any):  # httpx or httpx2, per the openai major
    # The OpenAI SDK hardcodes `/chat/completions`; Deepgram serves the same body at `/think`.
    if request.url.path.endswith("/chat/completions"):
        path = request.url.path.removesuffix("/chat/completions") + "/think"
        request.url = request.url.copy_with(path=path)


class DeepgramLLMService(OpenAILLMService):
    """LLM service for Deepgram-hosted models via ``/v1/think``.

    ``/v1/think`` takes an OpenAI chat-completions request with ``Authorization:
    Token <key>`` and rejects any field it doesn't accept. Of the settings,
    ``model``, ``temperature`` and ``reasoning_effort`` reach it; ``max_tokens``,
    ``max_completion_tokens``, ``top_p``, ``seed`` and the penalties are left out
    with a warning, as are a context's ``tool_choice`` and a ``response_schema``.
    Message content must be plain text (no images or content-part arrays), and
    every tool needs a description.
    """

    Settings = DeepgramLLMSettings
    _settings: Settings

    # `think-fast` rejects the "developer" role.
    supports_developer_role = False
    supports_response_schema = False
    _requires_api_key = True

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://api.deepgram.com/v1",
        mip_opt_out: bool | None = None,
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize the Deepgram LLM service.

        Args:
            api_key: Deepgram API key.
            base_url: Deepgram API base URL. Defaults to "https://api.deepgram.com/v1".
            mip_opt_out: Opt out of the Deepgram Model Improvement Program. See
                https://dpgr.am/deepgram-mip for pricing impacts before setting to True.
                ``think-fast`` is always in the program and rejects True.
            settings: Runtime-updatable settings.
            **kwargs: Additional keyword arguments passed to OpenAILLMService.
        """
        default_settings = self.Settings(model="think-fast", reasoning_effort=None)

        if settings is not None:
            default_settings.apply_update(settings)

        self._mip_opt_out = mip_opt_out
        self._warned_unsupported: set[str] = set()

        super().__init__(api_key=api_key, base_url=base_url, settings=default_settings, **kwargs)

    def create_client(self, api_key=None, base_url=None, default_headers=None, **kwargs):
        """Create an OpenAI client that speaks Deepgram's path and auth scheme.

        Args:
            api_key: Deepgram API key.
            base_url: Deepgram API base URL.
            default_headers: Additional HTTP headers.
            **kwargs: Ignored; ``organization`` and ``project`` are OpenAI-only.

        Returns:
            Configured AsyncOpenAI client instance.
        """
        logger.debug(f"Creating Deepgram client with api {base_url}")
        return AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            http_client=DefaultAsyncHttpxClient(
                limits=connection_limits(
                    max_keepalive_connections=100, max_connections=1000, keepalive_expiry=None
                ),
                event_hooks={"request": [_route_to_think]},
            ),
            default_headers={
                "User-Agent": USER_AGENT,
                **(default_headers or {}),
                "Authorization": f"Token {api_key}",
            },
        )

    def build_chat_completion_params(self, params_from_context: OpenAILLMInvocationParams) -> dict:
        """Build parameters for a Deepgram ``/v1/think`` request.

        Args:
            params_from_context: Parameters, derived from the LLM context, to
                use for the chat completion. Contains messages, tools, and tool
                choice.

        Returns:
            Dictionary of parameters for the chat completion request.
        """
        for name in _UNSUPPORTED_SETTINGS:
            if _is_set(getattr(self._settings, name)):
                self._warn_unsupported(name)
        if self._service_tier is not None:
            self._warn_unsupported("service_tier")
        if _is_set(params_from_context.get("tool_choice")):
            self._warn_unsupported("tool_choice")

        params: dict[str, Any] = {
            "model": self._settings.model,
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": self._settings.temperature,
            "messages": params_from_context["messages"],
            "tools": params_from_context["tools"],
        }

        if _is_set(self._settings.reasoning_effort):
            params["reasoning_effort"] = self._settings.reasoning_effort

        params.update(self._settings.extra)

        # The OpenAI client has no `mip_opt_out` argument, so it travels in the body.
        self._merge_extra_body(params, {"mip_opt_out": self._mip_opt_out})

        return params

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
            max_tokens: Ignored with a warning; ``/v1/think`` has no output limit.
            system_instruction: Optional system instruction to use for this inference.
                If provided, overrides any system instruction in the context.
            response_schema: Ignored with a warning; ``/v1/think`` can't enforce one.

        Returns:
            The LLM's response as a string, or None if no response is generated.
        """
        if max_tokens is not None:
            self._warn_unsupported("max_tokens")
        return await super().run_inference(
            context, system_instruction=system_instruction, response_schema=response_schema
        )

    def _warn_unsupported(self, name: str):
        if name not in self._warned_unsupported:
            logger.warning(f"{self}: Deepgram /v1/think does not support {name}; ignoring")
            self._warned_unsupported.add(name)
