#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for which token limit parameter an OpenAI Chat Completions request carries."""

import pytest

from pipecat.services.openai.llm import OpenAILLMService


def _params(**settings) -> dict:
    service = OpenAILLMService(api_key="test-key", settings=OpenAILLMService.Settings(**settings))
    params = service.build_chat_completion_params({"messages": []})
    return {k: v for k, v in params.items() if k.startswith("max_") and isinstance(v, int)}


@pytest.mark.parametrize("model", ["gpt-5.4", "gpt-6-luna", "o3"])
def test_reasoning_models_get_max_tokens_as_max_completion_tokens(model):
    assert _params(model=model, max_tokens=128) == {"max_completion_tokens": 128}


def test_default_model_gets_max_tokens_as_max_completion_tokens():
    assert _params(max_tokens=128) == {"max_completion_tokens": 128}


def test_max_completion_tokens_wins_over_max_tokens():
    assert _params(max_tokens=128, max_completion_tokens=64) == {"max_completion_tokens": 64}


def test_max_tokens_from_extra_is_renamed():
    assert _params(extra={"max_tokens": 128}) == {"max_completion_tokens": 128}


@pytest.mark.parametrize("model", ["gpt-4.1", "openai/gpt-5.4", "gpt-oss-120b"])
def test_other_models_keep_max_tokens(model):
    assert _params(model=model, max_tokens=128) == {"max_tokens": 128}
