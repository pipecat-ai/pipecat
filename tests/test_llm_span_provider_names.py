#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the ``gen_ai.provider.name`` an LLM span records.

The expected names are the OpenTelemetry GenAI semantic conventions' own, or
for a provider they don't list, the one its STT and TTS spans record.
"""

import pytest

pytest.importorskip("opentelemetry.sdk")

from opentelemetry.sdk.trace import TracerProvider

from pipecat.services.google.interactions.llm import GoogleInteractionsLLMService
from pipecat.services.google.interactions.vertex.llm import GoogleInteractionsVertexLLMService
from pipecat.services.meta.realtime.llm import MetaRealtimeLLMService
from pipecat.services.mistral.llm import MistralLLMService
from pipecat.services.nvidia.omni.llm import NvidiaOmniLLMService
from pipecat.services.openai.live.llm import OpenAILiveLLMService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.openai.responses.llm import (
    OpenAIResponsesHttpLLMService,
    OpenAIResponsesLLMService,
)
from pipecat.services.perplexity.llm import PerplexityAgentHttpLLMService
from pipecat.services.rime.realtime.llm import RimeRealtimeLLMService
from pipecat.services.soniox.omnio.llm import SonioxOmnioLLMService
from pipecat.services.zoom_ai.realtime.llm import ZoomAIRealtimeLLMService
from pipecat.utils.tracing.service_attributes import add_llm_span_attributes


@pytest.mark.parametrize(
    ("service", "provider"),
    [
        (GoogleInteractionsLLMService, "gcp.gemini"),
        (GoogleInteractionsVertexLLMService, "gcp.vertex_ai"),
        (MetaRealtimeLLMService, "meta"),
        (MistralLLMService, "mistral"),
        (NvidiaOmniLLMService, "nvidia"),
        (OpenAILiveLLMService, "openai"),
        (OpenAILLMService, "openai"),
        (OpenAIResponsesHttpLLMService, "openai"),
        (OpenAIResponsesLLMService, "openai"),
        (PerplexityAgentHttpLLMService, "perplexity"),
        (RimeRealtimeLLMService, "rime"),
        (SonioxOmnioLLMService, "soniox"),
        (ZoomAIRealtimeLLMService, "zoomai"),
    ],
)
def test_provider_name(service, provider):
    span = TracerProvider().get_tracer("test").start_span("llm")
    add_llm_span_attributes(span, service_name=service.__name__, model="model")

    assert span.attributes["gen_ai.provider.name"] == provider
