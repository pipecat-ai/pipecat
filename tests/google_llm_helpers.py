#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A stand-in for the google-genai client the Google LLM services send requests to."""

import json
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from google.genai.types import GenerateContentResponse

from pipecat.frames.frames import Frame, LLMContextFrame
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.google.llm import GoogleLLMService
from pipecat.services.google.vertex.llm import GoogleVertexLLMService
from pipecat.tests.utils import run_test

#: A service account's JSON, as the Vertex services take it.
SERVICE_ACCOUNT_JSON = json.dumps({"type": "service_account", "project_id": "test-project"})


def chunks(*responses: GenerateContentResponse) -> Callable[[], AsyncIterator]:
    """A stream that yields the given chunks and then ends."""

    async def stream():
        for response in responses:
            yield response

    return stream


class FakeGenaiModels:
    """Answers the client's ``aio.models`` requests with canned responses.

    Each streamed request gets the next of the given streams, the last one
    again once they run out. Every request's keyword arguments are recorded.
    """

    def __init__(
        self,
        *streams: Callable[[], AsyncIterator],
        response: GenerateContentResponse | None = None,
        error: Exception | None = None,
    ):
        """Initialize the fake.

        Args:
            *streams: Each one makes the chunks of one streamed response.
            response: What a one-shot ``generate_content`` request returns.
            error: Raised by every request instead of answering it.
        """
        self.requests: list[dict[str, Any]] = []
        self.streams = streams or (chunks(),)
        self.response = response or GenerateContentResponse(candidates=[])
        self.error = error

    async def generate_content_stream(self, **kwargs) -> AsyncIterator:
        """Record a streamed request and return its stream."""
        self.requests.append(kwargs)
        if self.error:
            raise self.error
        return self.streams[min(len(self.requests), len(self.streams)) - 1]()

    async def generate_content(self, **kwargs) -> GenerateContentResponse:
        """Record a one-shot request and return its response."""
        self.requests.append(kwargs)
        if self.error:
            raise self.error
        return self.response


def fake_genai_client(models: FakeGenaiModels) -> Any:
    """A client whose ``aio.models`` is the given fake."""
    return SimpleNamespace(aio=SimpleNamespace(models=models, aclose=AsyncMock()))


def google_llm_service(models: FakeGenaiModels | None = None, **kwargs) -> GoogleLLMService:
    """A GoogleLLMService that sends its requests to the given fake."""
    client = fake_genai_client(models or FakeGenaiModels())
    with patch("google.genai.Client", return_value=client):
        return GoogleLLMService(api_key="test-key", **kwargs)


@contextmanager
def service_account_credentials() -> Iterator[MagicMock]:
    """Load :data:`SERVICE_ACCOUNT_JSON` as credentials without reaching Google.

    Yields:
        The mock that builds the credentials; its ``return_value`` is them.
    """
    with patch(
        "google.oauth2.service_account.Credentials.from_service_account_info"
    ) as from_service_account_info:
        yield from_service_account_info


def google_vertex_llm_service(
    models: FakeGenaiModels | None = None, **kwargs
) -> tuple[GoogleVertexLLMService, MagicMock]:
    """A GoogleVertexLLMService that sends its requests to the given fake.

    Returns:
        The service and the mock its client was created with.
    """
    client = fake_genai_client(models or FakeGenaiModels())
    with (
        service_account_credentials(),
        patch("pipecat.services.google.vertex.llm.Client", return_value=client) as client_class,
    ):
        service = GoogleVertexLLMService(
            project_id="test-project", credentials=SERVICE_ACCOUNT_JSON, **kwargs
        )
    return service, client_class


async def run_context(
    service: GoogleLLMService,
    context: LLMContext | None = None,
    *,
    usage_metrics: bool = False,
) -> tuple[list[Frame], list[Frame]]:
    """Run a context through the service in a pipeline.

    Args:
        service: The service to run.
        context: The context to send; an empty one by default.
        usage_metrics: Whether the service reports its token usage.

    Returns:
        The frames the service pushed downstream and upstream.
    """
    params = PipelineParams(enable_metrics=usage_metrics, enable_usage_metrics=usage_metrics)
    down, up = await run_test(
        service,
        frames_to_send=[LLMContextFrame(context or LLMContext())],
        pipeline_params=params,
    )
    return list(down), list(up)
