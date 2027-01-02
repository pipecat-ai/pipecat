#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A fake Bedrock runtime for AWSBedrockLLMService tests.

``bedrock_service()`` builds a service on a fake aiobotocore session, so its
``converse_stream`` calls reach a ``FakeBedrockClient`` that records each
request and answers with the given stream events or error.
"""

from contextlib import asynccontextmanager
from unittest.mock import patch

from pipecat.services.aws.llm import AWSBedrockLLMService


class FakeBedrockClient:
    """Answers ``converse_stream`` with canned events, or fails as told.

    Args:
        events: The stream events to answer with.
        error: Raised by ``converse_stream`` itself, before any stream.
        stream_error: Raised by the stream after its events.
    """

    def __init__(
        self,
        events: list[dict] | None = None,
        *,
        error: Exception | None = None,
        stream_error: Exception | None = None,
    ):
        self.events = events or []
        self.error = error
        self.stream_error = stream_error
        self.requests: list[dict] = []

    async def converse_stream(self, **request):
        self.requests.append(request)
        if self.error:
            raise self.error
        return {"stream": self.stream()}

    async def stream(self):
        for event in self.events:
            yield event
        if self.stream_error:
            raise self.stream_error


class FakeBedrockSession:
    """Hands out the same fake client for every ``create_client``."""

    def __init__(self, client: FakeBedrockClient):
        self.client = client

    @asynccontextmanager
    async def create_client(self, service_name: str, **kwargs):
        yield self.client


def bedrock_service(client: FakeBedrockClient, **kwargs) -> AWSBedrockLLMService:
    """An AWSBedrockLLMService with test credentials that talks to the fake client."""
    with patch("aiobotocore.session.get_session", return_value=FakeBedrockSession(client)):
        return AWSBedrockLLMService(
            aws_access_key="test", aws_secret_key="test", aws_region="us-east-1", **kwargs
        )
