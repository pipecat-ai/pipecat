#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A fake Anthropic client for AnthropicLLMService tests."""

from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any


class FakeAnthropicClient:
    """Stands in for ``AsyncAnthropic``, passed to the service as ``client``.

    Records the params of every ``beta.messages.create`` call. A streaming
    request gets ``events`` as its stream and a one-shot request gets
    ``message``; with ``error`` set, every request raises it instead, and with
    ``stream_error`` set, a stream raises it after its events.
    """

    def __init__(
        self,
        *,
        events: Sequence[Any] = (),
        message: Any = None,
        error: Exception | None = None,
        stream_error: Exception | None = None,
    ):
        """Initialize the fake client.

        Args:
            events: The events a streaming request yields.
            message: The message a one-shot request returns. Defaults to one
                with no content.
            error: An exception every request raises, if set.
            stream_error: An exception a stream raises after its events, if set.
        """
        self.requests: list[dict[str, Any]] = []
        self.events = list(events)
        self.message = message or SimpleNamespace(content=[], stop_reason="end_turn")
        self.error = error
        self.stream_error = stream_error
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    async def create(self, **params):
        """Record a request and answer it."""
        self.requests.append(params)
        if self.error:
            raise self.error
        if params.get("stream"):
            return self.stream()
        return self.message

    async def stream(self):
        """Yield the canned stream events, then raise ``stream_error`` if set."""
        for event in self.events:
            yield event
        if self.stream_error:
            raise self.stream_error
