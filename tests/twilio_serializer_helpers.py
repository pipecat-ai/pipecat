#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A fake Twilio REST API for the serializer's auto hang-up."""

import contextlib
from collections.abc import Iterator
from dataclasses import dataclass
from unittest.mock import patch

import aiohttp

from pipecat.frames.frames import EndFrame
from pipecat.serializers.twilio import TwilioFrameSerializer


@dataclass
class HangUpRequest:
    """A request the serializer made to Twilio's REST API."""

    url: str
    auth: aiohttp.BasicAuth
    data: dict


class FakeResponse:
    """A successful response to a hang-up request."""

    status = 200

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        pass


class FakeClientSession:
    """An ``aiohttp.ClientSession`` that records its posts to a FakeTwilioAPI."""

    def __init__(self, api: "FakeTwilioAPI"):
        self.api = api

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        pass

    def post(self, url: str, *, auth: aiohttp.BasicAuth, data: dict) -> FakeResponse:
        self.api.requests.append(HangUpRequest(url, auth, data))
        return FakeResponse()


class FakeTwilioAPI:
    """Twilio's REST API, reached through ``aiohttp.ClientSession``; records every request."""

    def __init__(self):
        self.requests: list[HangUpRequest] = []

    @contextlib.contextmanager
    def patching(self) -> Iterator["FakeTwilioAPI"]:
        with patch("aiohttp.ClientSession", lambda **kwargs: FakeClientSession(self)):
            yield self


async def hang_up(serializer: TwilioFrameSerializer) -> HangUpRequest:
    """End the call through ``serializer`` and return the one request it made."""
    with FakeTwilioAPI().patching() as api:
        assert await serializer.serialize(EndFrame()) == []
    [request] = api.requests
    return request
