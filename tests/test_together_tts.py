#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
from urllib.parse import parse_qs, urlsplit

import pytest
from websockets.protocol import State

from pipecat.services.together.tts import TogetherTTSService
from pipecat.tests.utils import run_test
from pipecat.transcriptions.language import Language


class _FakeWebsocket:
    def __init__(self):
        self.state = State.OPEN

    async def send(self, data):
        pass

    async def close(self):
        self.state = State.CLOSED

    async def __aiter__(self):
        await asyncio.Event().wait()
        yield


async def _connected_url(monkeypatch, **settings) -> str:
    """Run the service and return the URL it connected to."""
    urls = []

    async def fake_websocket_connect(url, **kwargs):
        urls.append(url)
        return _FakeWebsocket()

    monkeypatch.setattr(
        "pipecat.services.websocket_service.websocket_connect", fake_websocket_connect
    )
    service = TogetherTTSService(
        api_key="test-key",
        settings=TogetherTTSService.Settings(**settings) if settings else None,
    )
    await run_test(service, frames_to_send=[])
    assert len(urls) == 1
    return urls[0]


@pytest.mark.asyncio
async def test_websocket_url_sends_default_language(monkeypatch):
    query = parse_qs(urlsplit(await _connected_url(monkeypatch)).query)

    assert query["model"] == ["hexgrad/Kokoro-82M"]
    assert query["voice"] == ["af_heart"]
    assert query["language"] == ["en"]
    assert "max_partial_length" not in query


@pytest.mark.asyncio
async def test_websocket_url_escapes_blended_voice(monkeypatch):
    url = await _connected_url(monkeypatch, voice="af_bella(2)+af_heart(1)")

    assert "voice=af_bella%282%29%2Baf_heart%281%29" in url
    assert "model=hexgrad/Kokoro-82M" in url


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "language,expected",
    [
        (Language.FR, "fr"),
        (Language.EN_US, "en"),
        (Language.ZH_HK, "zh-hk"),
        ("pt-BR", "pt"),
    ],
)
async def test_language_resolves_to_together_code(monkeypatch, language, expected):
    query = parse_qs(urlsplit(await _connected_url(monkeypatch, language=language)).query)

    assert query["language"] == [expected]


@pytest.mark.asyncio
async def test_language_none_is_omitted(monkeypatch):
    query = parse_qs(urlsplit(await _connected_url(monkeypatch, language=None)).query)

    assert "language" not in query
