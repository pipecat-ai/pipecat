#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Services keep the credential of a session out of their logs.

A provider issues it for one session or upload, as a token or a URL, and it
works without the account's API key.
"""

import asyncio
import io
import json
from types import SimpleNamespace

import aiohttp
import pytest
from loguru import logger
from websockets.protocol import State

from pipecat.services.gladia.stt import GladiaSTTService
from pipecat.services.google.gemini_live.file_api import GeminiFileAPI
from pipecat.services.heygen.api_interactive_avatar import HeyGenApi, NewSessionRequest
from pipecat.services.ultravox.llm import JoinUrlInputParams, UltravoxRealtimeLLMService
from pipecat.tests.utils import run_test


class FakeResponse:
    """A provider's answer to one HTTP request."""

    def __init__(self, body=None, *, headers=None):
        self.status = 200
        self.ok = True
        self.body = body
        self.headers = headers or {}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def json(self):
        return self.body

    async def text(self):
        return json.dumps(self.body)


class FakeClientSession:
    """An HTTP session that gives its responses in order and records the URLs requested."""

    def __init__(self, *responses: FakeResponse):
        self.responses = list(responses)
        self.urls: list[str] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    def post(self, url, **kwargs):
        self.urls.append(url)
        return self.responses.pop(0)


class FakeWebsocket:
    """An open socket that receives nothing, with the URL it was opened with."""

    def __init__(self, url: str):
        self.url = url
        self.state = State.OPEN
        self.closed = asyncio.Event()

    async def send(self, message):
        pass

    async def close(self):
        self.state = State.CLOSED
        self.closed.set()

    def __aiter__(self):
        return self

    async def __anext__(self):
        await self.closed.wait()
        raise StopAsyncIteration


@pytest.fixture
def logs():
    sink = io.StringIO()
    handler_id = logger.add(sink, level="TRACE", format="{message}")
    yield sink
    logger.remove(handler_id)


@pytest.fixture
def websockets(monkeypatch):
    """The sockets the services open."""
    opened = []

    async def connect(url, **kwargs):
        opened.append(FakeWebsocket(url))
        return opened[-1]

    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", connect)
    monkeypatch.setattr(
        "pipecat.services.ultravox.llm.websocket_client", SimpleNamespace(connect=connect)
    )
    return opened


@pytest.mark.asyncio
async def test_heygen_session_tokens_are_masked(logs):
    session = FakeClientSession(
        FakeResponse(
            {
                "data": {
                    "session_id": "session-1",
                    "access_token": "secret-access",
                    "livekit_agent_token": "secret-agent",
                    "realtime_endpoint": "wss://heygen.test/session-1?control_token=secret-control",
                    "url": "wss://livekit.test",
                }
            }
        ),
        FakeResponse({"data": None}),
    )

    response = await HeyGenApi("key", session).new_session(NewSessionRequest(avatar_id="avatar"))

    assert response.access_token == "secret-access"
    assert response.livekit_agent_token == "secret-agent"
    assert response.ws_url.endswith("control_token=secret-control")
    assert "HeyGen session info: {'session_id': 'session-1'" in logs.getvalue()
    assert "secret" not in logs.getvalue()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("session_id", "shown"),
    [
        # Gladia's live quickstart shows one value for the ID and the token.
        ("636c70f6-92c1-4026-a8b6-0dfe3ecf826f", "636c70f6"),
        ("45463597-20b7-4af7-b3b3-f5fb778203ab", "45463597-20b7-4af7-b3b3-f5fb778203ab"),
    ],
    ids=["id_is_the_token", "id_is_not_the_token"],
)
async def test_gladia_session_token_is_masked(monkeypatch, logs, websockets, session_id, shown):
    token = "636c70f6-92c1-4026-a8b6-0dfe3ecf826f"
    url = f"wss://gladia.test/v2/live?token={token}"
    session = FakeClientSession(FakeResponse({"id": session_id, "url": url}))
    monkeypatch.setattr(aiohttp, "ClientSession", lambda: session)

    await run_test(GladiaSTTService(api_key="key"), frames_to_send=[])

    assert [websocket.url for websocket in websockets] == [url]
    assert f"[{shown}] Session URL: wss://gladia.test/v2/live?token=[REDACTED]" in logs.getvalue()
    assert token not in logs.getvalue()


@pytest.mark.asyncio
async def test_ultravox_join_url_is_not_logged(logs, websockets):
    url = "wss://ultravox.test/calls/secret-call/server_web_socket"
    service = UltravoxRealtimeLLMService(params=JoinUrlInputParams(join_url=url))

    await run_test(service, frames_to_send=[])

    assert [websocket.url for websocket in websockets] == [url]
    assert "Joining Ultravox Realtime call" in logs.getvalue()
    assert "secret-call" not in logs.getvalue()


@pytest.mark.asyncio
async def test_gemini_upload_url_is_masked(monkeypatch, logs, tmp_path):
    file = tmp_path / "notes.txt"
    file.write_text("notes", encoding="utf-8")
    # The upload URL can carry the API key of the request, besides the upload ID.
    url = "https://gemini.test/files?key=secret-key&upload_id=secret-upload"
    session = FakeClientSession(
        FakeResponse(headers={"X-Goog-Upload-URL": url}),
        FakeResponse({"file": {"name": "files/notes"}}),
    )
    monkeypatch.setattr(aiohttp, "ClientSession", lambda: session)

    await GeminiFileAPI(api_key="secret-key").upload_file(str(file))

    assert session.urls[1] == url
    masked = "https://gemini.test/files?key=[REDACTED]&upload_id=[REDACTED]"
    assert f"Got upload URL: {masked}" in logs.getvalue()
    assert f"Uploading file data to {masked}" in logs.getvalue()
    assert "secret" not in logs.getvalue()


@pytest.mark.asyncio
async def test_gemini_response_without_an_upload_url_logs_only_header_names(
    monkeypatch, logs, tmp_path
):
    file = tmp_path / "notes.txt"
    file.write_text("notes", encoding="utf-8")
    headers = {"X-Goog-Upload-Status": "active", "X-GUploader-UploadID": "secret-upload"}
    session = FakeClientSession(FakeResponse(headers=headers))
    monkeypatch.setattr(aiohttp, "ClientSession", lambda: session)

    with pytest.raises(Exception, match="No upload URL in response headers"):
        await GeminiFileAPI(api_key="key").upload_file(str(file))

    assert "['X-Goog-Upload-Status', 'X-GUploader-UploadID']" in logs.getvalue()
    assert "secret-upload" not in logs.getvalue()
