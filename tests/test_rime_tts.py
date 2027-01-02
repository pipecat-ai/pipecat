#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import base64
import json
from contextlib import asynccontextmanager
from urllib.parse import parse_qsl, urlsplit

import pytest
from websockets.protocol import State

from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    StartFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.rime.tts import (
    RimeHttpTTSService,
    RimeNonJsonTTSService,
    RimeTTSService,
)
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transcriptions.language import Language
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup


class FakeWebsocket:
    """Websocket that records what the service sends and never yields a message."""

    def __init__(self):
        self.sent: list[dict] = []
        self.state = State.OPEN
        self._closed = asyncio.Event()

    async def send(self, msg: str):
        self.sent.append(json.loads(msg))

    async def ping(self):
        pass

    async def close(self):
        self.state = State.CLOSED
        self._closed.set()

    def __aiter__(self):
        return self

    async def __anext__(self):
        await self._closed.wait()
        raise StopAsyncIteration


class Connection:
    """The URL a service dialed and the websocket it got."""

    def __init__(self):
        self.url = ""
        self.websocket = FakeWebsocket()

    @property
    def query(self) -> dict[str, str]:
        return dict(parse_qsl(urlsplit(self.url).query))

    def texts(self) -> list[str]:
        return [msg["text"] for msg in self.websocket.sent if "text" in msg]

    async def wait_for_texts(self, count: int) -> list[dict]:
        async with asyncio.timeout(2.0):
            while len(self.texts()) < count:
                await asyncio.sleep(0.005)
        return [msg for msg in self.websocket.sent if "text" in msg]


@asynccontextmanager
async def _running(monkeypatch, service: FrameProcessor):
    """Set up and start ``service`` against a fake Rime websocket."""
    connection = Connection()

    async def connect(uri, **_kwargs):
        connection.url = uri
        return connection.websocket

    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", connect)
    await service.setup(frame_processor_setup(TaskManager()))
    await service.process_frame(StartFrame(), FrameDirection.DOWNSTREAM)
    try:
        yield connection
    finally:
        await service.cleanup()


async def _send(service: FrameProcessor, *frames: Frame):
    for frame in frames:
        await service.process_frame(frame, FrameDirection.DOWNSTREAM)


@pytest.mark.asyncio
async def test_coda_sampling_params_are_included_in_websocket_params(monkeypatch):
    service = RimeTTSService(
        api_key="test-api-key",
        settings=RimeTTSService.Settings(
            model="coda",
            voice="luna",
            repetition_penalty=1.1,
            temperature=0.5,
            top_p=0.9,
            timeScaleFactor=1.2,
        ),
    )

    async with _running(monkeypatch, service) as connection:
        params = connection.query

    assert params["modelId"] == "coda"
    assert params["speaker"] == "luna"
    assert params["repetition_penalty"] == "1.1"
    assert params["temperature"] == "0.5"
    assert params["top_p"] == "0.9"
    assert params["timeScaleFactor"] == "1.2"


@pytest.mark.asyncio
async def test_mist_v3_receives_the_time_scale_factor(monkeypatch):
    service = RimeTTSService(
        api_key="test-api-key",
        settings=RimeTTSService.Settings(
            model="mistv3",
            voice="luna",
            timeScaleFactor=0.8,
        ),
    )

    async with _running(monkeypatch, service) as connection:
        params = connection.query

    assert params["modelId"] == "mistv3"
    assert params["timeScaleFactor"] == "0.8"


@pytest.mark.asyncio
async def test_inline_speed_lists_one_speed_per_bracketed_span(monkeypatch):
    service = RimeTTSService(api_key="test-api-key")

    async with _running(monkeypatch, service) as connection:
        text = f"{service.INLINE_SPEED('slow', 0.5)} and {service.INLINE_SPEED('fast', 1.5)}"
        await _send(service, TTSSpeakFrame(text))
        [msg] = await connection.wait_for_texts(1)

    assert msg["text"].rstrip() == "[slow] and [fast]"
    assert msg["inlineSpeedAlpha"] == "0.5,1.5"


@pytest.mark.asyncio
async def test_pronounce_wraps_the_phoneme_in_braces(monkeypatch):
    service = RimeTTSService(api_key="test-api-key")

    async with _running(monkeypatch, service) as connection:
        await _send(service, TTSSpeakFrame(service.PRONOUNCE("Say hello", "hello", "h'El0")))
        [msg] = await connection.wait_for_texts(1)

    assert msg["text"].rstrip() == "Say {h'El0}"
    assert msg["phonemizeBetweenBrackets"] is True


@pytest.mark.asyncio
async def test_non_json_service_defaults_to_coda_without_a_voice(monkeypatch):
    with pytest.warns(DeprecationWarning, match="RimeNonJsonTTSService"):
        service = RimeNonJsonTTSService(api_key="test-api-key")

    assert service.settings.model == "coda"
    assert service.settings.voice is None

    async with _running(monkeypatch, service) as connection:
        url = connection.url

    assert url.startswith("wss://users.rime.ai/ws?")
    assert connection.query["modelId"] == "coda"
    assert "speaker" not in connection.query


class _ErroringWebsocket(FakeWebsocket):
    """Websocket that answers a text with an error, then with its audio."""

    def __init__(self):
        super().__init__()
        self._replies: asyncio.Queue[dict | None] = asyncio.Queue()

    async def send(self, msg: str):
        await super().send(msg)
        context_id = self.sent[-1].get("contextId")
        if context_id:
            # As documented for /ws3: errors carry no contextId, everything else does.
            self._replies.put_nowait({"type": "error", "message": "bad text"})
            audio = base64.b64encode(b"\x01\x00" * 240).decode()
            self._replies.put_nowait({"type": "chunk", "data": audio, "contextId": context_id})
            self._replies.put_nowait({"type": "done", "contextId": context_id})

    async def close(self):
        await super().close()
        self._replies.put_nowait(None)

    async def __anext__(self):
        reply = await self._replies.get()
        if reply is None:
            raise StopAsyncIteration
        return json.dumps(reply)


@pytest.mark.asyncio
async def test_an_error_without_a_context_id_is_reported(monkeypatch):
    websocket = _ErroringWebsocket()

    async def connect(_uri, **_kwargs):
        return websocket

    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", connect)
    service = RimeTTSService(api_key="test-api-key")

    down, up = await run_test(
        service, frames_to_send=[TTSSpeakFrame("Hello."), SleepFrame(sleep=0.2)]
    )

    assert [f.error for f in up if isinstance(f, ErrorFrame)] == ["Error: bad text"]
    # The error doesn't cost the turn the audio Rime still sends for it.
    assert any(isinstance(f, TTSAudioRawFrame) for f in down)


class _ErrorResponse:
    status = 400

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        return False


class _CapturingSession:
    def __init__(self):
        self.payload = None
        self.headers = None

    def post(self, url, *, json, headers):
        self.payload = json
        self.headers = headers
        return _ErrorResponse()


@pytest.mark.asyncio
async def test_coda_sampling_params_are_included_in_http_payload():
    session = _CapturingSession()
    service = RimeHttpTTSService(
        api_key="test-api-key",
        aiohttp_session=session,
        sample_rate=24000,
        settings=RimeHttpTTSService.Settings(
            model="coda",
            voice="luna",
            repetition_penalty=1.1,
            temperature=0.5,
            top_p=0.9,
            timeScaleFactor=1.2,
        ),
    )

    _ = [frame async for frame in service.run_tts("Hello", "context")]

    assert session.payload["modelId"] == "coda"
    assert session.payload["speaker"] == "luna"
    assert session.payload["repetition_penalty"] == 1.1
    assert session.payload["temperature"] == 0.5
    assert session.payload["top_p"] == 0.9
    assert session.payload["timeScaleFactor"] == 1.2
    assert session.headers["Accept"] == "audio/pcm"


@pytest.mark.asyncio
async def test_mist_text_settings_are_included_in_http_payload():
    session = _CapturingSession()
    service = RimeHttpTTSService(
        api_key="test-api-key",
        aiohttp_session=session,
        sample_rate=24000,
        settings=RimeHttpTTSService.Settings(
            model="mistv2",
            voice="luna",
            pauseBetweenBrackets=True,
            phonemizeBetweenBrackets=True,
            noTextNormalization=True,
        ),
    )

    _ = [frame async for frame in service.run_tts("Hello", "context")]

    assert session.payload["modelId"] == "mistv2"
    assert session.payload["pauseBetweenBrackets"] is True
    assert session.payload["phonemizeBetweenBrackets"] is True
    assert session.payload["noTextNormalization"] is True


@pytest.mark.asyncio
async def test_spell_tag_aggregator_keeps_the_settings_language(monkeypatch):
    # French doesn't take "ex." as the end of a sentence, English does.
    service = RimeTTSService(
        api_key="test-api-key",
        settings=RimeTTSService.Settings(voice="voice", language=Language.FR),
    )

    async with _running(monkeypatch, service) as connection:
        await _send(
            service,
            LLMFullResponseStartFrame(),
            LLMTextFrame("Voir p. ex. ceci. Ok"),
            LLMFullResponseEndFrame(),
        )
        texts = [msg["text"] for msg in await connection.wait_for_texts(2)]

    assert texts[0].strip() == "Voir p. ex. ceci."


@pytest.mark.asyncio
async def test_http_default_language_is_sent_as_rime_code_and_read_by_text_transforms():
    languages = []

    async def record(text, text_type, language):
        languages.append(language)
        return text

    session = _CapturingSession()
    service = RimeHttpTTSService(
        api_key="test-api-key",
        aiohttp_session=session,
        sample_rate=24000,
        text_transforms=[("*", record)],
    )

    await run_test(service, frames_to_send=[TTSSpeakFrame("Hello"), SleepFrame(sleep=0.2)])

    assert session.payload["lang"] == "eng"
    assert languages == [Language.EN]
