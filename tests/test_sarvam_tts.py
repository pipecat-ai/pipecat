#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import json
import time
from unittest.mock import AsyncMock
from urllib.parse import parse_qs, urlparse

import pytest
from websockets.datastructures import Headers
from websockets.exceptions import InvalidStatus
from websockets.http11 import Response
from websockets.protocol import State

from pipecat.frames.frames import ErrorFrame, TTSSpeakFrame, TTSStoppedFrame
from pipecat.services.sarvam.tts import SarvamHttpTTSService, SarvamTTSService
from pipecat.tests.utils import SleepFrame, run_test

V4_FLASH = "bulbul:v4-flash"


class _FakeWebsocket:
    def __init__(self, *, state=State.OPEN):
        self.state = state
        self.sent = []

    async def send(self, message):
        self.sent.append(message)

    async def close(self):
        self.state = State.CLOSED


class _FakeResponse:
    status = 200

    async def json(self):
        return {"audios": [""], "request_id": "test"}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


class _FakeSession:
    """Records the JSON body of each POST."""

    def __init__(self):
        self.payloads = []

    def post(self, url, json=None, headers=None):
        self.payloads.append(json)
        return _FakeResponse()


def _service(**settings_kwargs) -> SarvamTTSService:
    settings_kwargs.setdefault("model", V4_FLASH)
    return SarvamTTSService(
        api_key="test-key", settings=SarvamTTSService.Settings(**settings_kwargs)
    )


def _http_service(session: _FakeSession, **settings_kwargs) -> SarvamHttpTTSService:
    settings_kwargs.setdefault("model", V4_FLASH)
    service = SarvamHttpTTSService(
        api_key="test-key",
        aiohttp_session=session,  # type: ignore[arg-type]
        settings=SarvamHttpTTSService.Settings(**settings_kwargs),
    )
    service._sample_rate = service._init_sample_rate
    return service


def _sent_config(service: SarvamTTSService) -> dict:
    """Read back the config the service put on the wire."""
    messages = [json.loads(m) for m in service._websocket.sent]
    configs = [m["data"] for m in messages if m["type"] == "config"]
    assert configs, "no config message was sent"
    return configs[-1]


def _url_model(service: SarvamTTSService) -> str:
    return parse_qs(urlparse(service._websocket_url).query)["model"][0]


async def _synthesize(service: SarvamHttpTTSService) -> dict:
    async for _ in service.run_tts("hello", "ctx"):
        pass
    return service._session.payloads[-1]


def test_websocket_service_defaults_to_v4_flash():
    service = SarvamTTSService(api_key="test-key")

    assert service._settings.model == V4_FLASH
    assert _url_model(service) == V4_FLASH
    assert service._settings.voice == "shubh_en_narration_gentle"


def test_http_service_defaults_to_v4_flash():
    service = SarvamHttpTTSService(api_key="test-key", aiohttp_session=_FakeSession())  # type: ignore[arg-type]

    assert service._settings.model == V4_FLASH
    assert service._settings.voice == "shubh_en_narration_gentle"


def test_bulbul_v3_keeps_its_own_default_voice():
    service = SarvamTTSService(
        api_key="test-key", settings=SarvamTTSService.Settings(model="bulbul:v3")
    )

    assert service._settings.voice == "shubh"


@pytest.fixture
def warnings():
    """Collect loguru warnings."""
    from loguru import logger

    messages = []
    handler_id = logger.add(messages.append, level="WARNING", format="{message}")
    yield messages
    logger.remove(handler_id)


def _http(**kwargs) -> SarvamHttpTTSService:
    return SarvamHttpTTSService(api_key="test-key", aiohttp_session=_FakeSession(), **kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "build",
    [
        # As `pipecat init` generates it: `voice=os.getenv("SARVAM_VOICE_ID")`, no model.
        lambda: SarvamTTSService(
            api_key="test-key", settings=SarvamTTSService.Settings(voice="priya")
        ),
        lambda: _http(settings=SarvamHttpTTSService.Settings(voice="priya")),
        lambda: SarvamTTSService(api_key="test-key", voice_id="priya"),
        lambda: _http(voice_id="priya"),
    ],
    ids=["websocket", "http", "websocket-voice_id", "http-voice_id"],
)
def test_a_v3_voice_without_a_model_stays_on_v3(build, warnings):
    """v4-flash refuses every v3 voice, so the old default model is kept."""
    service = build()

    assert service._settings.model == "bulbul:v3"
    assert service._settings.voice == "priya"
    assert service._config.supports_temperature is True
    assert service._init_sample_rate == 24000
    if isinstance(service, SarvamTTSService):
        assert _url_model(service) == "bulbul:v3"
    assert any("'priya'" in m and 'model="bulbul:v3"' in m for m in warnings)


@pytest.mark.parametrize(
    "build",
    [
        lambda: SarvamTTSService(
            api_key="test-key", settings=SarvamTTSService.Settings(model=V4_FLASH, voice="priya")
        ),
        lambda: _http(settings=SarvamHttpTTSService.Settings(model=V4_FLASH, voice="priya")),
        lambda: SarvamTTSService(api_key="test-key", model=V4_FLASH, voice_id="priya"),
    ],
    ids=["websocket", "http", "websocket-deprecated-model"],
)
def test_an_explicit_model_with_a_v3_voice_is_left_alone(build, warnings):
    service = build()

    assert service._settings.model == V4_FLASH
    assert service._settings.voice == "priya"
    assert not any("bulbul:v3 voice" in m for m in warnings)


def test_a_v4_flash_voice_without_a_model_uses_v4_flash(warnings):
    service = SarvamTTSService(
        api_key="test-key", settings=SarvamTTSService.Settings(voice="ritu_hi_edtech")
    )

    assert service._settings.model == V4_FLASH
    assert _url_model(service) == V4_FLASH
    assert not any("bulbul:v3 voice" in m for m in warnings)


@pytest.mark.asyncio
async def test_a_runtime_v3_voice_on_v4_flash_is_left_to_the_api(warnings):
    """Sarvam rejects the voice with a 400 that names it, so Pipecat neither switches nor warns."""
    service = _service()
    service._websocket = _FakeWebsocket()

    await service._update_settings(SarvamTTSService.Settings(voice="priya"))

    assert service._settings.model == V4_FLASH
    assert _sent_config(service)["speaker"] == "priya"
    assert not any("bulbul:v3 voice" in m for m in warnings)


def test_v4_flash_defaults():
    """The service has to land on the same speaker and rate the API defaults to."""
    service = _service()

    assert service._settings.voice == "shubh_en_narration_gentle"
    assert service._init_sample_rate == 24000
    assert service._settings.enable_preprocessing is True


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["bulbul:v3", V4_FLASH])
async def test_both_models_send_every_voice_control(model):
    """Sarvam takes pace, pitch, loudness and temperature on v3 and v4-flash alike."""
    service = _service(model=model, voice=None, pitch=0.3, loudness=1.5, pace=1.2, temperature=0.9)
    service._websocket = _FakeWebsocket()

    await service._send_config()
    config = _sent_config(service)

    assert config["pitch"] == 0.3
    assert config["loudness"] == 1.5
    assert config["pace"] == 1.2
    assert config["temperature"] == 0.9


@pytest.mark.asyncio
async def test_a_runtime_temperature_update_reaches_v4_flash():
    service = _service()
    service._websocket = _FakeWebsocket()

    await service._update_settings(SarvamTTSService.Settings(temperature=0.9))

    assert _sent_config(service)["temperature"] == 0.9


def test_v4_flash_clamps_pace_to_its_own_range():
    service = _service(pace=2.5)

    assert service._settings.pace == 2.0


@pytest.mark.asyncio
async def test_switching_to_v4_flash_reconnects_with_its_capabilities(monkeypatch):
    """The model is pinned on the URL, so the switch needs a new connection."""
    service = _service(model="bulbul:v3", voice=None)
    disconnect, connect = AsyncMock(), AsyncMock()
    monkeypatch.setattr(service, "_disconnect", disconnect)
    monkeypatch.setattr(service, "_connect", connect)

    await service._update_settings(SarvamTTSService.Settings(model=V4_FLASH))

    assert _url_model(service) == V4_FLASH
    assert service._config.supports_pitch is True
    # bulbul:v4-flash rejects the v3 default, so the voice moves with the model.
    assert service._settings.voice == "shubh_en_narration_gentle"
    disconnect.assert_awaited_once()
    connect.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_voice_switched_with_the_model_is_kept(monkeypatch):
    service = _service(model="bulbul:v3", voice=None)
    monkeypatch.setattr(service, "_disconnect", AsyncMock())
    monkeypatch.setattr(service, "_connect", AsyncMock())

    await service._update_settings(
        SarvamTTSService.Settings(model=V4_FLASH, voice="ritu_hi_edtech")
    )

    assert service._settings.voice == "ritu_hi_edtech"


@pytest.mark.asyncio
async def test_an_unsupported_model_update_is_ignored(monkeypatch):
    service = _service(model="bulbul:v3", voice=None)
    service._websocket = _FakeWebsocket()
    connect = AsyncMock()
    monkeypatch.setattr(service, "_connect", connect)

    changed = await service._update_settings(SarvamTTSService.Settings(model="bulbul:v9"))

    assert service._settings.model == "bulbul:v3"
    assert _url_model(service) == "bulbul:v3"
    assert "model" not in changed
    connect.assert_not_awaited()


@pytest.mark.asyncio
async def test_http_payload_carries_every_voice_control():
    session = _FakeSession()
    service = _http_service(session, pitch=0.3, loudness=1.5, temperature=0.9)

    payload = await _synthesize(service)

    assert payload["model"] == V4_FLASH
    assert payload["speaker"] == "shubh_en_narration_gentle"
    assert payload["pitch"] == 0.3
    assert payload["loudness"] == 1.5
    assert payload["temperature"] == 0.9


@pytest.mark.asyncio
async def test_switching_the_http_service_to_v4_flash_takes_its_capabilities():
    """`run_tts` builds the payload from the model config, so the switch has to swap it."""
    session = _FakeSession()
    service = _http_service(session, model="bulbul:v3", voice=None)

    await service._update_settings(
        SarvamHttpTTSService.Settings(model=V4_FLASH, pitch=0.3, loudness=1.5)
    )
    payload = await _synthesize(service)

    assert payload["model"] == V4_FLASH
    assert payload["speaker"] == "shubh_en_narration_gentle"
    assert payload["pitch"] == 0.3


class _ErroringWebsocket(_FakeWebsocket):
    """Answers each text message with a Sarvam error message."""

    def __init__(self):
        super().__init__()
        self._replies: asyncio.Queue[str | None] = asyncio.Queue()

    async def send(self, message):
        await super().send(message)
        if json.loads(message).get("type") == "text":
            error = {"type": "error", "data": {"message": "Unable to process text"}}
            self._replies.put_nowait(json.dumps(error))

    async def close(self):
        await super().close()
        self._replies.put_nowait(None)

    async def __aiter__(self):
        while (reply := await self._replies.get()) is not None:
            yield reply


@pytest.mark.asyncio
async def test_a_server_error_is_reported_once_and_ends_the_turn(monkeypatch):
    """A Sarvam error is reported once, and the turn it cut short ends right away
    instead of waiting out stop_frame_timeout_s."""
    service = _service()
    monkeypatch.setattr(service, "_websocket_connect", AsyncMock(return_value=_ErroringWebsocket()))
    stopped_at = None
    original_push_frame = service.push_frame

    async def push_frame(frame, *args, **kwargs):
        nonlocal stopped_at
        if isinstance(frame, TTSStoppedFrame) and stopped_at is None:
            stopped_at = time.monotonic()
        await original_push_frame(frame, *args, **kwargs)

    monkeypatch.setattr(service, "push_frame", push_frame)

    started_at = time.monotonic()
    down, up = await run_test(
        service, frames_to_send=[TTSSpeakFrame("Hello."), SleepFrame(sleep=0.5)]
    )

    sarvam_errors = [f for f in up if isinstance(f, ErrorFrame) and "TTS Error" in f.error]
    assert len(sarvam_errors) == 1
    assert len([f for f in down if isinstance(f, TTSStoppedFrame)]) == 1
    assert stopped_at is not None and stopped_at - started_at < 1.0


@pytest.mark.parametrize("settings_cls", [SarvamTTSService.Settings, SarvamHttpTTSService.Settings])
@pytest.mark.parametrize(
    "key, field, value",
    [
        ("voice_id", "voice", "priya"),
        ("speaker", "voice", "priya"),
        ("target_language_code", "language", "hi-IN"),
    ],
)
def test_settings_dicts_accept_the_sarvam_api_names(settings_cls, key, field, value):
    """An unaliased key lands in ``extra``, which never reaches the API."""
    settings = settings_cls.from_mapping({key: value})

    assert getattr(settings, field) == value
    assert settings.extra == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["voice_id", "speaker"])
async def test_a_voice_from_a_settings_dict_is_sent_as_the_speaker(key):
    service = _service(model="bulbul:v3")
    service._websocket = _FakeWebsocket()

    await service._update_settings(SarvamTTSService.Settings.from_mapping({key: "priya"}))

    assert _sent_config(service)["speaker"] == "priya"


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["voice_id", "speaker"])
async def test_a_voice_from_a_settings_dict_reaches_the_http_payload(key):
    session = _FakeSession()
    service = _http_service(session, model="bulbul:v3")

    await service._update_settings(SarvamHttpTTSService.Settings.from_mapping({key: "priya"}))
    payload = await _synthesize(service)

    assert payload["speaker"] == "priya"


def _error_msg(message: str, request_id: str | None) -> str:
    data = {"message": message}
    if request_id:
        data["request_id"] = request_id
    return json.dumps({"type": "error", "data": data})


async def _receive(service: SarvamTTSService, messages: list[str]):
    """Run `_receive_messages` over one connection carrying `messages`."""

    async def connection():
        for message in messages:
            yield message

    service.append_to_audio_context = AsyncMock()
    service.remove_audio_context = AsyncMock()
    service.audio_context_available = lambda context_id: True
    service.push_error = AsyncMock()
    service.get_active_audio_context_id = lambda: "ctx"
    service._get_websocket = connection

    await service._receive_messages()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_id, expected",
    [("req-a", "TTS Error: bad text (request ID: req-a)"), (None, "TTS Error: bad text")],
)
async def test_an_error_carries_its_request_id(request_id, expected):
    service = _service()

    await _receive(service, [_error_msg("bad text", request_id)])

    service.push_error.assert_awaited_once_with(error_msg=expected)
    service.remove_audio_context.assert_awaited_once_with("ctx")


@pytest.mark.asyncio
async def test_dict_id_is_sent_in_the_websocket_config():
    service = _service(dict_id="p_5cb7faa6")
    service._websocket = _FakeWebsocket()

    await service._send_config()

    assert _sent_config(service)["dict_id"] == "p_5cb7faa6"


@pytest.mark.asyncio
async def test_a_runtime_dict_id_update_resends_the_config():
    service = _service()
    service._websocket = _FakeWebsocket()

    await service._update_settings(SarvamTTSService.Settings(dict_id="p_5cb7faa6"))

    assert _sent_config(service)["dict_id"] == "p_5cb7faa6"


@pytest.mark.asyncio
async def test_dict_id_reaches_the_http_payload():
    service = _http_service(_FakeSession(), dict_id="p_5cb7faa6")

    payload = await _synthesize(service)

    assert payload["dict_id"] == "p_5cb7faa6"


@pytest.mark.asyncio
async def test_no_dict_id_is_sent_by_default():
    service = _service()
    service._websocket = _FakeWebsocket()
    http_service = _http_service(_FakeSession())

    await service._send_config()
    payload = await _synthesize(http_service)

    assert "dict_id" not in _sent_config(service)
    assert "dict_id" not in payload


def _rate_limited(retry_after: str | None = None) -> InvalidStatus:
    headers = Headers({"Retry-After": retry_after} if retry_after is not None else {})
    return InvalidStatus(Response(429, "Too Many Requests", headers))


def _fast_retries(service: SarvamTTSService, interval: float = 0.05) -> SarvamTTSService:
    service._CONNECT_FIRST_RETRY_DELAY = interval
    service._CONNECT_RETRY_INTERVAL = interval
    return service


class _IdleWebsocket(_FakeWebsocket):
    """Stays open, sending nothing, until closed."""

    def __init__(self):
        super().__init__()
        self._closed = asyncio.Event()

    async def close(self):
        await super().close()
        self._closed.set()

    async def __aiter__(self):
        await self._closed.wait()
        return
        yield


class _ConnectRecorder:
    """Stands in for ``_websocket_connect``, failing the first ``failures`` calls."""

    def __init__(self, failures: int, error_factory=_rate_limited):
        self.failures = failures
        self.error_factory = error_factory
        self.times: list[float] = []

    async def __call__(self, *args, **kwargs):
        self.times.append(time.monotonic())
        if len(self.times) <= self.failures:
            raise self.error_factory()
        return _IdleWebsocket()


@pytest.mark.asyncio
async def test_a_refused_connection_stops_after_four_attempts(monkeypatch):
    """A connection refused with 429 is retried on the next turns, then given up
    for good: no turn after that opens another connection."""
    service = _fast_retries(_service())
    connect = _ConnectRecorder(failures=100)
    monkeypatch.setattr(service, "_websocket_connect", connect)

    frames = [TTSSpeakFrame(f"Turn {i}.") for i in range(8)]
    _, up = await run_test(service, frames_to_send=[*frames, SleepFrame(sleep=0.3)])

    assert len(connect.times) == SarvamTTSService._CONNECT_MAX_ATTEMPTS
    assert not service.is_usable
    errors = [f for f in up if isinstance(f, ErrorFrame) and "Sarvam TTS Websocket" in f.error]
    assert "giving up after 4 attempts" in errors[-1].error


@pytest.mark.asyncio
async def test_retries_are_spaced_out(monkeypatch):
    """Each retry waits out the backoff the failure before it set."""
    interval = 0.1
    service = _fast_retries(_service(), interval)
    connect = _ConnectRecorder(failures=100)
    monkeypatch.setattr(service, "_websocket_connect", connect)

    frames = [TTSSpeakFrame(f"Turn {i}.") for i in range(4)]
    await run_test(service, frames_to_send=frames)

    gaps = [b - a for a, b in zip(connect.times, connect.times[1:])]
    assert gaps and min(gaps) >= interval * (1 - SarvamTTSService._CONNECT_RETRY_JITTER)


@pytest.mark.asyncio
async def test_a_retry_after_header_is_waited_out(monkeypatch):
    service = _fast_retries(_service(), 0.01)
    connect = _ConnectRecorder(failures=1, error_factory=lambda: _rate_limited("0.3"))
    monkeypatch.setattr(service, "_websocket_connect", connect)

    await run_test(service, frames_to_send=[TTSSpeakFrame("Hello.")])

    assert len(connect.times) == 2
    assert connect.times[1] - connect.times[0] >= 0.3


@pytest.mark.asyncio
async def test_a_successful_connection_starts_the_retries_over(monkeypatch):
    service = _fast_retries(_service())
    connect = _ConnectRecorder(failures=2)
    monkeypatch.setattr(service, "_websocket_connect", connect)

    await run_test(service, frames_to_send=[TTSSpeakFrame("One."), TTSSpeakFrame("Two.")])

    assert len(connect.times) == 3
    assert service.is_usable
    assert service._connect_failures == 0
    assert service._next_connect_at == 0.0


@pytest.mark.asyncio
async def test_making_the_service_usable_again_resets_the_retries():
    service = _service()
    service._connect_failures = SarvamTTSService._CONNECT_MAX_ATTEMPTS
    service._next_connect_at = time.monotonic() + 60
    await service.set_usable(False)

    await service.set_usable(True)

    assert service._connect_failures == 0
    assert service._next_connect_at == 0.0
