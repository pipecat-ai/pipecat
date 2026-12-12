#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for SperoSTTService and SperoHttpSTTService."""

import asyncio
import json
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, patch
from urllib.parse import parse_qs, urlparse

import aiohttp
import pytest
from aiohttp import web
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosedError, InvalidStatus
from websockets.frames import Close
from websockets.http11 import Response
from websockets.protocol import State

from pipecat.frames.frames import (
    EndFrame,
    ErrorFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    STTUpdateSettingsFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.spero.stt import (
    SperoHttpSTTService,
    SperoSTTService,
    language_to_spero_language,
)
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transcriptions.language import Language
from pipecat.utils.errors import ErrorCategory


class _FakeWebsocket:
    """Mock WebSocket connection that replays events and records outbound frames."""

    def __init__(self, messages=None, *, state=State.OPEN, close_error: Exception | None = None):
        self._messages = list(messages or [])
        self.state = state
        self.sent: list[str | bytes] = []
        self.closed = False
        self._close_error = close_error

    async def send(self, payload: str | bytes):
        self.sent.append(payload)

    async def close(self):
        self.closed = True
        self.state = State.CLOSED

    def __aiter__(self):
        return self._iter_messages()

    async def _iter_messages(self):
        for message in self._messages:
            yield message
        if self._close_error is not None:
            raise self._close_error


def _patch_connect(monkeypatch, websocket: _FakeWebsocket) -> list[dict]:
    calls: list[dict] = []

    async def fake_websocket_connect(*args, **kwargs):
        calls.append({"args": args, "kwargs": kwargs})
        return websocket

    monkeypatch.setattr(
        "pipecat.services.websocket_service.websocket_connect", fake_websocket_connect
    )
    return calls


def _live_stt(sample_rate: int = 16000, **kwargs) -> SperoSTTService:
    service = SperoSTTService(api_key="test-key", **kwargs)
    service._sample_rate = sample_rate
    return service


def _record_frames(monkeypatch, service: SperoSTTService) -> list:
    frames: list = []
    monkeypatch.setattr(service, "push_frame", AsyncMock(side_effect=lambda f: frames.append(f)))
    monkeypatch.setattr(service, "emit_stt_usage_metrics", AsyncMock())
    return frames


def test_language_mapping():
    """Regional variants normalize to ISO 639-1 codes."""
    assert language_to_spero_language(Language.EN) == "en"
    assert language_to_spero_language(Language.EN_US) == "en"
    assert language_to_spero_language(Language.DE_DE) == "de"
    assert language_to_spero_language(Language.ZH_CN) == "zh"
    assert language_to_spero_language(Language.NB) == "no"


def test_auto_language_passes_through():
    """Passing 'auto' keeps auto-detection intact."""
    service = SperoSTTService(
        api_key="test-key",
        settings=SperoSTTService.Settings(language="auto"),
    )
    assert service._settings.language == "auto"


@pytest.mark.asyncio
async def test_ws_connect_url_params_and_bearer_auth(monkeypatch):
    """Connect uses Bearer header, never ?api_key=, and includes expected query params."""
    websocket = _FakeWebsocket()
    calls = _patch_connect(monkeypatch, websocket)
    service = _live_stt()

    await service._connect_websocket()

    ws_url = calls[0]["args"][0]
    parsed = urlparse(ws_url)
    params = parse_qs(parsed.query)
    assert parsed.scheme == "wss"
    assert parsed.netloc == "api.spero.audio"
    assert parsed.path == "/v1/audio/stream"
    assert "api_key" not in params
    assert params == {
        "model": ["odesa-1-pro"],
        "language": ["en"],
        "transcription_mode": ["verbatim"],
        "vad_silence_ms": ["600"],
        "partial_ms": ["320"],
        "vad_rms": ["0.012"],
        "max_turn_s": ["16.0"],
    }
    headers = calls[0]["kwargs"]["additional_headers"]
    assert headers == {"Authorization": "Bearer test-key"}


@pytest.mark.asyncio
async def test_ws_custom_settings_and_zdr_header(monkeypatch):
    """Custom STT settings and zero_data_retention propagate to WS URL and headers."""
    websocket = _FakeWebsocket()
    calls = _patch_connect(monkeypatch, websocket)
    service = _live_stt(
        zero_data_retention=True,
        settings=SperoSTTService.Settings(
            model="odesa-1-fast",
            language=Language.TR,
            smart_format=True,
            transcription_mode="clean",
            vad_silence_ms=800,
            partial_ms=200,
            vad_rms=0.02,
            max_turn_s=12.0,
        ),
    )

    await service._connect_websocket()

    params = parse_qs(urlparse(calls[0]["args"][0]).query)
    assert params["model"] == ["odesa-1-fast"]
    assert params["language"] == ["tr"]
    assert params["smart_format"] == ["true"]
    assert params["transcription_mode"] == ["clean"]
    assert params["vad_silence_ms"] == ["800"]
    assert params["partial_ms"] == ["200"]
    assert params["vad_rms"] == ["0.02"]
    assert params["max_turn_s"] == ["12.0"]
    headers = calls[0]["kwargs"]["additional_headers"]
    assert headers == {
        "Authorization": "Bearer test-key",
        "X-Data-Retention": "zero",
    }


def test_plaintext_ws_url_warns_only_for_remote_hosts():
    """Plaintext ws:// warns for remote hosts and stays quiet for loopback."""
    with patch("pipecat.services.spero.stt.logger") as log:
        SperoSTTService(api_key="test-key", url="ws://127.0.0.1:8080/v1/audio/stream")
        log.warning.assert_not_called()

        SperoSTTService(api_key="test-key", url="ws://example.com/v1/audio/stream")
        log.warning.assert_called_once()


@pytest.mark.asyncio
async def test_ws_sends_resampled_pcm16_audio_and_flush_and_stop(monkeypatch):
    """Audio is resampled to 16 kHz binary PCM; VAD stop flushes; EndFrame stops."""
    websocket = _FakeWebsocket()
    _patch_connect(monkeypatch, websocket)
    service = _live_stt(sample_rate=24000)
    await service._connect_websocket()

    # 20ms of 24 kHz mono PCM16 (480 samples = 960 bytes) -> 16 kHz (320 samples = 640 bytes)
    pcm_24k = b"\x01\x00" * 480
    frame = InputAudioRawFrame(audio=pcm_24k, sample_rate=24000, num_channels=1)
    await service.process_audio_frame(frame, FrameDirection.DOWNSTREAM)

    binary_frames = [m for m in websocket.sent if isinstance(m, bytes)]
    assert len(binary_frames) == 1
    assert len(binary_frames[0]) == 640

    await service.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    assert json.loads(websocket.sent[-1]) == {"type": "flush"}

    service._session_closed.set()
    await service.stop(EndFrame())
    json_cmds = [json.loads(m) for m in websocket.sent if isinstance(m, str)]
    assert {"type": "stop"} in json_cmds


@pytest.mark.asyncio
async def test_ws_handles_partial_final_summary_and_error_events(monkeypatch):
    """Server JSON events emit InterimTranscriptionFrame, TranscriptionFrame, and ErrorFrame."""
    events = [
        json.dumps({"type": "ready", "session_id": "s-1"}),
        json.dumps(
            {
                "type": "partial",
                "text": "hello wor",
                "stable": "hello",
                "audio_s": 0.4,
                "latency_ms": 24,
            }
        ),
        json.dumps(
            {
                "type": "final",
                "turn_id": 1,
                "text": "hello world",
                "audio_s": 0.8,
                "total_audio_s": 0.8,
                "latency_ms": 38,
            }
        ),
        json.dumps({"type": "usage", "audio_s": 0.8}),
        json.dumps({"type": "session_summary", "total_audio_s": 0.8}),
        json.dumps({"type": "error", "code": 4429, "message": "Rate limit exceeded"}),
    ]
    websocket = _FakeWebsocket(messages=events)
    service = _live_stt()
    service._websocket = websocket
    frames = _record_frames(monkeypatch, service)
    errors: list[tuple[str, ErrorCategory | None]] = []

    async def capture_error(error_msg: str, exception=None, fatal=False, category=None, **kwargs):
        errors.append((error_msg, category))

    monkeypatch.setattr(service, "push_error", capture_error)

    await service._receive_messages()

    interims = [f for f in frames if isinstance(f, InterimTranscriptionFrame)]
    finals = [f for f in frames if isinstance(f, TranscriptionFrame)]
    assert len(interims) == 1
    assert interims[0].text == "hello wor"
    assert interims[0].language == Language.EN
    assert interims[0].result["latency_ms"] == 24

    assert len(finals) == 1
    assert finals[0].text == "hello world"
    assert finals[0].language == Language.EN
    assert finals[0].result["turn_id"] == 1
    assert service._session_closed.is_set()
    assert errors == [("Spero STT error (4429): Rate limit exceeded", ErrorCategory.RATE_LIMIT)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("close_code", "expected_category"),
    [
        (4400, ErrorCategory.INVALID_REQUEST),
        (4401, ErrorCategory.AUTHENTICATION),
        (4402, ErrorCategory.QUOTA),
    ],
)
async def test_ws_permanent_close_codes_stop_reconnecting(
    monkeypatch, close_code, expected_category
):
    """Permanent Spero close codes report classified permanent errors without retrying."""
    close_err = ConnectionClosedError(Close(close_code, "rejected"), None)
    websocket = _FakeWebsocket(close_error=close_err)
    service = _live_stt()
    service._websocket = websocket
    reported: list[tuple[ErrorFrame, bool]] = []

    async def capture_report(error: ErrorFrame, force_treat_as_permanent: bool = False):
        reported.append((error, force_treat_as_permanent))

    monkeypatch.setattr(service, "_report_error", capture_report)

    await service._receive_messages()

    assert len(reported) == 1
    assert reported[0][0].category == expected_category
    assert reported[0][1] is True
    assert str(close_code) in reported[0][0].error


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("close_code", "expected_category"),
    [
        (4429, ErrorCategory.RATE_LIMIT),
        (4503, ErrorCategory.SERVER),
    ],
)
async def test_ws_transient_close_codes_propagate_for_reconnect(
    monkeypatch, close_code, expected_category
):
    """Transient Spero close codes re-raise so WebsocketService reconnects."""
    close_err = ConnectionClosedError(Close(close_code, "busy"), None)
    websocket = _FakeWebsocket(close_error=close_err)
    service = _live_stt()
    service._websocket = websocket

    with pytest.raises(ConnectionClosedError):
        await service._receive_messages()
    assert expected_category is not None


@pytest.mark.asyncio
async def test_ws_handshake_refusal_reports_classified_error(monkeypatch):
    """HTTP 401 handshake refusal pushes AUTHENTICATION error and calls on_connection_error."""
    response = Response(
        401,
        "Unauthorized",
        Headers({"Content-Type": "application/json"}),
        b'{"error":{"message":"Invalid API key"}}',
    )

    async def fail_connect(*args, **kwargs):
        raise InvalidStatus(response)

    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", fail_connect)
    service = _live_stt()
    pushed: list[tuple[str, ErrorCategory | None]] = []
    conn_errors: list[str] = []

    async def capture_error(error_msg: str, exception=None, fatal=False, category=None, **kwargs):
        pushed.append((error_msg, category))

    monkeypatch.setattr(service, "push_error", capture_error)

    @service.event_handler("on_connection_error")
    async def on_conn_err(_svc, msg):
        conn_errors.append(msg)

    await service._connect_websocket()
    await asyncio.sleep(0)

    assert len(pushed) == 1
    assert pushed[0][1] == ErrorCategory.AUTHENTICATION
    assert "Invalid API key" in pushed[0][0]
    assert len(conn_errors) == 1


@pytest.mark.asyncio
async def test_ws_settings_update_requests_reconnect(monkeypatch):
    """Updating STT settings mid-stream triggers a reconnect."""
    websocket = _FakeWebsocket()
    _patch_connect(monkeypatch, websocket)
    service = _live_stt()
    reconnect = AsyncMock()
    monkeypatch.setattr(service, "_request_reconnect", reconnect)

    await service.process_frame(
        STTUpdateSettingsFrame(
            delta=SperoSTTService.Settings(model="odesa-1-mini", smart_format=True)
        ),
        FrameDirection.DOWNSTREAM,
    )

    assert service._settings.model == "odesa-1-mini"
    assert service._settings.smart_format is True
    reconnect.assert_awaited_once()


# --- SperoHttpSTTService (REST Batch STT) ---


@asynccontextmanager
async def _http_stt(client, sample_rate: int = 16000, **kwargs):
    async with aiohttp.ClientSession() as session:
        yield SperoHttpSTTService(
            api_key="test-key",
            aiohttp_session=session,
            base_url=f"{client.make_url('/')!s}v1",
            sample_rate=sample_rate,
            **kwargs,
        )


def _make_stt_app(requests: list, *, status: int = 200, sse: bool = False):
    async def handler(request):
        reader = await request.multipart()
        fields: dict[str, str] = {}
        file_bytes = b""
        async for part in reader:
            if part.name == "file":
                file_bytes = await part.read()
            else:
                fields[part.name] = await part.text()
        requests.append(
            {"headers": dict(request.headers), "fields": fields, "file_bytes": file_bytes}
        )

        if status != 200:
            return web.json_response(
                {"error": {"code": "invalid_api_key", "message": "Bad key"}}, status=status
            )

        if sse:
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            await resp.write(b'data: {"type":"transcript.text.delta","delta":"hello"}\n\n')
            await asyncio.sleep(0.01)
            await resp.write(b'data: {"type":"transcript.text.done","text":"hello world"}\n\n')
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        return web.json_response({"text": "transcribed text", "language": "en"})

    app = web.Application()
    app.router.add_post("/v1/audio/transcriptions", handler)
    return app


@pytest.mark.asyncio
async def test_http_stt_uploads_wav_and_emits_transcription(aiohttp_client):
    """SperoHttpSTTService posts multipart WAV with Spero fields and emits TranscriptionFrame."""
    requests: list = []
    client = await aiohttp_client(_make_stt_app(requests))

    async with _http_stt(
        client,
        zero_data_retention=True,
        settings=SperoHttpSTTService.Settings(
            model="odesa-1-fast",
            language=Language.EN_US,
            smart_format=True,
            transcription_mode="clean",
            prompt="Spero",
            temperature=0.0,
        ),
    ) as stt:
        down_frames, _ = await run_test(
            stt,
            frames_to_send=[
                VADUserStartedSpeakingFrame(),
                InputAudioRawFrame(audio=b"\x00\x01" * 1600, sample_rate=16000, num_channels=1),
                VADUserStoppedSpeakingFrame(),
                SleepFrame(sleep=0.1),
            ],
        )

    finals = [f for f in down_frames if isinstance(f, TranscriptionFrame)]
    assert len(finals) == 1
    assert finals[0].text == "transcribed text"
    assert finals[0].language == Language.EN

    assert len(requests) == 1
    assert requests[0]["headers"]["Authorization"] == "Bearer test-key"
    assert requests[0]["headers"]["X-Data-Retention"] == "zero"
    assert requests[0]["file_bytes"][:4] == b"RIFF"
    assert requests[0]["fields"] == {
        "model": "odesa-1-fast",
        "language": "en",
        "response_format": "json",
        "smart_format": "true",
        "transcription_mode": "clean",
        "prompt": "Spero",
        "temperature": "0.0",
    }


@pytest.mark.asyncio
async def test_http_stt_sse_streaming(aiohttp_client):
    """When stream=True, SperoHttpSTTService emits interim and final frames from SSE."""
    requests: list = []
    client = await aiohttp_client(_make_stt_app(requests, sse=True))

    async with _http_stt(
        client,
        settings=SperoHttpSTTService.Settings(stream=True),
    ) as stt:
        down_frames, _ = await run_test(
            stt,
            frames_to_send=[
                VADUserStartedSpeakingFrame(),
                InputAudioRawFrame(audio=b"\x00\x01" * 1600, sample_rate=16000, num_channels=1),
                VADUserStoppedSpeakingFrame(),
                SleepFrame(sleep=0.1),
            ],
        )

    assert requests[0]["fields"]["stream"] == "true"
    interims = [f for f in down_frames if isinstance(f, InterimTranscriptionFrame)]
    finals = [f for f in down_frames if isinstance(f, TranscriptionFrame)]
    assert [f.text for f in interims] == ["hello"]
    assert [f.text for f in finals] == ["hello world"]


@pytest.mark.asyncio
async def test_http_stt_error_emits_error_frame(aiohttp_client):
    """HTTP error responses yield ErrorFrame with classified ErrorCategory."""
    requests: list = []
    client = await aiohttp_client(_make_stt_app(requests, status=401))

    async with _http_stt(client) as stt:
        _, up_frames = await run_test(
            stt,
            frames_to_send=[
                VADUserStartedSpeakingFrame(),
                InputAudioRawFrame(audio=b"\x00\x01" * 1600, sample_rate=16000, num_channels=1),
                VADUserStoppedSpeakingFrame(),
                SleepFrame(sleep=0.1),
            ],
        )

    errors = [f for f in up_frames if isinstance(f, ErrorFrame)]
    assert len(errors) == 1
    assert errors[0].category == ErrorCategory.AUTHENTICATION
    assert "401" in errors[0].error
