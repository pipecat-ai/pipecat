#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for IcosiaVideoService, IcosiaClient, and IcosiaApi."""

import asyncio
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import MagicMock, patch

import aiohttp
import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

import pipecat.services.icosia.video as icosia_video
from pipecat.audio.utils import create_stream_resampler
from pipecat.clocks.system_clock import SystemClock
from pipecat.frames.frames import (
    AudioRawFrame,
    ErrorFrame,
    ImageRawFrame,
    InterruptionFrame,
    OutputAudioRawFrame,
    OutputImageRawFrame,
    OutputTransportReadyFrame,
    SpeechOutputAudioRawFrame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameProcessorSetup
from pipecat.services.icosia.api import (
    IcosiaApi,
    IcosiaApiError,
    IcosiaLiveKitConfig,
    IcosiaSession,
    IcosiaSessionParams,
    IcosiaSessionReadyInfo,
)
from pipecat.services.icosia.client import (
    ICOSIA_SAMPLE_RATE,
    IcosiaCallbacks,
    IcosiaClient,
)
from pipecat.services.icosia.video import IcosiaVideoService
from pipecat.tests.utils import SleepFrame, WaitUntilFrame, run_test
from pipecat.transports.base_transport import TransportParams
from pipecat.utils.asyncio.task_manager import TaskManager


@dataclass
class FakeIcosiaClient:
    """Test double for ``IcosiaClient`` recording all control and audio calls."""

    callbacks: IcosiaCallbacks | None = None
    started_clips: list[str] = field(default_factory=list)
    sent_audio: list[bytes] = field(default_factory=list)
    ended_clips: list[str] = field(default_factory=list)
    interrupt_count: int = 0
    states: list[str] = field(default_factory=list)
    performs: list[dict[str, Any]] = field(default_factory=list)
    stopped: bool = False
    cleaned_up: bool = False
    is_transport_ready: bool = False
    video_callback: Any = None
    audio_callback: Any = None
    captured_participants: list[str] = field(default_factory=list)
    fail_on_send_audio: Exception | None = None

    @property
    def out_sample_rate(self) -> int:
        return ICOSIA_SAMPLE_RATE

    @property
    def audio(self) -> bytes:
        return b"".join(self.sent_audio)

    async def setup(self, setup: FrameProcessorSetup) -> None:
        pass

    async def cleanup(self) -> None:
        self.cleaned_up = True

    async def stop(self) -> None:
        self.stopped = True

    def transport_ready(self) -> None:
        self.is_transport_ready = True

    async def start_speech(
        self, clip_id: str, *, when: str = "now", text: str | None = None
    ) -> None:
        self.started_clips.append(clip_id)

    async def send_audio(self, pcm_24k_mono_le: bytes) -> None:
        if self.fail_on_send_audio is not None:
            raise self.fail_on_send_audio
        self.sent_audio.append(pcm_24k_mono_le)

    async def end_speech(self, clip_id: str) -> None:
        self.ended_clips.append(clip_id)

    async def interrupt(self, *, mode: str = "hard", fade_ms: int = 120) -> None:
        self.interrupt_count += 1

    async def set_state(
        self, state: str, *, intensity: str | None = None, camera: str | None = None
    ) -> None:
        self.states.append(state)

    async def perform(self, **kwargs: Any) -> None:
        self.performs.append(kwargs)

    async def capture_participant_video(self, participant_id: str, callback: Any) -> None:
        self.captured_participants.append(participant_id)
        self.video_callback = callback

    async def capture_participant_audio(self, participant_id: str, callback: Any) -> None:
        self.audio_callback = callback


def _tone(rate: int, samples: int) -> bytes:
    t = np.arange(samples) / rate
    return (np.sin(2 * np.pi * 220 * t) * 8000).astype(np.int16).tobytes()


async def _resampled(clip: bytes, in_rate: int) -> bytes:
    resampler = create_stream_resampler(clear_after_secs=None)
    return await resampler.resample(clip, in_rate, ICOSIA_SAMPLE_RATE) + await resampler.flush()


async def _run_video_service(
    frames_fn: Any,
) -> tuple[FakeIcosiaClient, list[Any]]:
    client = FakeIcosiaClient()

    def _make_client(**kwargs: Any) -> FakeIcosiaClient:
        client.callbacks = kwargs.get("callbacks")
        return client

    service = IcosiaVideoService(api_key="ik_test_secret", session=MagicMock())
    with patch("pipecat.services.icosia.video.IcosiaClient", side_effect=_make_client):
        down, _ = await run_test(service, frames_to_send=frames_fn(client))
    return client, list(down)


def _until(condition: Any) -> WaitUntilFrame:
    return WaitUntilFrame(condition=condition)


@pytest.mark.asyncio
async def test_pause_in_reply_leaves_no_gap_in_avatar_audio(monkeypatch):
    monkeypatch.setattr(icosia_video, "AVATAR_VAD_STOP_SECS", 1.0)
    clip = _tone(16000, 8000)
    half = len(clip) // 2

    client, _ = await _run_video_service(
        lambda c: [
            TTSAudioRawFrame(clip[:half], 16000, 1),
            SleepFrame(sleep=0.3),
            TTSAudioRawFrame(clip[half:], 16000, 1),
            _until(lambda: bool(c.ended_clips)),
        ]
    )

    assert client.audio == await _resampled(clip, 16000)
    assert len(client.started_clips) == 1
    assert client.ended_clips == client.started_clips


@pytest.mark.asyncio
async def test_tts_stopped_flushes_and_closes_clip_immediately(monkeypatch):
    monkeypatch.setattr(icosia_video, "AVATAR_VAD_STOP_SECS", 60.0)
    clip = _tone(16000, 3200)

    client, _ = await _run_video_service(
        lambda c: [
            TTSAudioRawFrame(clip, 16000, 1),
            TTSStoppedFrame(),
            _until(lambda: bool(c.ended_clips)),
        ]
    )

    assert client.audio == await _resampled(clip, 16000)
    assert len(client.ended_clips) == 1


@pytest.mark.asyncio
async def test_user_interruption_cancels_current_speech_and_resets_resampler(monkeypatch):
    monkeypatch.setattr(icosia_video, "AVATAR_VAD_STOP_SECS", 1.0)
    interrupted = TTSAudioRawFrame(_tone(16000, 8000), 16000, 1)
    reply = _tone(16000, 1600)

    client, _ = await _run_video_service(
        lambda c: [
            interrupted,
            _until(lambda: bool(c.sent_audio)),
            InterruptionFrame(),
            UserStartedSpeakingFrame(),
            _until(lambda: "listening" in c.states),
            UserStoppedSpeakingFrame(),
            _until(lambda: "thinking" in c.states),
            TTSAudioRawFrame(reply, 16000, 1),
            TTSStoppedFrame(),
            _until(lambda: bool(c.ended_clips)),
        ]
    )

    assert client.interrupt_count == 1
    assert client.states == ["listening", "thinking"]
    assert len(client.started_clips) == 2
    assert len(client.ended_clips) == 1


@pytest.mark.asyncio
async def test_user_started_speaking_without_interruption_frame_does_not_interrupt(monkeypatch):
    monkeypatch.setattr(icosia_video, "AVATAR_VAD_STOP_SECS", 60.0)
    clip = _tone(16000, 4000)

    client, _ = await _run_video_service(
        lambda c: [
            TTSAudioRawFrame(clip, 16000, 1),
            _until(lambda: bool(c.sent_audio)),
            UserStartedSpeakingFrame(),
            _until(lambda: "listening" in c.states),
            TTSStoppedFrame(),
            _until(lambda: bool(c.ended_clips)),
        ]
    )

    assert client.interrupt_count == 0
    assert client.states == ["listening"]
    assert client.audio == await _resampled(clip, 16000)
    assert len(client.ended_clips) == 1


@pytest.mark.asyncio
async def test_end_frame_drains_queued_speech_before_teardown(monkeypatch):
    monkeypatch.setattr(icosia_video, "AVATAR_VAD_STOP_SECS", 60.0)
    clip = _tone(16000, 3200)

    client, _ = await _run_video_service(
        lambda c: [
            TTSAudioRawFrame(clip, 16000, 1),
            TTSStoppedFrame(),
        ]
    )

    assert client.audio == await _resampled(clip, 16000)
    assert len(client.started_clips) == 1
    assert client.ended_clips == client.started_clips
    assert client.stopped


@pytest.mark.asyncio
async def test_sender_failure_pushes_error_and_clears_send_task(monkeypatch):
    monkeypatch.setattr(icosia_video, "AVATAR_VAD_STOP_SECS", 60.0)
    client = FakeIcosiaClient(fail_on_send_audio=ConnectionError("ws broken"))

    def _make_client(**kwargs: Any) -> FakeIcosiaClient:
        client.callbacks = kwargs.get("callbacks")
        return client

    service = IcosiaVideoService(api_key="ik_test_secret", session=MagicMock())
    with patch("pipecat.services.icosia.video.IcosiaClient", side_effect=_make_client):
        _, up = await run_test(
            service,
            frames_to_send=[
                TTSAudioRawFrame(_tone(ICOSIA_SAMPLE_RATE, 2400), ICOSIA_SAMPLE_RATE, 1),
                _until(lambda: service._send_task is None),
            ],
        )

    assert service._send_task is None
    assert any(isinstance(f, ErrorFrame) and "ws broken" in f.error for f in up)


@pytest.mark.asyncio
async def test_only_configured_avatar_participant_is_bound():
    client = FakeIcosiaClient()

    def _make_client(**kwargs: Any) -> FakeIcosiaClient:
        client.callbacks = kwargs.get("callbacks")
        return client

    service = IcosiaVideoService(
        api_key="ik_test_secret",
        session=MagicMock(),
        session_params=IcosiaSessionParams(
            livekit_config=IcosiaLiveKitConfig(
                url="wss://lk.example.com",
                publisher_token="pub_tok",
                avatar_identity="expected-avatar",
            )
        ),
    )
    done = asyncio.Event()

    async def _drive() -> None:
        while client.callbacks is None:
            await asyncio.sleep(0.01)
        await client.callbacks.on_participant_connected("other-user")
        assert client.captured_participants == []
        await client.callbacks.on_participant_connected("expected-avatar")
        assert client.captured_participants == ["expected-avatar"]
        await client.callbacks.on_participant_disconnected("expected-avatar")
        await client.callbacks.on_participant_connected("expected-avatar")
        assert client.captured_participants == ["expected-avatar", "expected-avatar"]
        done.set()

    driver = asyncio.create_task(_drive())
    try:
        with patch("pipecat.services.icosia.video.IcosiaClient", side_effect=_make_client):
            await run_test(service, frames_to_send=[_until(lambda: done.is_set())])
    finally:
        await driver


@pytest.mark.asyncio
async def test_interruption_frame_triggers_client_interrupt():
    client, _ = await _run_video_service(
        lambda c: [
            InterruptionFrame(),
            _until(lambda: c.interrupt_count == 1),
        ]
    )
    assert client.interrupt_count == 1
    assert client.states == []


@pytest.mark.asyncio
@pytest.mark.parametrize("frame_type", [TTSAudioRawFrame, SpeechOutputAudioRawFrame])
async def test_bot_voice_reaches_icosia_instead_of_downstream(frame_type):
    clip = _tone(ICOSIA_SAMPLE_RATE, 4800)

    client, down = await _run_video_service(
        lambda c: [
            frame_type(clip, ICOSIA_SAMPLE_RATE, 1),
            TTSStoppedFrame(),
            _until(lambda: bool(c.ended_clips)),
        ]
    )

    assert client.audio == await _resampled(clip, ICOSIA_SAMPLE_RATE)
    assert not [f for f in down if isinstance(f, OutputAudioRawFrame)]


@pytest.mark.asyncio
async def test_participant_video_and_audio_callbacks_emit_output_frames():
    emitted_video = ImageRawFrame(image=b"\x00\x01\x02" * 4, size=(2, 2), format="RGB")
    emitted_audio = AudioRawFrame(audio=b"\x00\x00" * 480, sample_rate=48000, num_channels=1)

    client = FakeIcosiaClient()

    def _make_client(**kwargs: Any) -> FakeIcosiaClient:
        client.callbacks = kwargs.get("callbacks")
        return client

    service = IcosiaVideoService(api_key="ik_test_secret", session=MagicMock())
    callbacks_done = asyncio.Event()

    async def _drive_callbacks() -> None:
        while not client.is_transport_ready or client.callbacks is None:
            await asyncio.sleep(0.01)
        await client.callbacks.on_participant_connected("ico-avatar")
        assert client.video_callback is not None
        assert client.audio_callback is not None
        await client.video_callback(emitted_video)
        await client.audio_callback(emitted_audio)
        callbacks_done.set()

    driver = asyncio.create_task(_drive_callbacks())
    try:
        with patch("pipecat.services.icosia.video.IcosiaClient", side_effect=_make_client):
            down, _ = await run_test(
                service,
                frames_to_send=[
                    OutputTransportReadyFrame(),
                    _until(lambda: callbacks_done.is_set()),
                    SleepFrame(sleep=0.05),
                ],
            )
    finally:
        await driver

    assert client.is_transport_ready
    assert client.stopped
    assert client.cleaned_up
    assert any(isinstance(f, OutputImageRawFrame) and f.size == (2, 2) for f in down)
    assert any(isinstance(f, SpeechOutputAudioRawFrame) and f.sample_rate == 48000 for f in down)


@pytest.mark.asyncio
async def test_secrets_are_not_exposed_in_model_repr():
    lk = IcosiaLiveKitConfig(
        url="wss://lk.example.com",
        room_name="room-1",
        api_key="lk_key_secret_val",
        api_secret="lk_secret_val",
        publisher_token="pub_tok_secret",
        subscriber_token="sub_tok_secret",
    )
    lk_repr = repr(lk)
    assert "lk_key_secret_val" not in lk_repr
    assert "lk_secret_val" not in lk_repr
    assert "pub_tok_secret" not in lk_repr
    assert "sub_tok_secret" not in lk_repr

    sess = IcosiaSession(
        id="sess_123",
        state="live",
        stream_token="ist_super_secret",
        play_url="https://cdn.example.com/live.flv?txSecret=abc",
    )
    sess_repr = repr(sess)
    assert "ist_super_secret" not in sess_repr
    assert "txSecret=abc" not in sess_repr


@pytest.mark.asyncio
async def test_api_empty_key_raises_value_error():
    async with aiohttp.ClientSession() as http:
        with pytest.raises(ValueError, match="Missing ICOSIA API key"):
            IcosiaApi("   ", session=http)


@pytest.mark.asyncio
async def test_session_ready_info_parses_dimensions():
    info = IcosiaSessionReadyInfo.from_event(
        {
            "event": "session.ready",
            "avatar": "av_test",
            "resolution": "720x1280",
            "output": [1280, 720],
            "fps": 25,
            "cut_insert": True,
        }
    )
    assert info.avatar == "av_test"
    assert info.resolution == (720, 1280)
    assert info.output == (1280, 720)
    assert info.fps == 25
    assert info.cut_insert is True


@pytest.mark.asyncio
async def test_mock_icosia_server_full_session_lifecycle():
    """End-to-end test of IcosiaClient against a local mock ICOSIA REST + WS server."""
    expected_key = "ik_test_mock_key_123"
    received_events: list[dict[str, Any]] = []
    received_audio = bytearray()
    deleted_sessions: list[str] = []
    keepalives: list[str] = []
    get_session_calls = 0

    def _authorized(request: web.Request) -> bool:
        return request.headers.get("Authorization") == f"Bearer {expected_key}"

    async def handle_avatars(request: web.Request) -> web.Response:
        if not _authorized(request):
            return web.json_response(
                {"error": {"code": "unauthorized", "message": "Invalid key"}}, status=401
            )
        return web.json_response(
            {
                "avatars": [
                    {"id": "av_preparing", "status": "preparing"},
                    {"id": "av_ready_01", "status": "ready"},
                ]
            }
        )

    async def handle_create_session(request: web.Request) -> web.Response:
        if not _authorized(request):
            return web.json_response({"error": {"code": "unauthorized"}}, status=401)
        assert request.headers.get("Idempotency-Key")
        return web.json_response({"id": "sess_mock_1", "state": "queued", "quality": "720p"})

    async def handle_get_session(request: web.Request) -> web.Response:
        nonlocal get_session_calls
        get_session_calls += 1
        state = "queued" if get_session_calls == 1 else "starting"
        return web.json_response({"id": request.match_info["id"], "state": state})

    async def handle_keepalive(request: web.Request) -> web.Response:
        keepalives.append(request.match_info["id"])
        return web.json_response({"ok": True})

    async def handle_delete_session(request: web.Request) -> web.Response:
        deleted_sessions.append(request.match_info["id"])
        return web.json_response({"id": request.match_info["id"], "state": "ended"})

    async def handle_control_ws(request: web.Request) -> web.WebSocketResponse:
        assert _authorized(request)
        ws = web.WebSocketResponse(protocols=("icosia.v1",))
        await ws.prepare(request)
        async for msg in ws:
            if msg.type == aiohttp.WSMsgType.TEXT:
                ev = msg.json()
                received_events.append(ev)
                if ev.get("event") == "session.start":
                    refs = ev.get("references") or []
                    avatar = refs[0].get("asset") if refs else "av_ready_01"
                    await ws.send_json(
                        {
                            "event": "session.ready",
                            "avatar": avatar,
                            "resolution": "720x1280",
                            "output": "720x1280",
                            "fps": 25,
                            "cut_insert": True,
                        }
                    )
                elif ev.get("event") == "session.end":
                    break
            elif msg.type == aiohttp.WSMsgType.BINARY:
                received_audio.extend(msg.data)
        await ws.close()
        return ws

    app = web.Application()
    app.router.add_get("/v1/avatars", handle_avatars)
    app.router.add_post("/v1/sessions", handle_create_session)
    app.router.add_get("/v1/sessions/{id}", handle_get_session)
    app.router.add_post("/v1/sessions/{id}/keepalive", handle_keepalive)
    app.router.add_delete("/v1/sessions/{id}", handle_delete_session)
    app.router.add_get("/v1/sessions/{id}/control", handle_control_ws)

    server = TestServer(app)
    await server.start_server()
    base_url = str(server.make_url("")).rstrip("/")

    connected = asyncio.Event()

    async def on_connected() -> None:
        connected.set()

    async def on_noop(_pid: str) -> None:
        pass

    task_manager = TaskManager(loop=asyncio.get_running_loop())

    try:
        async with aiohttp.ClientSession() as http:
            client = IcosiaClient(
                api_key=expected_key,
                session=http,
                params=TransportParams(
                    audio_in_sample_rate=48000,
                    audio_out_sample_rate=ICOSIA_SAMPLE_RATE,
                ),
                session_params=IcosiaSessionParams(
                    quality="720p",
                    aspect_ratio="16:9",
                ),
                callbacks=IcosiaCallbacks(
                    on_connected=on_connected,
                    on_participant_connected=on_noop,
                    on_participant_disconnected=on_noop,
                ),
                base_url=base_url,
                keepalive_interval_s=0.05,
            )

            await client.setup(
                FrameProcessorSetup(
                    clock=SystemClock(),
                    task_manager=task_manager,
                    pipeline_worker=MagicMock(),
                )
            )
            await asyncio.wait_for(connected.wait(), timeout=5.0)

            assert client.session_id == "sess_mock_1"
            assert client.ready_info is not None
            assert client.ready_info.avatar == "av_ready_01"

            pcm = _tone(ICOSIA_SAMPLE_RATE, 2400)
            await client.start_speech("clip-1")
            await client.send_audio(pcm)
            await client.end_speech("clip-1")
            await client.interrupt()
            await client.set_state("listening")
            await client.perform(presets=["wave"])

            await asyncio.sleep(0.1)
            await client.stop()
            await client.cleanup()

            # Verify API error handling does not leak the API key
            bad_api = IcosiaApi("ik_wrong_key", session=http, base_url=base_url, max_retries=0)
            with pytest.raises(IcosiaApiError) as exc_info:
                await bad_api.list_avatars()
            assert exc_info.value.status == 401
            assert exc_info.value.code == "unauthorized"
            assert "ik_wrong_key" not in str(exc_info.value)
    finally:
        await server.close()

    event_names = [e.get("event") for e in received_events]
    assert "session.start" in event_names
    assert "drive.speech.audio.start" in event_names
    assert "drive.speech.audio.end" in event_names
    assert "intervene.interrupt" in event_names
    assert "intervene.state" in event_names
    assert "intervene.perform" in event_names
    assert "session.end" in event_names
    assert bytes(received_audio) == pcm
    assert deleted_sessions == ["sess_mock_1"]
    assert "sess_mock_1" in keepalives


@pytest.mark.asyncio
async def test_unexpected_ws_closure_after_ready_notifies_on_disconnected():
    """Verify unexpected WS closure after session.ready triggers on_disconnected."""
    server_ws: list[web.WebSocketResponse] = []

    async def handle_create_session(_request: web.Request) -> web.Response:
        return web.json_response({"id": "sess_drop", "state": "starting"})

    async def handle_delete_session(request: web.Request) -> web.Response:
        return web.json_response({"id": request.match_info["id"], "state": "ended"})

    async def handle_control_ws(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(protocols=("icosia.v1",))
        await ws.prepare(request)
        server_ws.append(ws)
        async for msg in ws:
            if msg.type == aiohttp.WSMsgType.TEXT:
                ev = msg.json()
                if ev.get("event") == "session.start":
                    await ws.send_json({"event": "session.ready", "avatar": "av_1"})
        return ws

    app = web.Application()
    app.router.add_post("/v1/sessions", handle_create_session)
    app.router.add_delete("/v1/sessions/{id}", handle_delete_session)
    app.router.add_get("/v1/sessions/{id}/control", handle_control_ws)

    server = TestServer(app)
    await server.start_server()
    base_url = str(server.make_url("")).rstrip("/")
    disconnected_reasons: list[str] = []
    disconnected_ev = asyncio.Event()

    async def on_connected() -> None:
        pass

    async def on_noop(_pid: str) -> None:
        pass

    async def on_disconnected(reason: str) -> None:
        disconnected_reasons.append(reason)
        disconnected_ev.set()

    task_manager = TaskManager(loop=asyncio.get_running_loop())
    try:
        async with aiohttp.ClientSession() as http:
            client = IcosiaClient(
                api_key="ik_test_key",
                session=http,
                params=TransportParams(
                    audio_in_sample_rate=48000,
                    audio_out_sample_rate=ICOSIA_SAMPLE_RATE,
                ),
                session_params=IcosiaSessionParams(avatar_id="av_1"),
                callbacks=IcosiaCallbacks(
                    on_connected=on_connected,
                    on_participant_connected=on_noop,
                    on_participant_disconnected=on_noop,
                    on_disconnected=on_disconnected,
                ),
                base_url=base_url,
                keepalive_interval_s=0,
            )
            await client.setup(
                FrameProcessorSetup(
                    clock=SystemClock(),
                    task_manager=task_manager,
                    pipeline_worker=MagicMock(),
                )
            )
            await server_ws[0].close(code=1011, message=b"server crash")
            await asyncio.wait_for(disconnected_ev.wait(), timeout=5.0)
            assert disconnected_reasons

            with pytest.raises(ConnectionError):
                await client.send_audio(_tone(ICOSIA_SAMPLE_RATE, 240))

            await client.cleanup()
    finally:
        await server.close()


@pytest.mark.asyncio
async def test_teardown_retains_session_on_delete_failure_and_allows_retry():
    """If DELETE /v1/sessions/{id} fails, retain session_id and expose the error for retry."""
    delete_attempts = 0

    async def handle_create_session(_request: web.Request) -> web.Response:
        return web.json_response({"id": "sess_retry", "state": "starting"})

    async def handle_delete_session(request: web.Request) -> web.Response:
        nonlocal delete_attempts
        delete_attempts += 1
        if delete_attempts == 1:
            return web.json_response(
                {"error": {"code": "internal", "message": "transient error"}}, status=500
            )
        return web.json_response({"id": request.match_info["id"], "state": "ended"})

    async def handle_control_ws(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(protocols=("icosia.v1",))
        await ws.prepare(request)
        async for msg in ws:
            if msg.type == aiohttp.WSMsgType.TEXT and msg.json().get("event") == "session.start":
                await ws.send_json({"event": "session.ready", "avatar": "av_1"})
            elif msg.type == aiohttp.WSMsgType.TEXT and msg.json().get("event") == "session.end":
                break
        await ws.close()
        return ws

    app = web.Application()
    app.router.add_post("/v1/sessions", handle_create_session)
    app.router.add_delete("/v1/sessions/{id}", handle_delete_session)
    app.router.add_get("/v1/sessions/{id}/control", handle_control_ws)

    server = TestServer(app)
    await server.start_server()
    base_url = str(server.make_url("")).rstrip("/")
    task_manager = TaskManager(loop=asyncio.get_running_loop())

    async def on_connected() -> None:
        pass

    async def on_noop(_pid: str) -> None:
        pass

    try:
        async with aiohttp.ClientSession() as http:
            client = IcosiaClient(
                api_key="ik_test_key",
                session=http,
                params=TransportParams(
                    audio_in_sample_rate=48000,
                    audio_out_sample_rate=ICOSIA_SAMPLE_RATE,
                ),
                session_params=IcosiaSessionParams(avatar_id="av_1"),
                callbacks=IcosiaCallbacks(
                    on_connected=on_connected,
                    on_participant_connected=on_noop,
                    on_participant_disconnected=on_noop,
                ),
                base_url=base_url,
                keepalive_interval_s=0,
            )
            await client.setup(
                FrameProcessorSetup(
                    clock=SystemClock(),
                    task_manager=task_manager,
                    pipeline_worker=MagicMock(),
                )
            )
            with pytest.raises(IcosiaApiError):
                await client.stop()
            assert client.session_id == "sess_retry"

            await client.cleanup()
            assert client.session_id is None
            assert delete_attempts == 2
    finally:
        await server.close()


@pytest.mark.asyncio
async def test_setup_cancellation_releases_session():
    """Cancelling setup() after session creation tears down the REST session."""
    deleted_sessions: list[str] = []
    ws_connected = asyncio.Event()

    async def handle_create_session(_request: web.Request) -> web.Response:
        return web.json_response({"id": "sess_cancel", "state": "starting"})

    async def handle_delete_session(request: web.Request) -> web.Response:
        deleted_sessions.append(request.match_info["id"])
        return web.json_response({"id": request.match_info["id"], "state": "ended"})

    async def handle_control_ws(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(protocols=("icosia.v1",))
        await ws.prepare(request)
        ws_connected.set()
        async for _ in ws:
            pass
        return ws

    app = web.Application()
    app.router.add_post("/v1/sessions", handle_create_session)
    app.router.add_delete("/v1/sessions/{id}", handle_delete_session)
    app.router.add_get("/v1/sessions/{id}/control", handle_control_ws)

    server = TestServer(app)
    await server.start_server()
    base_url = str(server.make_url("")).rstrip("/")
    task_manager = TaskManager(loop=asyncio.get_running_loop())

    async def on_connected() -> None:
        pass

    async def on_noop(_pid: str) -> None:
        pass

    try:
        async with aiohttp.ClientSession() as http:
            client = IcosiaClient(
                api_key="ik_test_key",
                session=http,
                params=TransportParams(
                    audio_in_sample_rate=48000,
                    audio_out_sample_rate=ICOSIA_SAMPLE_RATE,
                ),
                session_params=IcosiaSessionParams(avatar_id="av_1"),
                callbacks=IcosiaCallbacks(
                    on_connected=on_connected,
                    on_participant_connected=on_noop,
                    on_participant_disconnected=on_noop,
                ),
                base_url=base_url,
                keepalive_interval_s=0,
            )
            setup_task = asyncio.create_task(
                client.setup(
                    FrameProcessorSetup(
                        clock=SystemClock(),
                        task_manager=task_manager,
                        pipeline_worker=MagicMock(),
                    )
                )
            )
            await asyncio.wait_for(ws_connected.wait(), timeout=5.0)
            setup_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await setup_task

            assert client.session_id is None
            assert deleted_sessions == ["sess_cancel"]
    finally:
        await server.close()


@pytest.mark.asyncio
async def test_drain_handles_sender_cancellation_without_skipping_stop():
    """If an interruption cancels _send_task during drain, client.stop() still runs."""
    client = FakeIcosiaClient()

    def _make_client(**kwargs: Any) -> FakeIcosiaClient:
        client.callbacks = kwargs.get("callbacks")
        return client

    service = IcosiaVideoService(api_key="ik_test_secret", session=MagicMock())
    task_manager = TaskManager(loop=asyncio.get_running_loop())
    with patch("pipecat.services.icosia.video.IcosiaClient", side_effect=_make_client):
        await service.setup(
            FrameProcessorSetup(
                clock=SystemClock(),
                task_manager=task_manager,
                pipeline_worker=MagicMock(),
            )
        )
        blocker = asyncio.Event()

        async def _slow_send() -> None:
            await blocker.wait()

        service._send_task = service.create_task(_slow_send())

        drain_task = asyncio.create_task(service._drain_and_teardown())
        await asyncio.sleep(0.01)
        await service._handle_interruption()
        await drain_task

    assert client.stopped
    assert service._send_task is None


@pytest.mark.asyncio
async def test_drain_times_out_stalled_sender_and_still_stops_client(monkeypatch):
    """If the sender stalls during graceful shutdown, drain times out and stops the client."""
    monkeypatch.setattr(icosia_video, "DRAIN_TIMEOUT_SECS", 0.05)
    client = FakeIcosiaClient()

    def _make_client(**kwargs: Any) -> FakeIcosiaClient:
        client.callbacks = kwargs.get("callbacks")
        return client

    service = IcosiaVideoService(api_key="ik_test_secret", session=MagicMock())
    task_manager = TaskManager(loop=asyncio.get_running_loop())
    with patch("pipecat.services.icosia.video.IcosiaClient", side_effect=_make_client):
        await service.setup(
            FrameProcessorSetup(
                clock=SystemClock(),
                task_manager=task_manager,
                pipeline_worker=MagicMock(),
            )
        )

        async def _stalled_send() -> None:
            await asyncio.Event().wait()

        service._send_task = service.create_task(_stalled_send())
        await service._drain_and_teardown()

    assert client.stopped
    assert service._send_task is None


def test_build_livekit_tokens_does_not_mint_mismatched_subscriber_room():
    """Do not mint a random-room subscriber token when publisher_token is given without room_name."""

    async def _noop(*_args: Any) -> None:
        pass

    client = IcosiaClient(
        api_key="ik_test_key",
        session=MagicMock(),
        params=TransportParams(),
        callbacks=IcosiaCallbacks(
            on_connected=_noop,
            on_participant_connected=_noop,
            on_participant_disconnected=_noop,
        ),
    )
    cfg = IcosiaLiveKitConfig(
        url="wss://lk.example.com",
        publisher_token="pub_tok_room_a",
        api_key="lk_key",
        api_secret="lk_secret",
    )
    pub, sub = client._build_livekit_tokens(cfg)
    assert pub == "pub_tok_room_a"
    assert sub is None
