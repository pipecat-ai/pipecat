#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import base64
import json
import time
from contextlib import asynccontextmanager
from urllib.parse import parse_qs, urlparse

import pytest
from websockets.protocol import State

from pipecat.frames.frames import (
    ErrorFrame,
    MetricsFrame,
    StartFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    TTSUpdateSettingsFrame,
)
from pipecat.metrics.metrics import TTSUsageMetricsData
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.sarvam.tts import SarvamHttpTTSService, SarvamTTSService
from pipecat.services.settings import TTSSettings
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup

V4_FLASH = "bulbul:v4-flash"


class _FakeWebsocket:
    """A Sarvam connection: records what the service sends and answers each
    text message with ``reply_to_text``, if set."""

    def __init__(self, url: str, reply_to_text: str | None):
        self.url = url
        self.state = State.OPEN
        self.sent: list[dict] = []
        self._reply_to_text = reply_to_text
        self._replies: asyncio.Queue[str | None] = asyncio.Queue()

    @property
    def model(self) -> str:
        return parse_qs(urlparse(self.url).query)["model"][0]

    @property
    def configs(self) -> list[dict]:
        return [m["data"] for m in self.sent if m["type"] == "config"]

    async def send(self, message: str):
        self.sent.append(json.loads(message))
        if self._reply_to_text and self.sent[-1]["type"] == "text":
            self._replies.put_nowait(self._reply_to_text)

    def queue_replies(self, replies: list[str]):
        for reply in replies:
            self._replies.put_nowait(reply)

    async def ping(self):
        pass

    async def close(self):
        self.state = State.CLOSED
        self._replies.put_nowait(None)

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        reply = await self._replies.get()
        if reply is None:
            raise StopAsyncIteration
        return reply


class _FakeSarvam:
    """Stands in for ``websocket_connect``, opening fake Sarvam connections."""

    def __init__(self, reply_to_text: str | None = None):
        self.reply_to_text = reply_to_text
        self.connections: list[_FakeWebsocket] = []

    async def connect(self, url, **kwargs):
        websocket = _FakeWebsocket(url, self.reply_to_text)
        self.connections.append(websocket)
        return websocket

    @property
    def config(self) -> dict:
        """The last config the service sent."""
        configs = self.connections[-1].configs
        assert configs, "no config message was sent"
        return configs[-1]


@pytest.fixture
def sarvam(monkeypatch) -> _FakeSarvam:
    fake = _FakeSarvam()
    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", fake.connect)
    return fake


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


class _Passthrough(FrameProcessor):
    """Passes frames on, so the service under test has neighbours."""

    def __init__(self):
        super().__init__(enable_direct_mode=True)

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)


@asynccontextmanager
async def _running(service: FrameProcessor):
    """Set up and start ``service`` in an output at a rate no Sarvam model defaults to."""
    manager = TaskManager()
    setup = frame_processor_setup(manager, audio_out_sample_rate=16000)
    before, after = _Passthrough(), _Passthrough()
    before.link(service)
    service.link(after)
    processors = [before, service, after]
    for processor in processors:
        await processor.setup(setup)
    await service.process_frame(StartFrame(), FrameDirection.DOWNSTREAM)
    try:
        yield
    finally:
        for processor in processors:
            await processor.cleanup()
        for task in list(manager.current_tasks()):
            await manager.cancel_task(task)


async def _update(service: FrameProcessor, delta: TTSSettings):
    await service.process_frame(TTSUpdateSettingsFrame(delta=delta), FrameDirection.DOWNSTREAM)


def _settings(service: SarvamHttpTTSService) -> SarvamHttpTTSService.Settings:
    settings = service.settings
    assert isinstance(settings, SarvamHttpTTSService.Settings)
    return settings


def _service(**settings_kwargs) -> SarvamTTSService:
    settings_kwargs.setdefault("model", V4_FLASH)
    return SarvamTTSService(
        api_key="test-key", settings=SarvamTTSService.Settings(**settings_kwargs)
    )


def _http_service(session: _FakeSession, **settings_kwargs) -> SarvamHttpTTSService:
    settings_kwargs.setdefault("model", V4_FLASH)
    return SarvamHttpTTSService(
        api_key="test-key",
        aiohttp_session=session,  # type: ignore[arg-type]
        settings=SarvamHttpTTSService.Settings(**settings_kwargs),
    )


async def _synthesize(service: SarvamHttpTTSService, session: _FakeSession) -> dict:
    """Synthesize on a set-up service and return the payload it posted."""
    async for _ in service.run_tts("hello", "ctx"):
        pass
    return session.payloads[-1]


@pytest.mark.asyncio
async def test_websocket_service_defaults_to_v4_flash(sarvam):
    service = SarvamTTSService(api_key="test-key")

    async with _running(service):
        pass

    assert _settings(service).model == V4_FLASH
    assert sarvam.connections[0].model == V4_FLASH
    assert _settings(service).voice == "shubh_en_narration_gentle"


def test_http_service_defaults_to_v4_flash():
    service = SarvamHttpTTSService(api_key="test-key", aiohttp_session=_FakeSession())  # type: ignore[arg-type]

    assert _settings(service).model == V4_FLASH
    assert _settings(service).voice == "shubh_en_narration_gentle"


def test_bulbul_v3_keeps_its_own_default_voice():
    service = SarvamTTSService(
        api_key="test-key", settings=SarvamTTSService.Settings(model="bulbul:v3")
    )

    assert _settings(service).voice == "shubh"


@pytest.fixture
def warnings():
    """Collect loguru warnings."""
    from loguru import logger

    messages = []
    handler_id = logger.add(messages.append, level="WARNING", format="{message}")
    yield messages
    logger.remove(handler_id)


def _http(session: _FakeSession, **kwargs) -> SarvamHttpTTSService:
    return SarvamHttpTTSService(api_key="test-key", aiohttp_session=session, **kwargs)  # type: ignore[arg-type]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "build",
    [
        # As `pipecat init` generates it: `voice=os.getenv("SARVAM_VOICE_ID")`, no model.
        lambda session: SarvamTTSService(
            api_key="test-key", settings=SarvamTTSService.Settings(voice="priya")
        ),
        lambda session: _http(session, settings=SarvamHttpTTSService.Settings(voice="priya")),
        lambda session: SarvamTTSService(api_key="test-key", voice_id="priya"),
        lambda session: _http(session, voice_id="priya"),
    ],
    ids=["websocket", "http", "websocket-voice_id", "http-voice_id"],
)
async def test_a_v3_voice_without_a_model_stays_on_v3(build, sarvam, warnings):
    """v4-flash refuses every v3 voice, so the old default model is kept."""
    session = _FakeSession()
    service = build(session)

    async with _running(service):
        if isinstance(service, SarvamTTSService):
            assert sarvam.connections[0].model == "bulbul:v3"
            request = sarvam.config
        else:
            request = await _synthesize(service, session)

    assert _settings(service).model == "bulbul:v3"
    assert _settings(service).voice == "priya"
    assert request["model"] == "bulbul:v3"
    assert request["speaker"] == "priya"
    assert service.sample_rate == 24000
    assert int(request["speech_sample_rate"]) == 24000
    assert any("'priya'" in m and 'model="bulbul:v3"' in m for m in warnings)


@pytest.mark.parametrize(
    "build",
    [
        lambda: SarvamTTSService(
            api_key="test-key", settings=SarvamTTSService.Settings(model=V4_FLASH, voice="priya")
        ),
        lambda: _http(
            _FakeSession(), settings=SarvamHttpTTSService.Settings(model=V4_FLASH, voice="priya")
        ),
        lambda: SarvamTTSService(api_key="test-key", model=V4_FLASH, voice_id="priya"),
    ],
    ids=["websocket", "http", "websocket-deprecated-model"],
)
def test_an_explicit_model_with_a_v3_voice_is_left_alone(build, warnings):
    service = build()

    assert _settings(service).model == V4_FLASH
    assert _settings(service).voice == "priya"
    assert not any("bulbul:v3 voice" in m for m in warnings)


@pytest.mark.asyncio
async def test_a_v4_flash_voice_without_a_model_uses_v4_flash(sarvam, warnings):
    service = SarvamTTSService(
        api_key="test-key", settings=SarvamTTSService.Settings(voice="ritu_hi_edtech")
    )

    async with _running(service):
        pass

    assert _settings(service).model == V4_FLASH
    assert sarvam.connections[0].model == V4_FLASH
    assert not any("bulbul:v3 voice" in m for m in warnings)


@pytest.mark.asyncio
async def test_a_runtime_v3_voice_on_v4_flash_is_left_to_the_api(sarvam, warnings):
    """Sarvam rejects the voice with a 400 that names it, so Pipecat neither switches nor warns."""
    service = _service()

    async with _running(service):
        await _update(service, SarvamTTSService.Settings(voice="priya"))

    assert _settings(service).model == V4_FLASH
    assert len(sarvam.connections) == 1
    assert sarvam.config["speaker"] == "priya"
    assert not any("bulbul:v3 voice" in m for m in warnings)


@pytest.mark.asyncio
async def test_v4_flash_defaults(sarvam):
    """The service has to land on the same speaker and rate the API defaults to."""
    service = _service()

    async with _running(service):
        pass

    assert _settings(service).voice == "shubh_en_narration_gentle"
    assert service.sample_rate == 24000
    assert sarvam.config["speech_sample_rate"] == "24000"
    assert _settings(service).enable_preprocessing is True


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["bulbul:v3", V4_FLASH])
async def test_both_models_send_every_voice_control(model, sarvam):
    """Sarvam takes pace, pitch, loudness and temperature on v3 and v4-flash alike."""
    service = _service(model=model, voice=None, pitch=0.3, loudness=1.5, pace=1.2, temperature=0.9)

    async with _running(service):
        pass

    config = sarvam.config
    assert config["pitch"] == 0.3
    assert config["loudness"] == 1.5
    assert config["pace"] == 1.2
    assert config["temperature"] == 0.9


@pytest.mark.asyncio
async def test_a_runtime_temperature_update_reaches_v4_flash(sarvam):
    service = _service()

    async with _running(service):
        await _update(service, SarvamTTSService.Settings(temperature=0.9))

    assert sarvam.config["temperature"] == 0.9


def test_v4_flash_clamps_pace_to_its_own_range():
    service = _service(pace=2.5)

    assert _settings(service).pace == 2.0


@pytest.mark.asyncio
async def test_switching_to_v4_flash_reconnects_with_its_capabilities(sarvam):
    """The model is pinned on the URL, so the switch needs a new connection."""
    service = _service(model="bulbul:v3", voice=None)

    async with _running(service):
        await _update(service, SarvamTTSService.Settings(model=V4_FLASH, pitch=0.3))

    first, second = sarvam.connections
    assert first.state is State.CLOSED
    assert second.model == V4_FLASH
    assert sarvam.config["model"] == V4_FLASH
    assert sarvam.config["pitch"] == 0.3
    # bulbul:v4-flash rejects the v3 default, so the voice moves with the model.
    assert _settings(service).voice == "shubh_en_narration_gentle"
    assert sarvam.config["speaker"] == "shubh_en_narration_gentle"


@pytest.mark.asyncio
async def test_a_voice_switched_with_the_model_is_kept(sarvam):
    service = _service(model="bulbul:v3", voice=None)

    async with _running(service):
        await _update(service, SarvamTTSService.Settings(model=V4_FLASH, voice="ritu_hi_edtech"))

    assert _settings(service).voice == "ritu_hi_edtech"
    assert sarvam.config["speaker"] == "ritu_hi_edtech"


@pytest.mark.asyncio
async def test_an_unsupported_model_update_is_ignored(sarvam):
    service = _service(model="bulbul:v3", voice=None)

    async with _running(service):
        await _update(service, SarvamTTSService.Settings(model="bulbul:v9"))

    assert _settings(service).model == "bulbul:v3"
    assert len(sarvam.connections) == 1
    assert sarvam.connections[0].model == "bulbul:v3"
    # Nothing changed, so no new config is sent.
    assert len(sarvam.connections[0].configs) == 1


@pytest.mark.asyncio
async def test_http_payload_carries_every_voice_control():
    session = _FakeSession()
    service = _http_service(session, pitch=0.3, loudness=1.5, temperature=0.9)

    async with _running(service):
        payload = await _synthesize(service, session)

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

    async with _running(service):
        await _update(
            service, SarvamHttpTTSService.Settings(model=V4_FLASH, pitch=0.3, loudness=1.5)
        )
        payload = await _synthesize(service, session)

    assert payload["model"] == V4_FLASH
    assert payload["speaker"] == "shubh_en_narration_gentle"
    assert payload["pitch"] == 0.3


def _error_msg(message: str, request_id: str | None) -> str:
    data = {"message": message}
    if request_id:
        data["request_id"] = request_id
    return json.dumps({"type": "error", "data": data})


@pytest.mark.asyncio
async def test_a_server_error_is_reported_once_and_ends_the_turn(sarvam, monkeypatch):
    """A Sarvam error is reported once, and the turn it cut short ends right away
    instead of waiting out stop_frame_timeout_s."""
    sarvam.reply_to_text = _error_msg("Unable to process text", None)
    service = SarvamTTSService(
        api_key="test-key",
        settings=SarvamTTSService.Settings(model=V4_FLASH),
        stop_frame_timeout_s=10,
    )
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
    assert stopped_at is not None and stopped_at - started_at < 5.0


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
async def test_a_voice_from_a_settings_dict_is_sent_as_the_speaker(key, sarvam):
    service = _service(model="bulbul:v3")

    async with _running(service):
        await _update(service, SarvamTTSService.Settings.from_mapping({key: "priya"}))

    assert sarvam.config["speaker"] == "priya"


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["voice_id", "speaker"])
async def test_a_voice_from_a_settings_dict_reaches_the_http_payload(key):
    session = _FakeSession()
    service = _http_service(session, model="bulbul:v3")

    async with _running(service):
        await _update(service, SarvamHttpTTSService.Settings.from_mapping({key: "priya"}))
        payload = await _synthesize(service, session)

    assert payload["speaker"] == "priya"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_id, expected",
    [("req-a", "TTS Error: bad text (request ID: req-a)"), (None, "TTS Error: bad text")],
)
async def test_an_error_carries_its_request_id(request_id, expected, sarvam):
    sarvam.reply_to_text = _error_msg("bad text", request_id)
    service = _service()

    down, up = await run_test(
        service, frames_to_send=[TTSSpeakFrame("Hello."), SleepFrame(sleep=0.2)]
    )

    errors = [f.error for f in up if isinstance(f, ErrorFrame) and "TTS Error" in f.error]
    assert errors == [expected]
    assert len([f for f in down if isinstance(f, TTSStoppedFrame)]) == 1


@pytest.mark.asyncio
async def test_dict_id_is_sent_in_the_websocket_config(sarvam):
    service = _service(dict_id="p_5cb7faa6")

    async with _running(service):
        pass

    assert sarvam.config["dict_id"] == "p_5cb7faa6"


@pytest.mark.asyncio
async def test_a_runtime_dict_id_update_resends_the_config(sarvam):
    service = _service()

    async with _running(service):
        await _update(service, SarvamTTSService.Settings(dict_id="p_5cb7faa6"))

    assert len(sarvam.connections[0].configs) == 2
    assert sarvam.config["dict_id"] == "p_5cb7faa6"


@pytest.mark.asyncio
async def test_dict_id_reaches_the_http_payload():
    session = _FakeSession()
    service = _http_service(session, dict_id="p_5cb7faa6")

    async with _running(service):
        payload = await _synthesize(service, session)

    assert payload["dict_id"] == "p_5cb7faa6"


@pytest.mark.asyncio
async def test_no_dict_id_is_sent_by_default(sarvam):
    service = _service()
    session = _FakeSession()
    http_service = _http_service(session)

    async with _running(service):
        pass
    async with _running(http_service):
        payload = await _synthesize(http_service, session)

    assert "dict_id" not in sarvam.config
    assert "dict_id" not in payload


def _audio_then_final_messages() -> list[str]:
    pcm = base64.b64encode(b"\x00\x00" * 16).decode("ascii")
    return [
        json.dumps({"type": "audio", "data": {"audio": pcm}}),
        json.dumps({"type": "event", "data": {"event_type": "final"}}),
    ]


def _reply_with_audio(conn: _FakeWebsocket):
    original_send = conn.send

    async def send_with_audio(message: str):
        await original_send(message)
        if json.loads(message).get("type") == "text":
            asyncio.get_running_loop().call_later(
                0.02, conn.queue_replies, _audio_then_final_messages()
            )

    conn.send = send_with_audio


@pytest.mark.asyncio
@pytest.mark.parametrize("ws_state", ["closed", "none"])
async def test_disconnected_send_reports_error_skips_usage_ends_turn_and_reconnects(
    ws_state, sarvam, monkeypatch
):
    """When the socket drops or is absent right before send, run_tts must fail
    fast, skip sentence-mode usage metrics and spoken text, end the turn, and
    reconnect with audio playback resetting the zero-audio counter."""
    service = SarvamTTSService(
        api_key="test-key",
        settings=SarvamTTSService.Settings(model=V4_FLASH),
        stop_frame_timeout_s=3.0,
        max_consecutive_zero_audio_contexts=2,
    )
    dropped_once = False
    original_connect = sarvam.connect
    connect_calls = 0

    async def connect(url, **kwargs):
        nonlocal connect_calls
        connect_calls += 1
        if ws_state == "none" and connect_calls in (1, 2):
            raise ConnectionError("initial connect failed")
        conn = await original_connect(url, **kwargs)
        if (ws_state == "closed" and connect_calls == 2) or (
            ws_state == "none" and connect_calls == 3
        ):
            _reply_with_audio(conn)
        return conn

    if ws_state == "closed":
        original_create_audio_context = service.create_audio_context

        async def create_and_drop_socket(context_id: str | None = None) -> bool:
            nonlocal dropped_once
            created = await original_create_audio_context(context_id)
            if not dropped_once:
                dropped_once = True
                sarvam.connections[0].state = State.CLOSED
            return created

        monkeypatch.setattr(service, "create_audio_context", create_and_drop_socket)

    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", connect)

    down, up = await run_test(
        service,
        frames_to_send=[
            TTSSpeakFrame("Unsent text."),
            SleepFrame(sleep=0.6 if ws_state == "none" else 0.2),
            TTSSpeakFrame("Recovered."),
            SleepFrame(sleep=0.2),
        ],
        pipeline_params=PipelineParams(enable_usage_metrics=True),
    )

    send_errors = [
        f for f in up if isinstance(f, ErrorFrame) and "not connected" in f.error.lower()
    ]
    assert len(send_errors) == 1
    assert isinstance(send_errors[0].exception, ConnectionError)

    zero_audio_errors = [
        f for f in up if isinstance(f, ErrorFrame) and "completed with no audio" in f.error
    ]
    assert len(zero_audio_errors) == 1
    assert service.is_usable is True

    usage = [
        d
        for f in down
        if isinstance(f, MetricsFrame)
        for d in f.data
        if isinstance(d, TTSUsageMetricsData)
    ]
    assert [u.value for u in usage] == [len("Recovered.")]

    # Failed utterance must never escape downstream as spoken text.
    assert [f.text for f in down if isinstance(f, TTSTextFrame)] == ["Recovered."]
    assert any(isinstance(f, TTSAudioRawFrame) for f in down)

    stopped = [f for f in down if isinstance(f, TTSStoppedFrame)]
    assert len(stopped) == 2
    assert len({f.context_id for f in stopped}) == 2

    # Reconnected and sent the second utterance on a fresh open connection.
    assert len(sarvam.connections) == (2 if ws_state == "closed" else 1)
    sent_texts = [
        m["data"]["text"] for conn in sarvam.connections for m in conn.sent if m["type"] == "text"
    ]
    assert sent_texts == ["Recovered."]


@pytest.mark.asyncio
async def test_send_exception_skips_usage_ends_turn_and_reconnects(sarvam, monkeypatch):
    """A WebSocket send failure must skip usage and spoken text, and reconnect."""
    service = SarvamTTSService(
        api_key="test-key",
        settings=SarvamTTSService.Settings(model=V4_FLASH),
        stop_frame_timeout_s=3.0,
        max_consecutive_zero_audio_contexts=2,
    )
    connect_calls = 0
    original_connect = sarvam.connect

    async def connect(url, **kwargs):
        nonlocal connect_calls
        connect_calls += 1
        conn = await original_connect(url, **kwargs)
        if connect_calls == 1:
            original_send = conn.send

            async def failing_send(message: str):
                if json.loads(message).get("type") == "text":
                    raise RuntimeError("socket dropped")
                await original_send(message)

            conn.send = failing_send
        else:
            _reply_with_audio(conn)
        return conn

    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", connect)

    down, up = await run_test(
        service,
        frames_to_send=[
            TTSSpeakFrame("Boom."),
            SleepFrame(sleep=0.2),
            TTSSpeakFrame("After recovery."),
            SleepFrame(sleep=0.2),
        ],
        pipeline_params=PipelineParams(enable_usage_metrics=True),
    )

    send_errors = [f for f in up if isinstance(f, ErrorFrame) and "socket dropped" in f.error]
    assert len(send_errors) == 1
    assert isinstance(send_errors[0].exception, RuntimeError)
    assert [f.text for f in down if isinstance(f, TTSTextFrame)] == ["After recovery."]
    assert any(isinstance(f, TTSAudioRawFrame) for f in down)
    zero_audio_errors = [
        f for f in up if isinstance(f, ErrorFrame) and "completed with no audio" in f.error
    ]
    assert len(zero_audio_errors) == 1
    assert service.is_usable is True
    usage = [
        d
        for f in down
        if isinstance(f, MetricsFrame)
        for d in f.data
        if isinstance(d, TTSUsageMetricsData)
    ]
    assert [u.value for u in usage] == [len("After recovery.")]
    stopped = [f for f in down if isinstance(f, TTSStoppedFrame)]
    assert len(stopped) == 2
    assert len({f.context_id for f in stopped}) == 2
    sent_texts = [
        m["data"]["text"] for conn in sarvam.connections for m in conn.sent if m["type"] == "text"
    ]
    assert sent_texts == ["After recovery."]


@pytest.mark.asyncio
async def test_disconnected_send_when_reconnect_fails_progresses_cleanly(sarvam, monkeypatch):
    """If reconnect also fails during recovery, the pipeline still completes
    cleanly without emitting usage metrics or spoken text for the failed turn."""
    service = SarvamTTSService(
        api_key="test-key",
        settings=SarvamTTSService.Settings(model=V4_FLASH),
        stop_frame_timeout_s=3.0,
    )
    connect_calls = 0
    original_connect = sarvam.connect

    async def connect(url, **kwargs):
        nonlocal connect_calls
        connect_calls += 1
        if connect_calls in (1, 2, 3):
            raise ConnectionError("network unreachable")
        return await original_connect(url, **kwargs)

    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", connect)

    down, up = await run_test(
        service,
        frames_to_send=[TTSSpeakFrame("Lost."), SleepFrame(sleep=0.2)],
        pipeline_params=PipelineParams(enable_usage_metrics=True),
    )

    assert any(isinstance(f, ErrorFrame) and "not connected" in f.error.lower() for f in up)
    assert any(isinstance(f, ErrorFrame) and "network unreachable" in f.error for f in up)
    assert [f for f in down if isinstance(f, TTSTextFrame)] == []
    usage = [
        d
        for f in down
        if isinstance(f, MetricsFrame)
        for d in f.data
        if isinstance(d, TTSUsageMetricsData)
    ]
    assert usage == []
    assert len([f for f in down if isinstance(f, TTSStoppedFrame)]) == 1
