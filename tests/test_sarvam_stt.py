#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import base64
import json
import platform
import time
from contextlib import asynccontextmanager, contextmanager, suppress
from dataclasses import dataclass, field, fields
from functools import partial
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import AsyncMock
from urllib.parse import parse_qs, urlparse

import pytest
import pytest_asyncio
from loguru import logger
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosedError
from websockets.frames import Close
from websockets.protocol import State

pytest.importorskip("sarvamai")

from sarvamai import AsyncSarvamAI
from sarvamai.environment import SarvamAIEnvironment

import pipecat.processors.frameworks.rtvi.models as RTVI
from pipecat import version as pipecat_version
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    MetricsFrame,
    OutputTransportMessageUrgentFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    StartFrame,
    STTUpdateSettingsFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import ProcessingMetricsData, STTUsageMetricsData, TTFBMetricsData
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.processors.frameworks.rtvi.processor import RTVIProcessor
from pipecat.services.sarvam.stt import (
    MODEL_CONFIGS,
    SarvamHttpSTTService,
    SarvamRealtimeSTTService,
    SarvamRealtimeSTTSettings,
    SarvamSTTService,
)
from pipecat.services.settings import STTSettings
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transcriptions.language import Language
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.utils.errors import ErrorCategory
from pipecat.utils.network import QuickFailureTracker
from tests.frame_processor_helpers import frame_processor_setup

_SESSION_BEGIN = json.dumps({"event": "session.begin", "request_id": "test-request"})

# The User-Agent Pipecat identifies itself with to Sarvam.
_USER_AGENT = f"Pipecat/{pipecat_version()} Python/{platform.python_version()}"


async def _until(predicate, timeout: float = 2.0):
    """Wait until ``predicate()`` holds."""
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(0.005)


class _Capture(FrameProcessor):
    """Records the frames that reach it and passes them on."""

    def __init__(self):
        super().__init__(enable_direct_mode=True)
        self.frames: list[Frame] = []

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        self.frames.append(frame)
        await self.push_frame(frame, direction)

    def of(self, *types) -> list:
        return [frame for frame in self.frames if isinstance(frame, types)]

    async def wait_for(self, frame_type, count: int = 1) -> list:
        await _until(lambda: len(self.of(frame_type)) >= count)
        return self.of(frame_type)


@asynccontextmanager
async def _running(service: FrameProcessor, *, sample_rate: int = 16000, **setup_kwargs):
    """Set up and start ``service`` between two captures.

    Yields the capture before the service, which records what it pushes
    upstream, and the one after it, which records what it pushes downstream.
    """
    manager = TaskManager()
    setup = frame_processor_setup(manager, audio_in_sample_rate=sample_rate, **setup_kwargs)
    before, after = _Capture(), _Capture()
    before.link(service)
    service.link(after)
    processors = [before, service, after]
    for processor in processors:
        await processor.setup(setup)
    await service.process_frame(StartFrame(), FrameDirection.DOWNSTREAM)
    try:
        yield before, after
    finally:
        for processor in processors:
            await processor.cleanup()
        for task in list(manager.current_tasks()):
            await manager.cancel_task(task)


async def _send(service: FrameProcessor, *frames: Frame):
    for frame in frames:
        await service.process_frame(frame, FrameDirection.DOWNSTREAM)


def _seconds_to_bytes(seconds: float, *, sample_rate: int = 16000) -> int:
    """Byte count for `seconds` of 16-bit mono audio."""
    return int(seconds * sample_rate * 2)


async def _send_audio(service: FrameProcessor, seconds: float, *, sample_rate: int = 16000):
    """Send ``seconds`` of audio in 50 ms frames, the size of one Sarvam chunk."""
    chunk = b"\x01\x00" * (sample_rate // 20)
    for _ in range(round(seconds * 20)):
        await _send(
            service, InputAudioRawFrame(audio=chunk, sample_rate=sample_rate, num_channels=1)
        )


@contextmanager
def _logged(level: str = "WARNING"):
    """Collect the log records written at ``level`` or above."""
    records = []
    handler_id = logger.add(lambda message: records.append(message.record), level=level)
    try:
        yield records
    finally:
        logger.remove(handler_id)


def _usage_seconds(frames) -> list[float]:
    return [
        data.value.audio_seconds
        for frame in frames
        if isinstance(frame, MetricsFrame)
        for data in frame.data
        if isinstance(data, STTUsageMetricsData)
    ]


# ---------------------------------------------------------------------------
# Sarvam realtime: a fake connection
# ---------------------------------------------------------------------------


class _FakeWebsocket:
    """A Sarvam realtime connection.

    Records what the service sends and replays what the test feeds it. Unless
    ``confirm`` is False, the server confirms the session first.
    """

    def __init__(
        self,
        *,
        confirm: bool = True,
        messages=(),
        fail_send: bool = False,
        drop_on_end: bool = False,
    ):
        self.state = State.OPEN
        self.sent = []
        self.fail_send = fail_send
        self.drop_on_end = drop_on_end
        self.incoming: asyncio.Queue = asyncio.Queue()
        if confirm:
            self.feed(_SESSION_BEGIN)
        self.feed(*messages)

    def feed(self, *messages):
        """Queue server messages, given as dicts or as raw text or bytes."""
        for message in messages:
            self.incoming.put_nowait(json.dumps(message) if isinstance(message, dict) else message)

    def drop(self, error: Exception | None = None):
        """End the connection, raising ``error`` to the reader if given."""
        self.state = State.CLOSED
        self.incoming.put_nowait(error)

    def events(self) -> list[dict]:
        return [json.loads(message) for message in self.sent]

    async def send(self, message):
        if self.fail_send:
            raise ConnectionResetError("socket went away")
        self.sent.append(message)
        if self.drop_on_end and json.loads(message) == {"event": "end"}:
            self.drop(ConnectionClosedError(Close(1006, "Abnormal closure"), None))
            # Let the reader see the drop before the service moves on.
            await asyncio.sleep(0.05)

    async def ping(self):
        pass

    async def close(self):
        if self.state is not State.CLOSED:
            self.drop()

    def __aiter__(self):
        return self

    async def __anext__(self):
        item = await self.incoming.get()
        if item is None:
            raise StopAsyncIteration
        if isinstance(item, Exception):
            raise item
        return item


class _FakeConnect:
    """Stands in for ``websocket_connect``, opening a :class:`_FakeWebsocket` each time."""

    def __init__(self):
        self.socket_kwargs = {}
        self.error: Exception | None = None
        self.urls = []
        self.kwargs = []
        self.sockets: list[_FakeWebsocket] = []

    async def __call__(self, url, **kwargs):
        if self.error:
            raise self.error
        self.urls.append(url)
        self.kwargs.append(kwargs)
        websocket = _FakeWebsocket(**self.socket_kwargs)
        self.sockets.append(websocket)
        return websocket

    def query(self, index: int = 0) -> dict[str, list[str]]:
        return parse_qs(urlparse(self.urls[index]).query)


@pytest.fixture
def connect(monkeypatch) -> _FakeConnect:
    fake = _FakeConnect()
    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", fake)
    return fake


async def _query(service, connect: _FakeConnect, *, sample_rate: int = 16000):
    """The query string ``service`` connects to Sarvam with."""
    async with _running(service, sample_rate=sample_rate):
        pass
    return connect.query()


def _fast_reconnect(**kwargs) -> SarvamRealtimeSTTService:
    return SarvamRealtimeSTTService(
        api_key="test-key",
        reconnect_backoff_min_wait=0.01,
        reconnect_backoff_max_wait=0.01,
        **kwargs,
    )


def _count_event(service, name: str) -> list:
    """Record each time ``service`` fires the event ``name``."""
    calls = []

    @service.event_handler(name)
    async def record(_service, *args):
        calls.append(args)

    return calls


# ---------------------------------------------------------------------------
# Sarvam SDK: a fake client
# ---------------------------------------------------------------------------


class _FakeSarvamSocket:
    """The SDK's streaming socket: records requests and delivers test messages."""

    def __init__(self):
        self.messages: asyncio.Queue = asyncio.Queue()
        self.transcribed = []
        self.flushes = 0

    async def __aiter__(self):
        while True:
            yield await self.messages.get()

    async def transcribe(self, **kwargs):
        self.transcribed.append(kwargs)

    async def flush(self):
        self.flushes += 1

    def deliver(self, message):
        self.messages.put_nowait(message)


class _FakeSarvamAI:
    """Stands in for ``AsyncSarvamAI``, recording streaming connections and REST requests."""

    def __init__(self):
        self.connections = []
        self.sockets: list[_FakeSarvamSocket] = []
        self.transcribe = AsyncMock()
        self.speech_to_text = SimpleNamespace(transcribe=self.transcribe)
        self.speech_to_text_streaming = SimpleNamespace(connect=self.connect)

    def __call__(self, **kwargs):
        return self

    @asynccontextmanager
    async def connect(self, **kwargs):
        self.connections.append(kwargs)
        socket = _FakeSarvamSocket()
        self.sockets.append(socket)
        yield socket


@pytest.fixture
def sarvam_sdk(monkeypatch) -> _FakeSarvamAI:
    fake = _FakeSarvamAI()
    monkeypatch.setattr("pipecat.services.sarvam.stt.AsyncSarvamAI", fake)
    return fake


class _FakeSarvamData:
    """Stands in for the SDK's `message.data` on a "data" (transcript) event."""

    def __init__(self, transcript: str, language_code: str | None = None):
        self.transcript = transcript
        self.language_code = language_code


class _FakeSarvamMessage:
    """Stands in for the SDK's parsed response object."""

    type = "data"

    def __init__(self, transcript: str, language_code: str | None = None):
        self.data = _FakeSarvamData(transcript, language_code)

    def dict(self):
        return {"type": self.type, "data": {"transcript": self.data.transcript}}


async def _transcribe_messages(service: SarvamSTTService, sarvam_sdk, *messages) -> list:
    """Deliver SDK messages to a running ``service`` and return its transcriptions."""
    async with _running(service) as (_, after):
        for message in messages:
            sarvam_sdk.sockets[0].deliver(message)
        return await after.wait_for(TranscriptionFrame, len(messages))


def test_supported_models():
    """The sunset saarika:v2.5 and saaras:v2.5 models are no longer offered."""
    assert set(MODEL_CONFIGS) == {"saaras:v3", "saaras:v4"}


def test_default_model():
    """Constructing without a model picks up the latest one."""
    service = SarvamSTTService(api_key="test-key")
    assert service.settings.model == "saaras:v4"


def test_sunset_model_raises():
    """A model that was removed reports what it can be replaced with."""
    with pytest.raises(ValueError, match="saaras:v3, saaras:v4"):
        SarvamSTTService(
            api_key="test-key",
            settings=SarvamSTTService.Settings(model="saaras:v2.5"),
        )


def test_sarvam_vad_signals_recommend_external_strategies():
    """With ``vad_signals`` on, Sarvam's boundaries are what drive turns."""
    service = SarvamSTTService(
        api_key="test-key",
        settings=SarvamSTTService.Settings(model="saaras:v3", vad_signals=True),
    )
    strategies = service.service_metadata_frame().user_turn_strategies
    assert isinstance(strategies, ExternalUserTurnStrategies)


def test_sarvam_without_vad_signals_recommends_no_strategies():
    """Without them Sarvam proposes no turns, so the defaults stand."""
    service = SarvamSTTService(api_key="test-key")
    assert service.service_metadata_frame().user_turn_strategies is None


@pytest.mark.asyncio
async def test_default_configuration_leaves_language_unset(sarvam_sdk):
    """No configured language and no language_code on the message -- Sarvam's own
    "unknown" auto-detect placeholder -- leaves the frame's language unset rather
    than guessing one."""
    service = SarvamSTTService(api_key="test-key")

    frames = await _transcribe_messages(service, sarvam_sdk, _FakeSarvamMessage("Hello there"))

    assert len(frames) == 1
    assert frames[0].language is None


@pytest.mark.asyncio
async def test_unrecognized_language_code_leaves_language_unset(sarvam_sdk):
    """An unrecognized code leaves the frame language unset and warns once."""
    service = SarvamSTTService(api_key="test-key")

    with _logged() as records:
        frames = await _transcribe_messages(
            service,
            sarvam_sdk,
            _FakeSarvamMessage("first", language_code="new-IN"),
            _FakeSarvamMessage("second", language_code="new-IN"),
        )

    assert frames[0].language is None
    assert frames[1].language is None
    assert len([r for r in records if "'new-IN'" in r["message"]]) == 1


@pytest.mark.asyncio
async def test_recognized_language_code_is_mapped(sarvam_sdk):
    """A language_code the table does have an entry for still resolves normally."""
    service = SarvamSTTService(api_key="test-key")

    frames = await _transcribe_messages(
        service, sarvam_sdk, _FakeSarvamMessage("नमस्ते", language_code="hi-IN")
    )

    assert frames[0].language == Language.HI_IN


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("language_code", "language"),
    [
        ("ur-IN", Language.UR_IN),
        ("mai-IN", Language.MAI_IN),
        ("sd-IN", Language.SD_IN),
        ("kok-IN", Language.KOK_IN),
        ("ne-IN", Language.NE_IN),
        ("ks-IN", Language.KS_IN),
        ("sa-IN", Language.SA_IN),
        ("sat-IN", Language.SAT_IN),
        ("mni-IN", Language.MNI_IN),
        ("brx-IN", Language.BRX_IN),
        ("doi-IN", Language.DOI_IN),
    ],
)
async def test_previously_missing_codes_now_map(sarvam_sdk, language_code, language):
    """Supported Sarvam locale codes resolve to exact Language members."""
    service = SarvamSTTService(api_key="test-key")
    assert Language(language_code) == language

    frames = await _transcribe_messages(
        service, sarvam_sdk, _FakeSarvamMessage("text", language_code=language_code)
    )

    assert frames[0].language == language


@pytest.mark.asyncio
async def test_configured_language_is_used_when_message_has_none(sarvam_sdk):
    """An explicitly configured language is honored when the message carries none."""
    service = SarvamSTTService(
        api_key="test-key", settings=SarvamSTTService.Settings(language=Language.EN_IN)
    )

    frames = await _transcribe_messages(service, sarvam_sdk, _FakeSarvamMessage("hello"))

    assert frames[0].language == Language.EN_IN


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "language,legacy_code,realtime_code",
    [
        (Language.HI, "hi-IN", "hi-IN"),
        (Language.OR, "od-IN", "or-IN"),
        (Language.NE, "ne-IN", "ne-IN"),
        (Language.SA, "sa-IN", "sa-IN"),
        (Language.KOK, "kok-IN", "kok-IN"),
        (Language.MAI, "mai-IN", "mai-IN"),
        (Language.SD, "sd-IN", "sd-IN"),
        (Language.UR, "ur-IN", "ur-IN"),
    ],
)
async def test_base_language_settings_use_sarvam_locale_codes(
    sarvam_sdk, connect, language, legacy_code, realtime_code
):
    legacy = SarvamSTTService(
        api_key="test-key", settings=SarvamSTTService.Settings(language=language)
    )
    realtime = SarvamRealtimeSTTService(
        api_key="test-key", settings=SarvamRealtimeSTTService.Settings(language=language)
    )

    async with _running(legacy):
        pass

    assert sarvam_sdk.connections[0]["language_code"] == legacy_code
    assert (await _query(realtime, connect))["language_code"] == [realtime_code]


@pytest.mark.asyncio
async def test_realtime_unrecognized_language_is_passed_through(connect):
    service = SarvamRealtimeSTTService(
        api_key="test-key", settings=SarvamRealtimeSTTService.Settings(language="new-IN")
    )

    async with _running(service):
        await _send(service, STTUpdateSettingsFrame(delta=STTSettings(language="next-IN")))

        assert connect.sockets[0].events() == [
            {"event": "config.update", "language_code": "next-IN"}
        ]
    assert connect.query()["language_code"] == ["new-IN"]
    assert service.settings.language == "next-IN"


@pytest.mark.asyncio
async def test_realtime_raw_language_through_pipeline_and_websocket():
    queries = []
    messages = []

    async def handle_connection(websocket):
        queries.append(parse_qs(urlparse(websocket.request.path).query))
        async for message in websocket:
            messages.append(json.loads(message))

    async with serve(handle_connection, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        service = SarvamRealtimeSTTService(
            api_key="test-key",
            base_url=f"ws://127.0.0.1:{port}/speech-to-text/realtime",
            settings=SarvamRealtimeSTTService.Settings(language="ne-IN"),
        )
        await run_test(
            service,
            frames_to_send=[
                STTUpdateSettingsFrame(delta=STTSettings(language="ks-IN")),
                STTUpdateSettingsFrame(delta=STTSettings(language=None)),
                STTUpdateSettingsFrame(delta=STTSettings(language="new-IN")),
            ],
        )

    assert queries[0]["language_code"] == ["ne-IN"]
    assert [message for message in messages if message["event"] == "config.update"] == [
        {"event": "config.update", "language_code": "ks-IN"},
        {"event": "config.update", "language_code": "auto"},
        {"event": "config.update", "language_code": "new-IN"},
    ]
    assert service.settings.language == "new-IN"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("stream_type", "balanced"),
        ("mode", "translate"),
    ],
)
def test_settings_fields_cannot_be_constructor_kwargs(field, value):
    with pytest.raises(TypeError, match="settings="):
        SarvamRealtimeSTTService(api_key="test-key", **{field: value})


@pytest.mark.asyncio
async def test_settings_values_are_applied_via_settings(connect):
    service = SarvamRealtimeSTTService(
        api_key="test-key",
        settings=SarvamRealtimeSTTService.Settings(
            stream_type="balanced",
            mode="translate",
        ),
    )

    query = await _query(service, connect)

    assert query["stream_type"] == ["balanced"]
    assert query["mode"] == ["translate"]


@pytest.mark.asyncio
async def test_connection_only_values_are_applied_via_constructor_arguments(connect):
    service = SarvamRealtimeSTTService(
        api_key="test-key",
        sample_rate=8000,
        return_timestamps=True,
        prefix_padding_ms=200,
    )

    query = await _query(service, connect)

    assert query["sample_rate"] == ["8000"]
    assert query["return_timestamps"] == ["true"]
    assert query["prefix_padding_ms"] == ["200"]


@pytest.mark.asyncio
async def test_default_url_uses_realtime_contract_params(connect):
    service = SarvamRealtimeSTTService(api_key="test-key")

    query = await _query(service, connect)

    assert connect.urls[0].startswith("wss://api.sarvam.ai/speech-to-text-realtime/ws?")
    assert query["language_code"] == ["en-IN"]
    assert query["stream_type"] == ["balanced"]
    assert query["endpointing"] == ["vad"]
    assert query["encoding"] == ["linear16"]
    assert query["sample_rate"] == ["16000"]
    assert query["model"] == ["saaras:v4"]
    assert query["mode"] == ["transcribe"]
    assert query["return_timestamps"] == ["false"]


@pytest.mark.asyncio
async def test_settings_allow_beta_realtime_model(connect):
    service = SarvamRealtimeSTTService(
        api_key="test-key",
        settings=SarvamRealtimeSTTService.Settings(model="saaras:v3-realtime"),
    )

    query = await _query(service, connect)

    assert query["model"] == ["saaras:v3-realtime"]


@pytest.mark.asyncio
async def test_validation_accepts_auto_language_and_modes(connect):
    service = SarvamRealtimeSTTService(
        api_key="test-key",
        settings=SarvamRealtimeSTTService.Settings(
            language=None,
            mode="translate",
            threshold=0.4,
            silence_duration_ms=700,
        ),
    )

    query = await _query(service, connect)

    assert query["language_code"] == ["auto"]
    assert query["mode"] == ["translate"]
    assert query["threshold"] == ["0.4"]
    assert query["silence_duration_ms"] == ["700"]


@pytest.mark.asyncio
async def test_string_language_setting_does_not_use_enum_converter(monkeypatch, connect):
    converter_calls = []
    from pipecat.services.sarvam.stt import language_to_sarvam_realtime_language

    monkeypatch.setattr(
        "pipecat.services.sarvam.stt.language_to_sarvam_realtime_language",
        lambda language: (
            converter_calls.append(language),
            language_to_sarvam_realtime_language(language),
        )[1],
    )

    service = SarvamRealtimeSTTService(
        api_key="test-key",
        settings=SarvamRealtimeSTTService.Settings(language="hi-IN"),
    )

    assert (await _query(service, connect))["language_code"] == ["hi-IN"]
    # Resolved through the enum path rather than forwarded as a raw string.
    assert Language.HI_IN in converter_calls


def test_invalid_realtime_settings_raise():
    """Only the settings this integration itself depends on are checked here."""
    with pytest.raises(ValueError):
        SarvamRealtimeSTTService(
            api_key="test-key",
            settings=SarvamRealtimeSTTService.Settings(model="saaras:v3"),
        )


def test_unusable_sample_rate_raises():
    """The audio path has to produce this rate, so it can't wait for the wire."""
    with pytest.raises(ValueError, match="44100"):
        SarvamRealtimeSTTService(api_key="test-key", sample_rate=44100)


@pytest.mark.parametrize(
    "settings",
    [
        SarvamRealtimeSTTService.Settings(language="fr-FR"),
        SarvamRealtimeSTTService.Settings(stream_type="slow"),
        SarvamRealtimeSTTService.Settings(mode="sing"),
        SarvamRealtimeSTTService.Settings(threshold=1.1),
    ],
)
def test_sarvam_vocabulary_is_left_to_the_server(settings):
    """Sarvam rejects these on the wire, and the rejection reaches the app.

    Repeating its vocabulary here would block values Sarvam adds later, so
    construction has to accept anything it does not itself depend on.
    """
    SarvamRealtimeSTTService(api_key="test-key", settings=settings)


def test_endpointing_is_not_a_setting():
    """The mode picks the turn strategies, which are announced once at startup.

    Leaving it out of `Settings` is what makes a mid-session switch — which the
    user aggregator would never see — impossible to express.
    """
    with pytest.raises(TypeError):
        SarvamRealtimeSTTService.Settings(endpointing="manual")


@pytest.mark.asyncio
async def test_connect_uses_subscription_key_and_user_agent(connect):
    service = SarvamRealtimeSTTService(api_key="test-key", ws_close_timeout=0.25)

    async with _running(service):
        pass

    assert connect.urls[0].startswith("wss://api.sarvam.ai/speech-to-text-realtime/ws?")
    assert connect.kwargs[0]["additional_headers"] == {"API-SUBSCRIPTION-KEY": "test-key"}
    assert connect.kwargs[0]["user_agent_header"] == _USER_AGENT
    # Routed through the base helper, so teardown uses the service's close
    # timeout rather than the library's much longer default.
    assert connect.kwargs[0]["close_timeout"] == 0.25


@pytest.mark.asyncio
async def test_failed_connect_leaves_the_service_usable(connect):
    """A socket that never opened can still be opened on a later attempt.

    `_try_reconnect` skips a service that has stopped being usable, so
    reporting the failure as permanent would bar the retry that could fix it.
    """
    connect.error = ConnectionError("no route to host")
    service = SarvamRealtimeSTTService(api_key="test-key")

    async with _running(service) as (before, _):
        assert service.is_usable is True

    assert connect.sockets == []
    assert any("no route to host" in error.error for error in before.of(ErrorFrame))


@pytest.mark.asyncio
@pytest.mark.parametrize("stream_type", ["fast", "balanced", "simulated"])
async def test_client_sends_50ms_chunks_regardless_of_stream_type(connect, stream_type):
    service = SarvamRealtimeSTTService(
        api_key="test-key",
        settings=SarvamRealtimeSTTService.Settings(stream_type=stream_type),
    )

    def audio(data: bytes) -> InputAudioRawFrame:
        return InputAudioRawFrame(audio=data, sample_rate=16000, num_channels=1)

    async with _running(service):
        websocket = connect.sockets[0]

        # 16 kHz linear16 => 1600 bytes per 50 ms.
        await _send(service, audio(b"\x01" * 800))
        assert websocket.sent == []

        await _send(service, audio(b"\x02" * 800))

        expected_audio = b"\x01" * 800 + b"\x02" * 800
        assert websocket.sent == [
            json.dumps({"event": "audio_input", "audio": base64.b64encode(expected_audio).decode()})
        ]


@pytest.mark.asyncio
async def test_manual_endpointing_sends_speech_boundaries(connect):
    service = SarvamRealtimeSTTService(
        api_key="test-key",
        endpointing="manual",
    )

    async with _running(service):
        await _send(service, VADUserStartedSpeakingFrame(), VADUserStoppedSpeakingFrame())

        assert connect.sockets[0].sent == [
            json.dumps({"event": "speech_start"}),
            json.dumps({"event": "speech_end"}),
        ]


@pytest.mark.asyncio
async def test_manual_endpointing_flushes_buffered_audio_before_speech_end(connect):
    service = SarvamRealtimeSTTService(
        api_key="test-key",
        endpointing="manual",
    )

    async with _running(service):
        websocket = connect.sockets[0]

        # Less than one 50 ms chunk, so it stays buffered until the turn ends.
        await _send(
            service, InputAudioRawFrame(audio=b"\x01" * 400, sample_rate=16000, num_channels=1)
        )
        assert websocket.sent == []

        await _send(service, VADUserStoppedSpeakingFrame())

        assert websocket.sent == [
            json.dumps({"event": "audio_input", "audio": base64.b64encode(b"\x01" * 400).decode()}),
            json.dumps({"event": "speech_end"}),
        ]

        # The flushed audio left the buffer, so the next turn end sends none.
        await _send(service, VADUserStoppedSpeakingFrame())
        assert websocket.sent[2:] == [json.dumps({"event": "speech_end"})]


@pytest.mark.asyncio
async def test_partial_transcript_emits_interim_frame(connect):
    service = SarvamRealtimeSTTService(api_key="test-key")

    async with _running(service) as (_, after):
        connect.sockets[0].feed(
            {"event": "transcript.partial", "text": ""},
            {"event": "transcript.partial", "utterance_idx": 7, "text": "हेलो", "language": "hi"},
        )
        interims = await after.wait_for(InterimTranscriptionFrame)

    assert len(interims) == 1
    assert interims[0].text == "हेलो"
    assert interims[0].language == Language.HI_IN
    assert interims[0].result["utterance_idx"] == 7
    assert interims[0].result["language"] == "hi"


def _speech_boundaries(frames) -> list[type]:
    return [
        type(frame)
        for frame in frames
        if isinstance(frame, (ProposedUserStartedSpeakingFrame, ProposedUserStoppedSpeakingFrame))
    ]


@pytest.mark.asyncio
async def test_speech_end_emits_eos_before_delayed_final(connect):
    service = SarvamRealtimeSTTService(api_key="test-key")

    async with _running(service) as (_, after):
        await _send_audio(service, 1.25)
        connect.sockets[0].feed(
            {"event": "vad.speech_start", "utterance_idx": 3},
            {"event": "vad.speech_end", "utterance_idx": 3},
            {"event": "transcript.final", "utterance_idx": 3, "text": "हेलो।"},
        )
        await after.wait_for(TranscriptionFrame)

    assert _speech_boundaries(after.frames) == [
        ProposedUserStartedSpeakingFrame,
        ProposedUserStoppedSpeakingFrame,
    ]
    transcripts = after.of(InterimTranscriptionFrame, TranscriptionFrame)
    assert len(transcripts) == 1
    assert isinstance(transcripts[0], TranscriptionFrame)
    assert transcripts[0].text == "हेलो।"
    assert transcripts[0].result["speech_end_audio_position_s"] == 1.25


@pytest.mark.asyncio
async def test_duplicate_speech_end_does_not_emit_duplicate_eos(connect):
    service = SarvamRealtimeSTTService(api_key="test-key")

    async with _running(service) as (_, after):
        connect.sockets[0].feed(
            {"event": "vad.speech_start", "utterance_idx": 1},
            {"event": "vad.speech_end", "utterance_idx": 1},
            {"event": "vad.speech_end", "utterance_idx": 1},
            {"event": "transcript.final", "text": "done"},
        )
        await after.wait_for(TranscriptionFrame)

    assert _speech_boundaries(after.frames) == [
        ProposedUserStartedSpeakingFrame,
        ProposedUserStoppedSpeakingFrame,
    ]


@pytest.mark.asyncio
async def test_post_eos_partial_is_interim_without_changing_eos_timing(connect):
    service = SarvamRealtimeSTTService(api_key="test-key")

    async with _running(service) as (_, after):
        await _send_audio(service, 2.0)
        connect.sockets[0].feed(
            {"event": "vad.speech_start", "utterance_idx": 2},
            {"event": "vad.speech_end", "utterance_idx": 2},
            {"event": "transcript.partial", "utterance_idx": 2, "text": "हेल"},
            {"event": "transcript.final", "utterance_idx": 2, "text": "हेलो।"},
        )
        await after.wait_for(TranscriptionFrame)

    assert _speech_boundaries(after.frames) == [
        ProposedUserStartedSpeakingFrame,
        ProposedUserStoppedSpeakingFrame,
    ]
    transcripts = after.of(InterimTranscriptionFrame, TranscriptionFrame)
    assert [type(frame) for frame in transcripts] == [InterimTranscriptionFrame, TranscriptionFrame]
    assert transcripts[-1].result["speech_end_audio_position_s"] == 2.0


@pytest.mark.asyncio
async def test_config_updated_and_pong_are_noops(connect):
    service = SarvamRealtimeSTTService(api_key="test-key")

    async with _running(service) as (_, after):
        start = len(after.frames)
        connect.sockets[0].feed(
            {"event": "config.updated", "applied": ["language_code"]},
            {"event": "pong"},
            {"event": "transcript.partial", "text": "marker"},
        )
        await after.wait_for(InterimTranscriptionFrame)

    assert [type(frame) for frame in after.frames[start:]] == [InterimTranscriptionFrame]


@pytest.mark.asyncio
async def test_nonfatal_error_emits_raw_payload(connect):
    service = SarvamRealtimeSTTService(api_key="test-key")

    async with _running(service) as (before, _):
        connect.sockets[0].feed(
            {
                "event": "error",
                "code": "transient_warning",
                "message": "retrying",
                "is_fatal": False,
            }
        )
        errors = await before.wait_for(ErrorFrame)

    assert errors[0].error == (
        'Sarvam realtime STT error: {"event": "error", "code": "transient_warning", '
        '"message": "retrying", "is_fatal": false}'
    )
    assert errors[0].exception is None
    assert errors[0].fatal is False


@pytest.mark.asyncio
async def test_sarvam_error_reaches_rtvi_client(connect):
    payload = {
        "event": "error",
        "code": "transient_warning",
        "message": "retrying",
        "is_fatal": False,
        "diagnostic": {"attempt": 2},
    }
    connect.socket_kwargs = {"messages": [payload]}
    service = SarvamRealtimeSTTService(api_key="test-key")

    down, _ = await run_test(
        Pipeline([RTVIProcessor(), service]), frames_to_send=[SleepFrame(sleep=0.1)]
    )

    client_messages = [
        frame.message
        for frame in down
        if isinstance(frame, OutputTransportMessageUrgentFrame)
        and frame.message.get("type") == "error"
    ]
    expected = RTVI.Error(
        data=RTVI.ErrorData(
            error=(
                'Sarvam realtime STT error: {"event": "error", '
                '"code": "transient_warning", "message": "retrying", '
                '"is_fatal": false, "diagnostic": {"attempt": 2}}'
            ),
            fatal=False,
        )
    )
    assert client_messages == [expected.model_dump(exclude_none=True)]


@pytest.mark.asyncio
async def test_session_begin_logs_request_id_at_info(connect):
    service = SarvamRealtimeSTTService(api_key="test-key")
    expected = f"{service} Sarvam realtime session.begin request_id=test-request"

    with _logged("DEBUG") as records:
        async with _running(service):
            await _until(lambda: any(r["message"] == expected for r in records))

    [record] = [r for r in records if r["message"] == expected]
    assert record["level"].name == "INFO"
    assert not [
        r for r in records if r["level"].name == "DEBUG" and "session.begin" in r["message"]
    ]


@pytest.mark.asyncio
async def test_config_update_sends_without_reconnect(connect):
    service = SarvamRealtimeSTTService(api_key="test-key")

    async with _running(service):
        await service.update_config(
            language_code="auto", mode="translate", prompt="prefer glossary"
        )

        assert connect.sockets[0].sent == [
            json.dumps(
                {
                    "event": "config.update",
                    "language_code": "auto",
                    "mode": "translate",
                    "prompt": "prefer glossary",
                }
            )
        ]
    assert len(connect.sockets) == 1


@pytest.mark.asyncio
async def test_update_config_rejects_a_field_sarvam_has_no_setting_for(connect):
    service = SarvamRealtimeSTTService(api_key="test-key")

    async with _running(service):
        with pytest.raises(ValueError, match="langauge_code"):
            await service.update_config(langauge_code="hi-IN")

        assert connect.sockets[0].sent == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("sample_rate", 8000),
        ("return_timestamps", True),
        ("prefix_padding_ms", 200),
        ("endpointing", "manual"),
    ],
)
async def test_connection_only_fields_rejected_by_update_config(connect, field, value):
    """Connection-time values are constructor arguments, so `Settings` has none.

    That leaves nothing for a `config.update` to carry them in, which is what
    keeps them from reaching a stream that cannot apply them.
    """
    assert field not in {setting.name for setting in fields(SarvamRealtimeSTTSettings)}

    service = SarvamRealtimeSTTService(api_key="test-key")

    async with _running(service):
        with pytest.raises(ValueError, match=field):
            await service.update_config(**{field: value})

        assert connect.sockets[0].sent == []


def _update(delta: STTSettings) -> STTUpdateSettingsFrame:
    return STTUpdateSettingsFrame(delta=delta)


@pytest.mark.asyncio
async def test_update_config_keeps_the_settings_store_in_step(connect):
    service = SarvamRealtimeSTTService(api_key="test-key")

    async with _running(service):
        websocket = connect.sockets[0]
        await service.update_config(mode="translate")
        assert service.settings.mode == "translate"

        # Without the write-back this diffs against a stale "transcribe" and sends
        # nothing, stranding the server in translate mode.
        websocket.sent.clear()
        await _send(service, _update(SarvamRealtimeSTTService.Settings(mode="transcribe")))

        assert websocket.sent == [json.dumps({"event": "config.update", "mode": "transcribe"})]
    assert service.settings.mode == "transcribe"


@pytest.mark.asyncio
async def test_stream_type_change_is_left_to_the_server(connect):
    service = SarvamRealtimeSTTService(
        api_key="test-key",
        settings=SarvamRealtimeSTTService.Settings(stream_type="simulated"),
    )

    async with _running(service):
        await _send(service, _update(SarvamRealtimeSTTService.Settings(stream_type="fast")))

        assert connect.sockets[0].sent == [
            json.dumps({"event": "config.update", "stream_type": "fast"})
        ]
    assert service.settings.stream_type == "fast"


@pytest.mark.asyncio
async def test_language_delta_is_sent_as_language_code(connect):
    service = SarvamRealtimeSTTService(api_key="test-key")

    async with _running(service):
        await _send(service, _update(SarvamRealtimeSTTService.Settings(language=Language.HI_IN)))

        assert connect.sockets[0].sent == [
            json.dumps({"event": "config.update", "language_code": "hi-IN"})
        ]
    assert service.settings.language == "hi-IN"


@pytest.mark.asyncio
async def test_base_settings_delta_still_derives_a_language_code(connect):
    """`STTUpdateSettingsFrame(delta=STTSettings(...))` carries no Sarvam fields.

    Widening the delta is what lets a caller who never imports the Sarvam
    settings change the language and have it reach the server.
    """
    service = SarvamRealtimeSTTService(api_key="test-key")

    async with _running(service):
        await _send(service, _update(STTSettings(language=Language.HI_IN)))

        assert connect.sockets[0].sent == [
            json.dumps({"event": "config.update", "language_code": "hi-IN"})
        ]
    assert service.settings.language == "hi-IN"


@pytest.mark.asyncio
async def test_sample_rate_defaults_to_the_pipeline_rate(connect):
    service = SarvamRealtimeSTTService(api_key="test-key")

    assert (await _query(service, connect, sample_rate=8000))["sample_rate"] == ["8000"]
    assert service.sample_rate == 8000


@pytest.mark.asyncio
async def test_explicit_sample_rate_pins_the_rate(connect):
    service = SarvamRealtimeSTTService(api_key="test-key", sample_rate=8000)

    assert (await _query(service, connect, sample_rate=16000))["sample_rate"] == ["8000"]
    assert service.sample_rate == 8000


@pytest.mark.asyncio
async def test_unsupported_resolved_sample_rate_reports_and_skips_connect(connect):
    """An unusable pipeline rate has to surface as an error frame."""
    service = SarvamRealtimeSTTService(api_key="test-key")

    async with _running(service, sample_rate=44100) as (before, _):
        errors = before.of(ErrorFrame)

    assert len(errors) == 1
    assert "sample_rate" in errors[0].error
    # Non-fatal, so a ServiceSwitcher can fail over to another provider.
    assert errors[0].fatal is False
    # Permanent, since the rate holds for the session: the service loses its
    # usability so the switcher stops handing it audio.
    assert errors[0].category is ErrorCategory.INVALID_REQUEST
    assert errors[0].category.is_permanent
    assert connect.urls == []


@pytest.mark.asyncio
async def test_unsupported_resolved_sample_rate_costs_the_service_its_usability(connect):
    """The verdict has to reach `is_usable`, which is what a switcher reads."""
    service = SarvamRealtimeSTTService(api_key="test-key")

    async with _running(service, sample_rate=44100):
        pass

    assert service.is_usable is False


@pytest.mark.asyncio
async def test_keepalive_uses_the_ping_event(connect):
    """Sarvam's socket only accepts JSON events.

    The inherited keepalive writes raw PCM, which this endpoint rejects.
    """
    service = SarvamRealtimeSTTService(
        api_key="test-key", keepalive_timeout=0.05, keepalive_interval=0.02
    )

    async with _running(service):
        websocket = connect.sockets[0]
        await _until(lambda: websocket.sent)

    assert websocket.sent[0] == json.dumps({"event": "ping"})
    assert all(isinstance(message, str) for message in websocket.sent)


@pytest.mark.parametrize("final_text", ["hello", "   "])
@pytest.mark.asyncio
async def test_final_transcript_reports_usage(connect, final_text):
    """Usage is a per-utterance billing event.

    Leaving it to the teardown flush reports one lump sum, and a cancelled
    session reports nothing at all.
    """
    service = SarvamRealtimeSTTService(api_key="test-key")

    async with _running(service, enable_usage_metrics=True) as (_, after):
        await _send_audio(service, 2.5)
        websocket = connect.sockets[0]
        websocket.feed({"event": "transcript.final", "text": final_text})
        await _until(lambda: _usage_seconds(after.frames))
        assert _usage_seconds(after.frames) == [pytest.approx(2.5)]

        # The usage was reported once, so the next final has none left to report.
        websocket.feed({"event": "transcript.final", "text": "marker"})
        await after.wait_for(TranscriptionFrame, 2 if final_text.strip() else 1)
        assert _usage_seconds(after.frames) == [pytest.approx(2.5)]


@pytest.mark.asyncio
async def test_provider_vad_events_are_ignored_under_manual_endpointing(connect):
    """The pipeline owns turn boundaries in manual mode.

    Acting on server VAD telemetry too would give the aggregator two competing
    sets of boundaries for the same utterance.
    """
    service = SarvamRealtimeSTTService(
        api_key="test-key",
        endpointing="manual",
    )

    async with _running(service) as (_, after):
        connect.sockets[0].feed(
            {"event": "vad.speech_start"},
            {"event": "vad.speech_end"},
            {"event": "transcript.partial", "text": "marker"},
        )
        await after.wait_for(InterimTranscriptionFrame)

    assert _speech_boundaries(after.frames) == []


@pytest.mark.asyncio
async def test_vad_params_are_omitted_for_manual_endpointing(connect):
    service = SarvamRealtimeSTTService(
        api_key="test-key",
        endpointing="manual",
        prefix_padding_ms=200,
        settings=SarvamRealtimeSTTService.Settings(
            threshold=0.4,
            silence_duration_ms=700,
            min_speech_duration_ms=120,
        ),
    )

    query = await _query(service, connect)

    for param in (
        "threshold",
        "silence_duration_ms",
        "min_speech_duration_ms",
        "prefix_padding_ms",
    ):
        assert param not in query


@pytest.mark.parametrize("final_text", ["hello", "   "])
@pytest.mark.asyncio
async def test_speech_cycle_emits_no_processing_metrics(connect, final_text):
    """A processing window anchored to the speech boundary measures nothing useful.

    It would time how long the user talked, and the interruption raised on
    speech start closes it immediately anyway.
    """
    service = SarvamRealtimeSTTService(api_key="test-key")

    async with _running(service, enable_metrics=True) as (_, after):
        connect.sockets[0].feed(
            {"event": "vad.speech_start"},
            {"event": "vad.speech_end"},
            {"event": "transcript.final", "text": final_text},
            {"event": "transcript.partial", "text": "marker"},
        )
        await after.wait_for(InterimTranscriptionFrame)

    assert not [
        data
        for frame in after.of(MetricsFrame)
        for data in frame.data
        if isinstance(data, ProcessingMetricsData)
    ]


def _ttfb_values(frames) -> list[float]:
    return [
        data.value
        for frame in frames
        if isinstance(frame, MetricsFrame)
        for data in frame.data
        if isinstance(data, TTFBMetricsData)
    ]


@pytest.mark.asyncio
async def test_ttfb_is_anchored_to_the_vad_stop_frame(connect):
    """TTFB has to run from the real end of speech, like every other STT service.

    Sarvam's own `vad.speech_end` only arrives once the server's silence window
    has elapsed, so timing from it would report a shorter interval than the
    rest of the services do. The VAD frame carries the stop delay needed to
    place the actual boundary.
    """
    service = SarvamRealtimeSTTService(api_key="test-key")

    async with _running(service, enable_metrics=True) as (_, after):
        websocket = connect.sockets[0]

        # The provider boundary alone must not start the measurement.
        websocket.feed(
            {"event": "vad.speech_start"},
            {"event": "vad.speech_end"},
            {"event": "transcript.final", "text": "first"},
        )
        await after.wait_for(TranscriptionFrame)
        assert _ttfb_values(after.frames) == []

        # The user stopped 0.2 s before the VAD decided, one second ago.
        await _send(service, VADUserStoppedSpeakingFrame(stop_secs=0.2, timestamp=time.time() - 1))
        websocket.feed({"event": "transcript.final", "text": "second"})
        await after.wait_for(TranscriptionFrame, 2)

    [ttfb] = _ttfb_values(after.frames)
    assert 1.2 <= ttfb < 2.0


@pytest.mark.asyncio
async def test_session_end_mid_utterance_completes_the_turn(connect):
    service = SarvamRealtimeSTTService(api_key="test-key")

    async with _running(service) as (_, after):
        connect.sockets[0].feed(
            {"event": "vad.speech_start"},
            {"event": "session.end", "audio_duration_s": 1.0},
        )
        await after.wait_for(ProposedUserStoppedSpeakingFrame)

    assert _speech_boundaries(after.frames) == [
        ProposedUserStartedSpeakingFrame,
        ProposedUserStoppedSpeakingFrame,
    ]


@pytest.mark.asyncio
async def test_socket_drop_mid_utterance_completes_the_turn(connect):
    """A dropped socket must still close the turn.

    With reconnection off, the boundary can never arrive on its own and
    external turn aggregation would wait on it forever.
    """
    service = SarvamRealtimeSTTService(api_key="test-key", reconnect_on_error=False)

    async with _running(service) as (_, after):
        # The socket dies after speech starts, with no matching `vad.speech_end`.
        websocket = connect.sockets[0]
        websocket.feed({"event": "vad.speech_start"})
        websocket.drop()
        await after.wait_for(ProposedUserStoppedSpeakingFrame)

    assert _speech_boundaries(after.frames) == [
        ProposedUserStartedSpeakingFrame,
        ProposedUserStoppedSpeakingFrame,
    ]


@pytest.mark.asyncio
async def test_disconnect_tolerates_socket_closing_during_flush(connect):
    connect.socket_kwargs = {"fail_send": True}
    service = SarvamRealtimeSTTService(api_key="test-key")

    async with _running(service) as (before, _):
        # Less than one chunk, so it is only sent by the flush on disconnect.
        await _send(
            service,
            InputAudioRawFrame(audio=b"\x01" * 400, sample_rate=16000, num_channels=1),
            EndFrame(),
        )

        assert connect.sockets[0].state is State.CLOSED
        assert any("flush failed" in error.error for error in before.of(ErrorFrame))


@pytest.mark.asyncio
async def test_confidence_defaults_to_one_when_not_numeric(connect):
    service = SarvamRealtimeSTTService(api_key="test-key")

    async with _running(service) as (_, after):
        connect.sockets[0].feed(
            {"event": "transcript.partial", "text": "hi"},
            {"event": "transcript.final", "text": "hi", "confidence": 0.42},
        )
        await after.wait_for(TranscriptionFrame)

    transcripts = after.of(InterimTranscriptionFrame, TranscriptionFrame)
    assert transcripts[0].result["confidence"] == 1.0
    assert transcripts[1].result["confidence"] == 0.42


@pytest.mark.asyncio
@pytest.mark.parametrize(("language_code", "language"), [("hi-IN", "hi-IN"), ("auto", None)])
async def test_deprecated_language_code_sets_language(connect, language_code, language):
    with pytest.warns(DeprecationWarning, match="language_code"):
        service = SarvamRealtimeSTTService(
            api_key="test-key",
            settings=SarvamRealtimeSTTService.Settings(
                language=Language.EN_IN, language_code=language_code
            ),
        )

    assert service.settings.language == language
    assert (await _query(service, connect))["language_code"] == [language_code]


@pytest.mark.asyncio
async def test_deprecated_language_code_delta_is_sent_as_language(connect):
    service = SarvamRealtimeSTTService(api_key="test-key")

    async with _running(service):
        with pytest.warns(DeprecationWarning, match="language_code"):
            await _send(service, _update(SarvamRealtimeSTTService.Settings(language_code="auto")))

        assert connect.sockets[0].sent == [
            json.dumps({"event": "config.update", "language_code": "auto"})
        ]
    assert service.settings.language is None


def test_service_metadata_recommends_external_turn_strategies_in_vad_mode():
    service = SarvamRealtimeSTTService(api_key="test-key")
    frame = service.service_metadata_frame()
    assert isinstance(frame.user_turn_strategies, ExternalUserTurnStrategies)


@pytest.mark.parametrize("should_interrupt", [True, False])
def test_should_interrupt_reaches_the_turn_strategies(should_interrupt):
    """The strategies own the interruption, so the setting has to travel to them.

    Keeping it in the service would leave a pipeline that pins its own
    `ExternalUserTurnStrategies` interrupting regardless.
    """
    service = SarvamRealtimeSTTService(api_key="test-key", should_interrupt=should_interrupt)
    strategies = service.service_metadata_frame().user_turn_strategies
    assert isinstance(strategies, ExternalUserTurnStrategies)
    assert strategies.enable_interruptions is should_interrupt


def test_service_metadata_leaves_turn_strategies_unset_in_manual_mode():
    service = SarvamRealtimeSTTService(
        api_key="test-key",
        endpointing="manual",
    )
    frame = service.service_metadata_frame()
    assert frame.user_turn_strategies is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kwargs", "reconnects"), [({}, True), ({"reconnect_on_error": False}, False)]
)
async def test_reconnect_on_error_defaults_on_and_can_be_turned_off(connect, kwargs, reconnects):
    service = _fast_reconnect(**kwargs)

    async with _running(service):
        connect.sockets[0].drop()
        if reconnects:
            await _until(lambda: len(connect.sockets) == 2)
        else:
            await _until(lambda: not service.is_usable)

    assert len(connect.sockets) == (2 if reconnects else 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "receive_error",
    [
        ConnectionClosedError(Close(1006, "Abnormal closure"), None),
        RuntimeError("unexpected receive failure"),
    ],
)
async def test_receive_errors_are_reported_without_reconnect(connect, receive_error):
    service = SarvamRealtimeSTTService(api_key="test-key", reconnect_on_error=False)
    connection_errors = _count_event(service, "on_connection_error")

    async with _running(service):
        connect.sockets[0].drop(receive_error)
        # With reconnection off, a dropped socket ends transcription for the
        # session and a switcher has to stop handing this service audio.
        await _until(lambda: not service.is_usable)
        await _until(lambda: connection_errors)

    assert len(connect.sockets) == 1
    assert len(connection_errors) == 1


@pytest.mark.asyncio
async def test_intentional_disconnect_leaves_the_service_usable(connect):
    """Teardown ends the same loop, and must not be read as a failure."""
    connect.socket_kwargs = {"drop_on_end": True}
    service = SarvamRealtimeSTTService(api_key="test-key")

    async with _running(service):
        await _send(service, EndFrame())

        assert service.is_usable is True


@pytest.mark.asyncio
async def test_sarvam_error_is_reported_without_reconnect(connect):
    service = SarvamRealtimeSTTService(api_key="test-key", reconnect_on_error=False)
    connection_errors = _count_event(service, "on_connection_error")

    async with _running(service) as (before, _):
        websocket = connect.sockets[0]
        websocket.feed(
            {
                "event": "error",
                "code": "invalid_subscription_key",
                "message": "Invalid subscription key",
                "is_fatal": True,
            }
        )
        websocket.drop()
        await _until(lambda: connection_errors)

    errors = before.of(ErrorFrame)
    assert "invalid_subscription_key" in errors[0].error
    assert errors[0].fatal is False
    assert len(connect.sockets) == 1
    assert len(connection_errors) == 1


async def _run_against_local_sarvam(*, close_first):
    """Stream 2 s of audio to a local stand-in for the realtime endpoint.

    Each connection answers 500 ms of audio with one final transcript. The
    first connection is then closed with ``close_first`` (a close code and
    reason). The extra audio gives the second connection time to answer after
    the reconnect.
    """
    handshakes = 0

    def process_request(connection, request):
        nonlocal handshakes
        handshakes += 1

    async def handle_connection(websocket):
        connection, chunks = handshakes, 0
        await websocket.send(_SESSION_BEGIN)
        async for message in websocket:
            if json.loads(message)["event"] != "audio_input":
                continue
            chunks += 1
            if chunks == 10:
                text = f"hello from connection {connection}"
                await websocket.send(json.dumps({"event": "transcript.final", "text": text}))
                if connection == 1:
                    await websocket.close(*close_first)
                    return

    async with serve(handle_connection, "127.0.0.1", 0, process_request=process_request) as server:
        port = server.sockets[0].getsockname()[1]
        service = SarvamRealtimeSTTService(
            api_key="test-key", base_url=f"ws://127.0.0.1:{port}/ws", sample_rate=8000
        )
        frames = []
        for _ in range(100):
            frames += [
                InputAudioRawFrame(audio=b"\0\0" * 160, sample_rate=8000, num_channels=1),
                SleepFrame(sleep=0.02),
            ]
        down, _ = await run_test(
            service,
            frames_to_send=frames,
            pipeline_params=PipelineParams(audio_in_sample_rate=8000),
        )

    transcripts = [frame.text for frame in down if isinstance(frame, TranscriptionFrame)]
    return service, handshakes, transcripts


@pytest.mark.asyncio
async def test_dropped_connection_is_reopened():
    """Sarvam documents 1011 as an internal error to retry with backoff."""
    service, handshakes, transcripts = await _run_against_local_sarvam(
        close_first=(1011, "internal server error")
    )

    assert handshakes == 2
    assert transcripts == ["hello from connection 1", "hello from connection 2"]
    assert service.is_usable is True


@dataclass
class _FakeSarvamRealtime:
    """A local stand-in for the realtime endpoint, counting audio per connection."""

    # Open an utterance on the first connection just before dropping it.
    drop_mid_utterance: bool = False
    # Send the utterance's final before dropping, so nothing is left pending.
    final_before_drop: bool = False
    # Continue speaking on the second connection: a new utterance.
    resume_utterance: bool = False
    drop_first_after: int | None = None
    # Reject every handshake after this many.
    reject_after: int | None = None
    # Open an utterance on the first connection after this many audio chunks;
    # it is never finalized.
    open_utterance_after: int | None = None
    # How many connections, from the first, never get session.begin; None for all.
    unconfirmed: int | None = 0
    # Close every connection as Sarvam does for a rejected parameter.
    reject_settings: bool = False
    # Answer every connection with this error event, then close it with
    # `error_close_code`, as Sarvam does when it refuses a connection.
    error_event: dict | None = None
    error_close_code: int = 1003
    handshakes: int = 0
    audio_per_connection: list[int] = field(default_factory=list)

    async def process_request(self, connection, request):
        self.handshakes += 1
        if self.reject_after is not None and self.handshakes > self.reject_after:
            return connection.respond(HTTPStatus.SERVICE_UNAVAILABLE, "unavailable\n")
        return None

    async def handle(self, websocket):
        index = len(self.audio_per_connection)
        self.audio_per_connection.append(0)
        if self.reject_settings:
            await websocket.close(4000, "Invalid model")
            return
        if self.error_event is not None:
            await websocket.send(json.dumps(self.error_event))
            await websocket.close(self.error_close_code, self.error_event["message"])
            return
        if self.unconfirmed is not None and index >= self.unconfirmed:
            await websocket.send(_SESSION_BEGIN)
        async for message in websocket:
            if json.loads(message)["event"] != "audio_input":
                continue
            self.audio_per_connection[index] += 1
            count = self.audio_per_connection[index]
            if index == 0 and count == self.open_utterance_after:
                await self.send_event(websocket, "vad.speech_start")
                await self.send_event(websocket, "transcript.partial", "hello there")
            if index == 1 and self.resume_utterance and count == 3:
                await self.send_event(websocket, "vad.speech_start")
                await self.send_event(websocket, "vad.speech_end")
                await self.send_event(websocket, "transcript.final", "how are you")
            if index == 0 and count == self.drop_first_after:
                if self.drop_mid_utterance:
                    await self.send_event(websocket, "vad.speech_start")
                    await self.send_event(websocket, "transcript.partial", "hello there")
                    if self.final_before_drop:
                        await self.send_event(websocket, "vad.speech_end")
                        await self.send_event(websocket, "transcript.final", "hello there")
                    await asyncio.sleep(0.05)
                websocket.transport.abort()
                return

    @staticmethod
    async def send_event(websocket, event: str, text: str | None = None):
        message = {"event": event}
        if text is not None:
            message["text"] = text
        await websocket.send(json.dumps(message))


async def _run_fake_sarvam(
    server: _FakeSarvamRealtime,
    seconds: float,
    **service_kwargs,
):
    async with serve(server.handle, "127.0.0.1", 0, process_request=server.process_request) as s:
        port = s.sockets[0].getsockname()[1]
        service = SarvamRealtimeSTTService(
            api_key="test-key",
            base_url=f"ws://127.0.0.1:{port}/ws",
            sample_rate=8000,
            **service_kwargs,
        )
        frames = []
        for _ in range(int(seconds / 0.02)):
            frames += [
                InputAudioRawFrame(audio=b"\0\0" * 160, sample_rate=8000, num_channels=1),
                SleepFrame(sleep=0.02),
            ]
        down, up = await run_test(
            service,
            frames_to_send=frames,
            pipeline_params=PipelineParams(audio_in_sample_rate=8000, enable_usage_metrics=True),
        )
        # Give a connection still being served time to record what it received.
        await asyncio.sleep(0.1)
    return service, down, up


def _transcripts(down) -> list[tuple[str, bool]]:
    return [(f.text, f.finalized) for f in down if isinstance(f, TranscriptionFrame)]


@pytest.mark.asyncio
async def test_an_utterance_cut_short_by_a_drop_ends_with_its_partial_transcript():
    server = _FakeSarvamRealtime(drop_first_after=10, drop_mid_utterance=True)

    _, down, _ = await _run_fake_sarvam(server, seconds=1.0)

    assert _transcripts(down) == [("hello there", False)]
    stops = [i for i, f in enumerate(down) if isinstance(f, ProposedUserStoppedSpeakingFrame)]
    transcript = next(i for i, f in enumerate(down) if isinstance(f, TranscriptionFrame))
    assert len(stops) == 1
    # The same order as a normal utterance: the boundary, then its transcript.
    assert stops[0] < transcript
    # Usage is reported ahead of the transcript, for the STT span it closes.
    assert _usage_seconds(down[:transcript])
    assert len(server.audio_per_connection) == 2


@pytest.mark.asyncio
async def test_a_finalized_utterance_is_not_repeated_after_a_drop():
    server = _FakeSarvamRealtime(
        drop_first_after=10, drop_mid_utterance=True, final_before_drop=True
    )

    _, down, _ = await _run_fake_sarvam(server, seconds=1.0)

    assert _transcripts(down) == [("hello there", True)]


@pytest.mark.asyncio
async def test_speech_continuing_after_a_drop_becomes_a_new_utterance():
    server = _FakeSarvamRealtime(
        drop_first_after=10, drop_mid_utterance=True, resume_utterance=True
    )

    _, down, _ = await _run_fake_sarvam(server, seconds=1.0)

    assert _transcripts(down) == [("hello there", False), ("how are you", True)]
    assert sum(isinstance(f, ProposedUserStoppedSpeakingFrame) for f in down) == 2


@pytest.mark.asyncio
async def test_an_utterance_ends_when_reconnecting_gives_up():
    server = _FakeSarvamRealtime(drop_first_after=10, drop_mid_utterance=True, reject_after=1)

    service, down, _ = await _run_fake_sarvam(
        server, seconds=1.0, reconnect_backoff_min_wait=0.01, reconnect_backoff_max_wait=0.01
    )

    assert _transcripts(down) == [("hello there", False)]
    assert sum(isinstance(f, ProposedUserStoppedSpeakingFrame) for f in down) == 1
    assert not service.is_usable


@pytest.mark.asyncio
async def test_stopping_mid_utterance_pushes_no_partial_transcript():
    server = _FakeSarvamRealtime(open_utterance_after=5)

    _, down, _ = await _run_fake_sarvam(server, seconds=0.4)

    assert _transcripts(down) == []


@pytest.mark.asyncio
async def test_an_unconfirmed_connection_is_retried():
    server = _FakeSarvamRealtime(unconfirmed=1)

    service, _, _ = await _run_fake_sarvam(server, seconds=0.5, connection_timeout=0.1)

    assert server.handshakes == 2
    assert server.audio_per_connection[1] > 0
    assert service.is_usable


@pytest.mark.asyncio
async def test_connections_that_never_confirm_are_given_up_after_three(monkeypatch):
    # As in production, the wait for session.begin outlasts the time after which
    # a connection counts as stable rather than a quick failure.
    monkeypatch.setattr(
        "pipecat.services.websocket_service.QuickFailureTracker",
        partial(QuickFailureTracker, min_stable_duration=0.05),
    )
    server = _FakeSarvamRealtime(unconfirmed=None)

    service, _, _ = await _run_fake_sarvam(server, seconds=1.0, connection_timeout=0.1)

    assert server.handshakes == 3
    assert not service.is_usable


@pytest.mark.asyncio
async def test_rejected_settings_are_not_retried():
    server = _FakeSarvamRealtime(reject_settings=True)

    service, _, up = await _run_fake_sarvam(server, seconds=0.5)

    assert server.handshakes == 1
    assert not service.is_usable
    errors = [f for f in up if isinstance(f, ErrorFrame)]
    assert errors[0].category == ErrorCategory.INVALID_REQUEST
    assert "Invalid model" in errors[0].error


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "code,status_code,close_code,category",
    [
        ("invalid_subscription_key", 401, 1003, ErrorCategory.AUTHENTICATION),
        ("beta_access_required", 403, 4000, ErrorCategory.AUTHORIZATION),
        ("invalid_model", 400, 4000, ErrorCategory.INVALID_REQUEST),
    ],
)
async def test_permanent_error_event_is_not_retried(code, status_code, close_code, category):
    """A refused key, model or account fails the same way on every reconnect."""
    server = _FakeSarvamRealtime(
        error_event={
            "event": "error",
            "code": code,
            "message": "refused",
            "is_fatal": True,
            "status_code": status_code,
        },
        error_close_code=close_code,
    )

    service, _, up = await _run_fake_sarvam(server, seconds=0.5)

    assert server.handshakes == 1
    assert not service.is_usable
    errors = [f for f in up if isinstance(f, ErrorFrame)]
    assert len(errors) == 1
    assert errors[0].category == category


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "code,status_code,category",
    [
        ("rate_limit_exceeded", 429, ErrorCategory.RATE_LIMIT),
        ("quota_exceeded", 402, ErrorCategory.QUOTA),
    ],
)
async def test_transient_error_event_is_retried(code, status_code, category):
    """Sarvam closes a rate limit and exhausted credits with the same 1003 as a bad key."""
    server = _FakeSarvamRealtime(
        error_event={
            "event": "error",
            "code": code,
            "message": "try later",
            "is_fatal": True,
            "status_code": status_code,
        }
    )

    _, _, up = await _run_fake_sarvam(server, seconds=0.5)

    assert server.handshakes > 1
    errors = [f for f in up if isinstance(f, ErrorFrame)]
    assert errors[0].category == category


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message,category",
    [
        ({"code": "invalid_subscription_key", "is_fatal": True}, ErrorCategory.AUTHENTICATION),
        (
            {"code": "invalid_subscription_key", "status_code": 401, "is_fatal": True},
            ErrorCategory.AUTHENTICATION,
        ),
        ({"code": "model_unavailable", "status_code": 503, "is_fatal": True}, ErrorCategory.SERVER),
        (
            {"code": "session_time_limit_exceeded", "status_code": 408, "is_fatal": True},
            ErrorCategory.UNKNOWN,
        ),
        ({"code": "transcriber_error", "is_fatal": False}, ErrorCategory.UNKNOWN),
        # A rejected config.update: the session carries on, so it stays uncategorized.
        (
            {"code": "invalid_config", "status_code": 400, "is_fatal": False},
            ErrorCategory.UNKNOWN,
        ),
        ({"code": "invalid_subscription_key", "status_code": 401}, ErrorCategory.UNKNOWN),
        ({"code": 401, "status_code": True, "is_fatal": True}, ErrorCategory.UNKNOWN),
    ],
)
async def test_error_event_category(connect, message, category):
    service = SarvamRealtimeSTTService(api_key="test-key")

    async with _running(service) as (before, _):
        connect.sockets[0].feed({"event": "error", **message})
        errors = await before.wait_for(ErrorFrame)

    assert errors[0].category == category


@pytest.mark.asyncio
async def test_connected_fires_once_the_session_begins(connect):
    service = SarvamRealtimeSTTService(api_key="test-key")
    connected = _count_event(service, "on_connected")

    async with _running(service) as (_, after):
        await _until(lambda: connected)
        # The session's request id is attached to what it transcribes.
        connect.sockets[0].feed({"event": "transcript.partial", "text": "hello"})
        [interim] = await after.wait_for(InterimTranscriptionFrame)

    assert len(connected) == 1
    assert interim.result["request_id"] == "test-request"


@pytest.mark.asyncio
async def test_a_connection_closed_before_the_session_begins_is_not_connected(connect):
    connect.socket_kwargs = {"confirm": False}
    service = SarvamRealtimeSTTService(api_key="test-key", reconnect_on_error=False)
    connected = _count_event(service, "on_connected")
    connection_errors = _count_event(service, "on_connection_error")

    async with _running(service):
        connect.sockets[0].drop()
        await _until(lambda: connection_errors)

    assert connected == []


@pytest.mark.asyncio
async def test_undecodable_messages_are_skipped(connect):
    service = SarvamRealtimeSTTService(api_key="test-key")

    async with _running(service) as (_, after):
        connect.sockets[0].feed(
            b"\x00\x01", "not json", {"event": "transcript.partial", "text": "hello"}
        )
        interims = await after.wait_for(InterimTranscriptionFrame)

    assert [f.text for f in interims] == ["hello"]


@pytest.mark.asyncio
async def test_reconnect_restarts_the_audio_position(connect):
    """A new session's speech-end position counts from its own start."""
    service = _fast_reconnect()
    connected = _count_event(service, "on_connected")

    async with _running(service) as (_, after):
        await _until(lambda: connected)
        await _send_audio(service, 3.0)
        connect.sockets[0].drop()
        await _until(lambda: len(connected) == 2)

        await _send_audio(service, 0.5)
        connect.sockets[1].feed(
            {"event": "vad.speech_start"},
            {"event": "vad.speech_end"},
            {"event": "transcript.final", "text": "hello"},
        )
        [transcript] = await after.wait_for(TranscriptionFrame)

    assert transcript.result["speech_end_audio_position_s"] == 0.5


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("boundaries", "resent"),
    [
        ([VADUserStartedSpeakingFrame], True),
        ([VADUserStartedSpeakingFrame, VADUserStoppedSpeakingFrame], False),
    ],
)
async def test_reconnect_reopens_an_open_manual_turn(connect, boundaries, resent):
    """Sarvam ignores a `speech_end` whose `speech_start` went to the old session."""
    service = _fast_reconnect(endpointing="manual")
    connected = _count_event(service, "on_connected")

    async with _running(service):
        await _until(lambda: connected)
        await _send(service, *(boundary() for boundary in boundaries))
        connect.sockets[0].drop()
        await _until(lambda: len(connected) == 2)

        expected = [json.dumps({"event": "speech_start"})] if resent else []
        assert connect.sockets[1].sent == expected


@pytest.mark.asyncio
async def test_error_preserves_raw_payload(connect):
    service = SarvamRealtimeSTTService(api_key="test-key")

    async with _running(service) as (before, _):
        connect.sockets[0].feed(
            {
                "event": "error",
                "code": "invalid_subscription_key",
                "message": "Invalid subscription key",
                "is_fatal": True,
                "status_code": 1003,
            }
        )
        errors = await before.wait_for(ErrorFrame)

    assert "invalid_subscription_key" in errors[0].error
    assert errors[0].exception is None
    assert errors[0].fatal is False


@pytest.mark.asyncio
async def test_realtime_keyterms_are_json_encoded_and_copied(connect):
    terms = ["New Delhi", "नाम", 'quote" & plus+', "x" * 64] + [f"term{i}" for i in range(46)]
    service = SarvamRealtimeSTTService(
        api_key="test-key",
        settings=SarvamRealtimeSTTService.Settings(model="saaras:v4"),
        keyterms=terms,
    )
    expected = list(terms)
    terms.append("not part of the connection")

    query = await _query(service, connect)

    assert json.loads(query["keyterms"][0]) == expected
    assert query["model"] == ["saaras:v4"]
    assert query["language_code"] == ["en-IN"]


@pytest.mark.asyncio
async def test_realtime_query_has_no_keyterms_by_default(connect):
    query = await _query(SarvamRealtimeSTTService(api_key="test-key"), connect)

    assert "keyterms" not in query


@pytest.mark.parametrize("keyterms", [None, [], ["New Delhi", "नाम", 'quote" & plus+']])
@pytest.mark.asyncio
async def test_legacy_sdk_carries_keyterms_on_every_connection(monkeypatch, keyterms):
    queries = []
    headers = []

    @asynccontextmanager
    async def fake_connect(url, **kwargs):
        queries.append(parse_qs(urlparse(url).query))
        headers.append(kwargs["extra_headers"])
        yield _FakeWebsocket(confirm=False)

    monkeypatch.setattr(
        "sarvamai.speech_to_text_streaming.client.websockets_client_connect", fake_connect
    )
    service = SarvamSTTService(api_key="test-key", sample_rate=16000, keyterms=keyterms)
    expected = list(keyterms) if keyterms is not None else None
    if keyterms is not None:
        keyterms.append("not part of the connection")

    async with _running(service):
        # A language change reconnects to apply it.
        await _send(service, _update(STTSettings(language=Language.HI_IN)))

    assert len(queries) == 2
    for query in queries:
        if expected is None:
            assert "keyterms" not in query
        else:
            assert json.loads(query["keyterms"][0]) == expected
        assert query["model"] == ["saaras:v4"]
        assert query["sample_rate"] == ["16000"]
    assert all(h["User-Agent"] == _USER_AGENT for h in headers)


@pytest.mark.asyncio
async def test_realtime_websocket_receives_keyterms():
    queries = []

    async def capture(websocket):
        queries.append(parse_qs(urlparse(websocket.request.path).query))
        await websocket.wait_closed()

    async with serve(capture, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        service = SarvamRealtimeSTTService(
            api_key="test-key",
            base_url=f"ws://127.0.0.1:{port}",
            settings=SarvamRealtimeSTTService.Settings(model="saaras:v4"),
            keyterms=["New Delhi", "नाम"],
        )
        await run_test(service, frames_to_send=[])
    assert json.loads(queries[0]["keyterms"][0]) == ["New Delhi", "नाम"]


@pytest.mark.asyncio
async def test_update_config_sends_keyterms_as_a_json_array(connect):
    service = SarvamRealtimeSTTService(api_key="test-key", keyterms=["New Delhi"])
    terms = ["Sarvam", "नाम"]

    async with _running(service):
        await service.update_config(keyterms=terms)
        terms.append("not part of the update")

        # config.update takes the list itself; only the query string wants it
        # JSON-encoded into a string.
        assert connect.sockets[0].sent == [
            json.dumps({"event": "config.update", "keyterms": ["Sarvam", "नाम"]})
        ]
    assert service.settings.keyterms == ["Sarvam", "नाम"]


@pytest.mark.asyncio
async def test_updated_keyterms_survive_a_reconnect(connect):
    service = _fast_reconnect(keyterms=["New Delhi"])

    async with _running(service):
        await _send(service, _update(SarvamRealtimeSTTService.Settings(keyterms=["Sarvam"])))

        assert connect.sockets[0].sent == [
            json.dumps({"event": "config.update", "keyterms": ["Sarvam"]})
        ]

        # A reconnect rebuilds the query from the settings store, so it has to
        # carry the updated terms and not the ones the service was built with.
        connect.sockets[0].drop()
        await _until(lambda: len(connect.urls) == 2)

    assert json.loads(connect.query(1)["keyterms"][0]) == ["Sarvam"]


@pytest.mark.asyncio
async def test_keyterms_can_be_cleared_mid_stream(connect):
    service = _fast_reconnect(keyterms=["New Delhi"])

    async with _running(service):
        await _send(service, _update(SarvamRealtimeSTTService.Settings(keyterms=None)))

        assert connect.sockets[0].sent == [json.dumps({"event": "config.update", "keyterms": None})]

        connect.sockets[0].drop()
        await _until(lambda: len(connect.urls) == 2)

    assert "keyterms" not in connect.query(1)


@pytest.mark.asyncio
async def test_settings_keyterms_take_precedence_over_the_constructor_argument(connect):
    service = SarvamRealtimeSTTService(
        api_key="test-key",
        keyterms=["New Delhi"],
        settings=SarvamRealtimeSTTService.Settings(keyterms=["Sarvam"]),
    )

    assert json.loads((await _query(service, connect))["keyterms"][0]) == ["Sarvam"]


# ---------------------------------------------------------------------------
# SarvamSTTService: reconnecting, against a local server
# ---------------------------------------------------------------------------


class _SarvamServer:
    """A local WebSocket server the Sarvam SDK connects to.

    Keeps each connection and the messages it received, in order. A connection
    is closed on arrival with the matching entry of ``close_on_connect``, if
    there is one, or refused with ``refuse_status``.
    """

    def __init__(self):
        self.connections: list = []
        self.received: list[list[dict]] = []
        self.attempts = 0
        self.refuse_status: HTTPStatus | None = None
        self.close_on_connect: tuple[int, str] | None = None

    def process_request(self, connection, request):
        self.attempts += 1
        if self.refuse_status:
            return connection.respond(self.refuse_status, "")
        return None

    async def handle(self, websocket):
        messages: list[dict] = []
        self.connections.append(websocket)
        self.received.append(messages)
        if self.close_on_connect:
            await websocket.close(*self.close_on_connect)
            return
        with suppress(ConnectionClosedError):
            async for message in websocket:
                messages.append(json.loads(message))

    async def send_vad_signal(self, index: int, signal: str):
        await self.connections[index].send(
            json.dumps({"type": "events", "data": {"signal_type": signal, "occured_at": 1.0}})
        )

    async def reach_session_limit(self, index: int):
        """Close a connection the way Sarvam does once it has lasted 2 hours."""
        await self.connections[index].close(1008, "Session time limit exceeded")

    def audio_count(self, index: int) -> int:
        return sum("audio" in message for message in self.received[index])


@pytest_asyncio.fixture
async def sarvam_server(monkeypatch):
    server = _SarvamServer()
    async with serve(
        server.handle, "127.0.0.1", 0, process_request=server.process_request
    ) as listener:
        url = f"ws://127.0.0.1:{listener.sockets[0].getsockname()[1]}"
        monkeypatch.setattr(
            "pipecat.services.sarvam.stt.AsyncSarvamAI",
            partial(AsyncSarvamAI, environment=SarvamAIEnvironment(base=url, production=url)),
        )
        yield server


def _reconnecting_stt(**kwargs) -> SarvamSTTService:
    kwargs = {
        "reconnect_backoff_min_wait": 0.01,
        "reconnect_backoff_max_wait": 0.01,
        **kwargs,
    }
    return SarvamSTTService(api_key="test-key", **kwargs)


@pytest.mark.asyncio
async def test_session_limit_opens_a_new_connection_that_gets_the_audio(sarvam_server):
    service = _reconnecting_stt()
    connected = _count_event(service, "on_connected")
    disconnected = _count_event(service, "on_disconnected")
    connection_errors = _count_event(service, "on_connection_error")

    async with _running(service) as (before, after):
        await _until(lambda: len(sarvam_server.connections) == 1)
        await sarvam_server.reach_session_limit(0)
        await _until(lambda: len(connected) == 2)

        await _send_audio(service, 0.1)
        await _until(lambda: sarvam_server.audio_count(1) == 2)
        await sarvam_server.connections[1].send(
            json.dumps(
                {
                    "type": "data",
                    "data": {
                        "request_id": "r",
                        "transcript": "hello",
                        "metrics": {"audio_duration": 0.1, "processing_latency": 0.1},
                    },
                }
            )
        )
        transcripts = await after.wait_for(TranscriptionFrame)

        assert transcripts[0].text == "hello"
        assert service.is_usable
        assert len(disconnected) == 1
        assert not connection_errors
        assert not before.of(ErrorFrame)
    await _until(lambda: len(disconnected) == 2)
    assert len(sarvam_server.connections) == 2


@pytest.mark.asyncio
async def test_session_limit_mid_turn_ends_the_turn(sarvam_server):
    service = _reconnecting_stt(settings=SarvamSTTService.Settings(vad_signals=True))
    stopped = _count_event(service, "on_speech_stopped")

    # Speech starts right before the close, so its start is still being reported
    # when the connection ends.
    @service.event_handler("on_before_push_frame")
    async def delay_speech_start(_service, frame):
        if isinstance(frame, ProposedUserStartedSpeakingFrame):
            await asyncio.sleep(0.05)

    async with _running(service) as (_, after):
        await _until(lambda: len(sarvam_server.connections) == 1)
        await sarvam_server.send_vad_signal(0, "START_SPEECH")
        await sarvam_server.reach_session_limit(0)
        await after.wait_for(ProposedUserStoppedSpeakingFrame)
        await _until(lambda: len(sarvam_server.connections) == 2)

        # The next turn is the new connection's to report.
        await sarvam_server.send_vad_signal(1, "START_SPEECH")
        await after.wait_for(ProposedUserStartedSpeakingFrame, 2)
        await sarvam_server.send_vad_signal(1, "END_SPEECH")
        await after.wait_for(ProposedUserStoppedSpeakingFrame, 2)
        await _until(lambda: len(stopped) == 2)

    turn = [ProposedUserStartedSpeakingFrame, ProposedUserStoppedSpeakingFrame]
    assert _speech_boundaries(after.frames) == turn * 2


@pytest.mark.asyncio
async def test_session_limit_between_turns_reports_no_turn_end(sarvam_server):
    service = _reconnecting_stt(settings=SarvamSTTService.Settings(vad_signals=True))

    async with _running(service) as (_, after):
        await _until(lambda: len(sarvam_server.connections) == 1)
        await sarvam_server.send_vad_signal(0, "START_SPEECH")
        await sarvam_server.send_vad_signal(0, "END_SPEECH")
        await after.wait_for(ProposedUserStoppedSpeakingFrame)
        await sarvam_server.reach_session_limit(0)
        await _until(lambda: len(sarvam_server.connections) == 2)

    assert len(after.of(ProposedUserStoppedSpeakingFrame)) == 1


@pytest.mark.asyncio
async def test_settings_change_mid_turn_ends_the_turn(sarvam_server):
    service = _reconnecting_stt(settings=SarvamSTTService.Settings(vad_signals=True))

    async with _running(service) as (_, after):
        await _until(lambda: len(sarvam_server.connections) == 1)
        await sarvam_server.send_vad_signal(0, "START_SPEECH")
        await after.wait_for(ProposedUserStartedSpeakingFrame)
        await _send(service, _update(STTSettings(language=Language.HI_IN)))
        await after.wait_for(ProposedUserStoppedSpeakingFrame)
        await _until(lambda: len(sarvam_server.connections) == 2)
        # The intentional close is not a drop to recover from as well.
        await asyncio.sleep(0.1)

    assert len(sarvam_server.connections) == 2


@pytest.mark.asyncio
async def test_settings_change_while_a_lost_turn_is_ending_still_ends_it(sarvam_server):
    service = _reconnecting_stt(settings=SarvamSTTService.Settings(vad_signals=True))
    ending = asyncio.Event()

    @service.event_handler("on_before_push_frame")
    async def delay_speech_stop(_service, frame):
        if isinstance(frame, ProposedUserStoppedSpeakingFrame):
            ending.set()
            await asyncio.sleep(0.05)

    async with _running(service) as (_, after):
        await _until(lambda: len(sarvam_server.connections) == 1)
        await sarvam_server.send_vad_signal(0, "START_SPEECH")
        await after.wait_for(ProposedUserStartedSpeakingFrame)
        await sarvam_server.reach_session_limit(0)
        await asyncio.wait_for(ending.wait(), 2)
        # Cancels the receive task, which is what noticed the close.
        await _send(service, _update(STTSettings(language=Language.HI_IN)))

        assert _speech_boundaries(after.frames) == [
            ProposedUserStartedSpeakingFrame,
            ProposedUserStoppedSpeakingFrame,
        ]


@pytest.mark.asyncio
async def test_audio_and_turn_ends_are_dropped_quietly_while_reconnecting(sarvam_server):
    # Long enough that the service is still waiting to retry when the test ends.
    service = _reconnecting_stt(reconnect_backoff_min_wait=30, reconnect_backoff_max_wait=30)
    connection_errors = _count_event(service, "on_connection_error")

    async with _running(service) as (before, _):
        await _until(lambda: len(sarvam_server.connections) == 1)
        sarvam_server.refuse_status = HTTPStatus.SERVICE_UNAVAILABLE
        await sarvam_server.reach_session_limit(0)
        # Sent from before the service has seen the close until after it has.
        await _send_audio(service, 0.5)
        await _until(lambda: connection_errors)
        await _send_audio(service, 0.5)
        await _send(service, VADUserStoppedSpeakingFrame())

        errors = before.of(ErrorFrame)
        assert len(errors) == 1
        assert "reconnection attempt 1 failed" in errors[0].error
        assert service.is_usable


@pytest.mark.asyncio
async def test_settings_rejected_on_connecting_are_not_retried(sarvam_server):
    sarvam_server.close_on_connect = (4000, "Invalid model")
    service = _reconnecting_stt()
    connection_errors = _count_event(service, "on_connection_error")

    async with _running(service) as (before, _):
        await _until(lambda: not service.is_usable)
        await _until(lambda: before.of(ErrorFrame))
        await asyncio.sleep(0.1)

        errors = before.of(ErrorFrame)
        assert [error.category for error in errors] == [ErrorCategory.INVALID_REQUEST]
        assert "Invalid model" in errors[0].error
        assert len(connection_errors) == 1
    assert sarvam_server.attempts == 1


@pytest.mark.asyncio
async def test_repeated_immediate_closes_give_up(sarvam_server):
    sarvam_server.close_on_connect = (1008, "Session time limit exceeded")
    service = _reconnecting_stt()
    connection_errors = _count_event(service, "on_connection_error")

    async with _running(service):
        await _until(lambda: not service.is_usable)
        await _until(lambda: connection_errors)
        await asyncio.sleep(0.1)

    assert sarvam_server.attempts == QuickFailureTracker().max_consecutive_failures


@pytest.mark.asyncio
async def test_failed_reconnects_give_up(sarvam_server):
    service = _reconnecting_stt()

    async with _running(service):
        await _until(lambda: len(sarvam_server.connections) == 1)
        sarvam_server.refuse_status = HTTPStatus.SERVICE_UNAVAILABLE
        await sarvam_server.reach_session_limit(0)
        await _until(lambda: not service.is_usable, timeout=5)
        attempts = sarvam_server.attempts
        await asyncio.sleep(0.1)

    # The first connection, then five attempts to replace it.
    assert attempts == sarvam_server.attempts == 6


@pytest.mark.asyncio
async def test_refused_connection_does_not_report_the_api_key(sarvam_server):
    sarvam_server.refuse_status = HTTPStatus.FORBIDDEN
    service = _reconnecting_stt()

    with _logged() as records:
        async with _running(service) as (before, _):
            errors = await before.wait_for(ErrorFrame)
            await _until(lambda: not service.is_usable)

    assert errors[0].category is ErrorCategory.AUTHORIZATION
    assert "test-key" not in str(errors[0].exception)
    assert not [record for record in records if "test-key" in record["message"]]
    assert sarvam_server.attempts == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("frame_type", [EndFrame, CancelFrame])
async def test_stopping_does_not_reconnect(sarvam_server, frame_type):
    service = _reconnecting_stt()
    disconnected = _count_event(service, "on_disconnected")

    async with _running(service) as (before, _):
        await _until(lambda: len(sarvam_server.connections) == 1)
        await _send(service, frame_type())
        await _until(lambda: disconnected)
        await asyncio.sleep(0.1)
        assert not before.of(ErrorFrame)

    assert len(disconnected) == 1
    assert sarvam_server.attempts == 1


@pytest.mark.asyncio
async def test_stopping_ends_a_reconnect_in_progress(sarvam_server):
    service = _reconnecting_stt(reconnect_backoff_min_wait=0.2, reconnect_backoff_max_wait=0.2)
    connection_errors = _count_event(service, "on_connection_error")

    async with _running(service):
        await _until(lambda: len(sarvam_server.connections) == 1)
        sarvam_server.refuse_status = HTTPStatus.SERVICE_UNAVAILABLE
        await sarvam_server.reach_session_limit(0)
        await _until(lambda: connection_errors)
        await _send(service, EndFrame())
        attempts = sarvam_server.attempts
        await asyncio.sleep(0.5)

    assert sarvam_server.attempts == attempts


@pytest.mark.asyncio
async def test_keepalive_carries_on_over_the_new_connection(sarvam_server):
    service = _reconnecting_stt(keepalive_timeout=0.01, keepalive_interval=0.02)

    async with _running(service):
        await _until(lambda: sarvam_server.connections and sarvam_server.audio_count(0))
        await sarvam_server.reach_session_limit(0)
        await _until(lambda: len(sarvam_server.connections) == 2)
        await _until(lambda: sarvam_server.audio_count(1))


# ---------------------------------------------------------------------------
# SarvamHttpSTTService (REST)
# ---------------------------------------------------------------------------


def _http_service(**kwargs) -> SarvamHttpSTTService:
    return SarvamHttpSTTService(api_key="test-key", **kwargs)


def _rest_response(transcript: str, language_code: str | None = None):
    from sarvamai.types.speech_to_text_response import SpeechToTextResponse

    return SpeechToTextResponse(transcript=transcript, language_code=language_code)


async def _run_stt(service: SarvamHttpSTTService, audio: bytes = b"RIFF-fake-wav"):
    return [frame async for frame in service.run_stt(audio)]


def _wav(seconds: float, sample_rate: int = 8000) -> bytes:
    """A WAV file of ``seconds`` of 16-bit mono audio."""
    from pipecat.audio.utils import pcm_to_wav

    return pcm_to_wav(b"\x01\x02" * int(sample_rate * seconds), sample_rate)


def _wav_seconds(audio: bytes) -> float:
    import io
    import wave

    with wave.open(io.BytesIO(audio)) as wav:
        return wav.getnframes() / wav.getframerate()


@pytest.mark.parametrize("model", sorted(MODEL_CONFIGS))
def test_http_accepts_websocket_models(model):
    """The REST endpoint offers the same models as the WebSocket one."""
    service = _http_service(settings=SarvamHttpSTTService.Settings(model=model))
    assert service.settings.model == model


def test_http_default_model():
    """Constructing without a model picks up the latest one, like the WS sibling."""
    service = _http_service()
    assert service.settings.model == "saaras:v4"


def test_http_unsupported_model_raises():
    """A model the REST service doesn't offer reports the allowed ones."""
    with pytest.raises(ValueError, match="saaras:v3, saaras:v4"):
        _http_service(settings=SarvamHttpSTTService.Settings(model="saarika:v2.5"))


@pytest.mark.asyncio
@pytest.mark.parametrize("model", sorted(MODEL_CONFIGS))
async def test_http_mode_accepted_by_each_model(sarvam_sdk, model):
    service = _http_service(mode="codemix", settings=SarvamHttpSTTService.Settings(model=model))
    sarvam_sdk.transcribe.return_value = _rest_response("hello")

    await _run_stt(service)

    assert sarvam_sdk.transcribe.await_args.kwargs["mode"] == "codemix"


@pytest.mark.asyncio
@pytest.mark.parametrize("model", sorted(MODEL_CONFIGS))
async def test_http_mode_defaults_to_transcribe(sarvam_sdk, model):
    service = _http_service(settings=SarvamHttpSTTService.Settings(model=model))
    sarvam_sdk.transcribe.return_value = _rest_response("hello")

    await _run_stt(service)

    assert sarvam_sdk.transcribe.await_args.kwargs["mode"] == "transcribe"


@pytest.mark.asyncio
async def test_http_run_stt_yields_transcription_inline(sarvam_sdk):
    """run_stt() transcribes the buffer and yields the frame itself, unlike the
    WebSocket services, whose run_stt() yields nothing."""
    service = _http_service(settings=SarvamHttpSTTService.Settings(model="saaras:v3"))
    sarvam_sdk.transcribe.return_value = _rest_response("मेरा ऑर्डर कहाँ है", language_code="hi-IN")

    frames = await _run_stt(service, b"RIFF-fake-wav")

    assert len(frames) == 1
    frame = frames[0]
    assert isinstance(frame, TranscriptionFrame)
    assert frame.text == "मेरा ऑर्डर कहाँ है"
    assert frame.language == Language.HI_IN

    kwargs = sarvam_sdk.transcribe.await_args.kwargs
    filename, audio, content_type = kwargs["file"]
    assert filename.endswith(".wav")
    assert audio == b"RIFF-fake-wav"
    assert content_type == "audio/wav"
    assert kwargs["model"] == "saaras:v3"
    assert kwargs["mode"] == "transcribe"
    # No language configured: auto-detect via Sarvam's "unknown".
    assert kwargs["language_code"] == "unknown"


@pytest.mark.asyncio
async def test_http_run_stt_sends_configured_language_and_mode_for_v4(sarvam_sdk):
    service = _http_service(
        mode="translate",
        settings=SarvamHttpSTTService.Settings(language=Language.EN_IN),
    )
    sarvam_sdk.transcribe.return_value = _rest_response("hello", language_code="en-IN")

    frames = await _run_stt(service)

    kwargs = sarvam_sdk.transcribe.await_args.kwargs
    assert kwargs["model"] == "saaras:v4"
    assert kwargs["language_code"] == "en-IN"
    assert kwargs["mode"] == "translate"
    assert "request_options" not in kwargs  # no keyterms configured
    assert frames[0].language == Language.EN_IN


@pytest.mark.asyncio
async def test_http_run_stt_sends_odia_code_without_warning(sarvam_sdk):
    """A configured language is sent as the Sarvam code the base class stored,
    without resolving it again (Odia's Sarvam code differs from its Language)."""
    service = _http_service(settings=SarvamHttpSTTService.Settings(language=Language.OR_IN))
    sarvam_sdk.transcribe.return_value = _rest_response("ନମସ୍କାର", language_code="od-IN")

    with _logged() as records:
        frames = await _run_stt(service)

    assert sarvam_sdk.transcribe.await_args.kwargs["language_code"] == "od-IN"
    assert frames[0].language == Language.OR_IN
    assert records == []


@pytest.mark.asyncio
async def test_http_run_stt_sends_keyterms_as_json_form_field(sarvam_sdk):
    service = _http_service(keyterms=["Sarvam", "New Delhi"])
    sarvam_sdk.transcribe.return_value = _rest_response("hello")

    await _run_stt(service)

    request_options = sarvam_sdk.transcribe.await_args.kwargs["request_options"]
    assert json.loads(request_options["additional_body_parameters"]["keyterms"]) == [
        "Sarvam",
        "New Delhi",
    ]


@pytest.mark.asyncio
async def test_http_run_stt_sends_short_segment_unchanged(sarvam_sdk):
    service = _http_service()
    sarvam_sdk.transcribe.return_value = _rest_response("hello")
    audio = _wav(30)

    await _run_stt(service, audio)

    assert sarvam_sdk.transcribe.await_count == 1
    assert sarvam_sdk.transcribe.await_args.kwargs["file"][1] == audio


@pytest.mark.asyncio
async def test_http_run_stt_splits_segment_over_30_seconds(sarvam_sdk):
    """The REST endpoint rejects audio over 30 seconds, so a longer segment is
    sent in pieces and the transcripts are joined into one frame."""
    service = _http_service()
    sarvam_sdk.transcribe.side_effect = [
        _rest_response("first part", language_code="hi-IN"),
        _rest_response("second part", language_code="hi-IN"),
        _rest_response("end"),
    ]

    frames = await _run_stt(service, _wav(65))

    pieces = [call.kwargs["file"][1] for call in sarvam_sdk.transcribe.await_args_list]
    assert [_wav_seconds(p) for p in pieces] == [30, 30, 5]
    assert len(frames) == 1
    assert frames[0].text == "first part second part end"
    assert frames[0].language == Language.HI_IN
    assert len(frames[0].result) == 3


@pytest.mark.asyncio
async def test_http_run_stt_split_failure_yields_error_frame(sarvam_sdk):
    service = _http_service()
    sarvam_sdk.transcribe.side_effect = [_rest_response("first part"), RuntimeError("piece failed")]

    frames = await _run_stt(service, _wav(45))

    assert len(frames) == 1
    assert isinstance(frames[0], ErrorFrame)
    assert "piece failed" in frames[0].error


@pytest.mark.asyncio
async def test_http_run_stt_prefers_detected_language(sarvam_sdk):
    """The language Sarvam detected wins over the configured one."""
    service = _http_service(settings=SarvamHttpSTTService.Settings(language=Language.EN_IN))
    sarvam_sdk.transcribe.return_value = _rest_response("नमस्ते", language_code="hi-IN")

    frames = await _run_stt(service)

    assert frames[0].language == Language.HI_IN


@pytest.mark.asyncio
async def test_http_run_stt_leaves_language_unset_when_undetected(sarvam_sdk):
    """With auto-detect configured and no code on the response, the frame
    carries no language rather than a guessed one."""
    service = _http_service()
    sarvam_sdk.transcribe.return_value = _rest_response("नमस्ते")

    frames = await _run_stt(service)

    assert frames[0].language is None


@pytest.mark.asyncio
async def test_http_run_stt_unrecognized_language_code_warns_once(sarvam_sdk):
    """A code the shared table lacks leaves the language unset and is warned
    about once per service, like the WebSocket sibling."""
    service = _http_service()
    sarvam_sdk.transcribe.return_value = _rest_response("text", language_code="xx-IN")

    with _logged() as records:
        first = await _run_stt(service)
        second = await _run_stt(service)

    assert first[0].language is None
    assert second[0].language is None
    assert len([r for r in records if "'xx-IN'" in r["message"]]) == 1


@pytest.mark.asyncio
async def test_http_run_stt_skips_empty_transcript(sarvam_sdk):
    service = _http_service()
    sarvam_sdk.transcribe.return_value = _rest_response("   ")

    frames = await _run_stt(service)

    assert frames == []


@pytest.mark.asyncio
async def test_http_run_stt_yields_error_frame_on_failure(sarvam_sdk):
    service = _http_service()
    sarvam_sdk.transcribe.side_effect = RuntimeError("boom")

    frames = await _run_stt(service)

    assert len(frames) == 1
    assert isinstance(frames[0], ErrorFrame)
    assert "boom" in frames[0].error


@pytest.mark.asyncio
async def test_http_update_settings_rejects_unsupported_model(sarvam_sdk):
    service = _http_service()

    async with _running(service):
        with pytest.raises(ValueError, match="saaras:v3, saaras:v4"):
            await _send(service, _update(STTSettings(model="saarika:v2.5")))

    # The store is untouched by the rejected delta.
    assert service.settings.model == "saaras:v4"


@pytest.mark.asyncio
async def test_http_update_settings_model_change_keeps_mode(sarvam_sdk):
    service = _http_service(
        mode="codemix", settings=SarvamHttpSTTService.Settings(model="saaras:v3")
    )
    sarvam_sdk.transcribe.return_value = _rest_response("hello")

    async with _running(service):
        await _send(service, _update(STTSettings(model="saaras:v4")))
        await _run_stt(service)

    assert sarvam_sdk.transcribe.await_args.kwargs["model"] == "saaras:v4"
    assert sarvam_sdk.transcribe.await_args.kwargs["mode"] == "codemix"


@pytest.mark.asyncio
async def test_http_segment_pipeline_emits_finalized_transcription(sarvam_sdk):
    """Driven by VAD frames in a pipeline, a segment comes back as one
    finalized TranscriptionFrame with usage metrics ahead of it."""
    sample_rate = 16000
    service = _http_service(sample_rate=sample_rate)
    sarvam_sdk.transcribe.return_value = _rest_response("chai aur samosa", language_code="hi-IN")

    pcm = b"\x01\x02" * sample_rate  # 1s of 16-bit mono audio
    received_down, _ = await run_test(
        service,
        frames_to_send=[
            VADUserStartedSpeakingFrame(),
            InputAudioRawFrame(audio=pcm, sample_rate=sample_rate, num_channels=1),
            VADUserStoppedSpeakingFrame(),
        ],
        pipeline_params=PipelineParams(enable_usage_metrics=True),
    )

    transcripts = [f for f in received_down if isinstance(f, TranscriptionFrame)]
    assert len(transcripts) == 1
    assert transcripts[0].text == "chai aur samosa"
    assert transcripts[0].finalized is True

    usage_indexes = [
        i
        for i, f in enumerate(received_down)
        if isinstance(f, MetricsFrame) and any(isinstance(d, STTUsageMetricsData) for d in f.data)
    ]
    assert len(usage_indexes) == 1
    assert usage_indexes[0] < received_down.index(transcripts[0])


def _timed_response(transcript: str, words, starts, ends, granularity: str = "word"):
    from sarvamai.types.speech_to_text_response import SpeechToTextResponse

    return SpeechToTextResponse(
        transcript=transcript,
        language_code="en-IN",
        timestamps={
            "words": words,
            "start_time_seconds": starts,
            "end_time_seconds": ends,
            "granularity": granularity,
        },
    )


@pytest.mark.asyncio
async def test_http_run_stt_requests_word_timestamps():
    service = _http_service(settings=SarvamHttpSTTService.Settings(timestamp_granularity="word"))
    # From a live saaras:v4 response (trimmed).
    transcribe = _mock_rest_client(
        service,
        _timed_response("Namaskar and I", ["Namaskar", "and", "I"], [1.97, 4.14, 4.43],
                        [2.77, 4.43, 4.586]),
    )  # fmt: skip

    frames = await _run_stt(service, _wav(5))

    body = transcribe.await_args.kwargs["request_options"]["additional_body_parameters"]
    assert body == {"timestamp_granularity": "word"}
    timestamps = frames[0].result["timestamps"]
    assert timestamps["words"] == ["Namaskar", "and", "I"]
    assert timestamps["start_time_seconds"] == [1.97, 4.14, 4.43]
    assert timestamps["end_time_seconds"] == [2.77, 4.43, 4.586]
    assert timestamps["granularity"] == "word"


@pytest.mark.asyncio
async def test_http_run_stt_sends_timestamp_granularity_with_keyterms():
    service = _http_service(
        keyterms=["Sarvam"],
        settings=SarvamHttpSTTService.Settings(timestamp_granularity="segment"),
    )
    transcribe = _mock_rest_client(service, _rest_response("hello"))

    await _run_stt(service)

    body = transcribe.await_args.kwargs["request_options"]["additional_body_parameters"]
    assert body["timestamp_granularity"] == "segment"
    assert json.loads(body["keyterms"]) == ["Sarvam"]


@pytest.mark.asyncio
async def test_http_run_stt_requests_no_timestamps_by_default():
    service = _http_service()
    transcribe = _mock_rest_client(service, _rest_response("hello"))

    await _run_stt(service)

    assert "request_options" not in transcribe.await_args.kwargs


@pytest.mark.asyncio
async def test_http_run_stt_shifts_timestamps_of_later_pieces():
    service = _http_service(settings=SarvamHttpSTTService.Settings(timestamp_granularity="word"))
    _mock_rest_client(
        service,
        responses=[
            _timed_response("one", ["one"], [0.5], [0.9]),
            _timed_response("two", ["two"], [1.25], [1.5]),
            _timed_response("three", ["three"], [0.1], [0.4]),
        ],
    )

    frames = await _run_stt(service, _wav(65))

    results = frames[0].result
    assert [r["timestamps"]["start_time_seconds"] for r in results] == [[0.5], [31.25], [60.1]]
    assert [r["timestamps"]["end_time_seconds"] for r in results] == [[0.9], [31.5], [60.4]]


@pytest.mark.asyncio
async def test_http_timestamp_granularity_update_applies_to_the_next_request():
    service = _http_service()
    transcribe = _mock_rest_client(service, _rest_response("hello"))

    await service._update_settings(SarvamHttpSTTService.Settings(timestamp_granularity="word"))
    await _run_stt(service)

    body = transcribe.await_args.kwargs["request_options"]["additional_body_parameters"]
    assert body == {"timestamp_granularity": "word"}
