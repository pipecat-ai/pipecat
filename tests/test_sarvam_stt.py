#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import base64
import json
from dataclasses import dataclass, field, fields
from http import HTTPStatus
from unittest.mock import AsyncMock
from urllib.parse import parse_qs, urlparse

import pytest
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosedError
from websockets.frames import Close
from websockets.protocol import State

pytest.importorskip("sarvamai")

from sarvamai import AsyncSarvamAI
from sarvamai.environment import SarvamAIEnvironment

import pipecat.processors.frameworks.rtvi.models as RTVI
from pipecat.frames.frames import (
    ErrorFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    MetricsFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    STTUpdateSettingsFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import STTUsageMetricsData
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.frame_processor import FrameDirection
from pipecat.processors.frameworks.rtvi.processor import RTVIProcessor
from pipecat.services.sarvam._sdk import sdk_headers
from pipecat.services.sarvam.stt import (
    MODEL_CONFIGS,
    SarvamHttpSTTService,
    SarvamRealtimeSTTService,
    SarvamRealtimeSTTSettings,
    SarvamSTTService,
    _error_event_category,
)
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import WebsocketSTTService
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transcriptions.language import Language
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.utils.errors import ErrorCategory
from tests.frame_processor_helpers import frame_processor_setup


class _FakeWebsocket:
    def __init__(self, messages=None, *, state=State.OPEN, stays_open=False):
        self._messages = messages or []
        self.state = state
        self.sent = []
        self.closed = False
        # Like a live socket, keep iteration going after the messages run out.
        self._stays_open = stays_open

    async def send(self, message):
        self.sent.append(message)

    async def close(self):
        self.closed = True
        self.state = State.CLOSED

    def __aiter__(self):
        return self._iter_messages()

    async def _iter_messages(self):
        for message in self._messages:
            yield message
        if self._stays_open:
            await asyncio.Event().wait()


_SESSION_BEGIN = json.dumps({"event": "session.begin", "request_id": "test-request"})


class _CapturingLogger:
    def __init__(self):
        self.debug_messages = []
        self.info_messages = []
        self.warning_messages = []

    def debug(self, message):
        self.debug_messages.append(message)

    def info(self, message):
        self.info_messages.append(message)

    def warning(self, message):
        self.warning_messages.append(message)


def _query(service: SarvamRealtimeSTTService, *, sample_rate: int = 16000) -> dict[str, list[str]]:
    # The URL is only built after StartFrame resolves the rate, so mirror what
    # STTService.start() does here.
    service._sample_rate = service._init_sample_rate or sample_rate
    return parse_qs(urlparse(service._build_ws_url()).query)


def _seconds_to_bytes(seconds: float, *, sample_rate: int = 16000) -> int:
    """Byte count for `seconds` of 16-bit mono audio."""
    return int(seconds * sample_rate * 2)


def test_supported_models():
    """The sunset saarika:v2.5 and saaras:v2.5 models are no longer offered."""
    assert set(MODEL_CONFIGS) == {"saaras:v3", "saaras:v4"}


def test_default_model():
    """Constructing without a model picks up the latest one."""
    service = SarvamSTTService(api_key="test-key")
    assert service._settings.model == "saaras:v4"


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


class _FakeSarvamData:
    """Stands in for the SDK's `message.data` on a "data" (transcript) event."""

    def __init__(self, transcript: str, language_code: str | None = None):
        self.transcript = transcript
        self.language_code = language_code


class _FakeSarvamMessage:
    """Stands in for the SDK's parsed response object passed to `_handle_message`."""

    type = "data"

    def __init__(self, transcript: str, language_code: str | None = None):
        self.data = _FakeSarvamData(transcript, language_code)

    def dict(self):
        return {"type": self.type, "data": {"transcript": self.data.transcript}}


@pytest.mark.asyncio
async def test_default_configuration_leaves_language_unset(monkeypatch):
    """No configured language and no language_code on the message -- Sarvam's own
    "unknown" auto-detect placeholder -- leaves the frame's language unset rather
    than guessing one."""
    service = SarvamSTTService(api_key="test-key")
    pushed = []
    monkeypatch.setattr(service, "push_frame", _capture(pushed))

    await service._handle_message(_FakeSarvamMessage("Hello there"))

    assert len(pushed) == 1
    assert pushed[0].language is None


@pytest.mark.asyncio
async def test_unrecognized_language_code_leaves_language_unset(monkeypatch):
    """An unrecognized code leaves the frame language unset and warns once."""
    service = SarvamSTTService(api_key="test-key")
    pushed = []
    monkeypatch.setattr(service, "push_frame", _capture(pushed))

    await service._handle_message(_FakeSarvamMessage("first", language_code="new-IN"))
    await service._handle_message(_FakeSarvamMessage("second", language_code="new-IN"))

    assert pushed[0].language is None
    assert pushed[1].language is None
    assert service._unmapped_language_codes_warned == {"new-IN"}


@pytest.mark.asyncio
async def test_recognized_language_code_is_mapped(monkeypatch):
    """A language_code the table does have an entry for still resolves normally."""
    service = SarvamSTTService(api_key="test-key")
    pushed = []
    monkeypatch.setattr(service, "push_frame", _capture(pushed))

    await service._handle_message(_FakeSarvamMessage("नमस्ते", language_code="hi-IN"))

    assert pushed[0].language == Language.HI_IN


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
def test_previously_missing_codes_now_map(language_code, language):
    """Supported Sarvam locale codes resolve to exact Language members."""
    service = SarvamSTTService(api_key="test-key")
    assert Language(language_code) == language
    assert service._map_language_code_to_enum(language_code) == language


def test_configured_language_is_used_when_message_has_none():
    """An explicitly configured language is honored when the message carries none."""
    service = SarvamSTTService(
        api_key="test-key", settings=SarvamSTTService.Settings(language=Language.EN_IN)
    )
    assert service._map_language_code_to_enum(service._get_language_string()) == Language.EN_IN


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
def test_base_language_settings_use_sarvam_locale_codes(language, legacy_code, realtime_code):
    legacy = SarvamSTTService(
        api_key="test-key", settings=SarvamSTTService.Settings(language=language)
    )
    realtime = SarvamRealtimeSTTService(
        api_key="test-key", settings=SarvamRealtimeSTTService.Settings(language=language)
    )

    assert legacy._get_language_string() == legacy_code
    assert _query(realtime)["language_code"] == [realtime_code]


@pytest.mark.asyncio
async def test_realtime_unrecognized_language_is_passed_through():
    service = SarvamRealtimeSTTService(
        api_key="test-key", settings=SarvamRealtimeSTTService.Settings(language="new-IN")
    )
    assert _query(service)["language_code"] == ["new-IN"]

    service._websocket = _FakeWebsocket()
    await service._update_settings(STTSettings(language="next-IN"))
    assert [json.loads(message) for message in service._websocket.sent] == [
        {"event": "config.update", "language_code": "next-IN"}
    ]
    assert service._settings.language == "next-IN"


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
    assert service._settings.language == "new-IN"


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


def test_settings_values_are_applied_via_settings():
    service = SarvamRealtimeSTTService(
        api_key="test-key",
        settings=SarvamRealtimeSTTService.Settings(
            stream_type="balanced",
            mode="translate",
        ),
    )

    query = _query(service)

    assert query["stream_type"] == ["balanced"]
    assert query["mode"] == ["translate"]


def test_connection_only_values_are_applied_via_constructor_arguments():
    service = SarvamRealtimeSTTService(
        api_key="test-key",
        sample_rate=8000,
        return_timestamps=True,
        prefix_padding_ms=200,
    )

    query = _query(service)

    assert query["sample_rate"] == ["8000"]
    assert query["return_timestamps"] == ["true"]
    assert query["prefix_padding_ms"] == ["200"]


def test_default_url_uses_realtime_contract_params():
    service = SarvamRealtimeSTTService(api_key="test-key")

    query = _query(service)

    assert (
        urlparse(service._build_ws_url())
        .geturl()
        .startswith("wss://api.sarvam.ai/speech-to-text-realtime/ws?")
    )
    assert query["language_code"] == ["en-IN"]
    assert query["stream_type"] == ["balanced"]
    assert query["endpointing"] == ["vad"]
    assert query["encoding"] == ["linear16"]
    assert query["sample_rate"] == ["16000"]
    assert query["model"] == ["saaras:v4"]
    assert query["mode"] == ["transcribe"]
    assert query["return_timestamps"] == ["false"]


def test_settings_allow_beta_realtime_model():
    service = SarvamRealtimeSTTService(
        api_key="test-key",
        settings=SarvamRealtimeSTTService.Settings(model="saaras:v3-realtime"),
    )

    query = _query(service)

    assert query["model"] == ["saaras:v3-realtime"]


def test_validation_accepts_auto_language_and_modes():
    service = SarvamRealtimeSTTService(
        api_key="test-key",
        settings=SarvamRealtimeSTTService.Settings(
            language=None,
            mode="translate",
            threshold=0.4,
            silence_duration_ms=700,
        ),
    )

    query = _query(service)

    assert query["language_code"] == ["auto"]
    assert query["mode"] == ["translate"]
    assert query["threshold"] == ["0.4"]
    assert query["silence_duration_ms"] == ["700"]


def test_string_language_setting_does_not_use_enum_converter(monkeypatch):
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

    assert _query(service)["language_code"] == ["hi-IN"]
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
async def test_connect_uses_subscription_key_and_user_agent(monkeypatch):
    captured = {}

    async def fake_websocket_connect(url, **kwargs):
        captured["url"] = url
        captured["kwargs"] = kwargs
        return _FakeWebsocket()

    monkeypatch.setattr(
        "pipecat.services.websocket_service.websocket_connect", fake_websocket_connect
    )

    service = SarvamRealtimeSTTService(api_key="test-key")
    await service._connect_websocket()

    assert captured["url"] == service._build_ws_url()
    assert captured["kwargs"]["additional_headers"] == {"API-SUBSCRIPTION-KEY": "test-key"}
    assert captured["kwargs"]["user_agent_header"] == sdk_headers()["User-Agent"]
    # Routed through the base helper, so teardown uses the service's close
    # timeout rather than the library's much longer default.
    assert captured["kwargs"]["close_timeout"] == service._ws_close_timeout


@pytest.mark.asyncio
async def test_failed_connect_leaves_the_service_usable(monkeypatch):
    """A socket that never opened can still be opened on a later attempt.

    `_try_reconnect` skips a service that has stopped being usable, so
    reporting the failure as permanent would bar the retry that could fix it.
    """
    monkeypatch.setattr(
        "pipecat.services.websocket_service.websocket_connect",
        AsyncMock(side_effect=ConnectionError("no route to host")),
    )
    service = SarvamRealtimeSTTService(api_key="test-key")
    monkeypatch.setattr(service, "push_frame", AsyncMock())

    await service._connect_websocket()

    assert service._websocket is None
    assert service.is_usable is True


@pytest.mark.asyncio
@pytest.mark.parametrize("stream_type", ["fast", "balanced", "simulated"])
async def test_client_sends_50ms_chunks_regardless_of_stream_type(stream_type):
    service = SarvamRealtimeSTTService(
        api_key="test-key",
        settings=SarvamRealtimeSTTService.Settings(stream_type=stream_type),
    )
    service._websocket = _FakeWebsocket()
    service._sample_rate = 16000

    # 16 kHz linear16 => 1600 bytes per 50 ms.
    await _consume(service.run_stt(b"\x01" * 800))
    assert service._websocket.sent == []

    await _consume(service.run_stt(b"\x02" * 800))

    expected_audio = b"\x01" * 800 + b"\x02" * 800
    assert service._websocket.sent == [
        json.dumps({"event": "audio_input", "audio": base64.b64encode(expected_audio).decode()})
    ]


@pytest.mark.asyncio
async def test_manual_endpointing_sends_speech_boundaries():
    service = SarvamRealtimeSTTService(
        api_key="test-key",
        endpointing="manual",
    )
    service._websocket = _FakeWebsocket()

    await service.process_frame(VADUserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await service.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)

    assert service._websocket.sent == [
        json.dumps({"event": "speech_start"}),
        json.dumps({"event": "speech_end"}),
    ]


@pytest.mark.asyncio
async def test_manual_endpointing_flushes_buffered_audio_before_speech_end():
    service = SarvamRealtimeSTTService(
        api_key="test-key",
        endpointing="manual",
    )
    service._websocket = _FakeWebsocket()
    service._sample_rate = 16000

    # Less than one 50 ms chunk, so it stays buffered until the turn ends.
    await _consume(service.run_stt(b"\x01" * 400))
    assert service._websocket.sent == []

    await service.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)

    assert service._websocket.sent == [
        json.dumps({"event": "audio_input", "audio": base64.b64encode(b"\x01" * 400).decode()}),
        json.dumps({"event": "speech_end"}),
    ]
    assert service._audio_buffer == bytearray()


@pytest.mark.asyncio
async def test_partial_transcript_emits_interim_frame(monkeypatch):
    service = SarvamRealtimeSTTService(api_key="test-key")
    pushed = []
    monkeypatch.setattr(service, "push_frame", _capture(pushed))

    await service._handle_message(
        {"event": "transcript.partial", "utterance_idx": 7, "text": "हेलो", "language": "hi"}
    )
    await service._handle_message({"event": "transcript.partial", "text": ""})

    assert len(pushed) == 1
    assert isinstance(pushed[0], InterimTranscriptionFrame)
    assert pushed[0].text == "हेलो"
    assert pushed[0].language == Language.HI_IN
    assert pushed[0].result["utterance_idx"] == 7
    assert pushed[0].result["language"] == "hi"


@pytest.mark.asyncio
async def test_speech_end_emits_eos_before_delayed_final(monkeypatch):
    service = SarvamRealtimeSTTService(api_key="test-key")
    pushed = []
    broadcasted = []
    monkeypatch.setattr(service, "push_frame", _capture(pushed))
    monkeypatch.setattr(service, "broadcast_frame", _capture_class(broadcasted))
    monkeypatch.setattr(service, "start_ttfb_metrics", _noop)
    monkeypatch.setattr(service, "stop_ttfb_metrics", _noop)

    service._sample_rate = 16000
    service._audio_position_bytes = _seconds_to_bytes(1.25)
    await service._handle_message({"event": "vad.speech_start", "utterance_idx": 3})
    await service._handle_message({"event": "vad.speech_end", "utterance_idx": 3})
    await service._handle_message({"event": "transcript.final", "utterance_idx": 3, "text": "हेलो।"})

    assert broadcasted == [ProposedUserStartedSpeakingFrame, ProposedUserStoppedSpeakingFrame]
    assert len(pushed) == 1
    assert isinstance(pushed[0], TranscriptionFrame)
    assert pushed[0].text == "हेलो।"
    assert pushed[0].result["speech_end_audio_position_s"] == 1.25


@pytest.mark.asyncio
async def test_duplicate_speech_end_does_not_emit_duplicate_eos(monkeypatch):
    service = SarvamRealtimeSTTService(api_key="test-key")
    broadcasted = []
    monkeypatch.setattr(service, "broadcast_frame", _capture_class(broadcasted))
    monkeypatch.setattr(service, "start_ttfb_metrics", _noop)

    await service._handle_message({"event": "vad.speech_start", "utterance_idx": 1})
    await service._handle_message({"event": "vad.speech_end", "utterance_idx": 1})
    await service._handle_message({"event": "vad.speech_end", "utterance_idx": 1})

    assert broadcasted == [ProposedUserStartedSpeakingFrame, ProposedUserStoppedSpeakingFrame]


@pytest.mark.asyncio
async def test_post_eos_partial_is_interim_without_changing_eos_timing(monkeypatch):
    service = SarvamRealtimeSTTService(api_key="test-key")
    pushed = []
    broadcasted = []
    monkeypatch.setattr(service, "push_frame", _capture(pushed))
    monkeypatch.setattr(service, "broadcast_frame", _capture_class(broadcasted))
    monkeypatch.setattr(service, "start_ttfb_metrics", _noop)
    monkeypatch.setattr(service, "stop_ttfb_metrics", _noop)

    service._sample_rate = 16000
    service._audio_position_bytes = _seconds_to_bytes(2.0)
    await service._handle_message({"event": "vad.speech_start", "utterance_idx": 2})
    await service._handle_message({"event": "vad.speech_end", "utterance_idx": 2})
    await service._handle_message({"event": "transcript.partial", "utterance_idx": 2, "text": "हेल"})
    await service._handle_message({"event": "transcript.final", "utterance_idx": 2, "text": "हेलो।"})

    assert broadcasted == [ProposedUserStartedSpeakingFrame, ProposedUserStoppedSpeakingFrame]
    assert [type(frame) for frame in pushed] == [InterimTranscriptionFrame, TranscriptionFrame]
    assert pushed[-1].result["speech_end_audio_position_s"] == 2.0


@pytest.mark.asyncio
async def test_config_updated_and_pong_are_noops(monkeypatch):
    service = SarvamRealtimeSTTService(api_key="test-key")
    pushed = []
    monkeypatch.setattr(service, "push_frame", _capture(pushed))

    await service._handle_message({"event": "config.updated", "applied": ["language_code"]})
    await service._handle_message({"event": "pong"})

    assert pushed == []


@pytest.mark.asyncio
async def test_nonfatal_error_emits_raw_payload(monkeypatch):
    service = SarvamRealtimeSTTService(api_key="test-key")
    pushed_errors = []

    async def fake_push_error(error_msg, exception=None, fatal=False, **_kwargs):
        pushed_errors.append((error_msg, exception, fatal))

    monkeypatch.setattr(service, "push_error", fake_push_error)

    await service._handle_message(
        {
            "event": "error",
            "code": "transient_warning",
            "message": "retrying",
            "is_fatal": False,
        }
    )

    assert pushed_errors[0][0] == (
        'Sarvam realtime STT error: {"event": "error", "code": "transient_warning", '
        '"message": "retrying", "is_fatal": false}'
    )
    assert pushed_errors[0][1] is None
    assert pushed_errors[0][2] is False


@pytest.mark.asyncio
async def test_sarvam_error_reaches_rtvi_client(monkeypatch):
    service = SarvamRealtimeSTTService(api_key="test-key")
    rtvi = RTVIProcessor()
    client_messages = []

    async def capture_transport_message(message, **_kwargs):
        client_messages.append(message)

    async def deliver_error(error_msg, exception=None, fatal=False, **_kwargs):
        await rtvi._send_error_frame(
            ErrorFrame(error=error_msg, exception=exception, fatal=fatal, processor=service)
        )

    monkeypatch.setattr(rtvi, "push_transport_message", capture_transport_message)
    monkeypatch.setattr(service, "push_error", deliver_error)
    payload = {
        "event": "error",
        "code": "transient_warning",
        "message": "retrying",
        "is_fatal": False,
        "diagnostic": {"attempt": 2},
    }

    await service._handle_message(payload)

    assert client_messages == [
        RTVI.Error(
            data=RTVI.ErrorData(
                error=(
                    'Sarvam realtime STT error: {"event": "error", '
                    '"code": "transient_warning", "message": "retrying", '
                    '"is_fatal": false, "diagnostic": {"attempt": 2}}'
                ),
                fatal=False,
            )
        )
    ]


@pytest.mark.asyncio
async def test_session_begin_logs_request_id_at_info(monkeypatch):
    service = SarvamRealtimeSTTService(api_key="test-key")
    captured_logger = _CapturingLogger()
    monkeypatch.setattr("pipecat.services.sarvam.stt.logger", captured_logger)

    await service._handle_message({"event": "session.begin", "request_id": "request-123"})

    assert captured_logger.info_messages == [
        f"{service} Sarvam realtime session.begin request_id=request-123"
    ]
    assert captured_logger.debug_messages == []


@pytest.mark.asyncio
async def test_config_update_sends_without_reconnect():
    service = SarvamRealtimeSTTService(api_key="test-key")
    service._websocket = _FakeWebsocket()

    await service.update_config(language_code="auto", mode="translate", prompt="prefer glossary")

    assert service._websocket.sent == [
        json.dumps(
            {
                "event": "config.update",
                "language_code": "auto",
                "mode": "translate",
                "prompt": "prefer glossary",
            }
        )
    ]


@pytest.mark.asyncio
async def test_update_config_rejects_a_field_sarvam_has_no_setting_for():
    service = SarvamRealtimeSTTService(api_key="test-key")
    service._websocket = _FakeWebsocket()

    with pytest.raises(ValueError, match="langauge_code"):
        await service.update_config(langauge_code="hi-IN")

    assert service._websocket.sent == []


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
async def test_connection_only_fields_rejected_by_update_config(field, value):
    """Connection-time values are constructor arguments, so `Settings` has none.

    That leaves nothing for a `config.update` to carry them in, which is what
    keeps them from reaching a stream that cannot apply them.
    """
    assert field not in {setting.name for setting in fields(SarvamRealtimeSTTSettings)}

    service = SarvamRealtimeSTTService(api_key="test-key")
    service._websocket = _FakeWebsocket()

    with pytest.raises(ValueError, match=field):
        await service.update_config(**{field: value})

    assert service._websocket.sent == []


@pytest.mark.asyncio
async def test_update_config_keeps_the_settings_store_in_step():
    service = SarvamRealtimeSTTService(api_key="test-key")
    service._websocket = _FakeWebsocket()

    await service.update_config(mode="translate")
    assert service._settings.mode == "translate"

    # Without the write-back this diffs against a stale "transcribe" and sends
    # nothing, stranding the server in translate mode.
    service._websocket.sent.clear()
    await service._update_settings(SarvamRealtimeSTTService.Settings(mode="transcribe"))

    assert service._websocket.sent == [json.dumps({"event": "config.update", "mode": "transcribe"})]
    assert service._settings.mode == "transcribe"


@pytest.mark.asyncio
async def test_stream_type_change_is_left_to_the_server():
    service = SarvamRealtimeSTTService(
        api_key="test-key",
        settings=SarvamRealtimeSTTService.Settings(stream_type="simulated"),
    )
    service._websocket = _FakeWebsocket()

    await service._update_settings(SarvamRealtimeSTTService.Settings(stream_type="fast"))

    assert service._websocket.sent == [
        json.dumps({"event": "config.update", "stream_type": "fast"})
    ]
    assert service._settings.stream_type == "fast"


@pytest.mark.asyncio
async def test_language_delta_is_sent_as_language_code():
    service = SarvamRealtimeSTTService(api_key="test-key")
    service._websocket = _FakeWebsocket()

    await service._update_settings(SarvamRealtimeSTTService.Settings(language=Language.HI_IN))

    assert service._websocket.sent == [
        json.dumps({"event": "config.update", "language_code": "hi-IN"})
    ]
    assert service._settings.language == "hi-IN"


@pytest.mark.asyncio
async def test_base_settings_delta_still_derives_a_language_code():
    """`STTUpdateSettingsFrame(delta=STTSettings(...))` carries no Sarvam fields.

    Widening the delta is what lets a caller who never imports the Sarvam
    settings change the language and have it reach the server.
    """
    service = SarvamRealtimeSTTService(api_key="test-key")
    service._websocket = _FakeWebsocket()

    await service._update_settings(STTSettings(language=Language.HI_IN))

    assert service._websocket.sent == [
        json.dumps({"event": "config.update", "language_code": "hi-IN"})
    ]
    assert service._settings.language == "hi-IN"


def test_sample_rate_defaults_to_the_pipeline_rate():
    service = SarvamRealtimeSTTService(api_key="test-key")

    assert service._init_sample_rate is None
    assert _query(service, sample_rate=8000)["sample_rate"] == ["8000"]


def test_explicit_sample_rate_pins_the_rate():
    service = SarvamRealtimeSTTService(api_key="test-key", sample_rate=8000)

    assert service._init_sample_rate == 8000


@pytest.mark.asyncio
async def test_unsupported_resolved_sample_rate_reports_and_skips_connect(monkeypatch):
    """An unusable pipeline rate has to surface as an error frame."""
    service = SarvamRealtimeSTTService(api_key="test-key")
    pushed_errors = []
    connects = []

    async def fake_push_error(error_msg, exception=None, fatal=False, category=None, **kwargs):
        pushed_errors.append((error_msg, fatal, category))

    async def fake_connect():
        connects.append(True)

    monkeypatch.setattr(service, "push_error", fake_push_error)
    monkeypatch.setattr(service, "_connect", fake_connect)
    monkeypatch.setattr(WebsocketSTTService, "setup", _noop)
    service._sample_rate = 44100

    await service.setup(frame_processor_setup())

    assert len(pushed_errors) == 1
    assert "sample_rate" in pushed_errors[0][0]
    # Non-fatal, so a ServiceSwitcher can fail over to another provider.
    assert pushed_errors[0][1] is False
    # Permanent, since the rate holds for the session: the service loses its
    # usability so the switcher stops handing it audio.
    assert pushed_errors[0][2] is ErrorCategory.INVALID_REQUEST
    assert pushed_errors[0][2].is_permanent
    assert connects == []


@pytest.mark.asyncio
async def test_unsupported_resolved_sample_rate_costs_the_service_its_usability(monkeypatch):
    """The verdict has to reach `is_usable`, which is what a switcher reads."""
    service = SarvamRealtimeSTTService(api_key="test-key")

    monkeypatch.setattr(service, "_connect", AsyncMock())
    monkeypatch.setattr(service, "push_frame", AsyncMock())
    monkeypatch.setattr(WebsocketSTTService, "setup", _noop)
    service._sample_rate = 44100

    await service.setup(frame_processor_setup())

    assert service.is_usable is False


@pytest.mark.asyncio
async def test_keepalive_uses_the_ping_event():
    """Sarvam's socket only accepts JSON events.

    The inherited keepalive writes raw PCM, which this endpoint rejects.
    """
    service = SarvamRealtimeSTTService(api_key="test-key")
    service._websocket = _FakeWebsocket()

    await service._send_keepalive(b"\x00" * 640)

    assert service._websocket.sent == [json.dumps({"event": "ping"})]


@pytest.mark.parametrize("final_text", ["hello", "   "])
@pytest.mark.asyncio
async def test_final_transcript_reports_usage(monkeypatch, final_text):
    """Usage is a per-utterance billing event.

    Leaving it to the teardown flush reports one lump sum, and a cancelled
    session reports nothing at all.
    """
    service = SarvamRealtimeSTTService(api_key="test-key")
    service._setup = frame_processor_setup(TaskManager(), enable_usage_metrics=True)
    service._stt_usage_pending_seconds = 2.5
    pushed = []
    monkeypatch.setattr(service, "push_frame", _capture(pushed))

    await service._handle_message({"event": "transcript.final", "text": final_text})

    usage = [
        data
        for frame in pushed
        if isinstance(frame, MetricsFrame)
        for data in frame.data
        if isinstance(data, STTUsageMetricsData)
    ]
    assert [data.value.audio_seconds for data in usage] == [2.5]
    assert service._stt_usage_pending_seconds == 0.0


@pytest.mark.asyncio
async def test_provider_vad_events_are_ignored_under_manual_endpointing(monkeypatch):
    """The pipeline owns turn boundaries in manual mode.

    Acting on server VAD telemetry too would give the aggregator two competing
    sets of boundaries for the same utterance.
    """
    service = SarvamRealtimeSTTService(
        api_key="test-key",
        endpointing="manual",
    )
    broadcasted = []
    monkeypatch.setattr(service, "push_frame", _noop)
    monkeypatch.setattr(service, "broadcast_frame", _capture_class(broadcasted))
    monkeypatch.setattr(service, "start_ttfb_metrics", _noop)

    await service._handle_message({"event": "vad.speech_start"})
    await service._handle_message({"event": "vad.speech_end"})

    assert broadcasted == []


def test_vad_params_are_omitted_for_manual_endpointing():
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

    query = _query(service)

    for param in (
        "threshold",
        "silence_duration_ms",
        "min_speech_duration_ms",
        "prefix_padding_ms",
    ):
        assert param not in query


@pytest.mark.parametrize("final_text", ["hello", "   "])
@pytest.mark.asyncio
async def test_speech_cycle_emits_no_processing_metrics(monkeypatch, final_text):
    """A processing window anchored to the speech boundary measures nothing useful.

    It would time how long the user talked, and the interruption raised on
    speech start closes it immediately anyway.
    """
    service = SarvamRealtimeSTTService(api_key="test-key")
    service._enable_metrics = True
    pushed = []
    monkeypatch.setattr(service, "push_frame", _capture(pushed))
    monkeypatch.setattr(service, "broadcast_frame", _noop)

    await service._handle_message({"event": "vad.speech_start"})
    await service._handle_message({"event": "vad.speech_end"})
    await service._handle_message({"event": "transcript.final", "text": final_text})

    assert not [frame for frame in pushed if isinstance(frame, MetricsFrame)]


@pytest.mark.asyncio
async def test_ttfb_is_anchored_to_the_vad_stop_frame(monkeypatch):
    """TTFB has to run from the real end of speech, like every other STT service.

    Sarvam's own `vad.speech_end` only arrives once the server's silence window
    has elapsed, so timing from it would report a shorter interval than the
    rest of the services do. The VAD frame carries the stop delay needed to
    place the actual boundary.
    """
    service = SarvamRealtimeSTTService(api_key="test-key")
    ttfb_starts = []
    monkeypatch.setattr(service, "push_frame", _noop)
    monkeypatch.setattr(service, "broadcast_frame", _noop)

    async def fake_start_ttfb_metrics(*, start_time=None):
        ttfb_starts.append(start_time)

    def fake_create_task(coro, name=None):
        # The base class arms a timeout task; this service has no task manager.
        coro.close()

    monkeypatch.setattr(service, "start_ttfb_metrics", fake_start_ttfb_metrics)
    monkeypatch.setattr(service, "create_task", fake_create_task)

    # The provider boundary alone must not start the measurement.
    await service._handle_message({"event": "vad.speech_start"})
    await service._handle_message({"event": "vad.speech_end"})
    assert ttfb_starts == []

    frame = VADUserStoppedSpeakingFrame(stop_secs=0.2, timestamp=1000.0)
    await service.process_frame(frame, FrameDirection.DOWNSTREAM)

    assert ttfb_starts == [1000.0 - 0.2]


@pytest.mark.asyncio
async def test_session_end_mid_utterance_completes_the_turn(monkeypatch):
    service = SarvamRealtimeSTTService(api_key="test-key")
    broadcasted = []
    monkeypatch.setattr(service, "push_frame", _noop)
    monkeypatch.setattr(service, "broadcast_frame", _capture_class(broadcasted))
    monkeypatch.setattr(service, "start_ttfb_metrics", _noop)

    await service._handle_message({"event": "vad.speech_start"})
    await service._handle_message({"event": "session.end", "audio_duration_s": 1.0})

    assert broadcasted == [ProposedUserStartedSpeakingFrame, ProposedUserStoppedSpeakingFrame]


@pytest.mark.asyncio
async def test_socket_drop_mid_utterance_completes_the_turn(monkeypatch):
    """A dropped socket must still close the turn.

    With reconnection off, the boundary can never arrive on its own and
    external turn aggregation would wait on it forever.
    """
    service = SarvamRealtimeSTTService(api_key="test-key", reconnect_on_error=False)
    broadcasted = []
    monkeypatch.setattr(service, "push_frame", _noop)
    monkeypatch.setattr(service, "broadcast_frame", _capture_class(broadcasted))
    monkeypatch.setattr(service, "start_ttfb_metrics", _noop)
    monkeypatch.setattr(service, "push_error", _noop)
    # The socket dies after speech starts, with no matching `vad.speech_end`.
    monkeypatch.setattr(
        service,
        "_websocket",
        _FakeWebsocket([_SESSION_BEGIN, json.dumps({"event": "vad.speech_start"})]),
    )

    await service._receive_task_handler(AsyncMock())

    assert broadcasted == [ProposedUserStartedSpeakingFrame, ProposedUserStoppedSpeakingFrame]


@pytest.mark.asyncio
async def test_disconnect_tolerates_socket_closing_during_flush(monkeypatch):
    service = SarvamRealtimeSTTService(api_key="test-key")
    service._sample_rate = 16000

    class _ClosingWebsocket(_FakeWebsocket):
        async def send(self, message):
            raise ConnectionResetError("socket went away")

    service._websocket = _ClosingWebsocket()
    service._audio_buffer.extend(b"\x01" * 400)
    monkeypatch.setattr(service, "push_error", _noop)

    await service._disconnect()

    assert service._websocket is None


@pytest.mark.asyncio
async def test_confidence_defaults_to_one_when_not_numeric(monkeypatch):
    service = SarvamRealtimeSTTService(api_key="test-key")
    pushed = []
    monkeypatch.setattr(service, "push_frame", _capture(pushed))

    await service._handle_message({"event": "transcript.partial", "text": "hi"})
    await service._handle_message({"event": "transcript.final", "text": "hi", "confidence": 0.42})

    assert pushed[0].result["confidence"] == 1.0
    assert pushed[1].result["confidence"] == 0.42


@pytest.mark.parametrize(("language_code", "language"), [("hi-IN", "hi-IN"), ("auto", None)])
def test_deprecated_language_code_sets_language(language_code, language):
    with pytest.warns(DeprecationWarning, match="language_code"):
        service = SarvamRealtimeSTTService(
            api_key="test-key",
            settings=SarvamRealtimeSTTService.Settings(
                language=Language.EN_IN, language_code=language_code
            ),
        )

    assert service._settings.language == language
    assert _query(service)["language_code"] == [language_code]


@pytest.mark.asyncio
async def test_deprecated_language_code_delta_is_sent_as_language():
    service = SarvamRealtimeSTTService(api_key="test-key")
    service._websocket = _FakeWebsocket()

    with pytest.warns(DeprecationWarning, match="language_code"):
        await service._update_settings(SarvamRealtimeSTTService.Settings(language_code="auto"))

    assert service._websocket.sent == [
        json.dumps({"event": "config.update", "language_code": "auto"})
    ]
    assert service._settings.language is None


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
    assert strategies.enable_interruptions is should_interrupt


def test_service_metadata_leaves_turn_strategies_unset_in_manual_mode():
    service = SarvamRealtimeSTTService(
        api_key="test-key",
        endpointing="manual",
    )
    frame = service.service_metadata_frame()
    assert frame.user_turn_strategies is None


@pytest.mark.parametrize(
    ("kwargs", "expected"), [({}, True), ({"reconnect_on_error": False}, False)]
)
def test_reconnect_on_error_defaults_on_and_can_be_turned_off(kwargs, expected):
    service = SarvamRealtimeSTTService(api_key="test-key", **kwargs)
    assert service._reconnect_on_error is expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "receive_error",
    [
        ConnectionClosedError(Close(1006, "Abnormal closure"), None),
        RuntimeError("unexpected receive failure"),
    ],
)
async def test_receive_errors_are_reported_without_reconnect(monkeypatch, receive_error):
    service = SarvamRealtimeSTTService(api_key="test-key", reconnect_on_error=False)
    report_error = AsyncMock()
    try_reconnect = AsyncMock(return_value=False)
    monkeypatch.setattr(service, "_receive_messages", AsyncMock(side_effect=receive_error))
    monkeypatch.setattr(service, "_try_reconnect", try_reconnect)

    await service._receive_task_handler(report_error)

    try_reconnect.assert_not_awaited()
    report_error.assert_awaited_once()
    # With reconnection off, a dropped socket ends transcription for the
    # session and a switcher has to stop handing this service audio.
    assert service.is_usable is False


@pytest.mark.asyncio
async def test_intentional_disconnect_leaves_the_service_usable(monkeypatch):
    """Teardown ends the same loop, and must not be read as a failure."""
    service = SarvamRealtimeSTTService(api_key="test-key")
    drop = ConnectionClosedError(Close(1006, "Abnormal closure"), None)
    monkeypatch.setattr(service, "_receive_messages", AsyncMock(side_effect=drop))
    service._disconnecting = True

    await service._receive_task_handler(AsyncMock())

    assert service.is_usable is True


@pytest.mark.asyncio
async def test_sarvam_error_is_reported_without_reconnect(monkeypatch):
    service = SarvamRealtimeSTTService(api_key="test-key", reconnect_on_error=False)
    report_error = AsyncMock()
    try_reconnect = AsyncMock(return_value=False)
    pushed_errors = []

    async def fake_push_error(error_msg, exception=None, fatal=False, **_kwargs):
        pushed_errors.append((error_msg, exception, fatal))

    monkeypatch.setattr(
        service,
        "_websocket",
        _FakeWebsocket(
            [
                _SESSION_BEGIN,
                json.dumps(
                    {
                        "event": "error",
                        "code": "invalid_subscription_key",
                        "message": "Invalid subscription key",
                        "is_fatal": True,
                    }
                ),
            ]
        ),
    )
    monkeypatch.setattr(service, "_try_reconnect", try_reconnect)
    monkeypatch.setattr(service, "push_error", fake_push_error)

    await service._receive_task_handler(report_error)

    assert pushed_errors[0][2] is False
    try_reconnect.assert_not_awaited()
    report_error.assert_awaited_once()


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
                await self._send(websocket, "vad.speech_start")
                await self._send(websocket, "transcript.partial", "hello there")
            if index == 1 and self.resume_utterance and count == 3:
                await self._send(websocket, "vad.speech_start")
                await self._send(websocket, "vad.speech_end")
                await self._send(websocket, "transcript.final", "how are you")
            if index == 0 and count == self.drop_first_after:
                if self.drop_mid_utterance:
                    await self._send(websocket, "vad.speech_start")
                    await self._send(websocket, "transcript.partial", "hello")
                    await self._send(websocket, "transcript.partial", "hello there")
                    if self.final_before_drop:
                        await self._send(websocket, "vad.speech_end")
                        await self._send(websocket, "transcript.final", "hello there")
                    await asyncio.sleep(0.05)
                websocket.transport.abort()
                return

    @staticmethod
    async def _send(websocket, event: str, text: str | None = None):
        message = {"event": event}
        if text is not None:
            message["text"] = text
        await websocket.send(json.dumps(message))


async def _run_fake_sarvam(server: _FakeSarvamRealtime, seconds: float, configure=None):
    async with serve(server.handle, "127.0.0.1", 0, process_request=server.process_request) as s:
        port = s.sockets[0].getsockname()[1]
        service = SarvamRealtimeSTTService(
            api_key="test-key", base_url=f"ws://127.0.0.1:{port}/ws", sample_rate=8000
        )
        if configure:
            configure(service)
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
    assert any(
        isinstance(f, MetricsFrame) and any(isinstance(d, STTUsageMetricsData) for d in f.data)
        for f in down[:transcript]
    )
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
    def fast_backoff(service):
        service._reconnect_backoff_min_wait = 0.01
        service._reconnect_backoff_max_wait = 0.01

    server = _FakeSarvamRealtime(drop_first_after=10, drop_mid_utterance=True, reject_after=1)

    service, down, _ = await _run_fake_sarvam(server, seconds=1.0, configure=fast_backoff)

    assert _transcripts(down) == [("hello there", False)]
    assert sum(isinstance(f, ProposedUserStoppedSpeakingFrame) for f in down) == 1
    assert not service.is_usable


@pytest.mark.asyncio
async def test_stopping_mid_utterance_pushes_no_partial_transcript():
    server = _FakeSarvamRealtime(open_utterance_after=5)

    _, down, _ = await _run_fake_sarvam(server, seconds=0.4)

    assert _transcripts(down) == []


@pytest.mark.asyncio
async def test_an_unconfirmed_connection_is_retried(monkeypatch):
    monkeypatch.setattr(SarvamRealtimeSTTService, "_CONNECTION_TIMEOUT", 0.1)
    server = _FakeSarvamRealtime(unconfirmed=1)

    service, _, _ = await _run_fake_sarvam(server, seconds=0.5)

    assert server.handshakes == 2
    assert server.audio_per_connection[1] > 0
    assert service.is_usable


@pytest.mark.asyncio
async def test_connections_that_never_confirm_are_given_up_after_three(monkeypatch):
    monkeypatch.setattr(SarvamRealtimeSTTService, "_CONNECTION_TIMEOUT", 0.1)
    server = _FakeSarvamRealtime(unconfirmed=None)

    def stable_before_timeout(service):
        # As in production, the wait for session.begin outlasts the time after
        # which a connection counts as stable rather than a quick failure.
        service._quick_failure_tracker.min_stable_duration = 0.05

    service, _, _ = await _run_fake_sarvam(server, seconds=1.0, configure=stable_before_timeout)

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


@pytest.mark.parametrize(
    "message,category",
    [
        ({"code": "invalid_subscription_key", "is_fatal": True}, ErrorCategory.AUTHENTICATION),
        (
            {"code": "invalid_subscription_key", "status_code": 401, "is_fatal": True},
            ErrorCategory.AUTHENTICATION,
        ),
        ({"code": "model_unavailable", "status_code": 503, "is_fatal": True}, ErrorCategory.SERVER),
        ({"code": "session_time_limit_exceeded", "status_code": 408, "is_fatal": True}, None),
        ({"code": "transcriber_error", "is_fatal": False}, None),
        # A rejected config.update: the session carries on, so it stays uncategorized.
        ({"code": "invalid_config", "status_code": 400, "is_fatal": False}, None),
        ({"code": "invalid_subscription_key", "status_code": 401}, None),
        ({"code": 401, "status_code": True, "is_fatal": True}, None),
    ],
)
def test_error_event_category(message, category):
    assert _error_event_category({"event": "error", **message}) == category


@pytest.mark.asyncio
async def test_connected_fires_once_the_session_begins():
    service = SarvamRealtimeSTTService(api_key="test-key")
    events = []

    async def record_event(name, *_args):
        events.append((name, service._request_id))

    service._call_event_handler = record_event
    service._websocket = _FakeWebsocket([_SESSION_BEGIN])

    await service._receive_messages()

    assert events == [("on_connected", "test-request")]


@pytest.mark.asyncio
async def test_a_connection_closed_before_the_session_begins_is_not_connected():
    service = SarvamRealtimeSTTService(api_key="test-key")
    events = []

    async def record_event(name, *_args):
        events.append(name)

    service._call_event_handler = record_event
    service._websocket = _FakeWebsocket([])

    await service._receive_messages()

    assert events == []
    assert not service._connection_established_event.is_set()


@pytest.mark.asyncio
async def test_undecodable_messages_are_skipped(monkeypatch):
    service = SarvamRealtimeSTTService(api_key="test-key")
    pushed = []
    monkeypatch.setattr(service, "push_frame", _capture(pushed))
    monkeypatch.setattr(service, "_call_event_handler", _noop)
    partial = json.dumps({"event": "transcript.partial", "text": "hello"})
    service._websocket = _FakeWebsocket([_SESSION_BEGIN, b"\x00\x01", "not json", partial])

    await service._receive_messages()

    assert [f.text for f in pushed if isinstance(f, InterimTranscriptionFrame)] == ["hello"]


@pytest.mark.asyncio
async def test_reconnect_restarts_the_audio_position(monkeypatch):
    """A new session's speech-end position counts from its own start."""
    service = SarvamRealtimeSTTService(api_key="test-key")
    monkeypatch.setattr(service, "push_frame", _noop)
    monkeypatch.setattr(service, "broadcast_frame", _noop)
    monkeypatch.setattr(WebsocketSTTService, "_reconnect_websocket", AsyncMock(return_value=True))
    service._sample_rate = 16000
    service._audio_position_bytes = _seconds_to_bytes(3.0)

    await service._reconnect_websocket(1)
    service._audio_position_bytes += _seconds_to_bytes(0.5)
    await service._handle_message({"event": "vad.speech_start"})
    await service._handle_message({"event": "vad.speech_end"})

    assert service._speech_end_audio_position_s == 0.5


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("boundaries", "resent"),
    [
        ([VADUserStartedSpeakingFrame], True),
        ([VADUserStartedSpeakingFrame, VADUserStoppedSpeakingFrame], False),
    ],
)
async def test_reconnect_reopens_an_open_manual_turn(monkeypatch, boundaries, resent):
    """Sarvam ignores a `speech_end` whose `speech_start` went to the old session."""
    service = SarvamRealtimeSTTService(api_key="test-key", endpointing="manual")
    monkeypatch.setattr(service, "push_frame", _noop)
    service._websocket = _FakeWebsocket()
    for boundary in boundaries:
        await service.process_frame(boundary(), FrameDirection.DOWNSTREAM)

    new_websocket = _FakeWebsocket()

    async def reconnect(self, attempt_number):
        self._websocket = new_websocket
        return True

    monkeypatch.setattr(WebsocketSTTService, "_reconnect_websocket", reconnect)
    await service._reconnect_websocket(1)

    expected = [json.dumps({"event": "speech_start"})] if resent else []
    assert new_websocket.sent == expected


@pytest.mark.asyncio
async def test_error_preserves_raw_payload(monkeypatch):
    service = SarvamRealtimeSTTService(api_key="test-key")
    pushed_errors = []

    async def fake_push_error(error_msg, exception=None, fatal=False, **_kwargs):
        pushed_errors.append((error_msg, exception, fatal))

    monkeypatch.setattr(service, "push_error", fake_push_error)

    payload = {
        "event": "error",
        "code": "invalid_subscription_key",
        "message": "Invalid subscription key",
        "is_fatal": True,
        "status_code": 1003,
    }
    await service._handle_message(payload)

    assert pushed_errors
    assert "invalid_subscription_key" in pushed_errors[0][0]
    assert pushed_errors[0][1] is None
    assert pushed_errors[0][2] is False


async def _consume(generator):
    async for _ in generator:
        pass


async def _noop(*_args, **_kwargs):
    return None


def _capture(frames):
    async def inner(frame, *_args, **_kwargs):
        frames.append(frame)

    return inner


def _capture_class(frames):
    async def inner(frame_cls, *_args, **_kwargs):
        frames.append(frame_cls)

    return inner


def test_realtime_keyterms_are_json_encoded_and_copied():
    terms = ["New Delhi", "नाम", 'quote" & plus+', "x" * 64] + [f"term{i}" for i in range(46)]
    service = SarvamRealtimeSTTService(
        api_key="test-key",
        settings=SarvamRealtimeSTTService.Settings(model="saaras:v4"),
        keyterms=terms,
    )
    expected = list(terms)
    terms.append("not part of the connection")
    query = _query(service)
    assert json.loads(query["keyterms"][0]) == expected
    assert query["model"] == ["saaras:v4"]
    assert query["language_code"] == ["en-IN"]
    assert "keyterms" not in _query(SarvamRealtimeSTTService(api_key="test-key"))


@pytest.mark.parametrize("keyterms", [None, [], ["New Delhi", "नाम", 'quote" & plus+']])
@pytest.mark.asyncio
async def test_legacy_sdk_carries_keyterms_on_every_connection(monkeypatch, keyterms):
    from contextlib import asynccontextmanager

    queries = []
    headers = []

    @asynccontextmanager
    async def fake_connect(url, **kwargs):
        queries.append(parse_qs(urlparse(url).query))
        headers.append(kwargs["extra_headers"])
        yield _FakeWebsocket(stays_open=True)

    monkeypatch.setattr(
        "sarvamai.speech_to_text_streaming.client.websockets_client_connect", fake_connect
    )
    service = SarvamSTTService(api_key="test-key", sample_rate=16000, keyterms=keyterms)
    expected = list(keyterms) if keyterms is not None else None
    if keyterms is not None:
        keyterms.append("not part of the connection")
    await service.setup(frame_processor_setup(TaskManager()))
    try:
        assert service._socket_client is not None
        await service._disconnect()
        await service._connect()
        assert service._socket_client is not None
        await service._disconnect()
    finally:
        await service.cleanup()
    assert len(queries) == 2
    for query in queries:
        if expected is None:
            assert "keyterms" not in query
        else:
            assert json.loads(query["keyterms"][0]) == expected
        assert query["model"] == ["saaras:v4"]
        assert query["sample_rate"] == ["16000"]
    assert all(h["User-Agent"] == sdk_headers()["User-Agent"] for h in headers)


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
        await service._connect_websocket()
        await service._disconnect_websocket()
    assert json.loads(queries[0]["keyterms"][0]) == ["New Delhi", "नाम"]


@pytest.mark.asyncio
async def test_update_config_sends_keyterms_as_a_json_array():
    service = SarvamRealtimeSTTService(api_key="test-key", keyterms=["New Delhi"])
    service._websocket = _FakeWebsocket()
    terms = ["Sarvam", "नाम"]

    await service.update_config(keyterms=terms)
    terms.append("not part of the update")

    # config.update takes the list itself; only the query string wants it
    # JSON-encoded into a string.
    assert service._websocket.sent == [
        json.dumps({"event": "config.update", "keyterms": ["Sarvam", "नाम"]})
    ]
    assert service._settings.keyterms == ["Sarvam", "नाम"]


@pytest.mark.asyncio
async def test_updated_keyterms_survive_a_reconnect():
    service = SarvamRealtimeSTTService(api_key="test-key", keyterms=["New Delhi"])
    service._websocket = _FakeWebsocket()

    await service._update_settings(SarvamRealtimeSTTService.Settings(keyterms=["Sarvam"]))

    assert service._websocket.sent == [
        json.dumps({"event": "config.update", "keyterms": ["Sarvam"]})
    ]
    # A reconnect rebuilds the query from the settings store, so it has to
    # carry the updated terms and not the ones the service was built with.
    assert json.loads(_query(service)["keyterms"][0]) == ["Sarvam"]


@pytest.mark.asyncio
async def test_keyterms_can_be_cleared_mid_stream():
    service = SarvamRealtimeSTTService(api_key="test-key", keyterms=["New Delhi"])
    service._websocket = _FakeWebsocket()

    await service._update_settings(SarvamRealtimeSTTService.Settings(keyterms=None))

    assert service._websocket.sent == [json.dumps({"event": "config.update", "keyterms": None})]
    assert "keyterms" not in _query(service)


def test_settings_keyterms_take_precedence_over_the_constructor_argument():
    service = SarvamRealtimeSTTService(
        api_key="test-key",
        keyterms=["New Delhi"],
        settings=SarvamRealtimeSTTService.Settings(keyterms=["Sarvam"]),
    )
    assert json.loads(_query(service)["keyterms"][0]) == ["Sarvam"]


def _legacy_service_for(port: int, **kwargs) -> SarvamSTTService:
    service = SarvamSTTService(api_key="secret-key", sample_rate=16000, **kwargs)
    service._sarvam_client = AsyncSarvamAI(
        api_subscription_key="secret-key",
        environment=SarvamAIEnvironment(
            base=f"http://127.0.0.1:{port}", production=f"ws://127.0.0.1:{port}"
        ),
    )
    return service


def _capture_errors(errors):
    """Record each error as (message, permanent, category), as push_error would judge it."""

    async def inner(
        error_msg, exception=None, fatal=False, category=None, force_treat_as_permanent=False
    ):
        permanent = force_treat_as_permanent or bool(category and category.is_permanent)
        errors.append((error_msg, permanent, category))

    return inner


async def _wait_for(condition, timeout=5.0):
    async def poll():
        while not condition():
            await asyncio.sleep(0.01)

    await asyncio.wait_for(poll(), timeout)


def _refuse(status, refused_handshakes):
    """Build a handshake hook that refuses the given handshake numbers with ``status``."""
    handshakes = []

    def process_request(connection, request):
        handshakes.append(request)
        if refused_handshakes is None or len(handshakes) in refused_handshakes:
            return connection.respond(status, "refused\n")

    return process_request, handshakes


@pytest.mark.asyncio
async def test_legacy_reconnects_after_the_connection_drops(monkeypatch):
    monkeypatch.setattr("pipecat.services.sarvam.stt.exponential_backoff_time", lambda _: 0)
    handshakes = []

    async def endpoint(websocket):
        handshakes.append(websocket)
        if len(handshakes) == 1:
            await websocket.close(1011, "internal server error")
            return
        await websocket.wait_closed()

    errors = []
    async with serve(endpoint, "127.0.0.1", 0) as server:
        service = _legacy_service_for(server.sockets[0].getsockname()[1])
        monkeypatch.setattr(service, "push_error", _capture_errors(errors))
        events = []
        for name in ("on_connected", "on_disconnected", "on_connection_error"):
            service.add_event_handler(name, lambda _service, *_args, name=name: events.append(name))
        await service.setup(frame_processor_setup(TaskManager()))
        try:
            await _wait_for(lambda: len(handshakes) == 2 and events.count("on_connected") == 2)
        finally:
            await service._disconnect()
            await service.cleanup()

    assert errors == []
    assert service.is_usable
    assert events[:3] == ["on_connected", "on_disconnected", "on_connected"]


@pytest.mark.asyncio
async def test_legacy_rejected_key_gives_up_without_reporting_the_key(monkeypatch):
    process_request, handshakes = _refuse(HTTPStatus.UNAUTHORIZED, None)
    errors = []
    connection_errors = []
    async with serve(AsyncMock(), "127.0.0.1", 0, process_request=process_request) as server:
        service = _legacy_service_for(server.sockets[0].getsockname()[1])
        monkeypatch.setattr(service, "push_error", _capture_errors(errors))
        service.add_event_handler(
            "on_connection_error", lambda _service, error: connection_errors.append(error)
        )
        await service.setup(frame_processor_setup(TaskManager()))
        try:
            await _wait_for(lambda: service._connection_task.done())
        finally:
            await service._disconnect()
            await service.cleanup()

    assert len(handshakes) == 1
    assert len(errors) == 1
    assert connection_errors == [errors[0][0]]
    message, permanent, category = errors[0]
    assert permanent
    assert category is ErrorCategory.AUTHENTICATION
    assert "401" in message
    assert "secret-key" not in message


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [HTTPStatus.SERVICE_UNAVAILABLE, HTTPStatus.TOO_MANY_REQUESTS])
async def test_legacy_gives_up_after_repeated_failed_connects(monkeypatch, status):
    """A refusal that may clear on its own, such as a rate limit, is retried before giving up."""
    monkeypatch.setattr("pipecat.services.sarvam.stt.exponential_backoff_time", lambda _: 0)
    process_request, handshakes = _refuse(status, None)
    errors = []
    async with serve(AsyncMock(), "127.0.0.1", 0, process_request=process_request) as server:
        service = _legacy_service_for(server.sockets[0].getsockname()[1])
        monkeypatch.setattr(service, "push_error", _capture_errors(errors))
        await service.setup(frame_processor_setup(TaskManager()))
        try:
            await _wait_for(lambda: service._connection_task.done())
        finally:
            await service._disconnect()
            await service.cleanup()

    assert len(handshakes) == service._quick_failure_tracker.max_consecutive_failures
    assert [permanent for _, permanent, _ in errors] == [False] * len(handshakes) + [True]


@pytest.mark.asyncio
async def test_legacy_failed_first_connect_is_retried_in_the_background(monkeypatch):
    monkeypatch.setattr("pipecat.services.sarvam.stt.exponential_backoff_time", lambda _: 0.2)
    process_request, handshakes = _refuse(HTTPStatus.SERVICE_UNAVAILABLE, {1})

    async def endpoint(websocket):
        await websocket.wait_closed()

    errors = []
    async with serve(endpoint, "127.0.0.1", 0, process_request=process_request) as server:
        service = _legacy_service_for(server.sockets[0].getsockname()[1])
        monkeypatch.setattr(service, "push_error", _capture_errors(errors))
        await service.setup(frame_processor_setup(TaskManager()))
        try:
            # setup returns after the refused attempt instead of waiting out the retry.
            assert service._socket_client is None
            await _wait_for(lambda: service._socket_client is not None)
        finally:
            await service._disconnect()
            await service.cleanup()

    assert len(handshakes) == 2
    assert [permanent for _, permanent, _ in errors] == [False]


@pytest.mark.asyncio
async def test_legacy_rejected_settings_give_up_at_once(monkeypatch):
    """Sarvam rejects a setting with a 4000 close right after the handshake."""
    monkeypatch.setattr("pipecat.services.sarvam.stt.exponential_backoff_time", lambda _: 0)
    handshakes = []
    reason = "Invalid model 'saarika:nope'."

    async def endpoint(websocket):
        handshakes.append(websocket)
        await websocket.close(4000, reason)

    errors = []
    async with serve(endpoint, "127.0.0.1", 0) as server:
        service = _legacy_service_for(server.sockets[0].getsockname()[1])
        monkeypatch.setattr(service, "push_error", _capture_errors(errors))
        await service.setup(frame_processor_setup(TaskManager()))
        try:
            await _wait_for(lambda: service._connection_task.done())
        finally:
            await service._disconnect()
            await service.cleanup()

    assert len(handshakes) == 1
    assert len(errors) == 1
    message, permanent, category = errors[0]
    assert permanent
    assert category is ErrorCategory.INVALID_REQUEST
    assert reason in message


@pytest.mark.asyncio
async def test_legacy_drop_mid_speech_ends_the_speech(monkeypatch):
    """A new connection never sends the old one's END_SPEECH, so the drop ends the speech."""
    monkeypatch.setattr("pipecat.services.sarvam.stt.exponential_backoff_time", lambda _: 0)
    handshakes = []
    start_speech = json.dumps(
        {"type": "events", "data": {"signal_type": "START_SPEECH", "occured_at": 1.0}}
    )

    async def endpoint(websocket):
        handshakes.append(websocket)
        if len(handshakes) == 1:
            await websocket.send(start_speech)
            await asyncio.sleep(0.05)
            await websocket.close(1011, "internal server error")
            return
        await websocket.wait_closed()

    broadcasted = []
    async with serve(endpoint, "127.0.0.1", 0) as server:
        service = _legacy_service_for(
            server.sockets[0].getsockname()[1],
            settings=SarvamSTTService.Settings(model="saaras:v3", vad_signals=True),
        )
        monkeypatch.setattr(service, "broadcast_frame", _capture_class(broadcasted))
        await service.setup(frame_processor_setup(TaskManager()))
        try:
            await _wait_for(lambda: len(handshakes) == 2 and service._socket_client is not None)
        finally:
            await service._disconnect()
            await service.cleanup()

    assert broadcasted == [ProposedUserStartedSpeakingFrame, ProposedUserStoppedSpeakingFrame]


@pytest.mark.asyncio
async def test_legacy_settings_reconnect_mid_speech_ends_the_speech(monkeypatch):
    """A settings change mid-speech reconnects, so it ends the speech like a drop does."""
    handshakes = []
    start_speech = json.dumps(
        {"type": "events", "data": {"signal_type": "START_SPEECH", "occured_at": 1.0}}
    )

    async def endpoint(websocket):
        handshakes.append(websocket)
        if len(handshakes) == 1:
            await websocket.send(start_speech)
        await websocket.wait_closed()

    broadcasted = []
    async with serve(endpoint, "127.0.0.1", 0) as server:
        service = _legacy_service_for(
            server.sockets[0].getsockname()[1],
            settings=SarvamSTTService.Settings(model="saaras:v3", vad_signals=True),
        )
        monkeypatch.setattr(service, "broadcast_frame", _capture_class(broadcasted))
        await service.setup(frame_processor_setup(TaskManager()))
        try:
            await _wait_for(lambda: service._speech_active)
            await service._update_settings(SarvamSTTService.Settings(language=Language.EN_IN))
            await _wait_for(lambda: len(handshakes) == 2 and service._socket_client is not None)
        finally:
            await service._disconnect()
            await service.cleanup()

    assert broadcasted == [ProposedUserStartedSpeakingFrame, ProposedUserStoppedSpeakingFrame]


# ---------------------------------------------------------------------------
# SarvamHttpSTTService (REST)
# ---------------------------------------------------------------------------


def _http_service(**kwargs) -> SarvamHttpSTTService:
    return SarvamHttpSTTService(api_key="test-key", **kwargs)


def _mock_rest_client(
    service: SarvamHttpSTTService, response=None, error=None, responses=None
) -> AsyncMock:
    """Replace the service's SDK client with a stub REST transcribe call.

    ``responses`` returns one response per call, in order; ``response`` is
    returned for every call.
    """
    from types import SimpleNamespace

    if error is not None:
        transcribe = AsyncMock(side_effect=error)
    elif responses is not None:
        transcribe = AsyncMock(side_effect=responses)
    else:
        transcribe = AsyncMock(return_value=response)
    service._sarvam_client = SimpleNamespace(speech_to_text=SimpleNamespace(transcribe=transcribe))
    return transcribe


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
    assert service._settings.model == model


def test_http_default_model():
    """Constructing without a model picks up the latest one, like the WS sibling."""
    service = _http_service()
    assert service._settings.model == "saaras:v4"


def test_http_unsupported_model_raises():
    """A model the REST service doesn't offer reports the allowed ones."""
    with pytest.raises(ValueError, match="saaras:v3, saaras:v4"):
        _http_service(settings=SarvamHttpSTTService.Settings(model="saarika:v2.5"))


@pytest.mark.parametrize("model", sorted(MODEL_CONFIGS))
def test_http_mode_accepted_by_each_model(model):
    service = _http_service(mode="codemix", settings=SarvamHttpSTTService.Settings(model=model))
    assert service._mode == "codemix"


@pytest.mark.parametrize("model", sorted(MODEL_CONFIGS))
def test_http_mode_defaults_to_transcribe(model):
    service = _http_service(settings=SarvamHttpSTTService.Settings(model=model))
    assert service._mode == "transcribe"


@pytest.mark.asyncio
async def test_http_run_stt_yields_transcription_inline():
    """run_stt() transcribes the buffer and yields the frame itself, unlike the
    WebSocket services, whose run_stt() yields nothing."""
    service = _http_service(settings=SarvamHttpSTTService.Settings(model="saaras:v3"))
    transcribe = _mock_rest_client(service, _rest_response("मेरा ऑर्डर कहाँ है", language_code="hi-IN"))

    frames = await _run_stt(service, b"RIFF-fake-wav")

    assert len(frames) == 1
    frame = frames[0]
    assert isinstance(frame, TranscriptionFrame)
    assert frame.text == "मेरा ऑर्डर कहाँ है"
    assert frame.language == Language.HI_IN

    kwargs = transcribe.await_args.kwargs
    filename, audio, content_type = kwargs["file"]
    assert filename.endswith(".wav")
    assert audio == b"RIFF-fake-wav"
    assert content_type == "audio/wav"
    assert kwargs["model"] == "saaras:v3"
    assert kwargs["mode"] == "transcribe"
    # No language configured: auto-detect via Sarvam's "unknown".
    assert kwargs["language_code"] == "unknown"


@pytest.mark.asyncio
async def test_http_run_stt_sends_configured_language_and_mode_for_v4():
    service = _http_service(
        mode="translate",
        settings=SarvamHttpSTTService.Settings(language=Language.EN_IN),
    )
    transcribe = _mock_rest_client(service, _rest_response("hello", language_code="en-IN"))

    frames = await _run_stt(service)

    kwargs = transcribe.await_args.kwargs
    assert kwargs["model"] == "saaras:v4"
    assert kwargs["language_code"] == "en-IN"
    assert kwargs["mode"] == "translate"
    assert "request_options" not in kwargs  # no keyterms configured
    assert frames[0].language == Language.EN_IN


@pytest.mark.asyncio
async def test_http_run_stt_sends_odia_code_without_warning():
    """A configured language is sent as the Sarvam code the base class stored,
    without resolving it again (Odia's Sarvam code differs from its Language)."""
    import io

    from loguru import logger

    service = _http_service(settings=SarvamHttpSTTService.Settings(language=Language.OR_IN))
    transcribe = _mock_rest_client(service, _rest_response("ନମସ୍କାର", language_code="od-IN"))

    sink = io.StringIO()
    handler_id = logger.add(sink, level="WARNING", format="{message}")
    try:
        frames = await _run_stt(service)
    finally:
        logger.remove(handler_id)

    assert transcribe.await_args.kwargs["language_code"] == "od-IN"
    assert frames[0].language == Language.OR_IN
    assert sink.getvalue() == ""


@pytest.mark.asyncio
async def test_http_run_stt_sends_keyterms_as_json_form_field():
    service = _http_service(keyterms=["Sarvam", "New Delhi"])
    transcribe = _mock_rest_client(service, _rest_response("hello"))

    await _run_stt(service)

    request_options = transcribe.await_args.kwargs["request_options"]
    assert json.loads(request_options["additional_body_parameters"]["keyterms"]) == [
        "Sarvam",
        "New Delhi",
    ]


@pytest.mark.asyncio
async def test_http_run_stt_sends_short_segment_unchanged():
    service = _http_service()
    transcribe = _mock_rest_client(service, _rest_response("hello"))
    audio = _wav(30)

    await _run_stt(service, audio)

    assert transcribe.await_count == 1
    assert transcribe.await_args.kwargs["file"][1] == audio


@pytest.mark.asyncio
async def test_http_run_stt_splits_segment_over_30_seconds():
    """The REST endpoint rejects audio over 30 seconds, so a longer segment is
    sent in pieces and the transcripts are joined into one frame."""
    service = _http_service()
    transcribe = _mock_rest_client(
        service,
        responses=[
            _rest_response("first part", language_code="hi-IN"),
            _rest_response("second part", language_code="hi-IN"),
            _rest_response("end"),
        ],
    )

    frames = await _run_stt(service, _wav(65))

    pieces = [call.kwargs["file"][1] for call in transcribe.await_args_list]
    assert [_wav_seconds(p) for p in pieces] == [30, 30, 5]
    assert len(frames) == 1
    assert frames[0].text == "first part second part end"
    assert frames[0].language == Language.HI_IN
    assert len(frames[0].result) == 3


@pytest.mark.asyncio
async def test_http_run_stt_split_failure_yields_error_frame():
    service = _http_service()
    _mock_rest_client(
        service, responses=[_rest_response("first part"), RuntimeError("piece failed")]
    )

    frames = await _run_stt(service, _wav(45))

    assert len(frames) == 1
    assert isinstance(frames[0], ErrorFrame)
    assert "piece failed" in frames[0].error


@pytest.mark.asyncio
async def test_http_run_stt_prefers_detected_language():
    """The language Sarvam detected wins over the configured one."""
    service = _http_service(settings=SarvamHttpSTTService.Settings(language=Language.EN_IN))
    _mock_rest_client(service, _rest_response("नमस्ते", language_code="hi-IN"))

    frames = await _run_stt(service)

    assert frames[0].language == Language.HI_IN


@pytest.mark.asyncio
async def test_http_run_stt_leaves_language_unset_when_undetected():
    """With auto-detect configured and no code on the response, the frame
    carries no language rather than a guessed one."""
    service = _http_service()
    _mock_rest_client(service, _rest_response("नमस्ते"))

    frames = await _run_stt(service)

    assert frames[0].language is None


@pytest.mark.asyncio
async def test_http_run_stt_unrecognized_language_code_warns_once():
    """A code the shared table lacks leaves the language unset and is warned
    about once per service, like the WebSocket sibling."""
    service = _http_service()
    _mock_rest_client(service, _rest_response("text", language_code="xx-IN"))

    first = await _run_stt(service)
    second = await _run_stt(service)

    assert first[0].language is None
    assert second[0].language is None
    assert service._unmapped_language_codes_warned == {"xx-IN"}


@pytest.mark.asyncio
async def test_http_run_stt_skips_empty_transcript():
    service = _http_service()
    _mock_rest_client(service, _rest_response("   "))

    frames = await _run_stt(service)

    assert frames == []


@pytest.mark.asyncio
async def test_http_run_stt_yields_error_frame_on_failure():
    service = _http_service()
    _mock_rest_client(service, error=RuntimeError("boom"))

    frames = await _run_stt(service)

    assert len(frames) == 1
    assert isinstance(frames[0], ErrorFrame)
    assert "boom" in frames[0].error


@pytest.mark.asyncio
async def test_http_update_settings_rejects_unsupported_model():
    service = _http_service()
    with pytest.raises(ValueError, match="saaras:v3, saaras:v4"):
        await service._update_settings(STTSettings(model="saarika:v2.5"))
    # The store is untouched by the rejected delta.
    assert service._settings.model == "saaras:v4"


@pytest.mark.asyncio
async def test_http_update_settings_model_change_keeps_mode():
    service = _http_service(
        mode="codemix", settings=SarvamHttpSTTService.Settings(model="saaras:v3")
    )
    transcribe = _mock_rest_client(service, _rest_response("hello"))

    await service._update_settings(STTSettings(model="saaras:v4"))
    await _run_stt(service)

    assert transcribe.await_args.kwargs["model"] == "saaras:v4"
    assert transcribe.await_args.kwargs["mode"] == "codemix"


@pytest.mark.asyncio
async def test_http_segment_pipeline_emits_finalized_transcription():
    """Driven by VAD frames in a pipeline, a segment comes back as one
    finalized TranscriptionFrame with usage metrics ahead of it."""
    from pipecat.frames.frames import InputAudioRawFrame
    from pipecat.pipeline.worker import PipelineParams
    from pipecat.tests.utils import run_test

    sample_rate = 16000
    service = _http_service(sample_rate=sample_rate)
    _mock_rest_client(service, _rest_response("chai aur samosa", language_code="hi-IN"))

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
