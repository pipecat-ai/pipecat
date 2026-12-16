#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import json
from unittest.mock import AsyncMock

import pytest
from websockets.protocol import State

from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    TranscriptionFinalizedFrame,
    TranscriptionFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.gladia.config import (
    CustomVocabularyItem,
    RealtimeProcessingConfig,
    TranslationConfig,
)
from pipecat.services.gladia.stt import GladiaSTTService
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup


class _FakeWebsocket:
    def __init__(self, *, state=State.OPEN, incoming=None):
        self.state = state
        self.sent = []
        self.closed = False
        self._incoming = incoming or []

    async def send(self, payload):
        self.sent.append(payload if isinstance(payload, bytes) else json.loads(payload))

    async def close(self):
        self.closed = True
        self.state = State.CLOSED

    def __aiter__(self):
        return self._iter_messages()

    async def _iter_messages(self):
        for message in self._incoming:
            yield json.dumps(message)


def _connected_service(incoming=None, **kwargs):
    """Build a service holding an open fake socket, without touching the network."""
    service = GladiaSTTService(api_key="test-key", **kwargs)
    service._setup = frame_processor_setup(TaskManager())
    websocket = _FakeWebsocket(incoming=incoming)
    service._websocket = websocket
    service._connection_active = True
    return service, websocket


def _message_types(websocket):
    return [message["type"] for message in websocket.sent if isinstance(message, dict)]


def _transcript(text, *, from_finalize=None):
    data = {
        "id": "00_00000000",
        "is_final": True,
        "utterance": {"text": text, "language": "en", "start": 0.0, "end": 1.0},
    }
    if from_finalize is not None:
        data["from_finalize"] = from_finalize
    return {"type": "transcript", "data": data}


@pytest.fixture
def pushed_frames(monkeypatch):
    """Capture frames below STTService.push_frame, so its finalize marking still runs."""
    frames = []

    async def capture(self, frame, direction=FrameDirection.DOWNSTREAM):
        frames.append(frame)

    monkeypatch.setattr(FrameProcessor, "push_frame", capture)
    return frames


@pytest.mark.asyncio
async def test_stop_sends_stop_recording_while_the_socket_is_open():
    service, websocket = _connected_service()

    await service.stop(EndFrame())

    assert _message_types(websocket) == ["stop_recording"]
    assert websocket.closed


@pytest.mark.asyncio
async def test_stop_disconnects_once():
    service, _ = _connected_service()
    service._disconnect_websocket = AsyncMock(wraps=service._disconnect_websocket)

    await service.stop(EndFrame())

    service._disconnect_websocket.assert_awaited_once()


@pytest.mark.asyncio
async def test_cancel_does_not_send_stop_recording():
    service, websocket = _connected_service()

    await service.cancel(CancelFrame())

    assert _message_types(websocket) == []
    assert websocket.closed


@pytest.mark.asyncio
async def test_audio_chunk_not_acknowledged_reports_error():
    """A rejected audio_chunk carries an ``error`` and no ``acknowledged: true``.

    The rejection is reported upstream as an error.
    """
    service, _ = _connected_service(
        incoming=[
            {
                "type": "audio_chunk",
                "acknowledged": False,
                "error": {"message": "quota exceeded"},
                "data": None,
            }
        ]
    )
    service.push_error = AsyncMock()

    await service._receive_messages()

    service.push_error.assert_awaited_once()
    assert "quota exceeded" in service.push_error.call_args.kwargs["error_msg"]


@pytest.mark.asyncio
async def test_translation_addon_error_reports_error_instead_of_crashing():
    """A failed translation addon call arrives with ``error`` set and ``data: null``.

    The failure is reported upstream as an error and the receive loop keeps
    running, so the connection is not torn down.
    """
    service, _ = _connected_service(
        incoming=[
            {
                "type": "translation",
                "error": {"message": "translation addon failed"},
                "data": None,
            }
        ]
    )
    service.push_error = AsyncMock()
    service.push_frame = AsyncMock()

    await service._receive_messages()

    service.push_error.assert_awaited_once()
    assert "translation addon failed" in service.push_error.call_args.kwargs["error_msg"]
    service.push_frame.assert_not_awaited()


@pytest.mark.asyncio
async def test_translation_without_error_still_pushes_translation_frame():
    """A translation with ``error: null`` pushes a ``TranslationFrame``."""
    service, _ = _connected_service(
        incoming=[
            {
                "type": "translation",
                "error": None,
                "data": {
                    "original_language": "en",
                    "translated_utterance": {"language": "fr", "text": "Bonjour"},
                },
            }
        ]
    )
    service.push_error = AsyncMock()
    service.push_frame = AsyncMock()

    await service._receive_messages()

    service.push_error.assert_not_awaited()
    service.push_frame.assert_awaited_once()
    pushed_frame = service.push_frame.call_args.args[0]
    assert pushed_frame.text == "Bonjour"


def test_init_body_sends_solaria_3_by_default():
    service = GladiaSTTService(api_key="test-key", sample_rate=16000)

    assert service._prepare_settings()["model"] == "solaria-3"


def test_init_body_omits_model_set_to_none():
    """With no model, Gladia picks the account's default."""
    service = GladiaSTTService(
        api_key="test-key", sample_rate=16000, settings=GladiaSTTService.Settings(model=None)
    )

    assert "model" not in service._prepare_settings()


@pytest.mark.parametrize(
    ("region", "url"),
    [
        (None, "https://eu.api.gladia.io/v2/live"),
        ("eu1", "https://eu.api.gladia.io/v2/live"),
        ("us1", "https://us.api.gladia.io/v2/live"),
    ],
)
def test_region_picks_the_gladia_connect_address(region, url):
    service = GladiaSTTService(api_key="test-key", region=region)

    assert service._url == url
    assert service._region is None


def test_url_overrides_region_and_receives_it_as_query_parameter():
    service = GladiaSTTService(
        api_key="test-key", region="us-west", url="https://api.gladia.io/v2/live"
    )

    assert service._url == "https://api.gladia.io/v2/live"
    assert service._region == "us-west"


def test_init_body_sends_configured_model_profile_and_diarization():
    service = GladiaSTTService(
        api_key="test-key",
        sample_rate=16000,
        settings=GladiaSTTService.Settings(model="solaria-3", profile="fast", diarization=True),
    )

    body = service._prepare_settings()

    assert body["model"] == "solaria-3"
    assert body["profile"] == "fast"
    assert body["diarization"] is True


@pytest.mark.parametrize(
    ("legacy", "url"),
    [
        ("eu-west", "https://eu.api.gladia.io/v2/live"),
        ("us-west", "https://us.api.gladia.io/v2/live"),
    ],
)
def test_legacy_region_picks_its_gladia_connect_address(legacy, url):
    with pytest.warns(DeprecationWarning, match=f'region="{legacy}"'):
        service = GladiaSTTService(api_key="test-key", region=legacy)

    assert service._url == url


@pytest.mark.parametrize(
    ("build", "field"),
    [
        (
            lambda: RealtimeProcessingConfig(words_accurate_timestamps=True),
            "words_accurate_timestamps",
        ),
        (lambda: TranslationConfig(lipsync=True), "lipsync"),
        (lambda: TranslationConfig(match_original_utterances=True), "match_original_utterances"),
        (lambda: CustomVocabularyItem(value="Pipecat", intensity=0.5, language="en"), "language"),
    ],
)
def test_fields_gladia_connect_ignores_are_deprecated(build, field):
    with pytest.warns(DeprecationWarning, match=field):
        build()


@pytest.mark.asyncio
async def test_audio_is_sent_as_binary_frames():
    service, websocket = _connected_service()

    await service._send_audio(b"\x01\x02")

    assert websocket.sent == [b"\x01\x02"]


@pytest.mark.asyncio
async def test_keepalive_sends_keep_alive_message():
    service, websocket = _connected_service()

    await service._send_keepalive(b"\x00\x00")

    assert _message_types(websocket) == ["keep_alive"]


@pytest.mark.asyncio
async def test_user_stopped_speaking_sends_finalize(pushed_frames):
    service, websocket = _connected_service()

    await service.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)

    assert _message_types(websocket) == ["finalize"]


@pytest.mark.asyncio
async def test_transcript_from_finalize_is_finalized(pushed_frames):
    service, _ = _connected_service(
        incoming=[
            _transcript("Hello there.", from_finalize=True),
            {"type": "finalize", "data": {"channel": 0, "finalized": True}},
        ]
    )
    service.request_finalize()

    await service._receive_messages()

    transcripts = [f for f in pushed_frames if isinstance(f, TranscriptionFrame)]
    assert [(t.text, t.finalized) for t in transcripts] == [("Hello there.", True)]
    assert not any(isinstance(f, TranscriptionFinalizedFrame) for f in pushed_frames)


@pytest.mark.asyncio
async def test_endpointed_transcript_is_not_finalized(pushed_frames):
    service, _ = _connected_service(incoming=[_transcript("Hello there.")])
    service.request_finalize()

    await service._receive_messages()

    transcripts = [f for f in pushed_frames if isinstance(f, TranscriptionFrame)]
    assert [t.finalized for t in transcripts] == [False]


@pytest.mark.asyncio
async def test_finalize_with_nothing_open_finalizes_earlier_transcripts(pushed_frames):
    """Gladia's endpointing already sent the final, so the ack carries ``finalized: false``."""
    service, _ = _connected_service(
        incoming=[{"type": "finalize", "data": {"channel": 0, "finalized": False}}]
    )
    service.request_finalize()

    await service._receive_messages()

    assert any(isinstance(f, TranscriptionFinalizedFrame) for f in pushed_frames)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error", ["cannot change during a session: model", {"message": "model_substituted"}]
)
async def test_error_message_reports_error(error):
    """Gladia sends ``error`` as a string or as an object with a ``message``."""
    service, _ = _connected_service(incoming=[{"type": "error", "error": error}])
    service.push_error = AsyncMock()

    await service._receive_messages()

    service.push_error.assert_awaited_once()
    text = error if isinstance(error, str) else error["message"]
    assert text in service.push_error.call_args.kwargs["error_msg"]


class _FakeResponse:
    def __init__(self, status, text):
        self.status = status
        self.ok = status < 400
        self.reason = ""
        self._text = text

    async def text(self):
        return self._text

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _FakeClientSession:
    def __init__(self, response):
        self._response = response

    def post(self, *args, **kwargs):
        return self._response

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("url", "hint"),
    [
        ("https://api.gladia.io/v2/live", "region='eu1' or 'us1'"),
        ("https://eu.api.gladia.io/v2/live", "url='https://api.gladia.io/v2/live'"),
        ("https://gladia.example.com/v2/live", None),
    ],
)
async def test_unauthorized_names_where_the_key_may_belong(monkeypatch, url, hint):
    response = _FakeResponse(401, "invalid or missing gladia key")
    monkeypatch.setattr(
        "pipecat.services.gladia.stt.aiohttp.ClientSession",
        lambda: _FakeClientSession(response),
    )
    service = GladiaSTTService(api_key="test-key", url=url)

    with pytest.raises(Exception) as error:
        await service._setup_gladia({})

    if hint:
        assert hint in str(error.value)
    else:
        assert str(error.value).endswith("invalid or missing gladia key")
