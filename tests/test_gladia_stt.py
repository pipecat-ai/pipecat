#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import aiohttp
import pytest
from websockets.protocol import State

from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    ErrorFrame,
    InputAudioRawFrame,
    StartFrame,
    TranscriptionFinalizedFrame,
    TranscriptionFrame,
    TranslationFrame,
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


class FakeWebsocket:
    """A Gladia socket that records what is sent and plays the messages it is given."""

    def __init__(self):
        self.state = State.OPEN
        self.sent = []
        self.messages = asyncio.Queue()

    async def send(self, payload):
        self.sent.append(payload if isinstance(payload, bytes) else json.loads(payload))

    async def close(self):
        self.state = State.CLOSED
        self.messages.put_nowait(None)

    def receive(self, message):
        self.messages.put_nowait(json.dumps(message))

    def __aiter__(self):
        return self

    async def __anext__(self):
        message = await self.messages.get()
        if message is None:
            raise StopAsyncIteration
        return message


class FakeSessionResponse:
    def __init__(self, status=201, text=""):
        self.status = status
        self.ok = status < 400
        self.reason = ""
        self.body_text = text

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def json(self):
        return {"url": "wss://gladia.test/session", "id": "session-1"}

    async def text(self):
        return self.body_text


@dataclass
class SessionRequest:
    url: str
    body: dict[str, Any]
    params: dict[str, Any]


@dataclass
class FakeClientSession:
    """A Gladia HTTP session that records each init request."""

    response: FakeSessionResponse = field(default_factory=FakeSessionResponse)
    requests: list[SessionRequest] = field(default_factory=list)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    def post(self, url, *, json=None, params=None, **kwargs):
        self.requests.append(SessionRequest(url, json or {}, params or {}))
        return self.response


class Capture(FrameProcessor):
    def __init__(self):
        super().__init__(enable_direct_mode=True)
        self.frames = []

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        self.frames.append(frame)
        await self.push_frame(frame, direction)

    async def wait_for(self, cls, count=1):
        async with asyncio.timeout(2):
            while len(self.of(cls)) < count:
                await asyncio.sleep(0.01)
        return self.of(cls)

    def of(self, cls):
        return [frame for frame in self.frames if isinstance(frame, cls)]


@asynccontextmanager
async def connected_service(monkeypatch, *, session=None, **service_kwargs):
    """A started service connected to a fake Gladia session and socket."""
    websocket = FakeWebsocket()
    session = session or FakeClientSession()

    async def websocket_connect(url, **kwargs):
        return websocket

    monkeypatch.setattr(aiohttp, "ClientSession", lambda: session)
    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", websocket_connect)

    service = GladiaSTTService(api_key="test-key", **service_kwargs)
    upstream, downstream = Capture(), Capture()
    upstream.link(service)
    service.link(downstream)
    manager = TaskManager()
    processors = [upstream, service, downstream]
    for processor in processors:
        await processor.setup(frame_processor_setup(manager))
    await upstream.process_frame(StartFrame(), FrameDirection.DOWNSTREAM)
    await downstream.wait_for(StartFrame)
    try:
        yield service, websocket, upstream, downstream
    finally:
        await service.cancel(CancelFrame())
        for processor in processors:
            await processor.cleanup()


def _message_types(websocket):
    return [message["type"] for message in websocket.sent if isinstance(message, dict)]


async def _wait_until_sent(websocket, count=1):
    """Wait for the service, which handles frames on its own task, to send to the socket."""
    async with asyncio.timeout(2):
        while len(websocket.sent) < count:
            await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_stop_sends_stop_recording_while_the_socket_is_open(monkeypatch):
    async with connected_service(monkeypatch) as (service, websocket, _, _):
        await service.stop(EndFrame())

        assert _message_types(websocket) == ["stop_recording"]
        assert websocket.state is State.CLOSED


@pytest.mark.asyncio
async def test_stop_disconnects_once(monkeypatch):
    async with connected_service(monkeypatch) as (service, _, _, _):
        disconnects = []

        @service.event_handler("on_disconnected")
        async def on_disconnected(service):
            disconnects.append(service)

        await service.stop(EndFrame())
        # Event handlers run in their own tasks.
        await asyncio.sleep(0.05)

        assert len(disconnects) == 1


@pytest.mark.asyncio
async def test_cancel_does_not_send_stop_recording(monkeypatch):
    async with connected_service(monkeypatch) as (service, websocket, _, _):
        await service.cancel(CancelFrame())

        assert _message_types(websocket) == []
        assert websocket.state is State.CLOSED


@pytest.mark.asyncio
async def test_audio_chunk_not_acknowledged_reports_error(monkeypatch):
    """A rejected audio_chunk carries an ``error`` and no ``acknowledged: true``.

    The rejection is reported upstream as an error.
    """
    async with connected_service(monkeypatch) as (_, websocket, upstream, _):
        websocket.receive(
            {
                "type": "audio_chunk",
                "acknowledged": False,
                "error": {"message": "quota exceeded"},
                "data": None,
            }
        )

        errors = await upstream.wait_for(ErrorFrame)

        assert len(errors) == 1
        assert "quota exceeded" in errors[0].error


@pytest.mark.asyncio
async def test_translation_addon_error_reports_error_instead_of_crashing(monkeypatch):
    """A failed translation addon call arrives with ``error`` set and ``data: null``.

    The failure is reported upstream as an error and the receive loop keeps
    running, so the connection is not torn down.
    """
    async with connected_service(monkeypatch) as (_, websocket, upstream, downstream):
        websocket.receive(
            {
                "type": "translation",
                "error": {"message": "translation addon failed"},
                "data": None,
            }
        )

        errors = await upstream.wait_for(ErrorFrame)

        assert len(errors) == 1
        assert "translation addon failed" in errors[0].error
        assert not downstream.of(TranslationFrame)

        websocket.receive(
            {
                "type": "translation",
                "error": None,
                "data": {
                    "original_language": "en",
                    "translated_utterance": {"language": "fr", "text": "Bonjour"},
                },
            }
        )

        translations = await downstream.wait_for(TranslationFrame)

        assert [frame.text for frame in translations] == ["Bonjour"]


@pytest.mark.asyncio
async def test_translation_without_error_still_pushes_translation_frame(monkeypatch):
    """A translation with ``error: null`` pushes a ``TranslationFrame``."""
    async with connected_service(monkeypatch) as (_, websocket, upstream, downstream):
        websocket.receive(
            {
                "type": "translation",
                "error": None,
                "data": {
                    "original_language": "en",
                    "translated_utterance": {"language": "fr", "text": "Bonjour"},
                },
            }
        )

        translations = await downstream.wait_for(TranslationFrame)

        assert [frame.text for frame in translations] == ["Bonjour"]
        assert not upstream.of(ErrorFrame)


def _final_transcript(words):
    return {
        "type": "transcript",
        "data": {
            "id": "00_00000000",
            "is_final": True,
            "utterance": {
                "text": "".join(word for word, _ in words).strip(),
                "language": "en",
                "words": [{"word": word, "speaker": speaker} for word, speaker in words],
            },
        },
    }


@pytest.mark.asyncio
async def test_diarized_final_transcript_is_pushed_per_speaker_run(monkeypatch):
    settings = GladiaSTTService.Settings(diarization=True, speaker_format="{speaker}: {text}")
    async with connected_service(monkeypatch, settings=settings) as (_, websocket, _, downstream):
        websocket.receive(_final_transcript([("Hello", 0), (" there.", 0), (" Hi.", 1)]))

        frames = await downstream.wait_for(TranscriptionFrame, count=2)

        assert [
            (frame.text, frame.speaker.label if frame.speaker else None) for frame in frames
        ] == [
            ("0: Hello there.", "0"),
            ("1: Hi.", "1"),
        ]


@pytest.mark.asyncio
async def test_final_transcript_without_diarization_is_one_frame(monkeypatch):
    async with connected_service(monkeypatch) as (_, websocket, _, downstream):
        websocket.receive(_final_transcript([("Hello", 0), (" there.", 0), (" Hi.", 1)]))

        frames = await downstream.wait_for(TranscriptionFrame)

        assert [(frame.text, frame.speaker) for frame in frames] == [("Hello there. Hi.", None)]


async def _init_request(monkeypatch, **service_kwargs):
    session = FakeClientSession()
    async with connected_service(monkeypatch, session=session, **service_kwargs):
        pass
    return session.requests[0]


@pytest.mark.asyncio
async def test_init_requests_solaria_3_at_gladia_connect_eu_by_default(monkeypatch):
    request = await _init_request(monkeypatch)

    assert request.url == "https://eu.api.gladia.io/v2/live"
    assert request.body["model"] == "solaria-3"
    assert request.params == {}


@pytest.mark.asyncio
async def test_init_omits_model_set_to_none(monkeypatch):
    """With no model, Gladia uses the account's default model."""
    request = await _init_request(monkeypatch, settings=GladiaSTTService.Settings(model=None))

    assert "model" not in request.body


@pytest.mark.asyncio
async def test_init_sends_profile_and_diarization(monkeypatch):
    request = await _init_request(
        monkeypatch, settings=GladiaSTTService.Settings(profile="fast", diarization=True)
    )

    assert request.body["profile"] == "fast"
    assert request.body["diarization"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("region", "url"),
    [
        ("eu-west", "https://eu.api.gladia.io/v2/live"),
        ("us-west", "https://us.api.gladia.io/v2/live"),
    ],
)
async def test_deprecated_region_picks_its_gladia_connect_address(monkeypatch, region, url):
    with pytest.warns(DeprecationWarning, match="region"):
        request = await _init_request(monkeypatch, region=region)

    assert request.url == url
    assert request.params == {}


@pytest.mark.asyncio
async def test_deprecated_region_is_sent_as_query_parameter_to_a_set_url(monkeypatch):
    with pytest.warns(DeprecationWarning, match="region"):
        request = await _init_request(
            monkeypatch, region="us-west", url="https://api.gladia.io/v2/live"
        )

    assert request.url == "https://api.gladia.io/v2/live"
    assert request.params == {"region": "us-west"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("region", "url"),
    [
        ("us-west", "https://eu.api.gladia.io/v2/live"),
        ("eu-west", "https://us.api.gladia.io/v2/live"),
    ],
)
async def test_gladia_connect_url_overrides_deprecated_region(monkeypatch, region, url):
    with pytest.warns(DeprecationWarning, match="region"):
        request = await _init_request(monkeypatch, region=region, url=url)

    assert request.url == url
    assert request.params == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("url", [None, ""])
async def test_empty_url_and_deprecated_region_use_the_eu_address(monkeypatch, url):
    with pytest.warns(DeprecationWarning, match="region"):
        request = await _init_request(monkeypatch, region="", url=url)

    assert request.url == "https://eu.api.gladia.io/v2/live"
    assert request.params == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("url", "hint"),
    [
        ("https://eu.api.gladia.io/v2/live", "url='https://us.api.gladia.io/v2/live'"),
        ("https://us.api.gladia.io/v2/live", "url='https://eu.api.gladia.io/v2/live'"),
        ("https://api.gladia.io/v2/live", "url='https://eu.api.gladia.io/v2/live'"),
    ],
)
async def test_unauthorized_init_names_where_the_key_may_belong(monkeypatch, url, hint):
    session = FakeClientSession(FakeSessionResponse(401, "invalid or missing gladia key"))

    with pytest.raises(Exception, match=hint.replace(".", r"\.")):
        async with connected_service(monkeypatch, session=session, url=url):
            pass


@pytest.mark.parametrize(
    ("build", "field_name"),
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
def test_fields_gladia_connect_ignores_are_deprecated(build, field_name):
    with pytest.warns(DeprecationWarning, match=field_name):
        build()


@pytest.mark.asyncio
async def test_audio_is_sent_as_binary_frames(monkeypatch):
    async with connected_service(monkeypatch) as (_, websocket, upstream, _):
        await upstream.process_frame(
            InputAudioRawFrame(audio=b"\x01\x02" * 160, sample_rate=16000, num_channels=1),
            FrameDirection.DOWNSTREAM,
        )
        await _wait_until_sent(websocket)

        assert websocket.sent == [b"\x01\x02" * 160]


def _transcript(text, *, from_finalize=None):
    message = _final_transcript([(text, None)])
    if from_finalize is not None:
        message["data"]["from_finalize"] = from_finalize
    return message


async def _stop_speaking(upstream, websocket):
    """Signal that the user stopped speaking, and wait for the finalize it sends."""
    await upstream.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await _wait_until_sent(websocket, count=len(websocket.sent) + 1)


@pytest.mark.asyncio
async def test_user_stopped_speaking_sends_finalize(monkeypatch):
    async with connected_service(monkeypatch) as (_, websocket, upstream, _):
        await _stop_speaking(upstream, websocket)

        assert _message_types(websocket) == ["finalize"]


@pytest.mark.asyncio
async def test_transcript_from_finalize_is_finalized(monkeypatch):
    async with connected_service(monkeypatch) as (_, websocket, upstream, downstream):
        await _stop_speaking(upstream, websocket)
        websocket.receive(_transcript("Hello there.", from_finalize=True))
        websocket.receive({"type": "finalize", "data": {"channel": 0, "finalized": True}})

        frames = await downstream.wait_for(TranscriptionFrame)
        await asyncio.sleep(0.05)

        assert [(frame.text, frame.finalized) for frame in frames] == [("Hello there.", True)]
        assert not downstream.of(TranscriptionFinalizedFrame)


@pytest.mark.asyncio
async def test_endpointed_transcript_is_not_finalized(monkeypatch):
    async with connected_service(monkeypatch) as (_, websocket, upstream, downstream):
        await _stop_speaking(upstream, websocket)
        websocket.receive(_transcript("Hello there."))

        frames = await downstream.wait_for(TranscriptionFrame)

        assert [frame.finalized for frame in frames] == [False]


@pytest.mark.asyncio
async def test_finalize_with_nothing_open_finalizes_earlier_transcripts(monkeypatch):
    """Gladia's endpointing already sent the final, so the ack carries ``finalized: false``."""
    async with connected_service(monkeypatch) as (_, websocket, upstream, downstream):
        websocket.receive(_transcript("Hello there."))
        await downstream.wait_for(TranscriptionFrame)
        await _stop_speaking(upstream, websocket)
        websocket.receive({"type": "finalize", "data": {"channel": 0, "finalized": False}})

        assert await downstream.wait_for(TranscriptionFinalizedFrame)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error", ["cannot change during a session: model", {"message": "model_substituted"}]
)
async def test_error_message_reports_error(monkeypatch, error):
    """Gladia sends ``error`` as a string or as an object with a ``message``."""
    async with connected_service(monkeypatch) as (_, websocket, upstream, _):
        websocket.receive({"type": "error", "error": error})

        errors = await upstream.wait_for(ErrorFrame)

        text = error if isinstance(error, str) else error["message"]
        assert [text in frame.error for frame in errors] == [True]
