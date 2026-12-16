#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import base64
import json
from unittest.mock import AsyncMock, MagicMock
from urllib.parse import parse_qs, urlparse

import aiohttp
import numpy as np
import pytest
from aiohttp import web
from websockets.protocol import State

from pipecat.audio.utils import create_stream_resampler
from pipecat.frames.frames import (
    InputAudioRawFrame,
    InterruptionFrame,
    STTUpdateSettingsFrame,
    TranscriptionFrame,
    TranscriptionSpeaker,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.elevenlabs.stt import (
    CommitStrategy,
    ElevenLabsRealtimeSTTService,
    ElevenLabsSTTService,
    audio_format_from_sample_rate,
    language_to_elevenlabs_language,
)
from pipecat.tests.utils import run_test
from pipecat.transcriptions.language import Language

COMMITTED_TEXT = "Hello. This is a test of the speech-to-text service."

PLAIN_COMMITTED_MESSAGE = {
    "message_type": "committed_transcript",
    "text": COMMITTED_TEXT,
}

TIMESTAMPED_COMMITTED_MESSAGE = {
    "message_type": "committed_transcript_with_timestamps",
    "text": COMMITTED_TEXT,
    "language_code": "en",
    "words": [{"text": "Hello.", "start": 0.0, "end": 0.5, "type": "word"}],
}


def _capture_transcriptions(service: ElevenLabsRealtimeSTTService) -> list[TranscriptionFrame]:
    """Collect the TranscriptionFrames a service pushes."""
    captured: list[TranscriptionFrame] = []

    async def push_frame(frame, direction=None):
        if isinstance(frame, TranscriptionFrame):
            captured.append(frame)

    service.push_frame = push_frame
    return captured


@pytest.mark.asyncio
async def test_elevenlabs_stt_sends_keyterms_multipart_fields(aiohttp_client):
    captured = {"headers": {}, "fields": []}

    async def handler(request):
        captured["headers"]["xi-api-key"] = request.headers.get("xi-api-key")
        reader = await request.multipart()

        async for part in reader:
            if part.name == "file":
                await part.read()
            else:
                captured["fields"].append((part.name, await part.text()))

        return web.json_response({"text": "hello", "language_code": "eng", "words": []})

    app = web.Application()
    app.router.add_post("/v1/speech-to-text", handler)
    client = await aiohttp_client(app)
    base_url = str(client.make_url("/")).rstrip("/")

    async with aiohttp.ClientSession() as session:
        service = ElevenLabsSTTService(
            api_key="test-key",
            aiohttp_session=session,
            base_url=base_url,
            settings=ElevenLabsSTTService.Settings(
                language=Language.EN,
                keyterms=["Pipecat", "Scribe V2"],
            ),
        )

        result = await service._transcribe_audio(b"RIFF")

    assert result["text"] == "hello"
    assert captured["headers"]["xi-api-key"] == "test-key"
    assert ("model_id", "scribe_v2") in captured["fields"]
    assert ("language_code", "eng") in captured["fields"]
    assert [value for name, value in captured["fields"] if name == "keyterms"] == [
        "Pipecat",
        "Scribe V2",
    ]


@pytest.mark.asyncio
async def test_elevenlabs_stt_diarized_segment_emits_one_frame_per_speaker_run(aiohttp_client):
    captured_fields = []

    async def handler(request):
        reader = await request.multipart()
        async for part in reader:
            if part.name == "file":
                await part.read()
            else:
                captured_fields.append((part.name, await part.text()))

        return web.json_response(
            {
                "text": "Hi there. Hello.",
                "language_code": "eng",
                "words": [
                    {"text": "Hi", "type": "word", "speaker_id": "speaker_0"},
                    {"text": " ", "type": "spacing"},
                    {"text": "there.", "type": "word", "speaker_id": "speaker_0"},
                    {"text": " ", "type": "spacing"},
                    {"text": "Hello.", "type": "word", "speaker_id": "speaker_1"},
                ],
            }
        )

    app = web.Application()
    app.router.add_post("/v1/speech-to-text", handler)
    client = await aiohttp_client(app)
    base_url = str(client.make_url("/")).rstrip("/")

    async with aiohttp.ClientSession() as session:
        service = ElevenLabsSTTService(
            api_key="test-key",
            aiohttp_session=session,
            base_url=base_url,
            settings=ElevenLabsSTTService.Settings(
                diarize=True, speaker_format="{speaker}: {text}"
            ),
        )
        service._user_id = "session-user"

        frames = [
            frame
            async for frame in service.run_stt(b"RIFF")
            if isinstance(frame, TranscriptionFrame)
        ]

    assert ("diarize", "true") in captured_fields
    assert [(f.speaker, f.text) for f in frames] == [
        (TranscriptionSpeaker("speaker_0", 1), "speaker_0: Hi there."),
        (TranscriptionSpeaker("speaker_1", 2), "speaker_1: Hello."),
    ]
    assert all(f.user_id == "session-user" for f in frames)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "strategy, model",
    [
        (CommitStrategy.VAD, "scribe_v2_realtime"),
        (CommitStrategy.TURN_PREDICTION, "scribe_v3_live"),
    ],
)
async def test_elevenlabs_realtime_websocket_url_includes_keyterms(monkeypatch, strategy, model):
    captured = {}

    async def fake_websocket_connect(url, *, additional_headers, **kwargs):
        captured["url"] = url
        captured["headers"] = additional_headers
        return object()

    monkeypatch.setattr(
        "pipecat.services.websocket_service.websocket_connect",
        fake_websocket_connect,
    )

    service = ElevenLabsRealtimeSTTService(
        api_key="test-key",
        base_url="example.test",
        commit_strategy=strategy,
        sample_rate=16000,
        include_timestamps=True,
        settings=ElevenLabsRealtimeSTTService.Settings(
            model=model,
            language=Language.EN,
            keyterms=["Pipecat", "Scribe V2"],
            vad_threshold=0.7,
            secondary_languages=["spa", "fra"],
        ),
    )
    service._audio_format = audio_format_from_sample_rate(16000)

    await service._connect_websocket()

    parsed = urlparse(captured["url"])
    query = parse_qs(parsed.query)
    assert parsed.scheme == "wss"
    assert parsed.netloc == "example.test"
    assert parsed.path == "/v1/speech-to-text/realtime"
    assert query["model_id"] == [model]
    assert query["language_code"] == ["eng"]
    assert query["audio_format"] == ["pcm_16000"]
    assert query["commit_strategy"] == [strategy.value]
    assert query["include_timestamps"] == ["true"]
    assert query["vad_threshold"] == ["0.7"]
    assert query["keyterms"] == ["Pipecat", "Scribe V2"]
    assert query["secondary_languages"] == ["spa", "fra"]
    assert captured["headers"] == {"xi-api-key": "test-key"}


class FakeRealtimeWebsocket:
    """An open websocket that records what is sent and never receives anything."""

    def __init__(self):
        self.state = State.OPEN
        self.sent: list[dict] = []

    async def send(self, message):
        self.sent.append(json.loads(message))

    async def ping(self):
        pass

    async def close(self):
        self.state = State.CLOSED

    def __aiter__(self):
        return self

    async def __anext__(self):
        await asyncio.sleep(3600)


@pytest.fixture
def realtime_connections(monkeypatch):
    """Patch the websocket connect; return the query and socket of each connection."""
    connections: list[tuple[dict, FakeRealtimeWebsocket]] = []

    async def connect(url, **kwargs):
        websocket = FakeRealtimeWebsocket()
        connections.append((parse_qs(urlparse(url).query), websocket))
        return websocket

    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", connect)
    return connections


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "strategy, expected_commits",
    [(CommitStrategy.MANUAL, 1), (CommitStrategy.VAD, 0), (CommitStrategy.TURN_PREDICTION, 0)],
)
async def test_realtime_commit_strategy_preserves_interruption(
    realtime_connections, strategy, expected_commits
):
    service = ElevenLabsRealtimeSTTService(
        api_key="test-key",
        commit_strategy=strategy,
        settings=ElevenLabsRealtimeSTTService.Settings(model="scribe_v3_live"),
    )

    interruption = InterruptionFrame()
    vad_stop = VADUserStoppedSpeakingFrame()
    downstream, _ = await run_test(service, frames_to_send=[interruption, vad_stop])

    assert interruption in downstream
    assert vad_stop in downstream
    [(_, websocket)] = realtime_connections
    commits = [message for message in websocket.sent if message["commit"]]
    assert len(commits) == expected_commits


@pytest.mark.asyncio
@pytest.mark.parametrize("threshold", [0.7, 0.95, None])
async def test_realtime_turn_prediction_threshold_and_silence_fallback(
    realtime_connections, threshold
):
    service = ElevenLabsRealtimeSTTService(
        api_key="test-key",
        commit_strategy=CommitStrategy.TURN_PREDICTION,
        settings=ElevenLabsRealtimeSTTService.Settings(
            model="scribe_v3_live",
            end_of_turn_threshold=threshold,
            vad_silence_threshold_secs=1.5,
        ),
    )

    await run_test(service, frames_to_send=[])

    [(query, _)] = realtime_connections
    assert query["commit_strategy"] == ["turn_prediction"]
    assert query["vad_silence_threshold_secs"] == ["1.5"]
    if threshold is None:
        assert "end_of_turn_threshold" not in query
    else:
        assert query["end_of_turn_threshold"] == [str(threshold)]


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", [CommitStrategy.MANUAL, CommitStrategy.VAD])
async def test_realtime_ignores_turn_prediction_threshold_in_other_modes(
    realtime_connections, strategy
):
    service = ElevenLabsRealtimeSTTService(
        api_key="test-key",
        commit_strategy=strategy,
        settings=ElevenLabsRealtimeSTTService.Settings(end_of_turn_threshold=0.7),
    )

    await run_test(service, frames_to_send=[])

    [(query, _)] = realtime_connections
    assert query["commit_strategy"] == [strategy.value]
    assert "end_of_turn_threshold" not in query


@pytest.mark.asyncio
async def test_realtime_turn_prediction_default_threshold_is_omitted(realtime_connections):
    service = ElevenLabsRealtimeSTTService(
        api_key="test-key",
        commit_strategy=CommitStrategy.TURN_PREDICTION,
        settings=ElevenLabsRealtimeSTTService.Settings(model="scribe_v3_live"),
    )

    await run_test(service, frames_to_send=[])

    [(query, _)] = realtime_connections
    assert "end_of_turn_threshold" not in query
    assert "vad_silence_threshold_secs" not in query


@pytest.mark.asyncio
async def test_realtime_threshold_update_reconnects_and_can_restore_provider_default(
    realtime_connections,
):
    service = ElevenLabsRealtimeSTTService(
        api_key="test-key",
        commit_strategy=CommitStrategy.TURN_PREDICTION,
        settings=ElevenLabsRealtimeSTTService.Settings(
            model="scribe_v3_live",
            vad_silence_threshold_secs=1.5,
        ),
    )

    await run_test(
        service,
        frames_to_send=[
            STTUpdateSettingsFrame(
                delta=ElevenLabsRealtimeSTTService.Settings(end_of_turn_threshold=0.7)
            ),
            STTUpdateSettingsFrame(
                delta=ElevenLabsRealtimeSTTService.Settings(end_of_turn_threshold=None)
            ),
        ],
    )

    queries = [query for query, _ in realtime_connections]
    assert len(queries) == 3
    assert "end_of_turn_threshold" not in queries[0]
    assert queries[1]["end_of_turn_threshold"] == ["0.7"]
    assert "end_of_turn_threshold" not in queries[2]
    assert all(query["vad_silence_threshold_secs"] == ["1.5"] for query in queries)


@pytest.mark.parametrize(
    "language, expected",
    [
        (Language.EN, "eng"),
        (Language.EN_US, "eng"),
        (Language.ES_MX, "spa"),
        (Language.YUE, "yue"),
    ],
)
def test_language_to_elevenlabs_language_resolves_regional_variants(language, expected):
    assert language_to_elevenlabs_language(language) == expected


@pytest.mark.asyncio
async def test_elevenlabs_realtime_converts_language_on_settings_update():
    service = ElevenLabsRealtimeSTTService(
        api_key="test-key",
        settings=ElevenLabsRealtimeSTTService.Settings(language=Language.EN_US),
    )
    assert service._settings.language == "eng"

    await service._update_settings(ElevenLabsRealtimeSTTService.Settings(language=Language.ES_MX))
    assert service._settings.language == "spa"


@pytest.mark.asyncio
async def test_elevenlabs_realtime_websocket_url_includes_filter_background_audio(monkeypatch):
    captured = {}

    async def fake_websocket_connect(url, *, additional_headers, **kwargs):
        captured["url"] = url
        return object()

    monkeypatch.setattr(
        "pipecat.services.websocket_service.websocket_connect",
        fake_websocket_connect,
    )

    # Background filtering applies under either commit strategy, unlike the VAD tuning params.
    service = ElevenLabsRealtimeSTTService(
        api_key="test-key",
        base_url="example.test",
        commit_strategy=CommitStrategy.MANUAL,
        sample_rate=16000,
        settings=ElevenLabsRealtimeSTTService.Settings(filter_background_audio=True),
    )
    service._audio_format = audio_format_from_sample_rate(16000)

    await service._connect_websocket()

    query = parse_qs(urlparse(captured["url"]).query)
    assert query["commit_strategy"] == ["manual"]
    assert query["filter_background_audio"] == ["true"]


@pytest.mark.asyncio
async def test_elevenlabs_realtime_websocket_url_omits_unset_filter_background_audio(monkeypatch):
    captured = {}

    async def fake_websocket_connect(url, *, additional_headers, **kwargs):
        captured["url"] = url
        return object()

    monkeypatch.setattr(
        "pipecat.services.websocket_service.websocket_connect",
        fake_websocket_connect,
    )

    service = ElevenLabsRealtimeSTTService(
        api_key="test-key",
        base_url="example.test",
        sample_rate=16000,
    )
    service._audio_format = audio_format_from_sample_rate(16000)

    await service._connect_websocket()

    query = parse_qs(urlparse(captured["url"]).query)
    assert "filter_background_audio" not in query
    assert "secondary_languages" not in query


@pytest.mark.asyncio
async def test_elevenlabs_realtime_language_detection_emits_single_final():
    """Language detection turns on the timestamped message, which alone carries language."""
    service = ElevenLabsRealtimeSTTService(
        api_key="test-key",
        sample_rate=16000,
        include_language_detection=True,
    )
    captured = _capture_transcriptions(service)

    # The server sends the timestamped message first in this configuration.
    await service._process_response(TIMESTAMPED_COMMITTED_MESSAGE)
    await service._process_response(PLAIN_COMMITTED_MESSAGE)

    assert len(captured) == 1
    assert captured[0].text == COMMITTED_TEXT
    assert captured[0].language == "en"


@pytest.mark.asyncio
async def test_elevenlabs_realtime_timestamps_emits_single_final():
    service = ElevenLabsRealtimeSTTService(
        api_key="test-key",
        sample_rate=16000,
        include_timestamps=True,
    )
    captured = _capture_transcriptions(service)

    await service._process_response(PLAIN_COMMITTED_MESSAGE)
    await service._process_response(TIMESTAMPED_COMMITTED_MESSAGE)

    assert len(captured) == 1
    assert captured[0].text == COMMITTED_TEXT


@pytest.mark.asyncio
async def test_elevenlabs_realtime_both_options_emit_single_final():
    service = ElevenLabsRealtimeSTTService(
        api_key="test-key",
        sample_rate=16000,
        include_timestamps=True,
        include_language_detection=True,
    )
    captured = _capture_transcriptions(service)

    await service._process_response(PLAIN_COMMITTED_MESSAGE)
    await service._process_response(TIMESTAMPED_COMMITTED_MESSAGE)

    assert len(captured) == 1
    assert captured[0].language == "en"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "strategy, finalized",
    [(CommitStrategy.MANUAL, True), (CommitStrategy.TURN_PREDICTION, False)],
)
async def test_elevenlabs_realtime_plain_committed_emitted_without_options(strategy, finalized):
    """Without either option the server sends only the plain message, so it must be emitted."""
    service = ElevenLabsRealtimeSTTService(
        api_key="test-key",
        sample_rate=16000,
        commit_strategy=strategy,
        settings=ElevenLabsRealtimeSTTService.Settings(model="scribe_v3_live"),
    )
    captured = _capture_transcriptions(service)

    await service._process_response(PLAIN_COMMITTED_MESSAGE)

    assert len(captured) == 1
    assert captured[0].text == COMMITTED_TEXT
    assert captured[0].language is None
    assert captured[0].finalized is finalized


@pytest.mark.asyncio
async def test_realtime_audio_at_a_rate_elevenlabs_does_not_take_is_sent_at_16_khz():
    service = ElevenLabsRealtimeSTTService(api_key="test-key")
    service._sample_rate = 32000
    sent: list[str] = []
    service._websocket = MagicMock(state=State.OPEN, send=AsyncMock(side_effect=sent.append))
    t = np.arange(3200) / 32000
    audio = (np.sin(2 * np.pi * 220 * t) * 8000).astype(np.int16).tobytes()
    frame = InputAudioRawFrame(audio=audio, sample_rate=32000, num_channels=1)

    await service.process_audio_frame(frame, FrameDirection.DOWNSTREAM)

    message = json.loads(sent[0])
    assert audio_format_from_sample_rate(service.send_sample_rate) == "pcm_16000"
    assert message["sample_rate"] == 16000
    assert base64.b64decode(message["audio_base_64"]) == (
        await create_stream_resampler().resample(audio, 32000, 16000)
    )
