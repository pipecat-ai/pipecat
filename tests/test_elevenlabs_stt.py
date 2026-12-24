#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import base64
import json
from urllib.parse import parse_qs, urlparse

import aiohttp
import numpy as np
import pytest
from aiohttp import web
from websockets.protocol import State

from pipecat.audio.utils import create_stream_resampler
from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    STTUpdateSettingsFrame,
    TranscriptionFrame,
    TranscriptionSpeaker,
    UserAudioRawFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.worker import PipelineParams
from pipecat.services.elevenlabs.stt import (
    CommitStrategy,
    ElevenLabsRealtimeSTTService,
    ElevenLabsSTTService,
    language_to_elevenlabs_language,
)
from pipecat.tests.utils import WaitUntilFrame, run_test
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


class FakeWebsocket:
    """An ElevenLabs Realtime connection that records what is sent.

    The server messages it was given are delivered on the next message sent, or
    not before the first audio chunk with ``holds_replies_until_audio``, and the
    iterator then parks until ``close()``, so the receive loop never reconnects
    on its own.
    """

    def __init__(
        self,
        url: str,
        headers: dict,
        replies: list[dict],
        keyterm_replies: list[dict],
        holds_replies_until_audio: bool,
    ):
        self.url = urlparse(url)
        self.query = parse_qs(self.url.query)
        self.headers = headers
        self.state = State.OPEN
        self.sent: list[dict] = []
        self._replies = replies
        self._keyterm_replies = keyterm_replies
        self._holds_replies = holds_replies_until_audio
        self._incoming: asyncio.Queue[str | None] = asyncio.Queue()
        self._waiting = False

    @property
    def answered(self) -> bool:
        """Whether the service has handled every reply and waits for the next message."""
        return not self._replies and self._incoming.empty() and self._waiting

    @property
    def keyterm_updates(self) -> list[list[str]]:
        return [m["keyterms"] for m in self.sent if m["message_type"] == "update_keyterms"]

    async def send(self, message: str):
        data = json.loads(message)
        self.sent.append(data)
        if data["message_type"] == "input_audio_chunk":
            self._holds_replies = False
        if data["message_type"] == "update_keyterms" and self._keyterm_replies:
            reply = self._keyterm_replies[0]
            if len(self._keyterm_replies) > 1:
                self._keyterm_replies.pop(0)
            self._replies.append(reply)
        if self._holds_replies:
            return
        for reply in self._replies:
            self._incoming.put_nowait(json.dumps(reply))
        self._replies = []

    async def ping(self):
        pass

    async def close(self):
        self.state = State.CLOSED
        self._incoming.put_nowait(None)

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        self._waiting = True
        message = await self._incoming.get()
        self._waiting = False
        if message is None:
            raise StopAsyncIteration
        return message


def _patch_server(
    monkeypatch,
    replies: list[dict] | None = None,
    *,
    keyterm_replies: list[dict] | None = None,
    holds_replies_until_audio: bool = False,
) -> list[FakeWebsocket]:
    """Answer each Realtime connection with a fake socket, returning the sockets opened.

    Each ``update_keyterms`` is answered with the next of ``keyterm_replies``, the last
    one repeating.
    """
    connections: list[FakeWebsocket] = []

    async def fake_websocket_connect(url, *, additional_headers, **kwargs):
        connections.append(
            FakeWebsocket(
                url,
                additional_headers,
                list(replies or []),
                list(keyterm_replies or []),
                holds_replies_until_audio,
            )
        )
        return connections[-1]

    monkeypatch.setattr(
        "pipecat.services.websocket_service.websocket_connect", fake_websocket_connect
    )
    return connections


async def _run_realtime(
    service: ElevenLabsRealtimeSTTService, frames: list[Frame], *, sample_rate: int = 16000
):
    return await run_test(
        service,
        frames_to_send=frames,
        pipeline_params=PipelineParams(
            audio_in_sample_rate=sample_rate, enable_metrics=False, enable_usage_metrics=False
        ),
    )


async def _realtime_transcriptions(
    monkeypatch, service: ElevenLabsRealtimeSTTService, replies: list[dict]
) -> list[TranscriptionFrame]:
    """Send audio so the server replies, and return the transcriptions the service pushed."""
    connections = _patch_server(monkeypatch, replies)
    audio = UserAudioRawFrame(audio=b"\x00" * 320, sample_rate=16000, num_channels=1)
    answered = WaitUntilFrame(condition=lambda: connections and connections[0].answered)
    down, _ = await _run_realtime(service, [audio, answered])
    return [f for f in down if isinstance(f, TranscriptionFrame)]


def _speech_to_text_app(response: dict, captured: dict) -> web.Application:
    """A fake batch speech-to-text endpoint that records the request."""

    async def handler(request):
        captured["headers"] = dict(request.headers)
        captured["fields"] = []
        reader = await request.multipart()
        async for part in reader:
            if part.name == "file":
                await part.read()
            else:
                captured["fields"].append((part.name, await part.text()))
        return web.json_response(response)

    app = web.Application()
    app.router.add_post("/v1/speech-to-text", handler)
    return app


async def _transcribe_segment(
    aiohttp_client, app: web.Application, settings: ElevenLabsSTTService.Settings
) -> list[TranscriptionFrame]:
    """Run one speech segment through ElevenLabsSTTService and return its transcriptions."""
    client = await aiohttp_client(app)
    base_url = str(client.make_url("/")).rstrip("/")

    async with aiohttp.ClientSession() as session:
        service = ElevenLabsSTTService(
            api_key="test-key", aiohttp_session=session, base_url=base_url, settings=settings
        )
        down, _ = await run_test(
            service,
            frames_to_send=[
                VADUserStartedSpeakingFrame(),
                UserAudioRawFrame(
                    audio=bytes(3200), sample_rate=16000, num_channels=1, user_id="session-user"
                ),
                VADUserStoppedSpeakingFrame(),
            ],
        )

    return [f for f in down if isinstance(f, TranscriptionFrame)]


@pytest.mark.asyncio
async def test_elevenlabs_stt_sends_keyterms_multipart_fields(aiohttp_client):
    captured = {}
    app = _speech_to_text_app({"text": "hello", "language_code": "eng", "words": []}, captured)

    frames = await _transcribe_segment(
        aiohttp_client,
        app,
        ElevenLabsSTTService.Settings(language=Language.EN, keyterms=["Pipecat", "Scribe V2"]),
    )

    assert [f.text for f in frames] == ["hello"]
    assert captured["headers"]["xi-api-key"] == "test-key"
    assert ("model_id", "scribe_v2") in captured["fields"]
    assert ("language_code", "eng") in captured["fields"]
    assert [value for name, value in captured["fields"] if name == "keyterms"] == [
        "Pipecat",
        "Scribe V2",
    ]


@pytest.mark.asyncio
async def test_elevenlabs_stt_diarized_segment_emits_one_frame_per_speaker_run(aiohttp_client):
    captured = {}
    app = _speech_to_text_app(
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
        },
        captured,
    )

    frames = await _transcribe_segment(
        aiohttp_client,
        app,
        ElevenLabsSTTService.Settings(diarize=True, speaker_format="{speaker}: {text}"),
    )

    assert ("diarize", "true") in captured["fields"]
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
    connections = _patch_server(monkeypatch)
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

    await _run_realtime(service, [])

    parsed = connections[0].url
    query = connections[0].query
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
    assert connections[0].headers == {"xi-api-key": "test-key"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "strategy, expected_commits",
    [(CommitStrategy.MANUAL, 1), (CommitStrategy.VAD, 0), (CommitStrategy.TURN_PREDICTION, 0)],
)
async def test_realtime_commit_strategy_preserves_interruption(
    monkeypatch, strategy, expected_commits
):
    connections = _patch_server(monkeypatch)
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
    [connection] = connections
    commits = [message for message in connection.sent if message["commit"]]
    assert len(commits) == expected_commits


@pytest.mark.asyncio
@pytest.mark.parametrize("threshold", [0.7, 0.95, None])
async def test_realtime_turn_prediction_threshold_and_silence_fallback(monkeypatch, threshold):
    connections = _patch_server(monkeypatch)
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

    [connection] = connections
    query = connection.query
    assert query["commit_strategy"] == ["turn_prediction"]
    assert query["vad_silence_threshold_secs"] == ["1.5"]
    if threshold is None:
        assert "end_of_turn_threshold" not in query
    else:
        assert query["end_of_turn_threshold"] == [str(threshold)]


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", [CommitStrategy.MANUAL, CommitStrategy.VAD])
async def test_realtime_ignores_turn_prediction_threshold_in_other_modes(monkeypatch, strategy):
    connections = _patch_server(monkeypatch)
    service = ElevenLabsRealtimeSTTService(
        api_key="test-key",
        commit_strategy=strategy,
        settings=ElevenLabsRealtimeSTTService.Settings(end_of_turn_threshold=0.7),
    )

    await run_test(service, frames_to_send=[])

    [connection] = connections
    assert connection.query["commit_strategy"] == [strategy.value]
    assert "end_of_turn_threshold" not in connection.query


@pytest.mark.asyncio
async def test_realtime_turn_prediction_default_threshold_is_omitted(monkeypatch):
    connections = _patch_server(monkeypatch)
    service = ElevenLabsRealtimeSTTService(
        api_key="test-key",
        commit_strategy=CommitStrategy.TURN_PREDICTION,
        settings=ElevenLabsRealtimeSTTService.Settings(model="scribe_v3_live"),
    )

    await run_test(service, frames_to_send=[])

    [connection] = connections
    assert "end_of_turn_threshold" not in connection.query
    assert "vad_silence_threshold_secs" not in connection.query


@pytest.mark.asyncio
async def test_realtime_threshold_update_reconnects_and_can_restore_provider_default(monkeypatch):
    connections = _patch_server(monkeypatch)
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

    queries = [connection.query for connection in connections]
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
async def test_elevenlabs_realtime_converts_language_on_settings_update(monkeypatch):
    connections = _patch_server(monkeypatch)
    service = ElevenLabsRealtimeSTTService(
        api_key="test-key",
        settings=ElevenLabsRealtimeSTTService.Settings(language=Language.EN_US),
    )
    assert service.settings.language == "eng"

    await _run_realtime(
        service,
        [
            STTUpdateSettingsFrame(
                delta=ElevenLabsRealtimeSTTService.Settings(language=Language.ES_MX)
            )
        ],
    )

    assert service.settings.language == "spa"
    assert connections[-1].query["language_code"] == ["spa"]


@pytest.mark.asyncio
async def test_elevenlabs_realtime_websocket_url_includes_filter_background_audio(monkeypatch):
    connections = _patch_server(monkeypatch)
    # Background filtering applies under either commit strategy, unlike the VAD tuning params.
    service = ElevenLabsRealtimeSTTService(
        api_key="test-key",
        base_url="example.test",
        commit_strategy=CommitStrategy.MANUAL,
        sample_rate=16000,
        settings=ElevenLabsRealtimeSTTService.Settings(filter_background_audio=True),
    )

    await _run_realtime(service, [])

    query = connections[0].query
    assert query["commit_strategy"] == ["manual"]
    assert query["filter_background_audio"] == ["true"]


@pytest.mark.asyncio
async def test_elevenlabs_realtime_websocket_url_omits_unset_filter_background_audio(monkeypatch):
    connections = _patch_server(monkeypatch)
    service = ElevenLabsRealtimeSTTService(
        api_key="test-key",
        base_url="example.test",
        sample_rate=16000,
    )

    await _run_realtime(service, [])

    query = connections[0].query
    assert "filter_background_audio" not in query
    assert "secondary_languages" not in query


@pytest.mark.asyncio
async def test_elevenlabs_realtime_language_detection_emits_single_final(monkeypatch):
    """Language detection turns on the timestamped message, which alone carries language."""
    service = ElevenLabsRealtimeSTTService(
        api_key="test-key",
        sample_rate=16000,
        include_language_detection=True,
    )

    # The server sends the timestamped message first in this configuration.
    captured = await _realtime_transcriptions(
        monkeypatch, service, [TIMESTAMPED_COMMITTED_MESSAGE, PLAIN_COMMITTED_MESSAGE]
    )

    assert len(captured) == 1
    assert captured[0].text == COMMITTED_TEXT
    assert captured[0].language == "en"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("code", "expected"),
    [("eng", Language.EN), ("spa", Language.ES), ("en", Language.EN), ("xyz", "xyz")],
)
async def test_elevenlabs_realtime_reports_the_language_it_detects_as_a_language(
    monkeypatch, code, expected
):
    service = ElevenLabsRealtimeSTTService(
        api_key="test-key",
        sample_rate=16000,
        include_language_detection=True,
    )

    captured = await _realtime_transcriptions(
        monkeypatch, service, [{**TIMESTAMPED_COMMITTED_MESSAGE, "language_code": code}]
    )

    assert captured[0].language == expected
    assert type(captured[0].language) is type(expected)


@pytest.mark.asyncio
async def test_elevenlabs_realtime_timestamps_emits_single_final(monkeypatch):
    service = ElevenLabsRealtimeSTTService(
        api_key="test-key",
        sample_rate=16000,
        include_timestamps=True,
    )

    captured = await _realtime_transcriptions(
        monkeypatch, service, [PLAIN_COMMITTED_MESSAGE, TIMESTAMPED_COMMITTED_MESSAGE]
    )

    assert len(captured) == 1
    assert captured[0].text == COMMITTED_TEXT


@pytest.mark.asyncio
async def test_elevenlabs_realtime_both_options_emit_single_final(monkeypatch):
    service = ElevenLabsRealtimeSTTService(
        api_key="test-key",
        sample_rate=16000,
        include_timestamps=True,
        include_language_detection=True,
    )

    captured = await _realtime_transcriptions(
        monkeypatch, service, [PLAIN_COMMITTED_MESSAGE, TIMESTAMPED_COMMITTED_MESSAGE]
    )

    assert len(captured) == 1
    assert captured[0].language == "en"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "strategy, finalized",
    [(CommitStrategy.MANUAL, True), (CommitStrategy.TURN_PREDICTION, False)],
)
async def test_elevenlabs_realtime_plain_committed_emitted_without_options(
    monkeypatch, strategy, finalized
):
    """Without either option the server sends only the plain message, so it must be emitted."""
    service = ElevenLabsRealtimeSTTService(
        api_key="test-key",
        sample_rate=16000,
        commit_strategy=strategy,
        settings=ElevenLabsRealtimeSTTService.Settings(model="scribe_v3_live"),
    )

    captured = await _realtime_transcriptions(monkeypatch, service, [PLAIN_COMMITTED_MESSAGE])

    assert len(captured) == 1
    assert captured[0].text == COMMITTED_TEXT
    assert captured[0].language is None
    assert captured[0].finalized is finalized


@pytest.mark.asyncio
async def test_realtime_audio_at_a_rate_elevenlabs_does_not_take_is_sent_at_16_khz(monkeypatch):
    connections = _patch_server(monkeypatch)
    t = np.arange(3200) / 32000
    audio = (np.sin(2 * np.pi * 220 * t) * 8000).astype(np.int16).tobytes()
    frame = InputAudioRawFrame(audio=audio, sample_rate=32000, num_channels=1)

    await _run_realtime(
        ElevenLabsRealtimeSTTService(api_key="test-key"), [frame], sample_rate=32000
    )

    message = connections[0].sent[0]
    assert connections[0].query["audio_format"] == ["pcm_16000"]
    assert message["sample_rate"] == 16000
    assert base64.b64decode(message["audio_base_64"]) == (
        await create_stream_resampler().resample(audio, 32000, 16000)
    )


KEYTERMS_UPDATED = {"message_type": "keyterms_updated", "keyterm_count": 1}
KEYTERMS_REJECTED = {
    "message_type": "keyterms_update_rejected",
    "reason": "invalid_keyterm",
    "detail": "Keyterm 'New' cannot be used.",
}


def _keyterms_update(keyterms: list[str] | None, **fields) -> STTUpdateSettingsFrame:
    return STTUpdateSettingsFrame(
        delta=ElevenLabsRealtimeSTTService.Settings(keyterms=keyterms, **fields)
    )


def _audio() -> UserAudioRawFrame:
    return UserAudioRawFrame(audio=b"\x00" * 320, sample_rate=16000, num_channels=1)


@pytest.mark.asyncio
async def test_realtime_keyterms_update_is_sent_without_reconnecting(monkeypatch):
    connections = _patch_server(monkeypatch, keyterm_replies=[KEYTERMS_UPDATED])
    service = ElevenLabsRealtimeSTTService(api_key="test-key")

    await _run_realtime(
        service,
        [
            _keyterms_update(["Pipecat"]),
            WaitUntilFrame(
                condition=lambda: (
                    connections[0].keyterm_updates == [["Pipecat"]] and connections[0].answered
                )
            ),
            _keyterms_update(None),
            WaitUntilFrame(
                condition=lambda: (
                    len(connections[0].keyterm_updates) == 2 and connections[0].answered
                )
            ),
        ],
    )

    assert len(connections) == 1
    assert connections[0].keyterm_updates == [["Pipecat"], []]


@pytest.mark.asyncio
async def test_realtime_rejected_keyterms_update_restores_the_previous_keyterms(monkeypatch):
    connections = _patch_server(monkeypatch, keyterm_replies=[KEYTERMS_REJECTED])
    service = ElevenLabsRealtimeSTTService(
        api_key="test-key", settings=ElevenLabsRealtimeSTTService.Settings(keyterms=["Old"])
    )

    _, up = await _run_realtime(
        service,
        [
            _keyterms_update(["New"]),
            WaitUntilFrame(
                condition=lambda: (
                    connections[0].keyterm_updates == [["New"]] and connections[0].answered
                )
            ),
            STTUpdateSettingsFrame(delta=ElevenLabsRealtimeSTTService.Settings(no_verbatim=True)),
        ],
    )

    errors = [f.error for f in up if isinstance(f, ErrorFrame)]
    assert len(errors) == 1
    assert "invalid_keyterm" in errors[0]
    assert "New" not in errors[0]
    assert connections[1].query["keyterms"] == ["Old"]


@pytest.mark.asyncio
async def test_realtime_keyterms_updates_during_one_in_flight_send_only_the_latest(monkeypatch):
    connections = _patch_server(
        monkeypatch, keyterm_replies=[KEYTERMS_UPDATED], holds_replies_until_audio=True
    )
    service = ElevenLabsRealtimeSTTService(api_key="test-key")

    await _run_realtime(
        service,
        [
            _keyterms_update(["A"]),
            _keyterms_update(["B"]),
            _keyterms_update(["C"]),
            _audio(),
            WaitUntilFrame(
                condition=lambda: (
                    len(connections[0].keyterm_updates) == 2 and connections[0].answered
                )
            ),
        ],
    )

    assert len(connections) == 1
    assert connections[0].keyterm_updates == [["A"], ["C"]]


@pytest.mark.asyncio
async def test_realtime_rejected_keyterms_update_keeps_the_newer_keyterms(monkeypatch):
    connections = _patch_server(
        monkeypatch,
        keyterm_replies=[KEYTERMS_REJECTED, KEYTERMS_UPDATED],
        holds_replies_until_audio=True,
    )
    service = ElevenLabsRealtimeSTTService(api_key="test-key")

    await _run_realtime(
        service,
        [
            _keyterms_update(["A"]),
            _keyterms_update(["B"]),
            _audio(),
            WaitUntilFrame(
                condition=lambda: (
                    len(connections[0].keyterm_updates) == 2 and connections[0].answered
                )
            ),
        ],
    )

    assert connections[0].keyterm_updates == [["A"], ["B"]]
    assert service.settings.keyterms == ["B"]


@pytest.mark.asyncio
async def test_realtime_keyterms_with_another_change_reconnects(monkeypatch):
    connections = _patch_server(monkeypatch, keyterm_replies=[KEYTERMS_UPDATED])
    service = ElevenLabsRealtimeSTTService(api_key="test-key")

    await _run_realtime(service, [_keyterms_update(["Pipecat"], no_verbatim=True)])

    assert len(connections) == 2
    assert connections[0].keyterm_updates == []
    assert connections[1].query["keyterms"] == ["Pipecat"]
    assert connections[1].query["no_verbatim"] == ["true"]


@pytest.mark.asyncio
async def test_realtime_keyterms_update_after_a_reconnect_is_sent(monkeypatch):
    connections = _patch_server(
        monkeypatch, keyterm_replies=[KEYTERMS_UPDATED], holds_replies_until_audio=True
    )
    service = ElevenLabsRealtimeSTTService(api_key="test-key")

    await _run_realtime(
        service,
        [
            _keyterms_update(["A"]),
            STTUpdateSettingsFrame(delta=ElevenLabsRealtimeSTTService.Settings(no_verbatim=True)),
            _keyterms_update(["B"]),
            WaitUntilFrame(condition=lambda: len(connections) == 2 and connections[1].sent),
        ],
    )

    assert connections[0].keyterm_updates == [["A"]]
    assert connections[1].keyterm_updates == [["B"]]
