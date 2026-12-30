#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import json
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

import pytest
from websockets.protocol import State

from pipecat.frames.frames import (
    EagerTranscriptionFrame,
    ErrorFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    MetricsFrame,
    STTUpdateSettingsFrame,
    TranscriptionFrame,
)
from pipecat.metrics.metrics import STTUsageMetricsData
from pipecat.pipeline.worker import PipelineParams
from pipecat.services.cartesia.turns.stt import CartesiaTurnsSTTService
from pipecat.tests.utils import SleepFrame, WaitUntilFrame, run_test
from pipecat.transcriptions.language import Language
from pipecat.turns.user_turn_strategies import (
    EagerUserTurnStrategies,
    ExternalUserTurnStrategies,
)


class _FakeWebsocket:
    """A Cartesia Turns connection that records what is sent and replays server events.

    The connection is confirmed as soon as it opens, ``replies`` are sent once
    the first audio arrives, and the server closes the connection when the
    service sends ``close``.
    """

    def __init__(self, url: str, replies: list[dict]):
        self.url = url
        self.state = State.OPEN
        self.sent = []
        self.replies = replies
        self.incoming: asyncio.Queue[str | None] = asyncio.Queue()
        self.incoming.put_nowait(json.dumps({"type": "connected", "request_id": "test"}))
        self.waiting = False

    @property
    def query(self) -> dict:
        return parse_qs(urlparse(self.url).query)

    @property
    def answered(self) -> bool:
        """Whether the service has handled every reply and waits for the next message."""
        return not self.replies and self.incoming.empty() and self.waiting

    @property
    def configs(self) -> list[dict]:
        messages = [json.loads(m) for m in self.sent if isinstance(m, str)]
        return [message for message in messages if message["type"] == "config"]

    async def send(self, message):
        self.sent.append(message)
        if isinstance(message, bytes):
            for reply in self.replies:
                self.incoming.put_nowait(json.dumps(reply))
            self.replies = []
        elif json.loads(message)["type"] == "close":
            await self.close()

    async def ping(self):
        pass

    async def close(self):
        self.state = State.CLOSED
        self.incoming.put_nowait(None)

    def __aiter__(self):
        return self

    async def __anext__(self):
        self.waiting = True
        message = await self.incoming.get()
        self.waiting = False
        if message is None:
            raise StopAsyncIteration
        return message


class _FakeCartesia:
    """Stands in for ``websocket_connect``, failing or opening fake connections."""

    def __init__(self, *, replies: list[dict] | None = None, failures: int = 0):
        self.replies = replies or []
        self.failures = failures
        self.connections: list[_FakeWebsocket] = []

    async def connect(self, url, **kwargs):
        if self.failures:
            self.failures -= 1
            raise ConnectionRefusedError("connection refused")
        websocket = _FakeWebsocket(url, self.replies)
        self.connections.append(websocket)
        return websocket


def _fake_cartesia(monkeypatch, **kwargs) -> _FakeCartesia:
    fake = _FakeCartesia(**kwargs)
    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", fake.connect)
    return fake


def _service(**kwargs) -> CartesiaTurnsSTTService:
    return CartesiaTurnsSTTService(api_key="test-key", sample_rate=16000, **kwargs)


def _audio() -> InputAudioRawFrame:
    return InputAudioRawFrame(audio=b"\x00\x00" * 320, sample_rate=16000, num_channels=1)


def _update(**settings) -> STTUpdateSettingsFrame:
    return STTUpdateSettingsFrame(delta=CartesiaTurnsSTTService.Settings(**settings))


async def _query(monkeypatch, **settings) -> dict:
    """The query of the URL the service connects to with these settings."""
    fake = _fake_cartesia(monkeypatch)

    await run_test(
        _service(settings=CartesiaTurnsSTTService.Settings(**settings)), frames_to_send=[]
    )

    return fake.connections[0].query


async def _server_events(monkeypatch, events: list[dict], **kwargs) -> list:
    """The frames the service pushes for the server events sent after the first audio."""
    fake = _fake_cartesia(monkeypatch, replies=events)

    down, _ = await run_test(
        _service(**kwargs),
        frames_to_send=[
            _audio(),
            WaitUntilFrame(condition=lambda: fake.connections and fake.connections[0].answered),
        ],
    )

    return down


@pytest.mark.asyncio
async def test_cartesia_turns_websocket_url_includes_keyterm(monkeypatch):
    fake = _fake_cartesia(monkeypatch)
    service = _service(settings=CartesiaTurnsSTTService.Settings(keyterm=["Cartesia", "Ink 2"]))

    await run_test(service, frames_to_send=[])

    parsed = urlparse(fake.connections[0].url)
    query = parse_qs(parsed.query)
    assert parsed.scheme == "wss"
    assert parsed.netloc == "api.cartesia.ai"
    assert parsed.path == "/stt/turns/websocket"
    assert query["model"] == ["ink-2"]
    assert query["sample_rate"] == ["16000"]
    assert query["keyterm"] == ["Cartesia", "Ink 2"]


@pytest.mark.asyncio
async def test_cartesia_turns_websocket_url_encodes_keyterm_spaces_as_percent_20(monkeypatch):
    fake = _fake_cartesia(monkeypatch)
    service = _service(settings=CartesiaTurnsSTTService.Settings(keyterm=["Ink 2"]))

    await run_test(service, frames_to_send=[])

    assert "keyterm=Ink%202" in fake.connections[0].url


@pytest.mark.asyncio
async def test_cartesia_turns_websocket_url_omits_keyterm_when_not_set(monkeypatch):
    query = await _query(monkeypatch)

    assert "keyterm" not in query


@pytest.mark.asyncio
async def test_cartesia_turns_websocket_url_includes_turn_detection_thresholds(monkeypatch):
    query = await _query(
        monkeypatch,
        turn_start_threshold=0.7,
        turn_eager_end_threshold=0.5,
        turn_end_threshold=0.4,
        turn_end_timeout_ms=4500,
    )

    assert query["turn_start_threshold"] == ["0.7"]
    assert query["turn_eager_end_threshold"] == ["0.5"]
    assert query["turn_end_threshold"] == ["0.4"]
    assert query["turn_end_timeout_ms"] == ["4500"]


@pytest.mark.asyncio
async def test_cartesia_turns_websocket_url_omits_unset_turn_detection_thresholds(monkeypatch):
    query = await _query(monkeypatch, turn_end_timeout_ms=8000)

    assert query["turn_end_timeout_ms"] == ["8000"]
    assert "turn_start_threshold" not in query
    assert "turn_eager_end_threshold" not in query
    assert "turn_end_threshold" not in query


@pytest.mark.asyncio
async def test_cartesia_turns_websocket_url_clamps_keyterms_to_limits(monkeypatch):
    query = await _query(monkeypatch, keyterm=[f"term{i}" for i in range(150)])

    assert query["keyterm"] == [f"term{i}" for i in range(100)]


@pytest.mark.asyncio
async def test_cartesia_turns_websocket_url_includes_language_hints_as_base_codes(monkeypatch):
    query = await _query(
        monkeypatch,
        language_hints=[
            Language.HI,
            Language.EN_US,
            Language.EN,
            Language.PT_BR,
            Language.ES,
            Language.FR,
            Language.DE,
        ],
    )

    assert query["language_hint"] == ["hi", "en", "pt", "es", "fr", "de"]


def test_cartesia_turns_rejects_more_than_six_distinct_language_hints():
    hints = [
        Language.EN,
        Language.ES,
        Language.PT,
        Language.FR,
        Language.DE,
        Language.HI,
        Language.JA,
    ]

    with pytest.raises(ValueError, match="language_hints accepts at most 6 distinct base codes"):
        _service(settings=CartesiaTurnsSTTService.Settings(language_hints=hints))


@pytest.mark.asyncio
@pytest.mark.parametrize("language_hints", [None, []])
async def test_cartesia_turns_websocket_url_omits_language_hints_when_not_set(
    monkeypatch, language_hints
):
    query = await _query(monkeypatch, language_hints=language_hints)

    assert "language_hint" not in query


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "language_hints, sent",
    [([Language.ES, Language.EN_GB], ["es", "en"]), ([], []), (None, [])],
)
async def test_cartesia_turns_update_language_hints_sends_config(monkeypatch, language_hints, sent):
    fake = _fake_cartesia(monkeypatch)
    service = _service(settings=CartesiaTurnsSTTService.Settings(language_hints=[Language.HI]))

    await run_test(service, frames_to_send=[_update(language_hints=language_hints)])

    assert len(fake.connections) == 1
    assert fake.connections[0].configs == [{"type": "config", "language_hints": sent}]


@pytest.mark.asyncio
async def test_cartesia_turns_rejects_an_oversized_language_hint_update(monkeypatch):
    fake = _fake_cartesia(monkeypatch)
    service = _service(settings=CartesiaTurnsSTTService.Settings(language_hints=[Language.HI]))
    hints = [
        Language.EN,
        Language.ES,
        Language.PT,
        Language.FR,
        Language.DE,
        Language.HI,
        Language.JA,
    ]

    _, up = await run_test(
        service, frames_to_send=[_update(keyterm=["Cartesia"], language_hints=hints)]
    )

    errors = [frame.error for frame in up if isinstance(frame, ErrorFrame)]
    assert any("language_hints accepts at most 6 distinct base codes" in e for e in errors)
    assert len(fake.connections) == 1
    assert fake.connections[0].configs == []
    assert service.settings.language_hints == [Language.HI]
    assert service.settings.keyterm is None


@pytest.mark.asyncio
async def test_cartesia_turns_update_language_hints_without_a_connection_waits_for_the_url(
    monkeypatch,
):
    # The first connect and the first reconnect fail; the next reconnect comes
    # after a backoff, by which time the update has been applied.
    fake = _fake_cartesia(monkeypatch, failures=2)
    service = _service(reconnect_backoff_min_wait=0.5, reconnect_backoff_max_wait=0.5)

    _, up = await run_test(
        service,
        frames_to_send=[
            _update(language_hints=[Language.JA]),
            WaitUntilFrame(condition=lambda: fake.connections),
        ],
    )

    errors = [frame.error for frame in up if isinstance(frame, ErrorFrame)]
    assert not any("language hints" in error for error in errors)
    assert len(fake.connections) == 1
    assert fake.connections[0].query["language_hint"] == ["ja"]
    assert fake.connections[0].configs == []


@pytest.mark.asyncio
async def test_cartesia_turns_update_with_a_reconnect_carries_language_hints_in_the_url(
    monkeypatch,
):
    fake = _fake_cartesia(monkeypatch)

    await run_test(
        _service(),
        frames_to_send=[_update(keyterm=["Cartesia"], language_hints=[Language.FR])],
    )

    assert len(fake.connections) == 2
    assert [websocket.configs for websocket in fake.connections] == [[], []]
    assert fake.connections[1].query["language_hint"] == ["fr"]
    assert fake.connections[1].query["keyterm"] == ["Cartesia"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "languages, expected",
    [
        (
            [{"language": "es", "confidence": 0.8}, {"language": "en", "confidence": 0.2}],
            Language.ES,
        ),
        ([{"language": "yue", "confidence": 0.9}], Language.YUE),
        ([], None),
        (None, None),
        ([{"language": "not-a-language", "confidence": 0.9}], None),
    ],
    ids=["strongest", "three-letter-code", "empty", "null", "unknown"],
)
async def test_cartesia_turns_labels_transcripts_with_the_detected_language(
    monkeypatch, languages, expected
):
    down = await _server_events(
        monkeypatch,
        [{"type": "turn.end", "transcript": "hola", "languages": languages}],
        settings=CartesiaTurnsSTTService.Settings(language_hints=[Language.HI]),
    )

    transcription = next(f for f in down if isinstance(f, TranscriptionFrame))
    assert transcription.language == expected


@pytest.mark.asyncio
async def test_cartesia_turns_uses_each_events_language_detection(monkeypatch):
    down = await _server_events(
        monkeypatch,
        [
            {
                "type": "turn.eager_end",
                "transcript": "bonjour",
                "languages": [{"language": "fr", "confidence": 0.9}],
            },
            {"type": "turn.resume"},
            {"type": "turn.update", "transcript": "bonjour à tous"},
            {"type": "turn.end", "transcript": "bonjour à tous"},
        ],
        enable_eager_end_of_turn=True,
    )

    transcriptions = [
        (type(frame), frame.language)
        for frame in down
        if isinstance(
            frame, (EagerTranscriptionFrame, InterimTranscriptionFrame, TranscriptionFrame)
        )
    ]
    assert transcriptions == [
        (EagerTranscriptionFrame, Language.FR),
        (InterimTranscriptionFrame, None),
        (TranscriptionFrame, None),
    ]


@pytest.mark.asyncio
async def test_cartesia_turns_update_keyterm_reconnects(monkeypatch):
    fake = _fake_cartesia(monkeypatch)
    service = _service(settings=CartesiaTurnsSTTService.Settings(keyterm=["Cartesia"]))

    await run_test(service, frames_to_send=[_update(keyterm=["Ink 2"])])

    assert service.settings.keyterm == ["Ink 2"]
    assert [websocket.query["keyterm"] for websocket in fake.connections] == [
        ["Cartesia"],
        ["Ink 2"],
    ]


@pytest.mark.asyncio
async def test_cartesia_turns_update_model_does_not_reconnect(monkeypatch):
    fake = _fake_cartesia(monkeypatch)

    await run_test(_service(), frames_to_send=[_update(model="ink-3")])

    assert len(fake.connections) == 1


def test_cartesia_turns_recommends_external_strategies_by_default():
    strategies = _service().service_metadata_frame().user_turn_strategies

    assert isinstance(strategies, ExternalUserTurnStrategies)
    assert not isinstance(strategies, EagerUserTurnStrategies)


def test_cartesia_turns_recommends_eager_strategies_when_asked():
    strategies = _service(enable_eager_end_of_turn=True).service_metadata_frame()

    assert isinstance(strategies.user_turn_strategies, EagerUserTurnStrategies)


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled, expected", [(False, 0), (True, 1)])
async def test_cartesia_turns_reports_an_eager_end_of_turn_only_when_enabled(
    monkeypatch, enabled, expected
):
    down = await _server_events(
        monkeypatch,
        [{"type": "turn.eager_end", "transcript": "book a flight"}],
        enable_eager_end_of_turn=enabled,
    )

    assert sum(isinstance(f, EagerTranscriptionFrame) for f in down) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(("gap", "filled"), [(0.625, 0.625), (300, 1.0)])
async def test_cartesia_turns_fills_a_gap_after_turn_end_on_request(monkeypatch, gap, filled):
    """Ink can have more words buffered when it ends the first turn."""
    now = 10.0
    monkeypatch.setattr(
        "pipecat.services.cartesia.turns.stt.time", SimpleNamespace(monotonic=lambda: now)
    )
    fake = _fake_cartesia(
        monkeypatch,
        replies=[
            {"type": "turn.start", "transcript": "Sorry"},
            {"type": "turn.end", "transcript": "Sorry."},
        ],
    )
    service = _service(send_silence_between_turns=True)

    @service.event_handler("on_turn_end")
    async def on_end(service, transcript):
        nonlocal now
        if transcript == "Sorry.":
            # The server releases the remaining words only on more audio.
            fake.connections[0].replies = [
                {"type": "turn.start", "transcript": "I"},
                {"type": "turn.end", "transcript": "I was late."},
            ]
            now += gap

    down, _ = await run_test(
        service,
        frames_to_send=[
            _audio(),
            WaitUntilFrame(
                condition=lambda: (
                    len(fake.connections[0].sent) >= 2 and fake.connections[0].answered
                ),
                timeout=2,
            ),
        ],
        pipeline_params=PipelineParams(enable_usage_metrics=True),
    )

    audio = [chunk for chunk in fake.connections[0].sent if isinstance(chunk, bytes)]
    assert audio == [_audio().audio, bytes(int(16000 * filled) * 2)]
    assert [f.text for f in down if isinstance(f, TranscriptionFrame)] == ["Sorry.", "I was late."]
    usage = [
        d.value.audio_seconds
        for f in down
        if isinstance(f, MetricsFrame)
        for d in f.data
        if isinstance(d, STTUsageMetricsData)
    ]
    assert sum(usage) == pytest.approx(0.02 + filled)


@pytest.mark.asyncio
async def test_cartesia_turns_skips_gaps_between_turns_by_default(monkeypatch):
    fake = _fake_cartesia(
        monkeypatch,
        replies=[
            {"type": "turn.start", "transcript": "Done"},
            {"type": "turn.end", "transcript": "Done."},
        ],
    )
    await run_test(
        _service(watchdog_min_timeout=0.05),
        frames_to_send=[
            _audio(),
            WaitUntilFrame(condition=lambda: fake.connections[0].answered),
            SleepFrame(sleep=0.25),
        ],
    )
    assert [m for m in fake.connections[0].sent if isinstance(m, bytes)] == [_audio().audio]


@pytest.mark.asyncio
async def test_cartesia_turns_waits_for_input_after_reconnect_before_filling_gaps(monkeypatch):
    fake = _fake_cartesia(monkeypatch)
    await run_test(
        _service(send_silence_between_turns=True, watchdog_min_timeout=0.05),
        frames_to_send=[
            _audio(),
            _update(keyterm=["Ink 2"]),
            WaitUntilFrame(
                condition=lambda: len(fake.connections) == 2 and fake.connections[1].answered
            ),
            SleepFrame(sleep=0.25),
        ],
    )
    assert not any(isinstance(m, bytes) for m in fake.connections[1].sent)


@pytest.mark.asyncio
async def test_cartesia_turns_old_silence_send_cannot_start_silence_on_new_socket(monkeypatch):
    """A receive-loop reconnect can finish while the watchdog is still sending."""
    fake = _fake_cartesia(monkeypatch)
    service = _service(send_silence_between_turns=True, watchdog_min_timeout=0.05)
    reconnected = asyncio.Event()
    send = _FakeWebsocket.send

    @service.event_handler("on_connected")
    async def connected(service):
        if len(fake.connections) == 2:
            reconnected.set()

    async def drop_during_silence(socket, message):
        await send(socket, message)
        if socket is fake.connections[0] and isinstance(message, bytes) and len(socket.sent) == 2:
            # Hold the second write (watchdog silence) until the new socket is ready.
            await socket.close()
            await reconnected.wait()

    monkeypatch.setattr(_FakeWebsocket, "send", drop_during_silence)
    await run_test(
        service,
        frames_to_send=[
            _audio(),
            WaitUntilFrame(condition=reconnected.is_set),
            SleepFrame(sleep=0.25),
        ],
    )

    assert not any(isinstance(m, bytes) for m in fake.connections[1].sent)


def test_cartesia_turns_rejects_two_sources_of_idle_silence():
    with pytest.raises(ValueError, match="keepalive_timeout"):
        _service(send_silence_between_turns=True, keepalive_timeout=1)
