#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import json
from urllib.parse import parse_qs, urlparse

import pytest
from websockets.datastructures import Headers
from websockets.exceptions import InvalidStatus
from websockets.http11 import Response
from websockets.protocol import State

from pipecat.frames.frames import (
    ErrorFrame,
    InputAudioRawFrame,
    STTUpdateSettingsFrame,
    TranscriptionFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.services.cartesia.stt import CartesiaSTTService
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.utils.errors import ErrorCategory
from pipecat.utils.string import TextPartForConcatenation, concatenate_aggregated_text


class _FakeWebsocket:
    """A Cartesia connection that records what is sent and stays open until closed.

    A ``finalize`` command is answered with ``final_chunks``, one final transcript each.
    """

    def __init__(
        self, url: str, headers: dict, *, failed_sends: int = 0, final_chunks: tuple[str, ...] = ()
    ):
        self.url = url
        self.headers = headers
        self.state = State.OPEN
        self.response = None
        self.sent = []
        self.failed_sends = failed_sends
        self.final_chunks = final_chunks
        self.incoming: asyncio.Queue[str | None] = asyncio.Queue()

    @property
    def query(self) -> dict:
        return parse_qs(urlparse(self.url).query)

    @property
    def audio(self) -> list[bytes]:
        return [message for message in self.sent if isinstance(message, bytes)]

    async def send(self, message):
        if self.failed_sends:
            self.failed_sends -= 1
            raise RuntimeError("websocket closed")
        self.sent.append(message)
        if message == "finalize":
            for text in self.final_chunks:
                self.incoming.put_nowait(
                    json.dumps({"type": "transcript", "text": text, "is_final": True})
                )

    async def ping(self):
        pass

    async def close(self):
        self.state = State.CLOSED
        self.incoming.put_nowait(None)

    def __aiter__(self):
        return self

    async def __anext__(self):
        message = await self.incoming.get()
        if message is None:
            raise StopAsyncIteration
        return message


class _FakeCartesia:
    """Stands in for ``websocket_connect``, failing or opening fake connections."""

    def __init__(
        self,
        *,
        error: Exception | None = None,
        failed_sends: int = 0,
        final_chunks: tuple[str, ...] = (),
    ):
        self.error = error
        self.failed_sends = failed_sends
        self.final_chunks = final_chunks
        self.connections: list[_FakeWebsocket] = []

    async def connect(self, url, **kwargs):
        if self.error:
            raise self.error
        websocket = _FakeWebsocket(
            url,
            kwargs.get("additional_headers") or {},
            failed_sends=self.failed_sends,
            final_chunks=self.final_chunks,
        )
        self.connections.append(websocket)
        return websocket


def _fake_cartesia(monkeypatch, **kwargs) -> _FakeCartesia:
    fake = _FakeCartesia(**kwargs)
    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", fake.connect)
    return fake


def _websocket_rejection(status_code: int) -> InvalidStatus:
    """Build the exception `websockets` raises when a handshake is rejected."""
    return InvalidStatus(Response(status_code, "", Headers()))


def _audio() -> InputAudioRawFrame:
    return InputAudioRawFrame(audio=b"\x01\x00" * 160, sample_rate=16000, num_channels=1)


async def _connect(monkeypatch, **kwargs) -> _FakeWebsocket:
    """Run the service through a pipeline and return the connection it opened."""
    fake = _fake_cartesia(monkeypatch)
    service = CartesiaSTTService(api_key="test-key", sample_rate=16000, **kwargs)

    await run_test(service, frames_to_send=[])

    assert len(fake.connections) == 1
    return fake.connections[0]


@pytest.mark.asyncio
async def test_cartesia_connect_websocket_url_includes_keyterm(monkeypatch):
    websocket = await _connect(
        monkeypatch,
        settings=CartesiaSTTService.Settings(model="ink-2", keyterm=["Cartesia", "Ink 2"]),
    )

    parsed = urlparse(websocket.url)
    assert parsed.scheme == "wss"
    assert parsed.netloc == "api.cartesia.ai"
    assert parsed.path == "/stt/websocket"
    assert websocket.query["model"] == ["ink-2"]
    assert websocket.query["sample_rate"] == ["16000"]
    assert websocket.query["keyterm"] == ["Cartesia", "Ink 2"]
    assert websocket.headers["X-API-Key"] == "test-key"


@pytest.mark.asyncio
async def test_cartesia_connect_websocket_url_encodes_keyterm_spaces_as_percent_20(monkeypatch):
    websocket = await _connect(
        monkeypatch, settings=CartesiaSTTService.Settings(model="ink-2", keyterm=["Ink 2"])
    )

    assert "keyterm=Ink%202" in websocket.url


@pytest.mark.asyncio
async def test_cartesia_connect_websocket_url_includes_keyterm_for_ink_preview(monkeypatch):
    websocket = await _connect(
        monkeypatch,
        settings=CartesiaSTTService.Settings(model="ink-preview", keyterm=["Cartesia"]),
    )

    assert websocket.query["model"] == ["ink-preview"]
    assert websocket.query["keyterm"] == ["Cartesia"]


@pytest.mark.asyncio
async def test_cartesia_connect_websocket_url_omits_keyterm_when_not_set(monkeypatch):
    websocket = await _connect(monkeypatch)

    assert "keyterm" not in websocket.query


@pytest.mark.asyncio
async def test_cartesia_connect_websocket_url_omits_keyterm_for_non_ink_2_model(monkeypatch):
    websocket = await _connect(
        monkeypatch, settings=CartesiaSTTService.Settings(keyterm=["Cartesia"])
    )

    assert websocket.query["model"] == ["ink-whisper"]
    assert "keyterm" not in websocket.query


@pytest.mark.asyncio
async def test_cartesia_connect_websocket_url_includes_finalization_settings(monkeypatch):
    websocket = await _connect(
        monkeypatch,
        settings=CartesiaSTTService.Settings(min_volume=0.1, max_silence_duration_secs=2.5),
    )

    assert websocket.query["min_volume"] == ["0.1"]
    assert websocket.query["max_silence_duration_secs"] == ["2.5"]


@pytest.mark.asyncio
async def test_cartesia_connect_websocket_url_omits_finalization_settings_when_not_set(monkeypatch):
    websocket = await _connect(monkeypatch)

    assert "min_volume" not in websocket.query
    assert "max_silence_duration_secs" not in websocket.query


@pytest.mark.asyncio
async def test_cartesia_connect_websocket_url_omits_finalization_for_non_ink_whisper_model(
    monkeypatch,
):
    websocket = await _connect(
        monkeypatch, settings=CartesiaSTTService.Settings(model="ink-2", min_volume=0.1)
    )

    assert websocket.query["model"] == ["ink-2"]
    assert "min_volume" not in websocket.query


@pytest.mark.asyncio
async def test_cartesia_connect_websocket_url_clamps_keyterms_to_limits(monkeypatch):
    websocket = await _connect(
        monkeypatch,
        settings=CartesiaSTTService.Settings(
            model="ink-2",
            keyterm=[f"term{i}" for i in range(150)],
        ),
    )

    assert websocket.query["keyterm"] == [f"term{i}" for i in range(100)]


@pytest.mark.asyncio
async def test_cartesia_connect_websocket_url_clamps_keyterms_to_character_budget(monkeypatch):
    websocket = await _connect(
        monkeypatch,
        settings=CartesiaSTTService.Settings(model="ink-2", keyterm=["a" * 700, "b" * 700, "c"]),
    )

    assert websocket.query["keyterm"] == ["a" * 700]


@pytest.mark.asyncio
async def test_cartesia_update_keyterm_reconnects(monkeypatch):
    fake = _fake_cartesia(monkeypatch)
    service = CartesiaSTTService(
        api_key="test-key",
        sample_rate=16000,
        settings=CartesiaSTTService.Settings(model="ink-2", keyterm=["Cartesia"]),
    )

    await run_test(
        service,
        frames_to_send=[
            STTUpdateSettingsFrame(delta=CartesiaSTTService.Settings(keyterm=["Ink 2"]))
        ],
    )

    assert service.settings.keyterm == ["Ink 2"]
    assert [websocket.query["keyterm"] for websocket in fake.connections] == [
        ["Cartesia"],
        ["Ink 2"],
    ]


@pytest.mark.asyncio
async def test_cartesia_run_stt_keeps_the_websocket_after_a_send_failure(monkeypatch):
    fake = _fake_cartesia(monkeypatch, failed_sends=1)
    service = CartesiaSTTService(api_key="test-key", sample_rate=16000)

    await run_test(service, frames_to_send=[_audio(), SleepFrame(sleep=0.05), _audio()])

    assert len(fake.connections) == 1
    assert fake.connections[0].audio == [_audio().audio]


@pytest.mark.asyncio
async def test_cartesia_rejected_api_key_makes_the_service_unusable(monkeypatch):
    _fake_cartesia(monkeypatch, error=_websocket_rejection(401))
    service = CartesiaSTTService(api_key="wrong-key", sample_rate=16000)

    await run_test(service, frames_to_send=[])

    assert not service.is_usable


@pytest.mark.asyncio
async def test_cartesia_server_error_leaves_the_service_usable(monkeypatch):
    _fake_cartesia(monkeypatch, error=_websocket_rejection(503))
    service = CartesiaSTTService(api_key="test-key", sample_rate=16000)

    await run_test(service, frames_to_send=[])

    assert service.is_usable


@pytest.mark.asyncio
async def test_cartesia_classifies_the_rejection(monkeypatch):
    _fake_cartesia(monkeypatch, error=_websocket_rejection(401))
    service = CartesiaSTTService(api_key="wrong-key", sample_rate=16000)

    _, up = await run_test(service, frames_to_send=[])

    errors = [frame for frame in up if isinstance(frame, ErrorFrame)]
    assert errors[0].category == ErrorCategory.AUTHENTICATION


@pytest.mark.asyncio
async def test_cartesia_connect_websocket_url_omits_language_when_not_set(monkeypatch):
    websocket = await _connect(monkeypatch, settings=CartesiaSTTService.Settings(language=None))

    assert "language" not in websocket.query


@pytest.mark.asyncio
async def test_cartesia_final_chunks_are_joined_without_added_spaces(monkeypatch):
    """Cartesia's final chunks carry their own spacing and can split a word."""
    chunks = ("I'", "d like to cancel", " a credit card.")
    _fake_cartesia(monkeypatch, final_chunks=chunks)
    service = CartesiaSTTService(api_key="test-key", sample_rate=16000)

    down, _ = await run_test(
        service, frames_to_send=[VADUserStoppedSpeakingFrame(), SleepFrame(sleep=0.05)]
    )

    transcriptions = [frame for frame in down if isinstance(frame, TranscriptionFrame)]
    assert [frame.text for frame in transcriptions] == list(chunks)
    assert (
        concatenate_aggregated_text(
            [
                TextPartForConcatenation(
                    frame.text, includes_inter_part_spaces=frame.includes_inter_frame_spaces
                )
                for frame in transcriptions
            ]
        )
        == "I'd like to cancel a credit card."
    )
