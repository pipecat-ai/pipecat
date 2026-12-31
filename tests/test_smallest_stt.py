#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for SmallestSTTService's Pulse 2.0 model support."""

import asyncio
import json
from urllib.parse import parse_qs, urlparse

import pytest
from websockets.protocol import State

from pipecat.frames.frames import (
    ErrorFrame,
    STTUpdateSettingsFrame,
    TranscriptionFrame,
    TranscriptionSpeaker,
    UserAudioRawFrame,
)
from pipecat.services.smallest.stt import SmallestSTTModel, SmallestSTTService
from pipecat.services.stt_service import STTSettings
from pipecat.tests.utils import WaitUntilFrame, run_test
from pipecat.transcriptions.language import Language


class FakeWebsocket:
    """A Smallest connection that records what is sent and replies once audio arrives.

    The iterator parks until ``close()``, so the receive loop never reconnects
    on its own.
    """

    def __init__(self, url: str, replies: list[dict]):
        self.query = parse_qs(urlparse(url).query)
        self.state = State.OPEN
        self.sent: list[str | bytes] = []
        self._replies = replies
        self._incoming: asyncio.Queue[str | None] = asyncio.Queue()
        self._waiting = False

    @property
    def answered(self) -> bool:
        """Whether the service has handled every reply and waits for the next message."""
        return not self._replies and self._incoming.empty() and self._waiting

    async def send(self, message: str | bytes):
        self.sent.append(message)
        if isinstance(message, bytes):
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


def _patch_server(monkeypatch, replies: list[dict] | None = None) -> list[FakeWebsocket]:
    """Answer each connection with a fake socket, returning the sockets opened."""
    connections: list[FakeWebsocket] = []

    async def fake_websocket_connect(url, **kwargs):
        connections.append(FakeWebsocket(url, list(replies or [])))
        return connections[-1]

    monkeypatch.setattr(
        "pipecat.services.websocket_service.websocket_connect", fake_websocket_connect
    )
    return connections


def _audio(user_id: str = "") -> UserAudioRawFrame:
    return UserAudioRawFrame(
        audio=b"\x00" * 320, sample_rate=16000, num_channels=1, user_id=user_id
    )


def test_default_model_is_pulse():
    service = SmallestSTTService(api_key="test-key")
    assert service.settings.model == SmallestSTTModel.PULSE.value


def test_pulse_2_defaults_to_english():
    service = SmallestSTTService(
        api_key="test-key",
        settings=SmallestSTTService.Settings(model=SmallestSTTModel.PULSE_2.value),
    )
    assert service.settings.language == "en"


def test_pulse_2_accepts_regional_english_string():
    service = SmallestSTTService(
        api_key="test-key",
        settings=SmallestSTTService.Settings(
            model=SmallestSTTModel.PULSE_2.value, language="en-US"
        ),
    )
    assert service.settings.language == "en"


def test_pulse_2_rejects_non_english_language_at_construction():
    with pytest.raises(ValueError, match="English-only"):
        SmallestSTTService(
            api_key="test-key",
            settings=SmallestSTTService.Settings(
                model=SmallestSTTModel.PULSE_2.value, language=Language.HI
            ),
        )


def test_pulse_rejects_english_only_restriction_does_not_apply():
    """Non-English languages are fine on the default `pulse` model."""
    service = SmallestSTTService(
        api_key="test-key",
        settings=SmallestSTTService.Settings(language=Language.HI),
    )
    assert service.settings.language == "hi"


@pytest.mark.asyncio
async def test_switching_to_pulse_2_with_non_english_language_raises(monkeypatch):
    connections = _patch_server(monkeypatch)
    service = SmallestSTTService(api_key="test-key")

    _, up = await run_test(
        service,
        frames_to_send=[
            STTUpdateSettingsFrame(
                delta=STTSettings(model=SmallestSTTModel.PULSE_2.value, language=Language.HI)
            )
        ],
    )

    errors = [f for f in up if isinstance(f, ErrorFrame)]
    assert len(errors) == 1
    assert "English-only" in errors[0].error
    assert service.settings.model == SmallestSTTModel.PULSE.value
    assert len(connections) == 1


@pytest.mark.asyncio
async def test_switching_to_pulse_2_with_regional_english_string_succeeds(monkeypatch):
    connections = _patch_server(monkeypatch)
    service = SmallestSTTService(api_key="test-key")

    await run_test(
        service,
        frames_to_send=[
            STTUpdateSettingsFrame(
                delta=STTSettings(model=SmallestSTTModel.PULSE_2.value, language="en-US")
            )
        ],
    )

    assert service.settings.model == SmallestSTTModel.PULSE_2.value
    assert len(connections) == 2
    assert connections[-1].query["model"] == [SmallestSTTModel.PULSE_2.value]
    assert connections[-1].query["language"] == ["en"]


def test_emotion_and_gender_detection_default_on():
    service = SmallestSTTService(api_key="test-key")
    assert service.settings.emotion_detection is True
    assert service.settings.gender_detection is True


def test_eou_timeout_ms_defaults_unset():
    service = SmallestSTTService(api_key="test-key")
    assert service.settings.eou_timeout_ms is None


@pytest.mark.asyncio
async def test_eou_timeout_ms_omitted_from_url_by_default(monkeypatch):
    connections = _patch_server(monkeypatch)

    await run_test(SmallestSTTService(api_key="test-key"), frames_to_send=[])

    assert "eou_timeout_ms" not in connections[0].query


@pytest.mark.asyncio
async def test_eou_timeout_ms_included_in_url_when_set(monkeypatch):
    connections = _patch_server(monkeypatch)
    service = SmallestSTTService(
        api_key="test-key",
        settings=SmallestSTTService.Settings(eou_timeout_ms=300),
    )

    await run_test(service, frames_to_send=[])

    assert connections[0].query["eou_timeout_ms"] == ["300"]


@pytest.mark.asyncio
async def test_diarize_requests_word_timestamps(monkeypatch):
    connections = _patch_server(monkeypatch)
    service = SmallestSTTService(
        api_key="test-key",
        settings=SmallestSTTService.Settings(diarize=True, speaker_format="{speaker}: {text}"),
    )

    await run_test(service, frames_to_send=[])

    query = connections[0].query
    assert query["diarize"] == ["true"]
    assert query["word_timestamps"] == ["true"]
    assert "speaker_format" not in query


@pytest.mark.asyncio
async def test_diarized_final_emits_one_frame_per_speaker_run(monkeypatch):
    connections = _patch_server(
        monkeypatch,
        replies=[
            {
                "transcript": "Hello, there. Hi.",
                "is_final": True,
                "words": [
                    {"word": "Hello,", "speaker": 0},
                    {"word": "there.", "speaker": 0},
                    {"word": "Hi.", "speaker": 1},
                ],
            }
        ],
    )
    service = SmallestSTTService(
        api_key="test-key",
        settings=SmallestSTTService.Settings(diarize=True, speaker_format="{speaker}: {text}"),
    )

    down, _ = await run_test(
        service,
        frames_to_send=[
            _audio("session-user"),
            WaitUntilFrame(condition=lambda: connections and connections[0].answered),
        ],
    )

    frames = [f for f in down if isinstance(f, TranscriptionFrame)]
    assert [(f.speaker, f.text) for f in frames] == [
        (TranscriptionSpeaker("0", 1), "0: Hello, there."),
        (TranscriptionSpeaker("1", 2), "1: Hi."),
    ]
    assert all(f.user_id == "session-user" for f in frames)


@pytest.mark.asyncio
async def test_speaker_format_update_does_not_reconnect(monkeypatch):
    connections = _patch_server(monkeypatch)
    service = SmallestSTTService(api_key="test-key")

    await run_test(
        service,
        frames_to_send=[
            STTUpdateSettingsFrame(
                delta=SmallestSTTService.Settings(speaker_format="{speaker}: {text}")
            )
        ],
    )

    assert service.settings.speaker_format == "{speaker}: {text}"
    assert len(connections) == 1


@pytest.mark.asyncio
async def test_unset_language_is_omitted_from_url(monkeypatch):
    connections = _patch_server(monkeypatch)
    service = SmallestSTTService(
        api_key="test-key", settings=SmallestSTTService.Settings(language=None)
    )

    await run_test(service, frames_to_send=[])

    assert "language" not in connections[0].query
