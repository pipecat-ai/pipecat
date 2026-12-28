#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the xAI streaming STT service."""

import asyncio
import json
from urllib.parse import parse_qs, urlparse

import pytest
from websockets.protocol import State

from pipecat.frames.frames import (
    Frame,
    InterimTranscriptionFrame,
    STTUpdateSettingsFrame,
    TranscriptionFrame,
    TranscriptionSpeaker,
    UserAudioRawFrame,
)
from pipecat.pipeline.worker import PipelineParams
from pipecat.services.xai.stt import XAISTTService
from pipecat.tests.utils import SleepFrame, run_test


class FakeWebsocket:
    """An xAI STT session that answers the first audio with ``replies``."""

    def __init__(self, replies):
        self.state = State.OPEN
        self.replies = list(replies)
        self.incoming = asyncio.Queue()
        self.incoming.put_nowait(json.dumps({"type": "transcript.created"}))

    async def send(self, message):
        if isinstance(message, bytes):
            for reply in self.replies:
                self.incoming.put_nowait(json.dumps(reply))
            self.replies = []

    async def close(self):
        self.state = State.CLOSED
        self.incoming.put_nowait(None)

    async def __aiter__(self):
        while (message := await self.incoming.get()) is not None:
            yield message


def _fake_xai(monkeypatch, replies=()) -> list[str]:
    """Connect the service to fake xAI sessions, returning the URLs it connects to."""
    urls = []

    async def websocket_connect(url, **kwargs):
        urls.append(url)
        return FakeWebsocket(replies)

    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", websocket_connect)
    return urls


async def _connection_query(
    service: XAISTTService, monkeypatch, sample_rate: int = 16000
) -> dict[str, list[str]]:
    """Run the service and return the query parameters of the URL it connects to."""
    urls = _fake_xai(monkeypatch)
    await run_test(
        service,
        frames_to_send=[],
        pipeline_params=PipelineParams(
            audio_in_sample_rate=sample_rate, enable_metrics=False, enable_usage_metrics=False
        ),
    )
    return parse_qs(urlparse(urls[0]).query)


async def _transcriptions(service: XAISTTService, monkeypatch, messages: list[dict]) -> list:
    """The transcription frames the service pushes for the server's ``messages``."""
    _fake_xai(monkeypatch, replies=messages)
    audio = UserAudioRawFrame(
        audio=b"\x00" * 320, sample_rate=16000, num_channels=1, user_id="session-user"
    )

    # The pause lets the session become ready before the audio is sent.
    down, _ = await run_test(
        service, frames_to_send=[SleepFrame(sleep=0.05), audio, SleepFrame(sleep=0.1)]
    )

    return [f for f in down if isinstance(f, (InterimTranscriptionFrame, TranscriptionFrame))]


@pytest.mark.asyncio
async def test_sample_rate_inherits_setup_when_omitted(monkeypatch):
    service = XAISTTService(api_key="test-key")

    query = await _connection_query(service, monkeypatch, 8000)

    assert service.sample_rate == 8000
    assert query["sample_rate"] == ["8000"]


@pytest.mark.asyncio
async def test_explicit_sample_rate_overrides_setup(monkeypatch):
    service = XAISTTService(api_key="test-key", sample_rate=16000)

    query = await _connection_query(service, monkeypatch, 8000)

    assert service.sample_rate == 16000
    assert query["sample_rate"] == ["16000"]


@pytest.mark.asyncio
async def test_model_is_sent_as_query_parameter(monkeypatch):
    service = XAISTTService(api_key="test-key")
    assert (await _connection_query(service, monkeypatch))["model"] == ["grok-voice-transcribe-2.0"]

    service = XAISTTService(
        api_key="test-key", settings=XAISTTService.Settings(model="grok-voice-transcribe-1.0")
    )
    assert (await _connection_query(service, monkeypatch))["model"] == ["grok-voice-transcribe-1.0"]


def _partial(text: str, *, is_final: bool = False, speech_final: bool = False) -> dict:
    return {
        "type": "transcript.partial",
        "text": text,
        "is_final": is_final,
        "speech_final": speech_final,
    }


def _describe(frames: list[Frame]) -> list[tuple[str, str]]:
    return [(type(frame).__name__, frame.text) for frame in frames]


@pytest.mark.asyncio
async def test_utterance_final_is_the_only_transcription_frame(monkeypatch):
    """The utterance final restates every chunk final, so it is the one
    TranscriptionFrame for the utterance; chunk finals are interims."""
    service = XAISTTService(api_key="test-key")

    pushed = await _transcriptions(
        service,
        monkeypatch,
        [
            _partial("my order"),
            _partial("my order number", is_final=True),
            _partial("is four"),
            _partial("is four two one.", is_final=True),
            _partial("my order number is four two one.", is_final=True, speech_final=True),
        ],
    )

    assert _describe(pushed) == [
        ("InterimTranscriptionFrame", "my order"),
        ("InterimTranscriptionFrame", "my order number"),
        ("InterimTranscriptionFrame", "is four"),
        ("InterimTranscriptionFrame", "is four two one."),
        ("TranscriptionFrame", "my order number is four two one."),
    ]
    assert pushed[-1].finalized is True


@pytest.mark.asyncio
async def test_each_utterance_gets_its_own_transcription_frame(monkeypatch):
    """Utterance finals are scoped to one utterance, not cumulative across
    the session, so back-to-back utterances yield one frame each."""
    service = XAISTTService(api_key="test-key")

    pushed = await _transcriptions(
        service,
        monkeypatch,
        [
            _partial("My order number is", is_final=False),
            _partial("My order number is four two one.", is_final=True),
            _partial("My order number is four two one.", is_final=True, speech_final=True),
            _partial("And I would like to know when it will ship.", is_final=True),
            _partial(
                "And I would like to know when it will ship.", is_final=True, speech_final=True
            ),
        ],
    )

    finals = [frame for frame in pushed if isinstance(frame, TranscriptionFrame)]
    assert [frame.text for frame in finals] == [
        "My order number is four two one.",
        "And I would like to know when it will ship.",
    ]


@pytest.mark.asyncio
async def test_empty_finals_are_ignored(monkeypatch):
    """The server sends an empty chunk final and an empty transcript.done
    after the stream ends; neither produces a frame."""
    service = XAISTTService(api_key="test-key")

    pushed = await _transcriptions(
        service,
        monkeypatch,
        [
            _partial("", is_final=True),
            {"type": "transcript.done", "text": "", "duration": 5.6},
        ],
    )

    assert pushed == []


@pytest.mark.asyncio
async def test_transcript_done_with_text_is_a_transcription_frame(monkeypatch):
    service = XAISTTService(api_key="test-key")

    pushed = await _transcriptions(
        service,
        monkeypatch,
        [{"type": "transcript.done", "text": "trailing words", "duration": 1.0}],
    )

    assert _describe(pushed) == [("TranscriptionFrame", "trailing words")]
    assert pushed[0].finalized is True


@pytest.mark.asyncio
async def test_keyterm_expands_into_one_parameter_per_term(monkeypatch):
    service = XAISTTService(
        api_key="test-key",
        settings=XAISTTService.Settings(keyterm=["Pipecat", "xAI"], smart_turn=0.7),
    )

    query = await _connection_query(service, monkeypatch)

    assert query["keyterm"] == ["Pipecat", "xAI"]
    assert query["smart_turn"] == ["0.7"]


@pytest.mark.asyncio
async def test_diarized_utterance_final_emits_one_frame_per_speaker_run(monkeypatch):
    service = XAISTTService(
        api_key="test-key",
        settings=XAISTTService.Settings(diarize=True, speaker_format="{speaker}: {text}"),
    )
    message = _partial("Hi there. Hello.", is_final=True, speech_final=True)
    message["words"] = [
        {"text": "Hi", "speaker": 0},
        {"text": "there.", "speaker": 0},
        {"text": "Hello.", "speaker": 1},
    ]

    pushed = await _transcriptions(service, monkeypatch, [message])

    frames = [f for f in pushed if isinstance(f, TranscriptionFrame)]
    assert [(f.speaker, f.text, f.finalized) for f in frames] == [
        (TranscriptionSpeaker("0", 1), "0: Hi there.", False),
        (TranscriptionSpeaker("1", 2), "1: Hello.", True),
    ]
    assert all(f.user_id == "session-user" for f in frames)


@pytest.mark.asyncio
async def test_speaker_format_update_does_not_reconnect(monkeypatch):
    urls = _fake_xai(monkeypatch)
    service = XAISTTService(api_key="test-key")

    await run_test(
        service,
        frames_to_send=[
            STTUpdateSettingsFrame(delta=XAISTTService.Settings(speaker_format="{speaker}: {text}"))
        ],
    )

    assert service.settings.speaker_format == "{speaker}: {text}"
    assert len(urls) == 1
