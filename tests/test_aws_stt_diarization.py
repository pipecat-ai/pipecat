#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for AWS Transcribe speaker diarization."""

import asyncio

import pytest
from websockets.protocol import State

from pipecat.frames.frames import (
    STTUpdateSettingsFrame,
    TranscriptionFrame,
    TranscriptionSpeaker,
    UserAudioRawFrame,
)
from pipecat.services.aws.stt import AWSTranscribeSTTService
from pipecat.tests.utils import WaitUntilFrame, run_test


class FakeWebsocket:
    """An AWS Transcribe connection that answers the first audio with ``replies``."""

    def __init__(self, replies):
        self.state = State.OPEN
        self.replies = list(replies)
        self.incoming = asyncio.Queue()
        self.waiting = False

    @property
    def answered(self) -> bool:
        """Whether the service has handled every reply and waits for the next message."""
        return not self.replies and self.incoming.empty() and self.waiting

    async def send(self, message):
        if isinstance(message, bytes):
            for reply in self.replies:
                self.incoming.put_nowait(reply)
            self.replies = []

    async def close(self):
        self.state = State.CLOSED
        self.incoming.put_nowait(None)

    async def __aiter__(self):
        while True:
            self.waiting = True
            message = await self.incoming.get()
            self.waiting = False
            if message is None:
                return
            yield message


def _fake_aws(monkeypatch, replies=()) -> list[FakeWebsocket]:
    """Connect the service to fake connections, returning the ones opened."""
    connections = []

    async def websocket_connect(url, **kwargs):
        connections.append(FakeWebsocket(replies))
        return connections[-1]

    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", websocket_connect)
    # The fake connection carries decoded payloads.
    monkeypatch.setattr(
        "pipecat.services.aws.stt.decode_event",
        lambda message: ({":message-type": "event"}, message),
    )
    return connections


def _service(**settings) -> AWSTranscribeSTTService:
    return AWSTranscribeSTTService(
        api_key="secret",
        aws_access_key_id="key-id",
        region="us-east-1",
        settings=AWSTranscribeSTTService.Settings(**settings),
    )


def _final_result(transcript: str, items: list[dict]) -> dict:
    return {
        "Transcript": {
            "Results": [
                {
                    "IsPartial": False,
                    "Alternatives": [{"Transcript": transcript, "Items": items}],
                }
            ]
        }
    }


def _word(content: str, speaker: str) -> dict:
    return {"Type": "pronunciation", "Content": content, "Speaker": speaker}


def _punctuation(content: str) -> dict:
    return {"Type": "punctuation", "Content": content}


async def _final_frames(service, payload, monkeypatch) -> list[TranscriptionFrame]:
    connections = _fake_aws(monkeypatch, replies=[payload])
    audio = UserAudioRawFrame(
        audio=b"\x00" * 320, sample_rate=16000, num_channels=1, user_id="session-user"
    )

    down, _ = await run_test(
        service,
        frames_to_send=[
            audio,
            WaitUntilFrame(condition=lambda: connections and connections[0].answered),
        ],
    )

    return [frame for frame in down if isinstance(frame, TranscriptionFrame)]


@pytest.mark.asyncio
async def test_diarized_final_result_emits_one_frame_per_speaker_run(monkeypatch):
    service = _service(show_speaker_label=True, speaker_format="{speaker}: {text}")
    payload = _final_result(
        "Hi there. Hello.",
        [
            _word("Hi", "0"),
            _word("there", "0"),
            _punctuation("."),
            _word("Hello", "1"),
            _punctuation("."),
        ],
    )

    frames = await _final_frames(service, payload, monkeypatch)

    assert [(f.speaker, f.text) for f in frames] == [
        (TranscriptionSpeaker("0", 1), "0: Hi there."),
        (TranscriptionSpeaker("1", 2), "1: Hello."),
    ]
    assert all(f.user_id == "session-user" for f in frames)


@pytest.mark.asyncio
async def test_final_result_is_not_split_without_speaker_labels(monkeypatch):
    service = _service()
    payload = _final_result("Hi. Hello.", [_word("Hi", "0"), _word("Hello", "1")])

    frames = await _final_frames(service, payload, monkeypatch)

    assert [(f.speaker, f.text) for f in frames] == [(None, "Hi. Hello.")]


@pytest.mark.asyncio
async def test_speaker_format_update_does_not_reconnect(monkeypatch):
    connections = _fake_aws(monkeypatch)
    service = _service()

    await run_test(
        service,
        frames_to_send=[
            STTUpdateSettingsFrame(
                delta=AWSTranscribeSTTService.Settings(speaker_format="{speaker}: {text}")
            )
        ],
    )

    assert service.settings.speaker_format == "{speaker}: {text}"
    assert len(connections) == 1
