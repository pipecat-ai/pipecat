#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for how AWSPollyTTSService manages its Polly client."""

from unittest.mock import patch

import pytest

from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
)
from pipecat.services.aws.tts import AWSPollyTTSService
from pipecat.tests.utils import run_test

SAMPLE_RATE = 16000
# 200 ms of 16 kHz mono PCM.
AUDIO = b"\x01\x00" * 3200


class FakeAudioStream:
    """The body of a ``synthesize_speech`` response."""

    def __init__(self, error: Exception | None = None):
        self.error = error
        self.closed = False

    async def read(self) -> bytes:
        if self.error:
            raise self.error
        return AUDIO

    def close(self):
        self.closed = True


class FakePollyClient:
    """A Polly client, entered and exited like an aiobotocore one."""

    def __init__(self, session: "FakePollySession"):
        self.session = session
        self.requests: list[str] = []
        self.closed = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        self.closed = True

    async def synthesize_speech(self, **kwargs) -> dict:
        self.requests.append(kwargs["Text"])
        if not self.session.has_audio:
            return {}
        stream = FakeAudioStream(self.session.read_error)
        self.session.streams.append(stream)
        return {"AudioStream": stream}


class FakePollySession:
    """Stands in for the aiobotocore session; records every client it creates.

    Args:
        has_audio: Whether responses carry an audio stream.
        read_error: Exception that reading a response's audio raises.
    """

    def __init__(self, *, has_audio: bool = True, read_error: Exception | None = None):
        self.has_audio = has_audio
        self.read_error = read_error
        self.clients: list[FakePollyClient] = []
        self.client_params: list[dict] = []
        self.streams: list[FakeAudioStream] = []

    def create_client(self, service_name: str, **params) -> FakePollyClient:
        assert service_name == "polly"
        self.client_params.append(params)
        self.clients.append(FakePollyClient(self))
        return self.clients[-1]

    def service(self) -> AWSPollyTTSService:
        """A service whose clients come from this session."""
        with patch("aiobotocore.session.get_session", return_value=self):
            return AWSPollyTTSService(
                api_key="secret",
                aws_access_key_id="key",
                region="us-east-1",
                sample_rate=SAMPLE_RATE,
            )


async def _speak(service: AWSPollyTTSService, *sentences: str) -> tuple[list[Frame], list[Frame]]:
    down, up = await run_test(
        service,
        frames_to_send=[TTSSpeakFrame(text=sentence) for sentence in sentences],
    )
    return list(down), list(up)


def _audio(frames: list[Frame]) -> list[Frame]:
    return [frame for frame in frames if isinstance(frame, TTSAudioRawFrame)]


@pytest.mark.asyncio
async def test_a_pipeline_shares_one_client_and_closes_it():
    """Every sentence goes through the same client, which is closed at teardown."""
    session = FakePollySession()

    down, _ = await _speak(session.service(), "Hello there.", "How are you?")

    [client] = session.clients
    assert len(client.requests) == 2
    assert client.closed
    assert _audio(down)


@pytest.mark.asyncio
async def test_client_keeps_idle_connections_open_between_sentences():
    """A connection outlives aiobotocore's default idle timeout of 12 seconds."""
    session = FakePollySession()

    await _speak(session.service(), "Hello there.")

    [params] = session.client_params
    assert params["config"].connector_args["keepalive_timeout"] > 12


@pytest.mark.asyncio
async def test_audio_stream_is_released_when_reading_it_fails():
    """A body that cannot be read to the end is closed rather than holding a connection."""
    session = FakePollySession(read_error=ConnectionResetError("reset"))

    down, up = await _speak(session.service(), "Hello there.")

    [stream] = session.streams
    assert stream.closed
    assert not _audio(down)
    assert any(isinstance(frame, ErrorFrame) for frame in up)


@pytest.mark.asyncio
async def test_a_response_without_audio_pushes_no_audio():
    """Polly answering without an audio stream leaves the client usable."""
    session = FakePollySession(has_audio=False)

    down, _ = await _speak(session.service(), "Hello there.", "How are you?")

    [client] = session.clients
    assert len(client.requests) == 2
    assert not _audio(down)
