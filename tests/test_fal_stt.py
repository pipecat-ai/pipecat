#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for FalSTTService's HTTP session lifecycle and language handling."""

import asyncio
from unittest.mock import patch

import aiohttp
import pytest

from pipecat.frames.frames import (
    InputAudioRawFrame,
    STTUpdateSettingsFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.services.fal.stt import FalSTTService
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transcriptions.language import Language


class FakeResponse:
    status = 200

    def __init__(self, delay: float = 0):
        self._delay = delay

    async def json(self):
        await asyncio.sleep(self._delay)
        return {"text": "hello there"}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False


class FakeSession:
    """Stands in for ``aiohttp.ClientSession``: records requests and closing."""

    def __init__(self, response_delay: float = 0):
        self.closed = False
        self.requests: list[str] = []
        self.payloads: list[dict] = []
        self._response_delay = response_delay

    def post(self, url, **kwargs):
        self.requests.append(url)
        self.payloads.append(kwargs["json"])
        return FakeResponse(self._response_delay)

    async def close(self):
        self.closed = True


@pytest.fixture
def created_sessions():
    """The sessions the service creates for itself."""
    sessions: list[FakeSession] = []

    def create_session():
        sessions.append(FakeSession())
        return sessions[-1]

    with patch.object(aiohttp, "ClientSession", create_session):
        yield sessions


async def transcribe(service: FalSTTService) -> list:
    return [frame async for frame in service.run_stt(b"\x00\x00" * 160)]


@pytest.mark.asyncio
async def test_cleanup_closes_the_session_the_service_created(created_sessions):
    """A session the service opened for itself is closed at teardown."""
    service = FalSTTService(api_key="test-key")

    frames = await transcribe(service)

    assert any(isinstance(frame, TranscriptionFrame) for frame in frames)
    [session] = created_sessions
    assert session.requests and not session.closed

    await service.cleanup()

    assert session.closed

    # A later request opens a fresh session rather than reusing the closed one.
    await transcribe(service)
    assert len(created_sessions) == 2 and created_sessions[1].requests


@pytest.mark.asyncio
async def test_cleanup_leaves_a_caller_provided_session_open(created_sessions):
    """A session the caller passed in belongs to the caller and stays open."""
    session = FakeSession()
    service = FalSTTService(api_key="test-key", aiohttp_session=session)  # type: ignore[arg-type]

    await transcribe(service)
    await service.cleanup()
    await transcribe(service)

    assert not session.closed
    assert len(session.requests) == 2
    assert created_sessions == []


@pytest.mark.asyncio
async def test_cleanup_without_a_request_is_harmless(created_sessions):
    """Tearing down a service that never transcribed has no session to close."""
    service = FalSTTService(api_key="test-key")

    await service.cleanup()

    assert created_sessions == []


async def run_turn(service: FalSTTService, *during_request) -> TranscriptionFrame:
    """Run one spoken turn through a pipeline and return its transcription."""
    down, _ = await run_test(
        service,
        frames_to_send=[
            VADUserStartedSpeakingFrame(),
            InputAudioRawFrame(audio=b"\x00\x00" * 1600, sample_rate=16000, num_channels=1),
            SleepFrame(0.05),
            VADUserStoppedSpeakingFrame(),
            SleepFrame(0.05),
            *during_request,
            SleepFrame(0.3),
        ],
    )
    [transcription] = [frame for frame in down if isinstance(frame, TranscriptionFrame)]
    return transcription


@pytest.mark.asyncio
@pytest.mark.parametrize("language", [None, Language.FR])
async def test_language_is_sent_and_set_on_the_transcription(language):
    """An unset language is left out of the request and off the frame."""
    session = FakeSession()
    service = FalSTTService(
        api_key="test-key",
        aiohttp_session=session,  # type: ignore[arg-type]
        settings=FalSTTService.Settings(language=language),
    )

    transcription = await run_turn(service)

    assert session.payloads[0].get("language") == language
    assert transcription.language == language


@pytest.mark.asyncio
async def test_transcription_language_is_the_one_in_its_request():
    """A language switch mid-request doesn't relabel that request's transcript."""
    session = FakeSession(response_delay=0.2)
    service = FalSTTService(
        api_key="test-key",
        aiohttp_session=session,  # type: ignore[arg-type]
        settings=FalSTTService.Settings(language=Language.FR),
    )
    update = STTUpdateSettingsFrame(delta=FalSTTService.Settings(language=Language.DE))

    transcription = await run_turn(service, update)

    assert session.payloads[0]["language"] == "fr"
    assert transcription.language == Language.FR


@pytest.mark.parametrize(
    ("language", "code"),
    [
        (Language.NB, "no"),
        (Language.NB_NO, "no"),
        (Language.FIL, "tl"),
        (Language.JV, "jw"),
        (Language.CMN, "zh"),
        (Language.MY_MR, "my"),
    ],
)
@pytest.mark.asyncio
async def test_language_that_wizper_names_differently_is_sent_as_its_code(language, code):
    session = FakeSession()
    service = FalSTTService(
        api_key="test-key",
        aiohttp_session=session,
        settings=FalSTTService.Settings(language=language),
    )

    await transcribe(service)

    [payload] = session.payloads
    assert payload["language"] == code
