#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for FalSTTService session lifecycle, language handling, and processing metrics."""

import asyncio
from collections.abc import Callable
from unittest.mock import patch

import aiohttp
import pytest

from pipecat.frames.frames import (
    ErrorFrame,
    InputAudioRawFrame,
    MetricsFrame,
    STTUpdateSettingsFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import ProcessingMetricsData
from pipecat.pipeline.worker import PipelineParams
from pipecat.services.fal.stt import FalSTTService
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transcriptions.language import Language

SAMPLE_RATE = 16000


class FakeResponse:
    """Stands in for an aiohttp response with configurable status, payload, error, and delay."""

    def __init__(
        self,
        status: int = 200,
        payload: dict | None = None,
        error_text: str = "",
        delay: float = 0,
    ):
        self.status = status
        self._payload = {"text": "hello there"} if payload is None else payload
        self._error_text = error_text
        self._delay = delay

    async def json(self):
        if self._delay:
            await asyncio.sleep(self._delay)
        return self._payload

    async def text(self):
        return self._error_text

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False


class FakeClock:
    """Deterministic wall clock for processing duration assertions."""

    def __init__(self, start: float = 1000.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeSession:
    """Stands in for ``aiohttp.ClientSession``: records requests and closing."""

    def __init__(
        self,
        response: FakeResponse | None = None,
        error: Exception | None = None,
        on_post: Callable[[], None] | None = None,
        response_delay: float = 0,
    ):
        self.closed = False
        self.requests: list[str] = []
        self.payloads: list[dict] = []
        self._response = response or FakeResponse(delay=response_delay)
        self._error = error
        self._on_post = on_post

    def post(self, url, **kwargs):
        self.requests.append(url)
        if "json" in kwargs:
            self.payloads.append(kwargs["json"])
        if self._on_post is not None:
            self._on_post()
        if self._error is not None:
            raise self._error
        return self._response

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


def _segment_with_pause() -> list:
    return [
        VADUserStartedSpeakingFrame(),
        InputAudioRawFrame(audio=b"\x01\x00" * 160, sample_rate=SAMPLE_RATE, num_channels=1),
        VADUserStoppedSpeakingFrame(),
        SleepFrame(sleep=0.2),
    ]


def _processing_metrics(frames: list) -> list[ProcessingMetricsData]:
    # PipelineWorker emits an initial MetricsFrame pairing TTFB and Processing
    # at 0.0 on startup; single-item ProcessingMetricsData frames come from
    # stop_processing_metrics().
    return [
        frame.data[0]
        for frame in frames
        if isinstance(frame, MetricsFrame)
        and len(frame.data) == 1
        and isinstance(frame.data[0], ProcessingMetricsData)
    ]


@pytest.mark.asyncio
async def test_transcribe_with_default_language_emits_frame_and_metrics():
    clock = FakeClock()
    session = FakeSession(
        FakeResponse(payload={"text": "  hello fal  "}),
        on_post=lambda: clock.advance(0.05),
    )
    service = FalSTTService(
        api_key="test-key",
        aiohttp_session=session,  # type: ignore[arg-type]
        trailing_silence_secs=0,
    )

    with patch("pipecat.processors.metrics.frame_processor_metrics.time.time", clock):
        received_down, received_up = await run_test(
            service,
            frames_to_send=_segment_with_pause(),
            pipeline_params=PipelineParams(enable_metrics=True),
        )

    transcripts = [f for f in received_down if isinstance(f, TranscriptionFrame)]
    assert len(transcripts) == 1
    assert transcripts[0].text == "hello fal"
    assert transcripts[0].language == Language.EN
    assert session.payloads[0]["language"] == "en"
    assert not any(isinstance(f, ErrorFrame) for f in received_up)

    metrics = _processing_metrics(list(received_down))
    assert len(metrics) == 1
    assert metrics[0].value == pytest.approx(0.05)


@pytest.mark.asyncio
async def test_transcribe_with_language_none_omits_language_and_succeeds():
    session = FakeSession(FakeResponse(payload={"text": "auto detected"}))
    service = FalSTTService(
        api_key="test-key",
        aiohttp_session=session,  # type: ignore[arg-type]
        settings=FalSTTService.Settings(language=None),
        trailing_silence_secs=0,
    )

    received_down, received_up = await run_test(
        service,
        frames_to_send=_segment_with_pause(),
        pipeline_params=PipelineParams(enable_metrics=True),
    )

    transcripts = [f for f in received_down if isinstance(f, TranscriptionFrame)]
    assert len(transcripts) == 1
    assert transcripts[0].text == "auto detected"
    assert transcripts[0].language is None
    assert "language" not in session.payloads[0]
    assert not any(isinstance(f, ErrorFrame) for f in received_up)


@pytest.mark.asyncio
async def test_empty_transcript_stops_processing_metrics():
    clock = FakeClock()
    session = FakeSession(
        FakeResponse(payload={"text": "   "}),
        on_post=lambda: clock.advance(0.05),
    )
    service = FalSTTService(
        api_key="test-key",
        aiohttp_session=session,  # type: ignore[arg-type]
        trailing_silence_secs=0,
    )

    with patch("pipecat.processors.metrics.frame_processor_metrics.time.time", clock):
        received_down, received_up = await run_test(
            service,
            frames_to_send=_segment_with_pause(),
            pipeline_params=PipelineParams(enable_metrics=True),
        )

    assert not any(isinstance(f, TranscriptionFrame) for f in received_down)
    assert not any(isinstance(f, ErrorFrame) for f in received_up)
    metrics = _processing_metrics(list(received_down))
    assert len(metrics) == 1
    assert metrics[0].value == pytest.approx(0.05)


@pytest.mark.asyncio
async def test_http_error_pushes_error_and_stops_processing_metrics():
    clock = FakeClock()
    session = FakeSession(
        FakeResponse(status=500, error_text="server error"),
        on_post=lambda: clock.advance(0.05),
    )
    service = FalSTTService(
        api_key="test-key",
        aiohttp_session=session,  # type: ignore[arg-type]
        trailing_silence_secs=0,
    )

    with patch("pipecat.processors.metrics.frame_processor_metrics.time.time", clock):
        received_down, received_up = await run_test(
            service,
            frames_to_send=_segment_with_pause(),
            pipeline_params=PipelineParams(enable_metrics=True),
        )

    errors = [f for f in received_up if isinstance(f, ErrorFrame)]
    assert len(errors) == 1
    assert "Fal API error (500): server error" in errors[0].error
    assert not any(isinstance(f, TranscriptionFrame) for f in received_down)
    metrics = _processing_metrics(list(received_down))
    assert len(metrics) == 1
    assert metrics[0].value == pytest.approx(0.05)


@pytest.mark.asyncio
async def test_request_exception_pushes_error_and_stops_processing_metrics():
    clock = FakeClock()
    session = FakeSession(
        error=RuntimeError("network down"),
        on_post=lambda: clock.advance(0.05),
    )
    service = FalSTTService(
        api_key="test-key",
        aiohttp_session=session,  # type: ignore[arg-type]
        trailing_silence_secs=0,
    )

    with patch("pipecat.processors.metrics.frame_processor_metrics.time.time", clock):
        received_down, received_up = await run_test(
            service,
            frames_to_send=_segment_with_pause(),
            pipeline_params=PipelineParams(enable_metrics=True),
        )

    errors = [f for f in received_up if isinstance(f, ErrorFrame)]
    assert len(errors) == 1
    assert "network down" in errors[0].error
    assert not any(isinstance(f, TranscriptionFrame) for f in received_down)
    metrics = _processing_metrics(list(received_down))
    assert len(metrics) == 1
    assert metrics[0].value == pytest.approx(0.05)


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
