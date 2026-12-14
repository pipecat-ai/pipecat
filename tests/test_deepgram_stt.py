#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Deepgram STT service tests against a fake Deepgram SDK client."""

import asyncio
import io
import itertools
import time
from collections.abc import Callable
from contextlib import asynccontextmanager, contextmanager
from types import SimpleNamespace

import pytest
from deepgram.core import ApiError
from deepgram.core.events import EventType
from deepgram.listen.v1.types import ListenV1Results
from loguru import logger

from pipecat.frames.frames import (
    CancelFrame,
    ErrorFrame,
    Frame,
    InterimTranscriptionFrame,
    MetricsFrame,
    StartFrame,
    STTUpdateSettingsFrame,
    TranscriptionFinalizedFrame,
    TranscriptionFrame,
    TranscriptionSpeaker,
    UserAudioRawFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import STTUsageMetricsData
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.utils.network import QuickFailureTracker
from tests.frame_processor_helpers import frame_processor_setup

MAX_QUICK_FAILURES = QuickFailureTracker().max_consecutive_failures


class Capture(FrameProcessor):
    """Records the frames that reach it, in either direction, and passes them on."""

    def __init__(self):
        super().__init__(enable_direct_mode=True)
        self.frames: list[Frame] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        self.frames.append(frame)
        await self.push_frame(frame, direction)

    def of(self, *types: type) -> list:
        return [f for f in self.frames if isinstance(f, types)]

    async def wait_for(self, cls: type, count: int = 1) -> list:
        await eventually(lambda: len(self.of(cls)) >= count)
        return self.of(cls)


async def eventually(condition: Callable[[], object], timeout: float = 2.0):
    """Wait until the condition holds."""
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.005)


@asynccontextmanager
async def started(service: FrameProcessor, **setup_kwargs):
    """Set the service up between two captures and start it.

    Yields the capture before the service, which receives the frames it pushes
    upstream, and the one after it, which receives those it pushes downstream.
    """
    manager = TaskManager()
    setup = frame_processor_setup(manager, **setup_kwargs)
    upstream, downstream = Capture(), Capture()
    upstream.link(service)
    service.link(downstream)
    processors = [upstream, service, downstream]
    try:
        for processor in processors:
            await processor.setup(setup)
        await upstream.process_frame(StartFrame(), FrameDirection.DOWNSTREAM)
        await downstream.wait_for(StartFrame)
        yield upstream, downstream
    finally:
        for processor in processors:
            await processor.cleanup()
        for task in list(manager.current_tasks()):
            await manager.cancel_task(task)


async def send(service: FrameProcessor, *frames: Frame):
    for frame in frames:
        await service.process_frame(frame, FrameDirection.DOWNSTREAM)


def audio(seconds: float = 0.01, user_id: str = "") -> UserAudioRawFrame:
    samples = int(16000 * seconds)
    return UserAudioRawFrame(
        audio=b"\x01\x00" * samples, sample_rate=16000, num_channels=1, user_id=user_id
    )


@contextmanager
def captured_logs():
    sink = io.StringIO()
    handler_id = logger.add(sink, format="{message}")
    try:
        yield sink
    finally:
        logger.remove(handler_id)


class FakeConnection:
    """A Deepgram live connection the test drives.

    Listens until the test drops it, or drops at once when built with ``drop``.
    """

    def __init__(self, *, drop: Exception | None = None, media_error: Exception | None = None):
        self.handlers: dict = {}
        self.media: list[bytes] = []
        self.media_attempts = 0
        self.media_error = media_error
        self.finalizes = 0
        self.drop_error = drop
        self.dropped = asyncio.Event()
        if drop:
            self.dropped.set()

    def on(self, event, handler):
        self.handlers[event] = handler

    async def start_listening(self):
        await self.dropped.wait()
        assert self.drop_error
        raise self.drop_error

    def drop(self, error: Exception):
        self.drop_error = error
        self.dropped.set()

    async def receive(self, message):
        """Deliver a message from Deepgram to the service."""
        await self.handlers[EventType.MESSAGE](message)

    async def send_media(self, audio: bytes):
        self.media_attempts += 1
        if self.media_error:
            raise self.media_error
        self.media.append(audio)

    async def send_finalize(self, message):
        self.finalizes += 1

    async def send_keep_alive(self, message):
        pass

    async def send_close_stream(self, message):
        pass


class FakeDeepgramClient:
    """Stands in for ``AsyncDeepgramClient``.

    Each connect uses the next of ``outcomes``: an exception fails the
    handshake, a :class:`FakeConnection` is connected. Once they run out, every
    connect gets a new connection that listens until dropped.
    """

    def __init__(self):
        self.options: dict = {}
        self.outcomes: list = []
        self.connects: list[dict] = []
        self.connect_times: list[float] = []
        self.connections: list[FakeConnection] = []
        self.listen = SimpleNamespace(v1=SimpleNamespace(connect=self.connect))

    def connect(self, **kwargs):
        self.connects.append(kwargs)
        self.connect_times.append(time.monotonic())
        outcome = self.outcomes.pop(0) if self.outcomes else FakeConnection()
        return self.session(outcome)

    @asynccontextmanager
    async def session(self, outcome):
        if isinstance(outcome, Exception):
            raise outcome
        self.connections.append(outcome)
        yield outcome

    @property
    def connection(self) -> FakeConnection:
        return self.connections[-1]


@pytest.fixture
def deepgram(monkeypatch) -> FakeDeepgramClient:
    client = FakeDeepgramClient()

    def create(**kwargs):
        client.options = kwargs
        return client

    monkeypatch.setattr("pipecat.services.deepgram.stt.AsyncDeepgramClient", create)
    return client


@pytest.fixture
def no_backoff(monkeypatch):
    monkeypatch.setattr("pipecat.services.deepgram.stt.exponential_backoff_time", lambda attempt: 0)


def fake_clock(monkeypatch):
    """Make every reading of the service's clock 10 s after the one before."""
    clock = SimpleNamespace(monotonic=itertools.count(0, 10).__next__)
    monkeypatch.setattr("pipecat.services.deepgram.stt.time", clock)


def service(**kwargs) -> DeepgramSTTService:
    return DeepgramSTTService(api_key="test-key", sample_rate=16000, **kwargs)


async def gave_up(upstream: Capture):
    """Wait for the error saying the service stopped retrying."""
    await eventually(lambda: any("in a row" in f.error for f in upstream.of(ErrorFrame)))


@pytest.mark.parametrize(
    "base_url, expected_ws, expected_http",
    [
        # Secure schemes
        ("wss://mydeepgram.com", "wss://mydeepgram.com", "https://mydeepgram.com"),
        ("https://mydeepgram.com", "wss://mydeepgram.com", "https://mydeepgram.com"),
        # Insecure schemes (air-gapped deployments)
        ("ws://mydeepgram.com", "ws://mydeepgram.com", "http://mydeepgram.com"),
        ("http://mydeepgram.com", "ws://mydeepgram.com", "http://mydeepgram.com"),
        # Bare hostname defaults to secure
        ("mydeepgram.com", "wss://mydeepgram.com", "https://mydeepgram.com"),
        # With port
        ("ws://localhost:8080", "ws://localhost:8080", "http://localhost:8080"),
        ("wss://localhost:443", "wss://localhost:443", "https://localhost:443"),
        ("localhost:8080", "wss://localhost:8080", "https://localhost:8080"),
        # With path
        ("wss://host/v1/listen", "wss://host/v1/listen", "https://host/v1/listen"),
        ("http://host/v1/listen", "ws://host/v1/listen", "http://host/v1/listen"),
    ],
)
def test_base_url_sets_the_client_urls(deepgram, base_url, expected_ws, expected_http):
    service(base_url=base_url)

    environment = deepgram.options["environment"]
    assert environment.production == expected_ws
    assert environment.base == expected_http


def test_base_url_with_an_unknown_scheme_warns_and_uses_secure_urls(deepgram):
    with captured_logs() as logs:
        service(base_url="ftp://mydeepgram.com")

    environment = deepgram.options["environment"]
    assert environment.production == "wss://mydeepgram.com"
    assert environment.base == "https://mydeepgram.com"
    assert "Unrecognized scheme" in logs.getvalue()


@pytest.mark.asyncio
async def test_failed_send_drops_the_connection(deepgram):
    """A failed send is logged, and the audio after it isn't sent to the broken connection."""
    deepgram.outcomes = [FakeConnection(media_error=Exception("websocket closed"))]
    stt = service()

    async with started(stt):
        with captured_logs() as logs:
            await send(stt, audio(), audio())

    assert deepgram.connection.media_attempts == 1
    assert "send_media failed" in logs.getvalue()


@pytest.mark.asyncio
async def test_audio_without_a_connection_is_skipped(deepgram, monkeypatch):
    """While the service waits to reconnect, audio is dropped without trying to send it."""
    monkeypatch.setattr(
        "pipecat.services.deepgram.stt.exponential_backoff_time", lambda attempt: 60
    )
    stt = service()

    async with started(stt) as (upstream, _):
        deepgram.connection.drop(ConnectionError("network drop"))
        await upstream.wait_for(ErrorFrame)
        with captured_logs() as logs:
            await send(stt, audio())

    assert len(deepgram.connects) == 1
    assert deepgram.connection.media_attempts == 0
    assert "send_media failed" not in logs.getvalue()


@pytest.mark.asyncio
async def test_rejected_connection_gives_up_at_once(deepgram):
    """A 4xx ApiError (e.g. invalid API key) stops retrying after one attempt."""
    deepgram.outcomes = [ApiError(status_code=401, body="invalid credentials")]

    async with started(service()) as (upstream, _):
        pass

    assert len(deepgram.connects) == 1
    assert len(upstream.of(ErrorFrame)) == 1


@pytest.mark.asyncio
async def test_gives_up_after_max_quick_failures(deepgram, no_backoff):
    """Repeated fast failures (e.g. network errors) stop retrying after enough in a row."""
    deepgram.outcomes = [ConnectionError("boom") for _ in range(MAX_QUICK_FAILURES)]

    async with started(service()) as (upstream, _):
        pass

    assert len(deepgram.connects) == MAX_QUICK_FAILURES
    # One error per failed attempt, plus a final give-up error.
    assert len(upstream.of(ErrorFrame)) == MAX_QUICK_FAILURES + 1


@pytest.mark.asyncio
async def test_stable_connection_resets_the_quick_failure_count(deepgram, no_backoff, monkeypatch):
    """Quick failures before a connection that stayed up don't count against those after it."""
    fake_clock(monkeypatch)
    deepgram.outcomes = [
        *[ConnectionError("quick") for _ in range(MAX_QUICK_FAILURES - 1)],
        FakeConnection(drop=ConnectionError("stable then dropped")),
        *[ConnectionError("quick") for _ in range(MAX_QUICK_FAILURES)],
    ]

    async with started(service()) as (upstream, _):
        await gave_up(upstream)

    assert len(deepgram.connects) == 2 * MAX_QUICK_FAILURES


@pytest.mark.asyncio
async def test_gives_up_on_handshakes_that_fail_slowly(deepgram, no_backoff, monkeypatch):
    """A handshake that hangs before failing is a quick failure, however long it took."""
    fake_clock(monkeypatch)
    deepgram.outcomes = [ConnectionError("timed out") for _ in range(8)]

    async with started(service()) as (upstream, _):
        pass

    assert len(deepgram.connects) == MAX_QUICK_FAILURES
    assert "in a row" in upstream.of(ErrorFrame)[-1].error


@pytest.mark.asyncio
async def test_setup_finishes_once_the_connection_is_given_up_on(deepgram):
    """A connection that will never come up doesn't hold the service's setup open."""
    deepgram.outcomes = [ApiError(status_code=401, body="invalid credentials")]

    async with asyncio.timeout(5):
        async with started(service()):
            pass

    assert deepgram.connections == []


@pytest.mark.asyncio
async def test_backs_off_after_a_failure_that_is_not_quick(deepgram, monkeypatch):
    """A connection that stayed up and then dropped is retried after a backoff, not at once."""
    backoff = 0.05
    monkeypatch.setattr(
        "pipecat.services.deepgram.stt.exponential_backoff_time", lambda attempt: backoff
    )
    fake_clock(monkeypatch)
    deepgram.outcomes = [
        *[FakeConnection(drop=ConnectionError("dropped")) for _ in range(3)],
        ApiError(status_code=401, body="invalid credentials"),
    ]

    async with started(service()) as (upstream, _):
        await eventually(lambda: any("rejected" in f.error for f in upstream.of(ErrorFrame)))

    times = deepgram.connect_times
    assert len(times) == 4
    # A little under the backoff, for the clock's resolution.
    assert all(later - earlier >= backoff * 0.8 for earlier, later in itertools.pairwise(times))


def results(
    transcript: str, is_final: bool, words: list | None = None, from_finalize: bool = False
) -> ListenV1Results:
    return ListenV1Results.model_validate(
        {
            "type": "Results",
            "from_finalize": from_finalize,
            "channel_index": [0, 1],
            "duration": 1.2,
            "start": 0.0,
            "is_final": is_final,
            "speech_final": is_final,
            "channel": {
                "alternatives": [
                    {"transcript": transcript, "confidence": 0.99, "words": words or []}
                ]
            },
            "metadata": {
                "request_id": "req-123",
                "model_info": {"name": "n", "version": "v", "arch": "a"},
                "model_uuid": "u",
            },
        }
    )


@pytest.mark.asyncio
async def test_final_transcript_emits_usage_before_transcription_frame(deepgram):
    stt = service()

    async with started(stt, enable_usage_metrics=True) as (_, downstream):
        await send(stt, audio(seconds=1.25))
        connection = deepgram.connection

        # Interim results don't emit usage.
        await connection.receive(results("hello", is_final=False))
        # A final transcript emits usage before the TranscriptionFrame so
        # tracing can attach it to the span the frame closes.
        await connection.receive(results("hello world", is_final=True))
        # The usage was reported, so the next final has none to report.
        await connection.receive(results("again", is_final=True))

    frames = downstream.of(InterimTranscriptionFrame, MetricsFrame, TranscriptionFrame)
    assert [type(f) for f in frames] == [
        InterimTranscriptionFrame,
        MetricsFrame,
        TranscriptionFrame,
        TranscriptionFrame,
    ]
    data = frames[1].data[0]
    assert isinstance(data, STTUsageMetricsData)
    assert data.value.audio_seconds == 1.25


@pytest.mark.asyncio
async def test_connection_handler_does_not_reconnect_after_cancel(deepgram, monkeypatch):
    """A cancelled connection must stay down, not loop and reconnect.

    Cancelling the service can land while the connection handler is still
    cleaning up after a mid-call network drop, waiting for its keepalive (blocked
    on the dead socket) to stop. A handler that survived that cancellation would
    reconnect to Deepgram unsupervised.
    """
    keepalive_parked = asyncio.Event()
    keepalive_cancelled = asyncio.Event()
    release_keepalive = asyncio.Event()

    class BlockedKeepAlive(FakeConnection):
        """A connection whose keepalive blocks, and takes a while to stop when cancelled."""

        async def send_keep_alive(self, message):
            keepalive_parked.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                keepalive_cancelled.set()
                await release_keepalive.wait()
                raise

    class InstantSleeps:
        """The asyncio module, with sleeps that return at once."""

        def __getattr__(self, name):
            return getattr(asyncio, name)

        @staticmethod
        async def sleep(delay, result=None):
            return await asyncio.sleep(0, result)

    # The keepalive reaches the socket, and a reconnect wouldn't wait.
    monkeypatch.setattr("pipecat.services.deepgram.stt.asyncio", InstantSleeps())
    deepgram.outcomes = [BlockedKeepAlive()]
    stt = service()

    async with started(stt):
        await asyncio.wait_for(keepalive_parked.wait(), 2)
        # The connection drops mid-call, and the handler waits for the
        # keepalive to stop.
        deepgram.connection.drop(ConnectionError("simulated mid-call network drop"))
        await asyncio.wait_for(keepalive_cancelled.wait(), 2)

        # The service is cancelled in that window.
        cancelling = asyncio.create_task(send(stt, CancelFrame()))
        try:
            await asyncio.wait({cancelling}, timeout=1)
            await asyncio.sleep(0.05)
            assert cancelling.done(), "cancelling the service waited on a connection handler"
            assert len(deepgram.connects) == 1, "the connection handler reconnected"
        finally:
            release_keepalive.set()
            cancelling.cancel()
            await asyncio.gather(cancelling, return_exceptions=True)


def word(text: str, speaker: int, punctuated: str | None = None) -> dict:
    return {
        "word": text,
        "punctuated_word": punctuated or text,
        "start": 0.0,
        "end": 0.1,
        "confidence": 0.9,
        "speaker": speaker,
    }


@pytest.mark.asyncio
async def test_diarized_final_result_emits_one_frame_per_speaker_run(deepgram):
    stt = service(
        settings=DeepgramSTTService.Settings(diarize=True, speaker_format="{speaker}: {text}")
    )

    async with started(stt) as (_, downstream):
        await send(stt, audio(user_id="session-user"))
        await deepgram.connection.receive(
            results(
                "Hi there. Hello.",
                is_final=True,
                words=[word("hi", 0, "Hi"), word("there", 0, "there."), word("hello", 1, "Hello.")],
            )
        )

    frames = downstream.of(TranscriptionFrame)
    assert [(f.speaker, f.text) for f in frames] == [
        (TranscriptionSpeaker("0", 1), "0: Hi there."),
        (TranscriptionSpeaker("1", 2), "1: Hello."),
    ]
    assert all(f.user_id == "session-user" for f in frames)


@pytest.mark.asyncio
async def test_empty_finalize_response_finalizes_the_transcript_before_it(deepgram):
    """Deepgram's endpointing can send the transcript before it is asked to finalize.

    The finalize response then has no text. The transcript already pushed
    cannot be marked finalized any more, so the confirmation is pushed as a
    frame of its own.
    """
    stt = service()

    async with started(stt) as (_, downstream):
        await send(stt, audio(user_id="session-user"))
        connection = deepgram.connection
        await connection.receive(results("Hello there.", is_final=True))
        # The VAD stop asks Deepgram to finalize.
        await send(stt, VADUserStoppedSpeakingFrame())
        await connection.receive(results("", is_final=True, from_finalize=True))

    assert connection.finalizes == 1
    transcript, confirmation = downstream.of(TranscriptionFrame, TranscriptionFinalizedFrame)
    assert isinstance(transcript, TranscriptionFrame)
    assert (transcript.text, transcript.finalized) == ("Hello there.", False)
    assert isinstance(confirmation, TranscriptionFinalizedFrame)
    assert confirmation.user_id == "session-user"


@pytest.mark.asyncio
async def test_finalize_response_with_text_finalizes_its_own_transcript(deepgram):
    stt = service()

    async with started(stt) as (_, downstream):
        await send(stt, VADUserStoppedSpeakingFrame())
        await deepgram.connection.receive(
            results("Hello there.", is_final=True, from_finalize=True)
        )

    frames = downstream.of(TranscriptionFrame, TranscriptionFinalizedFrame)
    assert [(type(f), f.text, f.finalized) for f in frames] == [
        (TranscriptionFrame, "Hello there.", True)
    ]


@pytest.mark.asyncio
async def test_empty_finalize_response_nobody_asked_for_finalizes_nothing(deepgram):
    """A confirmation that arrives after the user spoke again belongs to no utterance."""
    stt = service()

    async with started(stt) as (_, downstream):
        await deepgram.connection.receive(results("", is_final=True, from_finalize=True))

    assert downstream.of(TranscriptionFrame, TranscriptionFinalizedFrame) == []


@pytest.mark.asyncio
async def test_final_result_is_not_split_without_diarization(deepgram):
    stt = service()

    async with started(stt) as (_, downstream):
        await deepgram.connection.receive(
            results(
                "Hi. Hello.",
                is_final=True,
                words=[word("hi", 0, "Hi."), word("hello", 1, "Hello.")],
            )
        )

    frames = downstream.of(TranscriptionFrame)
    assert [(f.speaker, f.text) for f in frames] == [(None, "Hi. Hello.")]


@pytest.mark.asyncio
async def test_speaker_format_is_not_sent_to_deepgram(deepgram):
    stt = service(settings=DeepgramSTTService.Settings(speaker_format="{speaker}: {text}"))

    async with started(stt):
        pass

    assert deepgram.connects[0]["model"] == "nova-3-general"
    assert "speaker_format" not in deepgram.connects[0]


@pytest.mark.asyncio
async def test_speaker_format_update_does_not_reconnect(deepgram):
    stt = service()
    Settings = DeepgramSTTService.Settings

    async with started(stt):
        await send(stt, STTUpdateSettingsFrame(delta=Settings(speaker_format="{speaker}: {text}")))
        assert stt.settings.speaker_format == "{speaker}: {text}"
        assert len(deepgram.connects) == 1

        await send(stt, STTUpdateSettingsFrame(delta=Settings(language="es")))
        assert len(deepgram.connects) == 2
        assert deepgram.connects[1]["language"] == "es"
