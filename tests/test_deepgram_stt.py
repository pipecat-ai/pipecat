#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Deepgram STT service tests against a local stand-in for Deepgram's WebSocket API."""

import asyncio
import io
import itertools
import json
import time
from collections.abc import Callable
from contextlib import asynccontextmanager, contextmanager
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import parse_qsl, urlsplit

import pytest
from loguru import logger
from websockets.asyncio.server import serve
from websockets.protocol import State

from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    MetricsFrame,
    StartFrame,
    STTUpdateSettingsFrame,
    TranscriptionFinalizedFrame,
    TranscriptionFrame,
    TranscriptionSpeaker,
    UserAudioRawFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import STTUsageMetricsData
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.deepgram.stt import USER_AGENT, DeepgramSTTService
from pipecat.services.whisper.utils import extract_deepgram_probability
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup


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


class FakeDeepgram:
    """A local stand-in for Deepgram's ``/v1/listen`` WebSocket API.

    Records each connection's request and what the service sends on it, and
    sends the service the messages the test gives it.
    """

    def __init__(self):
        self.url = ""
        self.paths: list[str] = []
        self.headers: list = []
        self.connections: list = []
        self.control: list[dict] = []
        self.audio_chunks = 0

    @property
    def queries(self) -> list[dict]:
        """Each connection's query parameters."""
        return [dict(parse_qsl(urlsplit(path).query)) for path in self.paths]

    @asynccontextmanager
    async def serving(self):
        async with serve(self.handle, "127.0.0.1", 0, process_request=self.record) as server:
            self.url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            yield self

    def record(self, connection, request):
        self.paths.append(request.path)
        self.headers.append(request.headers)

    async def handle(self, websocket):
        self.connections.append(websocket)
        async for message in websocket:
            if isinstance(message, bytes):
                self.audio_chunks += 1
                await self.on_audio(websocket)
                continue
            data = json.loads(message)
            self.control.append(data)
            await self.on_control(websocket, data)

    async def on_audio(self, websocket):
        """Called for each audio chunk the service sends."""

    async def on_control(self, websocket, data: dict):
        """Called for each control message the service sends."""

    async def send(self, message: dict):
        """Send a message to the service on its latest connection."""
        await eventually(lambda: self.connections)
        await self.connections[-1].send(json.dumps(message))


def service(server: FakeDeepgram, **kwargs) -> DeepgramSTTService:
    return DeepgramSTTService(api_key="test-key", sample_rate=16000, base_url=server.url, **kwargs)


async def connected_url(base_url: str) -> str:
    """Run a service with ``base_url`` and return the URL it connects to, without the query."""
    uris = []

    async def refuse(uri, **kwargs):
        uris.append(uri)
        raise ConnectionRefusedError("nothing is listening")

    with patch("pipecat.services.websocket_service.websocket_connect", refuse):
        stt = DeepgramSTTService(api_key="k", sample_rate=16000, base_url=base_url)
        await run_test(stt, frames_to_send=[], expected_up_frames=None)
    return uris[0].split("?")[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "base_url,expected",
    [
        ("", "wss://api.deepgram.com/v1/listen"),
        ("wss://mydeepgram.com", "wss://mydeepgram.com/v1/listen"),
        ("https://mydeepgram.com", "wss://mydeepgram.com/v1/listen"),
        ("ws://mydeepgram.com", "ws://mydeepgram.com/v1/listen"),
        ("http://mydeepgram.com", "ws://mydeepgram.com/v1/listen"),
        ("mydeepgram.com", "wss://mydeepgram.com/v1/listen"),
        ("http://localhost:8080/", "ws://localhost:8080/v1/listen"),
        ("https://proxy.example.com/deepgram", "wss://proxy.example.com/deepgram/v1/listen"),
    ],
)
async def test_connects_to_listen_under_the_base_url(base_url, expected):
    assert await connected_url(base_url) == expected


@pytest.mark.asyncio
async def test_base_url_with_an_unknown_scheme_warns_and_uses_wss():
    with captured_logs() as logs:
        url = await connected_url("ftp://mydeepgram.com")

    assert url == "wss://mydeepgram.com/v1/listen"
    assert "Unrecognized scheme" in logs.getvalue()


@pytest.mark.asyncio
async def test_connects_with_the_settings_as_query_parameters():
    async with FakeDeepgram().serving() as server:
        stt = service(
            server,
            tag="billing",
            mip_opt_out=True,
            addons={"vad_events": True},
            settings=DeepgramSTTService.Settings(
                keyterm=["Pipecat", "Deepgram"],
                endpointing=False,
                utterance_end_ms=1000,
                extra={"filler_words": True},
            ),
        )
        await run_test(stt, frames_to_send=[])

    params = parse_qsl(urlsplit(server.paths[0]).query)
    assert params.count(("keyterm", "Pipecat")) == 1
    assert params.count(("keyterm", "Deepgram")) == 1
    query = dict(params)
    assert query["model"] == "nova-3-general"
    assert query["language"] == "en"
    assert query["endpointing"] == "false"
    assert query["utterance_end_ms"] == "1000"
    assert query["interim_results"] == "true"
    assert query["encoding"] == "linear16"
    assert query["channels"] == "1"
    assert query["multichannel"] == "false"
    assert query["sample_rate"] == "16000"
    assert query["tag"] == "billing"
    assert query["mip_opt_out"] == "true"
    assert query["filler_words"] == "true"
    assert query["vad_events"] == "true"
    # None leaves a setting out.
    assert "keywords" not in query
    assert "redact" not in query


@pytest.mark.asyncio
async def test_run_stt_skips_send_when_not_connected():
    service = DeepgramSTTService(api_key="k")

    async for frame in service.run_stt(b"\x00" * 160):
        assert frame is None


class _SocketThatCannotSend:
    """An open connection whose sends fail."""

    state = State.OPEN
    response = None

    async def send(self, message):
        raise ConnectionError("websocket closed")

    async def close(self):
        pass

    def __aiter__(self):
        return self

    async def __anext__(self):
        await asyncio.Event().wait()


@pytest.mark.asyncio
async def test_a_failed_audio_send_is_logged_not_raised():
    async def connect(uri, **kwargs):
        return _SocketThatCannotSend()

    with (
        patch("pipecat.services.websocket_service.websocket_connect", connect),
        captured_logs() as logs,
    ):
        stt = DeepgramSTTService(api_key="k", sample_rate=16000)
        await run_test(stt, frames_to_send=[audio()], expected_up_frames=None)

    assert "send failed" in logs.getvalue()


@pytest.mark.asyncio
async def test_an_idle_connection_gets_deepgram_keepalive_messages(monkeypatch):
    # Each reading of the keepalive clock is 10 s after the one before, so the
    # connection is idle at the first check.
    clock = SimpleNamespace(monotonic=itertools.count(0, 10).__next__, time=time.time)
    monkeypatch.setattr("pipecat.services.stt_service.time", clock)

    async with FakeDeepgram().serving() as server, started(service(server)):
        await eventually(lambda: {"type": "KeepAlive"} in server.control, timeout=3)

    # The KeepAlive message takes the place of silent audio, which would be billed.
    assert server.audio_chunks == 0


class _TranscribingDeepgram(FakeDeepgram):
    """Transcribes the fifth audio chunk, and answers a Finalize with the rest."""

    async def on_audio(self, websocket):
        if self.audio_chunks == 5:
            await websocket.send(json.dumps(_results_message("hello", is_final=True)))

    async def on_control(self, websocket, data: dict):
        if data["type"] == "Finalize":
            await websocket.send(
                json.dumps(_results_message("world", is_final=True, from_finalize=True))
            )


@pytest.mark.asyncio
async def test_transcribes_against_a_deepgram_websocket():
    frames = []
    for i in range(10):
        frames.append(
            InputAudioRawFrame(audio=b"\x00\x00" * 320, sample_rate=16000, num_channels=1)
        )
        frames.append(SleepFrame(sleep=0.02))
    frames.append(VADUserStoppedSpeakingFrame())
    frames.append(SleepFrame(sleep=0.2))

    async with _TranscribingDeepgram().serving() as server:
        service = DeepgramSTTService(api_key="test-key", base_url=server.url)
        down, _ = await run_test(service, frames_to_send=frames)
        await asyncio.sleep(0.1)

    path = urlsplit(server.paths[0])
    assert path.path == "/v1/listen"
    assert dict(parse_qsl(path.query))["model"] == "nova-3-general"
    assert server.headers[0]["Authorization"] == "Token test-key"
    assert server.headers[0].get_all("User-Agent") == [USER_AGENT]
    assert server.audio_chunks >= 5
    assert {"type": "Finalize"} in server.control
    assert {"type": "CloseStream"} in server.control

    transcripts = [f for f in down if isinstance(f, TranscriptionFrame)]
    assert [(f.text, f.finalized) for f in transcripts] == [("hello", False), ("world", True)]
    assert transcripts[0].result["metadata"]["request_id"] == "req-123"
    assert extract_deepgram_probability(transcripts[0]) == 0.99


def test_extract_deepgram_probability_averages_words_without_alternative_confidence():
    result = _results_message("hi there", is_final=True, words=[_word("hi", 0), _word("there", 0)])
    del result["channel"]["alternatives"][0]["confidence"]
    result["channel"]["alternatives"][0]["words"][1]["confidence"] = 0.5
    frame = TranscriptionFrame("hi there", "user", "now", result=result)

    assert extract_deepgram_probability(frame) == pytest.approx(0.7)
    assert extract_deepgram_probability(TranscriptionFrame("x", "user", "now")) is None


@pytest.mark.asyncio
async def test_gives_up_and_becomes_unusable_when_deepgram_keeps_refusing():
    """Giving up reaches the pipeline as a permanent error, so a ServiceSwitcher can fail over."""
    from http import HTTPStatus

    handshakes = 0

    async def refuse(connection, request):
        nonlocal handshakes
        handshakes += 1
        return connection.respond(HTTPStatus.SERVICE_UNAVAILABLE, "unavailable\n")

    frames = []
    for _ in range(25):
        frames.append(
            InputAudioRawFrame(audio=b"\x00\x00" * 320, sample_rate=16000, num_channels=1)
        )
        frames.append(SleepFrame(sleep=0.02))

    async with serve(lambda ws: None, "127.0.0.1", 0, process_request=refuse) as s:
        service = DeepgramSTTService(
            api_key="test-key",
            base_url=f"ws://127.0.0.1:{s.sockets[0].getsockname()[1]}",
            reconnect_backoff_min_wait=0.01,
            reconnect_backoff_max_wait=0.01,
        )
        _, up = await run_test(service, frames_to_send=frames, expected_up_frames=None)

    assert handshakes == 6
    assert not service.is_usable
    assert any(isinstance(f, ErrorFrame) and "6 times in a row" in f.error for f in up)


def _results_message(
    transcript: str, is_final: bool, words: list | None = None, from_finalize: bool = False
) -> dict:
    return {
        "type": "Results",
        "from_finalize": from_finalize,
        "channel_index": [0, 1],
        "duration": 1.2,
        "start": 0.0,
        "is_final": is_final,
        "speech_final": is_final,
        "channel": {
            "alternatives": [{"transcript": transcript, "confidence": 0.99, "words": words or []}]
        },
        "metadata": {
            "request_id": "req-123",
            "model_info": {"name": "n", "version": "v", "arch": "a"},
            "model_uuid": "u",
        },
    }


@pytest.mark.asyncio
async def test_final_transcript_emits_usage_before_transcription_frame():
    async with FakeDeepgram().serving() as server:
        stt = service(server)
        async with started(stt, enable_usage_metrics=True) as (_, downstream):
            await send(stt, audio(seconds=1.25))
            # Interim results don't emit usage.
            await server.send(_results_message("hello", is_final=False))
            # A final transcript emits usage before the TranscriptionFrame so
            # tracing can attach it to the span the frame closes.
            await server.send(_results_message("hello world", is_final=True))
            # The usage was reported, so the next final has none to report.
            await server.send(_results_message("again", is_final=True))
            await downstream.wait_for(TranscriptionFrame, count=2)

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


def _word(word: str, speaker: int, punctuated: str | None = None) -> dict:
    return {
        "word": word,
        "punctuated_word": punctuated or word,
        "start": 0.0,
        "end": 0.1,
        "confidence": 0.9,
        "speaker": speaker,
    }


@pytest.mark.asyncio
async def test_diarized_final_result_emits_one_frame_per_speaker_run():
    async with FakeDeepgram().serving() as server:
        stt = service(
            server,
            settings=DeepgramSTTService.Settings(diarize=True, speaker_format="{speaker}: {text}"),
        )
        async with started(stt) as (_, downstream):
            await send(stt, audio(user_id="session-user"))
            await server.send(
                _results_message(
                    "Hi there. Hello.",
                    is_final=True,
                    words=[
                        _word("hi", 0, "Hi"),
                        _word("there", 0, "there."),
                        _word("hello", 1, "Hello."),
                    ],
                )
            )
            frames = await downstream.wait_for(TranscriptionFrame, count=2)

    assert [(f.speaker, f.text) for f in frames] == [
        (TranscriptionSpeaker("0", 1), "0: Hi there."),
        (TranscriptionSpeaker("1", 2), "1: Hello."),
    ]
    assert all(f.user_id == "session-user" for f in frames)


@pytest.mark.asyncio
async def test_empty_finalize_response_finalizes_the_transcript_before_it():
    """Deepgram's endpointing can send the transcript before it is asked to finalize.

    The finalize response then has no text. The transcript already pushed
    cannot be marked finalized any more, so the confirmation is pushed as a
    frame of its own.
    """
    async with FakeDeepgram().serving() as server:
        stt = service(server)
        async with started(stt) as (_, downstream):
            await send(stt, audio(user_id="session-user"))
            await server.send(_results_message("Hello there.", is_final=True))
            await downstream.wait_for(TranscriptionFrame)
            # The VAD stop asks Deepgram to finalize.
            await send(stt, VADUserStoppedSpeakingFrame())
            await eventually(lambda: {"type": "Finalize"} in server.control)
            await server.send(_results_message("", is_final=True, from_finalize=True))
            await downstream.wait_for(TranscriptionFinalizedFrame)

    transcript, confirmation = downstream.of(TranscriptionFrame, TranscriptionFinalizedFrame)
    assert isinstance(transcript, TranscriptionFrame)
    assert (transcript.text, transcript.finalized) == ("Hello there.", False)
    assert isinstance(confirmation, TranscriptionFinalizedFrame)
    assert confirmation.user_id == "session-user"


@pytest.mark.asyncio
async def test_finalize_response_with_text_finalizes_its_own_transcript():
    async with FakeDeepgram().serving() as server:
        stt = service(server)
        async with started(stt) as (_, downstream):
            await send(stt, VADUserStoppedSpeakingFrame())
            await eventually(lambda: {"type": "Finalize"} in server.control)
            await server.send(_results_message("Hello there.", is_final=True, from_finalize=True))
            await downstream.wait_for(TranscriptionFrame)

    frames = downstream.of(TranscriptionFrame, TranscriptionFinalizedFrame)
    assert [(type(f), f.text, f.finalized) for f in frames] == [
        (TranscriptionFrame, "Hello there.", True)
    ]


@pytest.mark.asyncio
async def test_empty_finalize_response_nobody_asked_for_finalizes_nothing():
    """A confirmation that arrives after the user spoke again belongs to no utterance."""
    async with FakeDeepgram().serving() as server:
        stt = service(server)
        async with started(stt) as (_, downstream):
            await server.send(_results_message("", is_final=True, from_finalize=True))
            # A later transcript, so the confirmation has been handled by the time it arrives.
            await server.send(_results_message("Later.", is_final=True))
            await downstream.wait_for(TranscriptionFrame)

    frames = downstream.of(TranscriptionFrame, TranscriptionFinalizedFrame)
    assert [(type(f), f.text, f.finalized) for f in frames] == [
        (TranscriptionFrame, "Later.", False)
    ]


@pytest.mark.asyncio
async def test_final_result_is_not_split_without_diarization():
    async with FakeDeepgram().serving() as server:
        stt = service(server)
        async with started(stt) as (_, downstream):
            await server.send(
                _results_message(
                    "Hi. Hello.",
                    is_final=True,
                    words=[_word("hi", 0, "Hi."), _word("hello", 1, "Hello.")],
                )
            )
            frames = await downstream.wait_for(TranscriptionFrame)

    assert [(f.speaker, f.text) for f in frames] == [(None, "Hi. Hello.")]


@pytest.mark.asyncio
async def test_speaker_format_is_not_sent_to_deepgram():
    async with FakeDeepgram().serving() as server:
        stt = service(
            server, settings=DeepgramSTTService.Settings(speaker_format="{speaker}: {text}")
        )
        await run_test(stt, frames_to_send=[])

    assert server.queries[0]["model"] == "nova-3-general"
    assert "speaker_format" not in server.queries[0]


@pytest.mark.asyncio
async def test_speaker_format_update_does_not_reconnect():
    Settings = DeepgramSTTService.Settings

    async with FakeDeepgram().serving() as server:
        stt = service(server)
        async with started(stt):
            await send(
                stt, STTUpdateSettingsFrame(delta=Settings(speaker_format="{speaker}: {text}"))
            )
            assert stt.settings.speaker_format == "{speaker}: {text}"

            # A connection setting reconnects, and is the only reconnect.
            await send(stt, STTUpdateSettingsFrame(delta=Settings(language="es")))
            await eventually(lambda: len(server.paths) >= 2)
            await asyncio.sleep(0.1)

    assert len(server.queries) == 2
    assert server.queries[1]["language"] == "es"


class _ConfiguringDeepgram(FakeDeepgram):
    def __init__(self, *replies: dict):
        super().__init__()
        self.replies = list(replies)
        self.release = asyncio.Event()
        self.release.set()

    @property
    def configures(self) -> list[dict]:
        return [c for c in self.control if c["type"] == "Configure"]

    async def on_control(self, websocket, data: dict):
        if data["type"] == "Configure":
            await self.release.wait()
            reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
            await websocket.send(json.dumps(reply))


_CONFIGURE_SUCCESS = {"type": "ConfigureSuccess", "request_id": "req-123"}


def _configure_failure(code: str) -> dict:
    return {"type": "ConfigureFailure", "request_id": "req-123", "code": code, "description": "no"}


@pytest.mark.asyncio
async def test_keyterm_update_on_nova_3_sends_configure_without_reconnecting():
    Settings = DeepgramSTTService.Settings

    async with _ConfiguringDeepgram(_CONFIGURE_SUCCESS).serving() as server:
        stt = service(server)
        async with started(stt):
            await send(stt, STTUpdateSettingsFrame(delta=Settings(keyterm=["Pipecat"])))
            await eventually(lambda: server.configures)
            await asyncio.sleep(0.05)
            assert len(server.paths) == 1

            await send(stt, STTUpdateSettingsFrame(delta=Settings(language="es")))
            await eventually(lambda: len(server.paths) >= 2)

    assert server.configures == [{"type": "Configure", "keyterms": ["Pipecat"]}]
    assert server.queries[1]["keyterm"] == "Pipecat"


@pytest.mark.asyncio
async def test_rejected_keyterm_configure_restores_the_previous_keyterms():
    Settings = DeepgramSTTService.Settings
    server = _ConfiguringDeepgram(_configure_failure("CONFIGURE_KEYTERM_LIMIT_EXCEEDED"))

    async with server.serving():
        stt = service(server, settings=Settings(keyterm=["Old"]))
        async with started(stt) as (upstream, _):
            await send(stt, STTUpdateSettingsFrame(delta=Settings(keyterm=["New"])))
            errors = await upstream.wait_for(ErrorFrame)
            assert stt.settings.keyterm == ["Old"]

            await send(stt, STTUpdateSettingsFrame(delta=Settings(language="es")))
            await eventually(lambda: len(server.paths) >= 2)

    assert "CONFIGURE_KEYTERM_LIMIT_EXCEEDED" in errors[0].error
    assert server.queries[1]["keyterm"] == "Old"


@pytest.mark.asyncio
async def test_keyterm_updates_wait_for_the_configure_in_flight():
    Settings = DeepgramSTTService.Settings
    server = _ConfiguringDeepgram(_CONFIGURE_SUCCESS)
    server.release.clear()

    async with server.serving():
        stt = service(server)
        async with started(stt):
            for term in ("A", "B", "C"):
                await send(stt, STTUpdateSettingsFrame(delta=Settings(keyterm=[term])))
            await eventually(lambda: server.configures)
            await asyncio.sleep(0.05)
            assert len(server.configures) == 1

            server.release.set()
            await eventually(lambda: len(server.configures) == 2)

    assert [c["keyterms"] for c in server.configures] == [["A"], ["C"]]
    assert len(server.paths) == 1


@pytest.mark.asyncio
async def test_rejected_keyterm_configure_keeps_newer_keyterms_waiting_for_a_reconnect():
    Settings = DeepgramSTTService.Settings
    server = _ConfiguringDeepgram(_configure_failure("CONFIGURE_KEYTERM_LIMIT_EXCEEDED"))
    server.release.clear()

    async with server.serving():
        stt = service(server)
        async with started(stt) as (upstream, _):
            await send(stt, VADUserStartedSpeakingFrame())
            await send(stt, STTUpdateSettingsFrame(delta=Settings(keyterm=["A"])))
            await send(stt, STTUpdateSettingsFrame(delta=Settings(keyterm=["B"], endpointing=500)))
            await eventually(lambda: server.configures)
            server.release.set()
            await upstream.wait_for(ErrorFrame)
            assert stt.settings.keyterm == ["B"]


@pytest.mark.asyncio
async def test_rejected_keyterm_configure_sends_the_newer_queued_keyterms():
    Settings = DeepgramSTTService.Settings
    server = _ConfiguringDeepgram(
        _configure_failure("CONFIGURE_KEYTERM_LIMIT_EXCEEDED"), _CONFIGURE_SUCCESS
    )
    server.release.clear()

    async with server.serving():
        stt = service(server)
        async with started(stt):
            await send(stt, STTUpdateSettingsFrame(delta=Settings(keyterm=["A"])))
            await send(stt, STTUpdateSettingsFrame(delta=Settings(keyterm=["B"])))
            await eventually(lambda: server.configures)
            server.release.set()
            await eventually(lambda: len(server.configures) == 2)
            await asyncio.sleep(0.05)
            assert stt.settings.keyterm == ["B"]

    assert [c["keyterms"] for c in server.configures] == [["A"], ["B"]]


@pytest.mark.asyncio
async def test_unsupported_keyterm_configure_reconnects_to_apply_the_change():
    Settings = DeepgramSTTService.Settings
    server = _ConfiguringDeepgram(_configure_failure("CONFIGURE_KEYTERMS_NOT_SUPPORTED"))

    async with server.serving():
        stt = service(server)
        async with started(stt):
            await send(stt, STTUpdateSettingsFrame(delta=Settings(keyterm=["A"])))
            await eventually(lambda: len(server.paths) >= 2)

            await send(stt, STTUpdateSettingsFrame(delta=Settings(keyterm=["B"])))
            await eventually(lambda: len(server.paths) >= 3)

    assert len(server.configures) == 1
    assert server.queries[1]["keyterm"] == "A"
    assert server.queries[2]["keyterm"] == "B"
