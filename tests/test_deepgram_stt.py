#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import io
import json
from unittest.mock import AsyncMock, MagicMock
from urllib.parse import parse_qsl, urlsplit

import pytest
from loguru import logger
from websockets.asyncio.server import serve
from websockets.protocol import State

from pipecat.frames.frames import (
    InputAudioRawFrame,
    TranscriptionFrame,
    TranscriptionSpeaker,
    VADUserStoppedSpeakingFrame,
)
from pipecat.services.deepgram.stt import USER_AGENT, DeepgramSTTService, _websocket_base_url
from pipecat.services.whisper.utils import extract_deepgram_probability
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup


@pytest.mark.parametrize(
    "base_url,expected",
    [
        ("wss://mydeepgram.com", "wss://mydeepgram.com"),
        ("https://mydeepgram.com", "wss://mydeepgram.com"),
        ("ws://mydeepgram.com", "ws://mydeepgram.com"),
        ("http://mydeepgram.com", "ws://mydeepgram.com"),
        ("mydeepgram.com", "wss://mydeepgram.com"),
        ("http://localhost:8080/", "ws://localhost:8080"),
        ("https://proxy.example.com/deepgram", "wss://proxy.example.com/deepgram"),
    ],
)
def test_websocket_base_url(base_url, expected):
    assert _websocket_base_url(base_url) == expected


def test_websocket_base_url_unknown_scheme_warns():
    sink = io.StringIO()
    handler_id = logger.add(sink, format="{message}")
    try:
        assert _websocket_base_url("ftp://mydeepgram.com") == "wss://mydeepgram.com"
        assert "Unrecognized scheme" in sink.getvalue()
    finally:
        logger.remove(handler_id)


def test_service_connects_to_listen_under_base_url():
    assert DeepgramSTTService(api_key="k")._url == "wss://api.deepgram.com/v1/listen"
    service = DeepgramSTTService(api_key="k", base_url="http://localhost:8080")
    assert service._url == "ws://localhost:8080/v1/listen"


def test_query_params_encode_settings_for_deepgram():
    service = DeepgramSTTService(
        api_key="k",
        sample_rate=16000,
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
    service._sample_rate = 16000

    params = service._query_params()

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


@pytest.mark.asyncio
async def test_run_stt_send_failure_is_logged_not_raised():
    service = DeepgramSTTService(api_key="k")
    websocket = MagicMock(state=State.OPEN)
    websocket.send = AsyncMock(side_effect=Exception("websocket closed"))
    service._websocket = websocket

    sink = io.StringIO()
    handler_id = logger.add(sink, format="{message}")
    try:
        async for _ in service.run_stt(b"\x00" * 160):
            pass
        assert "send failed" in sink.getvalue()
    finally:
        logger.remove(handler_id)


@pytest.mark.asyncio
async def test_keepalive_sends_deepgram_keepalive_message():
    service = DeepgramSTTService(api_key="k")
    websocket = MagicMock(state=State.OPEN)
    websocket.send = AsyncMock()
    service._websocket = websocket

    await service._send_keepalive(b"\x00" * 3200)

    websocket.send.assert_awaited_once_with(json.dumps({"type": "KeepAlive"}))


class _FakeDeepgram:
    """A local stand-in for Deepgram's ``/v1/listen`` WebSocket API."""

    def __init__(self):
        self.paths: list[str] = []
        self.headers: list = []
        self.control: list[dict] = []
        self.audio_chunks = 0

    async def handle(self, websocket):
        self.paths.append(websocket.request.path)
        self.headers.append(websocket.request.headers)
        async for message in websocket:
            if isinstance(message, bytes):
                self.audio_chunks += 1
                if self.audio_chunks == 5:
                    await websocket.send(json.dumps(_results_message("hello", is_final=True)))
                continue
            data = json.loads(message)
            self.control.append(data)
            if data["type"] == "Finalize":
                await websocket.send(
                    json.dumps(_results_message("world", is_final=True, from_finalize=True))
                )


@pytest.mark.asyncio
async def test_transcribes_against_a_deepgram_websocket():
    server = _FakeDeepgram()
    frames = []
    for i in range(10):
        frames.append(
            InputAudioRawFrame(audio=b"\x00\x00" * 320, sample_rate=16000, num_channels=1)
        )
        frames.append(SleepFrame(sleep=0.02))
    frames.append(VADUserStoppedSpeakingFrame())
    frames.append(SleepFrame(sleep=0.2))

    async with serve(server.handle, "127.0.0.1", 0) as s:
        service = DeepgramSTTService(
            api_key="test-key", base_url=f"ws://127.0.0.1:{s.sockets[0].getsockname()[1]}"
        )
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

    from pipecat.frames.frames import ErrorFrame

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

    assert handshakes == 4
    assert not service.is_usable
    assert any(isinstance(f, ErrorFrame) and "4 times in a row" in f.error for f in up)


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
async def test_final_transcript_emits_usage_before_transcription_frame(monkeypatch):
    from pipecat.frames.frames import InterimTranscriptionFrame, MetricsFrame, TranscriptionFrame
    from pipecat.metrics.metrics import STTUsageMetricsData

    service = DeepgramSTTService(api_key="test-key")
    service._setup = frame_processor_setup(TaskManager(), enable_usage_metrics=True)
    pushed_frames = []

    async def fake_push_frame(frame, direction=None):
        pushed_frames.append(frame)

    monkeypatch.setattr(service, "push_frame", fake_push_frame)

    # Simulate audio previously submitted to the service.
    service._stt_usage_pending_seconds = 1.25

    # Interim results must not emit usage.
    await service._on_message(_results_message("hello", is_final=False))
    assert [type(f) for f in pushed_frames] == [InterimTranscriptionFrame]

    # A final transcript emits usage before the TranscriptionFrame so tracing
    # can attach it to the span the frame closes.
    await service._on_message(_results_message("hello world", is_final=True))

    frame_types = [type(f) for f in pushed_frames]
    assert frame_types == [InterimTranscriptionFrame, MetricsFrame, TranscriptionFrame]

    data = pushed_frames[1].data[0]
    assert isinstance(data, STTUsageMetricsData)
    assert data.value.audio_seconds == 1.25
    assert service._stt_usage_pending_seconds == 0.0


def _word(word: str, speaker: int, punctuated: str | None = None) -> dict:
    return {
        "word": word,
        "punctuated_word": punctuated or word,
        "start": 0.0,
        "end": 0.1,
        "confidence": 0.9,
        "speaker": speaker,
    }


async def _final_transcription_frames(service: DeepgramSTTService, message) -> list:
    from pipecat.frames.frames import TranscriptionFrame

    pushed = []

    async def fake_push_frame(frame, direction=None):
        pushed.append(frame)

    service.push_frame = fake_push_frame
    await service._on_message(message)
    return [f for f in pushed if isinstance(f, TranscriptionFrame)]


@pytest.mark.asyncio
async def test_diarized_final_result_emits_one_frame_per_speaker_run():
    service = DeepgramSTTService(
        api_key="test-key",
        settings=DeepgramSTTService.Settings(diarize=True, speaker_format="{speaker}: {text}"),
    )
    service._user_id = "session-user"
    message = _results_message(
        "Hi there. Hello.",
        is_final=True,
        words=[_word("hi", 0, "Hi"), _word("there", 0, "there."), _word("hello", 1, "Hello.")],
    )

    frames = await _final_transcription_frames(service, message)

    assert [(f.speaker, f.text) for f in frames] == [
        (TranscriptionSpeaker("0", 1), "0: Hi there."),
        (TranscriptionSpeaker("1", 2), "1: Hello."),
    ]
    assert all(f.user_id == "session-user" for f in frames)


async def _frames_pushed_below_the_stt_service(monkeypatch) -> list:
    """Capture frames below STTService.push_frame, so its finalize handling still runs."""
    from pipecat.services.ai_service import AIService

    pushed: list = []

    async def fake_push_frame(self, frame, direction=None):
        pushed.append(frame)

    monkeypatch.setattr(AIService, "push_frame", fake_push_frame)
    return pushed


@pytest.mark.asyncio
async def test_empty_finalize_response_finalizes_the_transcript_before_it(monkeypatch):
    """Deepgram's endpointing can send the transcript before it is asked to finalize.

    The finalize response then has no text. The transcript already pushed
    cannot be marked finalized any more, so the confirmation is pushed as a
    frame of its own.
    """
    from pipecat.frames.frames import TranscriptionFinalizedFrame

    pushed = await _frames_pushed_below_the_stt_service(monkeypatch)
    service = DeepgramSTTService(api_key="test-key")
    service._user_id = "session-user"

    await service._on_message(_results_message("Hello there.", is_final=True))
    # The VAD stop asks Deepgram to finalize.
    service.request_finalize()
    await service._on_message(_results_message("", is_final=True, from_finalize=True))

    transcript, confirmation = pushed
    assert (transcript.text, transcript.finalized) == ("Hello there.", False)
    assert isinstance(confirmation, TranscriptionFinalizedFrame)
    assert confirmation.user_id == "session-user"


@pytest.mark.asyncio
async def test_finalize_response_with_text_finalizes_its_own_transcript(monkeypatch):
    from pipecat.frames.frames import TranscriptionFrame

    pushed = await _frames_pushed_below_the_stt_service(monkeypatch)
    service = DeepgramSTTService(api_key="test-key")

    service.request_finalize()
    await service._on_message(_results_message("Hello there.", is_final=True, from_finalize=True))

    assert [(type(f), f.text, f.finalized) for f in pushed] == [
        (TranscriptionFrame, "Hello there.", True)
    ]


@pytest.mark.asyncio
async def test_empty_finalize_response_nobody_asked_for_finalizes_nothing(monkeypatch):
    """A confirmation that arrives after the user spoke again belongs to no utterance."""
    pushed = await _frames_pushed_below_the_stt_service(monkeypatch)
    service = DeepgramSTTService(api_key="test-key")

    await service._on_message(_results_message("", is_final=True, from_finalize=True))

    assert pushed == []


@pytest.mark.asyncio
async def test_final_result_is_not_split_without_diarization():
    service = DeepgramSTTService(api_key="test-key")
    message = _results_message(
        "Hi. Hello.", is_final=True, words=[_word("hi", 0, "Hi."), _word("hello", 1, "Hello.")]
    )

    frames = await _final_transcription_frames(service, message)

    assert [(f.speaker, f.text) for f in frames] == [(None, "Hi. Hello.")]


def test_speaker_format_is_not_sent_to_deepgram():
    service = DeepgramSTTService(
        api_key="test-key", settings=DeepgramSTTService.Settings(speaker_format="{speaker}: {text}")
    )

    assert "speaker_format" not in dict(service._query_params())


@pytest.mark.asyncio
async def test_speaker_format_update_does_not_reconnect():
    service = DeepgramSTTService(api_key="test-key")
    service._request_reconnect = AsyncMock()

    changed = await service._update_settings(
        DeepgramSTTService.Settings(speaker_format="{speaker}: {text}")
    )

    assert "speaker_format" in changed
    service._request_reconnect.assert_not_awaited()
