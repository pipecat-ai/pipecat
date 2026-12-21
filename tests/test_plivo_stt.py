#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for PlivoSTTService."""

import asyncio
import json
import time
from collections.abc import Iterator
from unittest.mock import AsyncMock
from urllib.parse import parse_qs, urlsplit

import pytest
from loguru import logger
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosedError, InvalidStatus
from websockets.frames import Close
from websockets.http11 import Response
from websockets.protocol import State

from pipecat import version as pipecat_version
from pipecat.frames.frames import (
    ErrorFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    STTUpdateSettingsFrame,
    TranscriptionFinalizedFrame,
    TranscriptionFrame,
    UserAudioRawFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker, WorkerParams
from pipecat.services.plivo.stt import PlivoSTTService, language_to_plivo_language
from pipecat.tests.utils import SleepFrame, WaitUntilFrame, run_test
from pipecat.transcriptions.language import Language
from pipecat.utils.asyncio.task_manager import TaskManager

AUDIO = b"\x01\x00" * 320
PARAMS = PipelineParams(audio_in_sample_rate=16000)
FIVE_LANGUAGES = [Language.EN, Language.HI, Language.TA, Language.TE, Language.KN]
FINALIZE = json.dumps({"type": "Finalize"})
CLOSE_STREAM = json.dumps({"type": "CloseStream"})


def _results(transcript: str, *, is_final: bool = True, **fields) -> dict:
    return {
        "type": "Results",
        "is_final": is_final,
        "channel": {"alternatives": [{"transcript": transcript, "confidence": 0.9}]},
        "metadata": {"request_id": "request-1"},
        **fields,
    }


class _FakeSocket:
    """A fake Realtime API connection.

    It answers a Finalize with a final transcript, and closes after a CloseStream.
    """

    def __init__(self, *messages: dict | str | Exception):
        self.state = State.OPEN
        self.sent: list[str | bytes] = []
        self.ping = AsyncMock()
        self.events: asyncio.Queue = asyncio.Queue()
        for message in messages:
            self.emit(message)

    def emit(self, message: dict | str | Exception | None):
        self.events.put_nowait(json.dumps(message) if isinstance(message, dict) else message)

    async def send(self, data: str | bytes):
        self.sent.append(data)
        if data == FINALIZE:
            self.emit(_results("hello there", from_finalize=True))
        elif data == CLOSE_STREAM:
            self.emit(None)

    async def close(self):
        self.state = State.CLOSED
        self.emit(None)

    async def __aiter__(self):
        while (message := await self.events.get()) is not None:
            if isinstance(message, Exception):
                self.state = State.CLOSED
                raise message
            yield message


class _Connects(list):
    """The connects made, as (uri, headers). ``outcomes`` are the next sockets or refusals."""

    outcomes: list


@pytest.fixture
def connects(monkeypatch) -> _Connects:
    calls = _Connects()
    calls.outcomes = []

    async def connect(uri, **kwargs):
        calls.append((uri, kwargs["additional_headers"]))
        outcome = calls.outcomes.pop(0) if calls.outcomes else _FakeSocket()
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", connect)
    return calls


@pytest.fixture
def logged() -> Iterator[list[str]]:
    lines: list[str] = []
    sink = logger.add(lines.append, level="TRACE")
    yield lines
    logger.remove(sink)


def _service(**kwargs) -> PlivoSTTService:
    kwargs.setdefault("reconnect_backoff_min_wait", 0)
    kwargs.setdefault("reconnect_backoff_max_wait", 0)
    return PlivoSTTService(auth_id="MA_TEST", auth_token="secret", **kwargs)


async def _run(service: PlivoSTTService, *frames, **kwargs) -> tuple[list, list]:
    return await run_test(service, frames_to_send=list(frames), pipeline_params=PARAMS, **kwargs)


def _query(connects: list, at: int = 0) -> dict[str, list[str]]:
    return parse_qs(urlsplit(connects[at][0]).query)


def _types(frames, *types: type) -> list:
    return [frame for frame in frames if isinstance(frame, types)]


def _errors(frames) -> list[str]:
    return [frame.error for frame in frames if isinstance(frame, ErrorFrame)]


def _refusal(status: int, **headers) -> InvalidStatus:
    return InvalidStatus(Response(status, "", Headers(headers), b"refused"))


@pytest.mark.asyncio
async def test_connect_sends_the_settings_and_basic_auth(connects):
    await _run(_service())

    uri, headers = connects[0]
    url = urlsplit(uri)
    assert (url.scheme, url.netloc) == ("wss", "api.plivo.com")
    assert url.path == "/v1/Account/MA_TEST/STT/Realtime/"
    assert _query(connects) == {
        "model": ["mayna-v1"],
        "language": ["en"],
        "encoding": ["linear16"],
        "sample_rate": ["16000"],
        "interim_results": ["true"],
        "punct_hold": ["0"],
    }
    assert headers["Authorization"].startswith("Basic ")
    assert headers["User-Agent"] == f"pipecat/{pipecat_version()}"


@pytest.mark.parametrize(
    "language,code",
    [(Language.HI, "hi"), (Language.HI_IN, "hi"), (Language.EN_IN, "en"), (Language.TA, "ta")],
)
def test_language_is_mapped_to_a_plivo_code(language, code):
    assert language_to_plivo_language(language) == code


@pytest.mark.asyncio
async def test_interim_and_final_results_become_transcription_frames(connects):
    connects.outcomes = [_FakeSocket(_results("hel", is_final=False), _results("hello"))]

    down, _ = await _run(_service())

    (interim,) = _types(down, InterimTranscriptionFrame)
    (final,) = _types(down, TranscriptionFrame)
    assert (interim.text, final.text, final.language) == ("hel", "hello", Language.EN)
    assert not final.finalized
    assert final.result["metadata"]["request_id"] == "request-1"


@pytest.mark.asyncio
async def test_a_language_list_is_sent_and_the_matched_language_comes_back(connects):
    alternative = {"transcript": "नमस्ते", "languages": ["hi", "en"]}
    connects.outcomes = [
        _FakeSocket(_results("", channel={"alternatives": [alternative]}), _results("hello"))
    ]
    service = _service(settings=PlivoSTTService.Settings(languages=[Language.EN, Language.HI_IN]))

    down, _ = await _run(service)

    query = _query(connects)
    assert (query["language"], query["languages"]) == (["multi"], ["en,hi"])
    assert [f.language for f in _types(down, TranscriptionFrame)] == [Language.HI, None]


@pytest.mark.parametrize(
    "message",
    [
        _results("  "),
        _results(" ", is_final=False),
        {"type": "Results", "is_final": True, "channel": {"alternatives": [None]}},
        {"type": "Results", "is_final": True},
        {"type": "Results", "channel": {"alternatives": []}},
        {"type": "SpeechStarted"},
        {},
    ],
)
@pytest.mark.asyncio
async def test_message_without_a_transcript_pushes_nothing(connects, message):
    connects.outcomes = [_FakeSocket(message)]

    down, up = await _run(_service())

    assert _types(down, InterimTranscriptionFrame, TranscriptionFrame) == []
    assert _errors(down + up) == []


@pytest.mark.asyncio
async def test_vad_stop_sends_finalize_and_the_reply_is_finalized(connects):
    socket = _FakeSocket()
    connects.outcomes = [socket]

    down, _ = await _run(
        _service(),
        InputAudioRawFrame(audio=AUDIO, sample_rate=16000, num_channels=1),
        VADUserStoppedSpeakingFrame(),
        SleepFrame(sleep=0.05),
    )

    (final,) = _types(down, TranscriptionFrame)
    assert final.text == "hello there"
    assert final.finalized
    assert socket.sent == [AUDIO, FINALIZE, CLOSE_STREAM]


@pytest.mark.asyncio
async def test_final_that_arrives_after_close_stream_is_pushed(connects):
    class _LateFinal(_FakeSocket):
        async def send(self, data):
            if data == CLOSE_STREAM:
                self.emit(_results("last words"))
            await super().send(data)

    connects.outcomes = [_LateFinal()]

    down, _ = await _run(_service())

    assert [f.text for f in _types(down, TranscriptionFrame)] == ["last words"]


@pytest.mark.asyncio
async def test_cancel_does_not_wait_for_the_last_transcripts(connects):
    class _NeverCloses(_FakeSocket):
        async def send(self, data):
            self.sent.append(data)

    socket = _NeverCloses()
    connects.outcomes = [socket]
    worker = PipelineWorker(Pipeline([_service()]), params=PARAMS, enable_rtvi=False)
    started = asyncio.Event()

    @worker.event_handler("on_pipeline_started")
    async def on_pipeline_started(worker, frame):
        started.set()

    run = asyncio.create_task(worker.run(WorkerParams(task_manager=TaskManager())))
    await asyncio.wait_for(started.wait(), 5)

    await worker.cancel()

    await asyncio.wait_for(run, timeout=0.5)
    assert socket.state is State.CLOSED


@pytest.mark.asyncio
async def test_punctuation_left_over_from_a_phrase_is_not_a_transcript(connects):
    connects.outcomes = [
        _FakeSocket(
            _results(".", from_finalize=True),
            _results(", so can you please"),
            _results(".net is down"),
        )
    ]

    down, _ = await _run(_service())

    assert [f.text for f in _types(down, TranscriptionFrame)] == [
        "so can you please",
        ".net is down",
    ]


@pytest.mark.asyncio
async def test_empty_finalize_reply_confirms_without_a_transcript(connects):
    class _EmptyReply(_FakeSocket):
        async def send(self, data):
            self.sent.append(data)
            if data == FINALIZE:
                self.emit(_results("", from_finalize=True))
            elif data == CLOSE_STREAM:
                self.emit(None)

    connects.outcomes = [_EmptyReply()]

    down, _ = await _run(_service(), VADUserStoppedSpeakingFrame(), SleepFrame(sleep=0.05))

    assert len(_types(down, TranscriptionFinalizedFrame)) == 1
    assert _types(down, TranscriptionFrame) == []


@pytest.mark.asyncio
async def test_keepalive_is_a_message_not_silent_audio(connects):
    socket = _FakeSocket()
    connects.outcomes = [socket]
    service = _service(keepalive_timeout=0.02, keepalive_interval=0.01)

    await _run(service, WaitUntilFrame(lambda: len(socket.sent) > 0))

    assert socket.sent[0] == json.dumps({"type": "KeepAlive"})


@pytest.mark.parametrize(
    "status,usable",
    [(400, False), (401, False), (402, False), (408, True), (429, True), (503, True)],
)
@pytest.mark.asyncio
async def test_refused_handshake_is_permanent_unless_a_retry_can_work(connects, status, usable):
    connects.outcomes = [_refusal(status)]
    service = _service()

    down, up = await _run(service)

    assert service.is_usable is usable
    assert "refused" in _errors(down + up)[0]


@pytest.mark.parametrize("code,reconnects", [(1008, 0), (1011, 1), (1012, 1), (1013, 1)])
@pytest.mark.asyncio
async def test_receive_loop_reconnects_unless_the_close_is_1008(connects, code, reconnects):
    connects.outcomes = [_FakeSocket(ConnectionClosedError(Close(code, ""), None))]
    service = _service()

    await _run(service, SleepFrame(sleep=0.1))

    assert len(connects) == 1 + reconnects
    assert service.is_usable is bool(reconnects)


@pytest.mark.asyncio
async def test_a_bad_message_does_not_end_the_connection(connects):
    connects.outcomes = [_FakeSocket("not json", "[]", "null", _results("after"))]

    down, _ = await _run(_service())

    assert [f.text for f in _types(down, TranscriptionFrame)] == ["after"]
    assert len(connects) == 1


@pytest.mark.asyncio
async def test_server_error_is_reported(connects):
    error = {"type": "error", "code": "invalid_request", "message": "bad audio"}
    connects.outcomes = [_FakeSocket(error)]

    down, up = await _run(_service())

    assert _errors(down + up) == ["Plivo error invalid_request: bad audio"]


@pytest.mark.asyncio
async def test_settings_update_reconnects_with_the_new_settings(connects):
    delta = PlivoSTTService.Settings(language=Language.HI, endpointing=300)

    await _run(
        _service(), STTUpdateSettingsFrame(delta=delta), WaitUntilFrame(lambda: len(connects) == 2)
    )

    query = _query(connects, 1)
    assert (query["language"], query["endpointing"]) == (["hi"], ["300"])


@pytest.mark.asyncio
async def test_transcripts_are_not_logged(connects, logged):
    connects.outcomes = [
        _FakeSocket(_results("private words", is_final=False), _results("private words"))
    ]

    await _run(_service())

    # The pipeline's own trace logs a frame with its text.
    assert "private words" not in "".join(line for line in logged if "services.plivo" in line)


@pytest.mark.asyncio
async def test_keyterms_are_sent(connects):
    service = _service(settings=PlivoSTTService.Settings(keyterms=["Siobhan", "Koramangala"]))

    await _run(service)

    assert _query(connects)["keyterm"] == ["Siobhan,Koramangala"]


@pytest.mark.asyncio
async def test_a_language_list_sends_each_code_once_and_up_to_four(connects):
    english = [Language.EN, Language.EN_US, Language.EN_IN]

    await _run(_service(settings=PlivoSTTService.Settings(languages=english)))

    assert _query(connects)["languages"] == ["en"]
    with pytest.raises(ValueError, match="up to 4"):
        _service(settings=PlivoSTTService.Settings(languages=FIVE_LANGUAGES))


@pytest.mark.asyncio
async def test_a_bad_language_update_is_refused_and_the_old_settings_stay(connects):
    delta = PlivoSTTService.Settings(language=Language.HI, languages=FIVE_LANGUAGES)

    down, up = await _run(_service(), STTUpdateSettingsFrame(delta=delta), SleepFrame(sleep=0.1))

    assert len(connects) == 1
    assert _query(connects)["language"] == ["en"]
    assert "up to 4" in _errors(down + up)[0]


@pytest.mark.asyncio
async def test_audio_and_finalize_sent_while_reconnecting_go_to_the_new_connection(connects):
    socket = _FakeSocket()
    connects.outcomes = [_FakeSocket(ConnectionClosedError(Close(1011, ""), None)), _refusal(503)]
    connects.outcomes.append(socket)
    service = _service(reconnect_backoff_min_wait=0.2, reconnect_backoff_max_wait=0.2)
    next_turn = b"\x02\x00" * 320

    down, _ = await _run(
        service,
        SleepFrame(sleep=0.05),
        UserAudioRawFrame(user_id="alice", audio=AUDIO, sample_rate=16000, num_channels=1),
        VADUserStoppedSpeakingFrame(),
        UserAudioRawFrame(user_id="alice", audio=next_turn, sample_rate=16000, num_channels=1),
        VADUserStoppedSpeakingFrame(),
        UserAudioRawFrame(user_id="alice", audio=AUDIO, sample_rate=16000, num_channels=1),
        WaitUntilFrame(lambda: FINALIZE in socket.sent),
        SleepFrame(sleep=0.05),
    )

    # The last turn's Finalize, after its audio; the server's endpointing ends the one before.
    assert socket.sent == [AUDIO, next_turn, FINALIZE, AUDIO, CLOSE_STREAM]
    (final,) = _types(down, TranscriptionFrame)
    assert (final.text, final.finalized, final.user_id) == ("hello there", True, "alice")


@pytest.mark.asyncio
async def test_idle_settings_update_does_not_wait_for_the_old_connection(connects):
    class _NeverCloses(_FakeSocket):
        async def send(self, data):
            self.sent.append(data)

    connects.outcomes = [_NeverCloses()]
    delta = PlivoSTTService.Settings(language=Language.HI)
    start = time.monotonic()

    await _run(
        _service(), STTUpdateSettingsFrame(delta=delta), WaitUntilFrame(lambda: len(connects) == 2)
    )

    assert time.monotonic() - start < 0.5


@pytest.mark.asyncio
async def test_transcripts_keep_the_language_of_their_connection_after_an_update(connects):
    class _AnswersAudio(_FakeSocket):
        async def send(self, data):
            if data == AUDIO:
                self.emit(_results("hello"))
            await super().send(data)

    connects.outcomes = [_AnswersAudio()]
    delta = PlivoSTTService.Settings(language=Language.HI)

    down, _ = await _run(
        _service(),
        VADUserStartedSpeakingFrame(),
        SleepFrame(sleep=0.05),
        STTUpdateSettingsFrame(delta=delta),
        SleepFrame(sleep=0.05),
        InputAudioRawFrame(audio=AUDIO, sample_rate=16000, num_channels=1),
        VADUserStoppedSpeakingFrame(),
        SleepFrame(sleep=0.05),
        UserStoppedSpeakingFrame(),
        WaitUntilFrame(lambda: len(connects) == 2),
    )

    assert [f.language for f in _types(down, TranscriptionFrame)] == [Language.EN, Language.EN]
    assert _query(connects, 1)["language"] == ["hi"]
