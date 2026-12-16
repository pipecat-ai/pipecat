#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Which text Inworld TTS reports as spoken, against a local fake Inworld server.

The fake server answers each ``send_text`` the way it is told to: with audio
that has word timestamps, audio without them, no audio, or an error status. It
closes a context when asked to. The first tests check the ``TTSTextFrame``s that
come out: text is reported once when it was spoken, and not at all when it
produced no audio. The rest run the service ahead of an output transport that
plays audio in real time and the assistant aggregator, and check the assistant
messages that reach the LLM context, including when the user interrupts.
"""

import asyncio
import base64
import json
from dataclasses import dataclass, field
from unittest.mock import MagicMock

import pytest
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from pipecat.frames.frames import (
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    OutputAudioRawFrame,
    StartFrame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.services.inworld.tts import InworldHttpTTSService, InworldTTSService
from pipecat.services.tts_service import TextAggregationMode, TTSService
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import TransportParams

SENTENCE = "Your balance is forty two dollars."

AUDIO = base64.b64encode(b"\x00\x00" * 480).decode()


def _alignment(text: str, seconds: float = 0.6) -> dict:
    words = text.split()
    step = seconds / len(words)
    return {
        "wordAlignment": {
            "words": words,
            "wordStartTimeSeconds": [i * step for i in range(len(words))],
            "wordEndTimeSeconds": [(i + 0.9) * step for i in range(len(words))],
        }
    }


@dataclass
class _FakeInworld:
    # How to answer text: "timestamps", "audio" (no timestamps), "silent" or "error".
    reply: str
    # Audio per text, in 100 ms chunks; one 20 ms chunk when unset.
    audio_seconds: float | None = None
    # How long to wait before answering text.
    delay: float = 0.0
    messages: list[dict] = field(default_factory=list)

    def _chunks(self) -> list[str]:
        if self.audio_seconds is None:
            return [AUDIO]
        chunk = base64.b64encode(b"\x00\x00" * 2400).decode()
        return [chunk] * round(self.audio_seconds * 10)

    async def handle(self, websocket):
        try:
            async for raw in websocket:
                message = json.loads(raw)
                self.messages.append(message)
                await self._answer(websocket, message)
        except ConnectionClosed:
            pass

    async def _answer(self, websocket, message: dict):
        context_id = message.get("contextId")
        if "create" in message:
            await self._send(websocket, context_id, contextCreated={})
        elif "send_text" in message and message["send_text"]["text"].strip():
            text = message["send_text"]["text"]
            await asyncio.sleep(self.delay)
            if self.reply in ("timestamps", "audio"):
                for i, audio in enumerate(self._chunks()):
                    chunk = {"audioContent": audio}
                    if self.reply == "timestamps" and i == 0:
                        chunk["timestampInfo"] = _alignment(text, self.audio_seconds or 0.6)
                    await self._send(websocket, context_id, audioChunk=chunk)
            elif self.reply == "error":
                await self._send(websocket, context_id, status={"code": 3, "message": "rejected"})
        elif "flush_context" in message:
            await self._send(websocket, context_id, flushCompleted={})
        elif "close_context" in message:
            await self._send(websocket, context_id, contextClosed={})

    @staticmethod
    async def _send(websocket, context_id: str | None, **result):
        await websocket.send(json.dumps({"result": {"contextId": context_id, **result}}))


def _reply(*texts: str, end: bool = True) -> list:
    frames = [LLMFullResponseStartFrame(), *(LLMTextFrame(t) for t in texts)]
    if end:
        frames.append(LLMFullResponseEndFrame())
    return frames


def _record_force_completed(service: TTSService) -> list[Frame]:
    """Collect the frames the service's sequencer emits when it force-completes a context."""
    sequencer = service._aggregated_frame_sequencer
    force_complete = sequencer.force_complete
    emitted: list[Frame] = []

    def recording_force_complete(*args, **kwargs):
        frames = force_complete(*args, **kwargs)
        emitted.extend(frames)
        return frames

    sequencer.force_complete = recording_force_complete
    return emitted


async def _run_ws(reply: str, frames: list, **kwargs):
    server = _FakeInworld(reply=reply)
    async with serve(server.handle, "127.0.0.1", 0) as s:
        service = InworldTTSService(
            api_key="test-key", url=f"ws://127.0.0.1:{s.sockets[0].getsockname()[1]}", **kwargs
        )
        force_completed = _record_force_completed(service)
        down, _ = await run_test(service, frames_to_send=frames)
    return down, force_completed


def _text_frames(frames) -> list[TTSTextFrame]:
    return [f for f in frames if isinstance(f, TTSTextFrame)]


def _spoken(down) -> list[str]:
    """The words reported as spoken, in order."""
    return " ".join(f.text for f in _text_frames(down)).split()


def _assert_text_source(reply: str, down, force_completed):
    """Timed words come from the timestamps; untimed text only from force-complete."""
    text_frames = _text_frames(down)
    # Every frame belongs to the sentence it was synthesized for.
    assert all(f.segment_id is not None for f in text_frames)
    if reply == "audio":
        assert text_frames == _text_frames(force_completed)
    else:
        assert _text_frames(force_completed) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", ["timestamps", "audio"])
@pytest.mark.parametrize("mode", [TextAggregationMode.SENTENCE, TextAggregationMode.TOKEN])
async def test_spoken_reply_is_reported_once(reply, mode):
    down, force_completed = await _run_ws(
        reply,
        [*_reply("Your balance is ", "forty two dollars."), SleepFrame(sleep=0.5)],
        text_aggregation_mode=mode,
    )

    assert any(isinstance(f, TTSAudioRawFrame) for f in down)
    assert _spoken(down) == SENTENCE.split()
    _assert_text_source(reply, down, force_completed)


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", ["silent", "error"])
async def test_reply_without_audio_reports_no_text(reply):
    down, _ = await _run_ws(reply, [*_reply(SENTENCE), SleepFrame(sleep=0.5)])

    assert not any(isinstance(f, TTSAudioRawFrame) for f in down)
    assert _spoken(down) == []
    assert any(isinstance(f, TTSStoppedFrame) for f in down)


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", ["silent", "audio"])
async def test_interrupted_reply_without_timestamps_reports_no_text(reply):
    down, _ = await _run_ws(
        reply,
        # The text after the sentence releases it for synthesis.
        [*_reply(SENTENCE, " Anything", end=False), SleepFrame(sleep=0.2), InterruptionFrame()],
    )

    assert _spoken(down) == []


class _FakeResponse:
    def __init__(self, lines: list[dict] | None = None, body: dict | None = None):
        self.status = 200
        self._lines = lines or []
        self._body = body
        self.content = MagicMock()
        self.content.iter_any = self._iter_any

    async def _iter_any(self):
        for line in self._lines:
            yield (json.dumps(line) + "\n").encode()

    async def json(self):
        return self._body

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


def _http_service(response: _FakeResponse, streaming: bool) -> InworldHttpTTSService:
    session = MagicMock()
    session.post = MagicMock(return_value=response)
    return InworldHttpTTSService(api_key="test-key", aiohttp_session=session, streaming=streaming)


def _http_response(
    reply: str, streaming: bool, audio_seconds: float | None = None
) -> _FakeResponse:
    if reply not in ("timestamps", "audio"):
        return _FakeResponse(lines=[]) if streaming else _FakeResponse(body={})
    chunks = _FakeInworld(reply=reply, audio_seconds=audio_seconds)._chunks()
    timestamps = {"timestampInfo": _alignment(SENTENCE, audio_seconds or 0.6)}
    if reply != "timestamps":
        timestamps = {}
    if streaming:
        lines = [{"result": {"audioContent": c}} for c in chunks]
        lines[0]["result"].update(timestamps)
        return _FakeResponse(lines=lines)
    audio = b"".join(base64.b64decode(c) for c in chunks)
    return _FakeResponse(body={"audioContent": base64.b64encode(audio).decode(), **timestamps})


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [True, False])
@pytest.mark.parametrize("reply", ["timestamps", "audio"])
async def test_http_spoken_reply_is_reported_once(reply, streaming):
    service = _http_service(_http_response(reply, streaming), streaming)
    force_completed = _record_force_completed(service)

    down, _ = await run_test(service, frames_to_send=[*_reply(SENTENCE), SleepFrame(sleep=0.5)])

    assert any(isinstance(f, TTSAudioRawFrame) for f in down)
    assert _spoken(down) == SENTENCE.split()
    _assert_text_source(reply, down, force_completed)


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [True, False])
async def test_http_reply_without_audio_reports_no_text(streaming):
    service = _http_service(_http_response("silent", streaming), streaming)

    down, _ = await run_test(service, frames_to_send=[*_reply(SENTENCE), SleepFrame(sleep=0.5)])

    assert not any(isinstance(f, TTSAudioRawFrame) for f in down)
    assert _spoken(down) == []


# What reaches the LLM context through a pipeline like the getting-started voice
# agent's: TTS, then an output transport that takes as long to write audio as it
# takes to play, then the assistant aggregator.


class _PlayingOutputTransport(BaseOutputTransport):
    """An output transport that takes as long to write audio as it takes to play."""

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self.set_transport_ready(frame)

    async def write_audio_frame(self, frame: OutputAudioRawFrame) -> bool:
        await asyncio.sleep(len(frame.audio) / (2 * frame.sample_rate * frame.num_channels))
        return True


async def _assistant_messages(service: TTSService, frames: list) -> list[str]:
    context = LLMContext()
    _, assistant = LLMContextAggregatorPair(context)
    transport = _PlayingOutputTransport(TransportParams(audio_out_enabled=True))
    await run_test(Pipeline([service, transport, assistant]), frames_to_send=frames)
    return [m["content"] for m in context.get_messages() if m.get("role") == "assistant"]


async def _ws_assistant_messages(server: _FakeInworld, frames: list) -> list[str]:
    async with serve(server.handle, "127.0.0.1", 0) as s:
        service = InworldTTSService(
            api_key="test-key", url=f"ws://127.0.0.1:{s.sockets[0].getsockname()[1]}"
        )
        return await _assistant_messages(service, frames)


async def _service_assistant_messages(service: str, reply: str, frames: list, **server):
    if service == "ws":
        return await _ws_assistant_messages(_FakeInworld(reply=reply, **server), frames)
    streaming = service == "http-streaming"
    response = _http_response(reply, streaming, server.get("audio_seconds"))
    return await _assistant_messages(_http_service(response, streaming), frames)


def _interrupted_at(seconds: float) -> list:
    """A reply the user interrupts after the given time, while it is still streaming."""
    # The text after the sentence releases it for synthesis.
    return [
        *_reply(SENTENCE, " Anything", end=False),
        SleepFrame(sleep=seconds),
        InterruptionFrame(),
        SleepFrame(sleep=1.0),
    ]


SERVICES = ["ws", "http-streaming", "http"]


@pytest.mark.asyncio
@pytest.mark.parametrize("service", SERVICES)
async def test_context_holds_an_untimed_reply_once(service):
    messages = await _service_assistant_messages(
        service, "audio", [*_reply(SENTENCE), SleepFrame(sleep=1.5)], audio_seconds=0.5
    )

    assert messages == [SENTENCE]


@pytest.mark.asyncio
@pytest.mark.parametrize("service,reply", [("ws", "silent"), ("ws", "error"), ("http", "silent")])
async def test_context_holds_no_reply_without_audio(service, reply):
    messages = await _service_assistant_messages(
        service, reply, [*_reply(SENTENCE), SleepFrame(sleep=1.0)]
    )

    assert messages == []


@pytest.mark.asyncio
async def test_context_holds_the_timed_words_played_before_an_interruption():
    messages = await _ws_assistant_messages(
        _FakeInworld(reply="timestamps", audio_seconds=2.0), _interrupted_at(1.0)
    )

    assert len(messages) == 1
    words = messages[0].split()
    assert 0 < len(words) < len(SENTENCE.split())
    assert words == SENTENCE.split()[: len(words)]


@pytest.mark.asyncio
@pytest.mark.parametrize("service", SERVICES)
async def test_context_holds_nothing_of_an_untimed_reply_interrupted_while_playing(service):
    messages = await _service_assistant_messages(
        service, "audio", _interrupted_at(1.0), audio_seconds=2.0
    )

    assert messages == []


@pytest.mark.asyncio
async def test_context_holds_nothing_of_a_reply_interrupted_before_its_audio():
    messages = await _ws_assistant_messages(
        _FakeInworld(reply="audio", audio_seconds=2.0, delay=1.0), _interrupted_at(0.3)
    )

    assert messages == []
