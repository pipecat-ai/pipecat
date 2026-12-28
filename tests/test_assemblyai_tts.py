#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for AssemblyAITTSService against a fake Streaming TTS server."""

import asyncio
import base64
import json
import re
import time
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

import pytest
import websockets
from websockets.asyncio.server import serve

from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    ErrorFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.services.assemblyai import tts as assemblyai_tts
from pipecat.services.assemblyai.tts import AssemblyAITTSService
from pipecat.services.tts_service import TextAggregationMode
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transcriptions.language import Language
from tests.websocket_service_helpers import FakeClock, ModuleAsyncio, ServiceRun, wait_until

# 80 ms of 24 kHz 16-bit mono audio per Audio frame, two frames per request.
AUDIO_CHUNK = b"\x01\x02" * 1920
CHUNK_MS = 80
WORD_MS = 50
# Montgomery, the voice the service sends when no voice is set and the language is English or unset.
MONTGOMERY_VOICE_ID = "aai-montgomery"


@pytest.mark.asyncio
@pytest.mark.parametrize("protected", [False, True])
@pytest.mark.parametrize("fillers", [1, 2])
async def test_token_speak_frame_preserves_unflushed_llm_request(protected, fillers):
    """Filler speech does not steal an LLM turn's unflushed request."""
    captured = {"messages": []}
    requests = []
    frames = [LLMFullResponseStartFrame(), LLMTextFrame(text="Before ")]
    for number in range(fillers):
        if number:
            frames.append(LLMTextFrame(text="Middle "))
        speech = TTSSpeakFrame(text=f"Filler {number}.", append_to_context=False)
        speech.interruptible = not protected
        frames.append(speech)
    frames.extend(
        [
            LLMTextFrame(text="after."),
            LLMFullResponseEndFrame(),
            SleepFrame(sleep=0.6),
            BotStoppedSpeakingFrame(),
        ]
    )
    async with serve(_server(captured), "127.0.0.1", 0) as server:
        service = _service(
            server, text_aggregation_mode=TextAggregationMode.TOKEN, stop_frame_timeout_s=0.3
        )

        @service.event_handler("on_tts_request")
        async def requested(service, context_id, text):
            requests.append((context_id, text))

        down, up = await asyncio.wait_for(run_test(service, frames_to_send=frames), timeout=5)
    groups, buffer = [], ""
    for msg in captured["messages"]:
        if msg["type"] == "Generate":
            buffer += msg["text"]
        elif msg["type"] == "Flush":
            groups.append(buffer)
            buffer = ""
    audio = [f for f in down if isinstance(f, TTSAudioRawFrame)]
    llm_id = requests[0][0]
    by_context = {
        cid: sum(len(f.audio) for f in audio if f.context_id == cid) for cid, _ in requests
    }
    print(
        "protected=",
        protected,
        "fillers=",
        fillers,
        "groups=",
        groups,
        "llm_audio_chunks=",
        by_context[llm_id] // len(AUDIO_CHUNK),
        "words=",
        [f.text for f in down if isinstance(f, TTSTextFrame)],
    )
    expected_groups = ["Before "]
    for number in range(fillers):
        if number:
            expected_groups.append("Middle ")
        expected_groups.append(f"Filler {number}.")
    expected_groups.append("after.")
    assert groups == expected_groups
    assert by_context[llm_id] == len(AUDIO_CHUNK) * 2 * (fillers + 1)
    for cid, text in requests:
        if text.startswith("Filler"):
            assert by_context[cid] == len(AUDIO_CHUNK) * 2
            assert all(f.interruptible == (not protected) for f in audio if f.context_id == cid)
    assert all(f.interruptible for f in audio if f.context_id == llm_id)
    assert not any(isinstance(f, ErrorFrame) for f in up)
    assert captured["connections"] == 1


def _skipping_cancel_server(
    captured: dict, skip: int, *, empty_first: bool = False, cancel_delay: float = 0
):
    """A Cancel may advance the server's next ID by more than one."""

    async def handler(ws):
        captured["connections"] = captured.get("connections", 0) + 1
        await ws.send(
            json.dumps(
                {
                    "type": "Begin",
                    "id": "skipping",
                    "expires_at": time.time() + 3600,
                    "configuration": {"word_boundaries": True},
                }
            )
        )
        flush_id, session_ms, buffer = 0, 0, ""
        empty_due = False
        async for raw in ws:
            msg = json.loads(raw)
            captured["messages"].append(msg)
            if msg["type"] == "Generate":
                buffer += msg["text"]
            elif msg["type"] == "Cancel":
                # A tail already in transit belongs to an old request.
                await ws.send(
                    json.dumps(
                        {
                            "type": "Audio",
                            "audio": base64.b64encode(AUDIO_CHUNK).decode(),
                            "flush_id": max(0, flush_id - 1),
                        }
                    )
                )
                flush_id += skip
                buffer = ""
                empty_due = empty_first
                await asyncio.sleep(cancel_delay)
                await ws.send(json.dumps({"type": "Cancelled", "audio_duration_seconds": 0.08}))
            elif msg["type"] == "Flush":
                text, buffer = buffer, ""
                interrupted = text.startswith("Interrupted")
                duration = 0 if empty_due else CHUNK_MS
                if duration:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "Audio",
                                "audio": base64.b64encode(AUDIO_CHUNK).decode(),
                                "flush_id": flush_id,
                            }
                        )
                    )
                if not interrupted:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "FlushDone",
                                "flush_id": flush_id,
                                "audio_duration_ms": duration,
                            }
                        )
                    )
                    if duration:
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "WordBoundaries",
                                    "flush_id": flush_id,
                                    "audio_start_ms": session_ms,
                                    "words": [
                                        {
                                            "word": word,
                                            "start": session_ms + i * 10,
                                            "end": session_ms + (i + 1) * 10,
                                        }
                                        for i, word in enumerate(text.split())
                                    ],
                                }
                            )
                        )
                empty_due = False
                session_ms += duration
                flush_id += 1

    return handler


@pytest.mark.asyncio
@pytest.mark.parametrize("skip", [1, 4, 9])
@pytest.mark.parametrize("token_mode", [False, True])
async def test_repeated_interruptions_follow_server_flush_ids(skip, token_mode):
    """New replies survive skipped IDs, queued requests and repeated barge-in."""
    captured = {"messages": []}
    mode = TextAggregationMode.TOKEN if token_mode else TextAggregationMode.SENTENCE
    frames = []
    for number in range(2):
        frames.extend(
            [
                LLMFullResponseStartFrame(),
                LLMTextFrame(text=f"Interrupted {number}. "),
                LLMTextFrame(text="Interrupted tail. "),
                LLMFullResponseEndFrame(),
                SleepFrame(sleep=0.1),
                InterruptionFrame(),
                SleepFrame(sleep=0.05),
                TTSSpeakFrame(text=f"Recovered {number}."),
                SleepFrame(sleep=0.15),
                BotStoppedSpeakingFrame(),
            ]
        )
    async with serve(_skipping_cancel_server(captured, skip), "127.0.0.1", 0) as server:
        service = _service(server, text_aggregation_mode=mode, stop_frame_timeout_s=0.3)
        down, up = await asyncio.wait_for(run_test(service, frames_to_send=frames), timeout=5)
    words = [f.text for f in down if isinstance(f, TTSTextFrame)]
    assert words == ["Recovered", "0.", "Recovered", "1."]
    assert len(_sent(captured, "Cancel")) == 2
    assert captured["connections"] == 1
    assert not any(isinstance(f, ErrorFrame) for f in up)
    assert not service.get_audio_contexts()


@pytest.mark.asyncio
async def test_empty_flush_done_after_cancel_anchors_next_audio_request():
    """An empty request's FlushDone establishes the ID before the next Audio."""
    captured = {"messages": []}
    async with serve(
        _skipping_cancel_server(captured, 7, empty_first=True), "127.0.0.1", 0
    ) as server:
        down, _ = await asyncio.wait_for(
            run_test(
                _service(server, stop_frame_timeout_s=0.3),
                frames_to_send=[
                    TTSSpeakFrame(text="Interrupted reply."),
                    SleepFrame(sleep=0.1),
                    InterruptionFrame(),
                    SleepFrame(sleep=0.05),
                    TTSSpeakFrame(text="Silent."),
                    SleepFrame(sleep=0.4),
                    TTSSpeakFrame(text="Recovered audio."),
                    SleepFrame(sleep=0.2),
                ],
            ),
            timeout=5,
        )
    words = [f.text for f in down if isinstance(f, TTSTextFrame)]
    assert words == ["Recovered", "audio."]


@pytest.mark.asyncio
async def test_queued_replies_after_overlapping_cancel_acknowledgments():
    """Two outstanding Cancels gate stale audio before rebasing queued new requests."""
    captured = {"messages": []}
    async with serve(
        _skipping_cancel_server(captured, 5, cancel_delay=0.1), "127.0.0.1", 0
    ) as server:
        service = _service(server, stop_frame_timeout_s=0.5)
        down, up = await asyncio.wait_for(
            run_test(
                service,
                frames_to_send=[
                    TTSSpeakFrame(text="Interrupted first."),
                    SleepFrame(sleep=0.03),
                    InterruptionFrame(),
                    SleepFrame(sleep=0.02),
                    TTSSpeakFrame(text="Interrupted second."),
                    SleepFrame(sleep=0.02),
                    InterruptionFrame(),
                    SleepFrame(sleep=0.02),
                    LLMFullResponseStartFrame(),
                    LLMTextFrame(text="Recovered first. "),
                    LLMTextFrame(text="Recovered second."),
                    LLMFullResponseEndFrame(),
                    SleepFrame(sleep=0.4),
                ],
            ),
            timeout=5,
        )
    words = [f.text for f in down if isinstance(f, TTSTextFrame)]
    assert words == ["Recovered", "first.", "Recovered", "second."]
    recovered = {f.context_id for f in down if isinstance(f, TTSTextFrame)}
    audio = b"".join(
        f.audio for f in down if isinstance(f, TTSAudioRawFrame) and f.context_id in recovered
    )
    assert audio == AUDIO_CHUNK * 2
    assert len(_sent(captured, "Cancel")) == 2
    assert not any(isinstance(f, ErrorFrame) for f in up)
    assert not service.get_audio_contexts()
    assert captured["connections"] == 1


def _server(
    captured: dict,
    *,
    word_boundaries: bool = True,
    stall_first_flush: bool = False,
    error_after_begin: dict | None = None,
    error_before_begin: dict | None = None,
    error_once: bool = False,
    configuration: dict | None = None,
    expires_in: float = 3600,
    split_words=str.split,
    drop_after_flush: int = 0,
    drop_mid_request: tuple[int, ...] = (),
    refuse_text: str | None = None,
):
    """Build a fake server following the documented Streaming TTS protocol.

    Each Flush is answered with two Audio frames, a FlushDone and (unless
    ``word_boundaries`` is False) a WordBoundaries frame placing the request's
    words on the session timeline. With ``stall_first_flush`` the first request
    sends one Audio frame and then waits, so it is still in flight when the
    client cancels it. ``error_after_begin`` ends every session (or only the
    first, with ``error_once``) with that Error; ``error_before_begin`` refuses
    every session with it in place of Begin. ``configuration`` adds keys to
    Begin's configuration, and ``expires_in`` sets the first session's
    expires_at; later sessions last an hour. ``split_words`` splits a request's
    text into the units WordBoundaries lists. The first ``drop_after_flush``
    sessions are dropped once they have answered a Flush. ``drop_mid_request``
    gives, for each of the first sessions, the request (from 1) between whose two
    Audio frames it is dropped, or 0 to refuse it when its first text arrives,
    without a Begin. A Generate with ``refuse_text`` in it ends the session with
    an Error.
    """

    async def handler(ws):
        session = captured["connections"] = captured.get("connections", 0) + 1
        captured["ws"] = ws
        captured.setdefault("connect_times", []).append(time.monotonic())
        captured["path"] = ws.request.path
        captured["auth"] = ws.request.headers.get("Authorization")
        if error_before_begin:
            await ws.send(json.dumps({"type": "Error", **error_before_begin}))
            await ws.close(error_before_begin["error_code"], "See Error message for details")
            return
        if drop_mid_request[session - 1 : session] == (0,):
            await ws.recv()
            await ws.close(1013, "try again later")
            return
        await ws.send(
            json.dumps(
                {
                    "type": "Begin",
                    "id": f"session-{captured['connections']}",
                    "expires_at": time.time()
                    + (expires_in if captured["connections"] == 1 else 3600),
                    "configuration": {
                        "voice": "jane",
                        "word_boundaries": word_boundaries,
                        **(configuration or {}),
                    },
                }
            )
        )
        if error_after_begin and not (error_once and captured["connections"] > 1):
            await ws.send(json.dumps({"type": "Error", **error_after_begin}))
            await ws.close(error_after_begin["error_code"], "See Error message for details")
            return

        flush_id = 0
        requests = 0
        session_ms = 0
        buffer = ""
        stalled = stall_first_flush
        try:
            async for raw in ws:
                msg = json.loads(raw)
                captured["messages"].append(msg)
                if msg["type"] == "Generate":
                    if refuse_text and refuse_text in msg["text"]:
                        error = _error(3006, "invalid_request", "Text can't be split.")
                        await ws.send(json.dumps({"type": "Error", **error}))
                        await ws.close(3006, "See Error message for details")
                        return
                    buffer += msg["text"]
                elif msg["type"] == "Flush":
                    requests += 1
                    audio = base64.b64encode(AUDIO_CHUNK).decode()
                    frame = {"type": "Audio", "audio": audio, "flush_id": flush_id}
                    if stalled:
                        stalled = False
                        await ws.send(json.dumps(frame))
                        # Cancelled audio still holds its place on the timeline.
                        session_ms += CHUNK_MS
                        flush_id += 1
                        buffer = ""
                        continue
                    await ws.send(json.dumps(frame))
                    if (requests,) == drop_mid_request[session - 1 : session]:
                        await ws.close(1011, "dropped")
                        return
                    await ws.send(json.dumps(frame))
                    duration = 2 * CHUNK_MS
                    await ws.send(
                        json.dumps(
                            {
                                "type": "FlushDone",
                                "flush_id": flush_id,
                                "audio_duration_ms": duration,
                            }
                        )
                    )
                    if word_boundaries:
                        words = [
                            {
                                "word": word,
                                "start": session_ms + i * WORD_MS,
                                "end": session_ms + (i + 1) * WORD_MS,
                                "confidence": 0.9,
                            }
                            for i, word in enumerate(split_words(buffer))
                        ]
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "WordBoundaries",
                                    "flush_id": flush_id,
                                    "audio_start_ms": session_ms,
                                    "words": words,
                                }
                            )
                        )
                    session_ms += duration
                    flush_id += 1
                    buffer = ""
                    if captured["connections"] <= drop_after_flush:
                        await ws.close(1011, "dropped")
                        return
                elif msg["type"] == "Cancel":
                    await ws.send(json.dumps({"type": "Cancelled", "audio_duration_seconds": 0.08}))
                    flush_id += 1
                    buffer = ""
                elif msg["type"] == "Terminate":
                    await ws.send(
                        json.dumps(
                            {
                                "type": "Termination",
                                "session_duration_seconds": 0,
                                "total_input_char_length": 0,
                                "audio_duration_seconds": 0.0,
                            }
                        )
                    )
                    await ws.close(1000, "Session ended")
                    return
        except websockets.ConnectionClosed:
            pass

    return handler


def _service(server, **kwargs) -> AssemblyAITTSService:
    port = next(iter(server.sockets)).getsockname()[1]
    return AssemblyAITTSService(
        api_key="test-key", url=f"ws://127.0.0.1:{port}/v1/ws", sample_rate=24000, **kwargs
    )


def _sent(captured: dict, msg_type: str) -> list[dict]:
    return [m for m in captured["messages"] if m["type"] == msg_type]


@pytest.mark.asyncio
async def test_speak_streams_audio_and_words():
    """A TTSSpeakFrame is sent as one flushed request and its audio and words come back."""
    captured: dict = {"messages": []}
    async with serve(_server(captured), "127.0.0.1", 0) as server:
        down_frames, up_frames = await run_test(
            _service(server),
            frames_to_send=[
                TTSSpeakFrame(text="Hello from AssemblyAI."),
                SleepFrame(sleep=0.3),
                BotStoppedSpeakingFrame(),
            ],
        )

    assert not any(isinstance(f, ErrorFrame) for f in [*down_frames, *up_frames])
    assert sum(isinstance(f, TTSStartedFrame) for f in down_frames) == 1
    assert sum(isinstance(f, TTSStoppedFrame) for f in down_frames) == 1
    audio = b"".join(f.audio for f in down_frames if isinstance(f, TTSAudioRawFrame))
    assert audio == AUDIO_CHUNK * 2
    words = [f.text for f in down_frames if isinstance(f, TTSTextFrame)]
    assert words == ["Hello", "from", "AssemblyAI."]

    # The key goes in the header raw, and the session is configured in the URL.
    assert captured["auth"] == "test-key"
    query = parse_qs(urlparse(captured["path"]).query)
    assert query["sample_rate"] == ["24000"]
    assert query["encoding"] == ["pcm_s16le"]
    assert [m["type"] for m in captured["messages"]] == ["Generate", "Flush"]
    assert captured["connections"] == 1


@pytest.mark.asyncio
async def test_llm_turn_flushes_each_sentence_into_one_context():
    """Each sentence is its own request, and the turn's words stay in order."""
    captured: dict = {"messages": []}
    tokens = "Hi there! Thanks for calling. How can I help?".split(" ")
    async with serve(_server(captured), "127.0.0.1", 0) as server:
        down_frames, _ = await run_test(
            _service(server),
            frames_to_send=[
                LLMFullResponseStartFrame(),
                *[LLMTextFrame(text=token + " ") for token in tokens],
                LLMFullResponseEndFrame(),
                SleepFrame(sleep=0.3),
                BotStoppedSpeakingFrame(),
            ],
        )

    generates = [m["text"] for m in _sent(captured, "Generate")]
    assert generates == ["Hi there!", "Thanks for calling.", "How can I help?"]
    assert len(_sent(captured, "Flush")) == 3

    assert sum(isinstance(f, TTSStartedFrame) for f in down_frames) == 1
    assert sum(isinstance(f, TTSStoppedFrame) for f in down_frames) == 1
    word_frames = [f for f in down_frames if isinstance(f, TTSTextFrame)]
    assert [f.text for f in word_frames] == tokens
    # Word times are on the session's timeline, measured from the turn's first audio.
    pts = [f.pts for f in word_frames]
    assert pts == sorted(pts)
    assert pts[2] - pts[0] == CHUNK_MS * 2 * 1_000_000


# Units as the server lists them in Japanese, Chinese and Cantonese: each Han or
# kana character, with the punctuation around it, and each run of other letters
# and numbers.
_CJK = "぀-ヿ一-鿿"
_CJK_PUNCT = "、。，！？「」"
_CJK_UNITS = re.compile(rf"[「]*[{_CJK}][{_CJK_PUNCT}]*|[^\s{_CJK}{_CJK_PUNCT}]+[{_CJK_PUNCT}]*")


def _cjk_units(text: str) -> list[str]:
    return _CJK_UNITS.findall(text)


@pytest.mark.asyncio
async def test_japanese_words_keep_the_text_spacing():
    """Character units are not words: the transcript keeps the text's own spacing."""
    captured: dict = {"messages": []}
    text = "私はiPhone 15で写真を撮りました。"
    server_handler = _server(captured, split_words=_cjk_units)
    async with serve(server_handler, "127.0.0.1", 0) as server:
        service = _service(server, settings=AssemblyAITTSService.Settings(language=Language.JA))
        down_frames, _ = await run_test(
            service,
            frames_to_send=[
                TTSSpeakFrame(text=text),
                SleepFrame(sleep=0.3),
                BotStoppedSpeakingFrame(),
            ],
        )

    word_frames = [f for f in down_frames if isinstance(f, TTSTextFrame)]
    assert len(word_frames) == len(_cjk_units(text))
    assert all(f.includes_inter_frame_spaces for f in word_frames)
    assert "".join(f.text for f in word_frames) == text


@pytest.mark.asyncio
async def test_voice_language_reported_by_begin_decides_word_spacing():
    """Without a language set, the session speaks the voice's own, as Begin reports it."""
    captured: dict = {"messages": []}
    text = "こんにちは、元気ですか？"
    server_handler = _server(
        captured, split_words=_cjk_units, configuration={"language": "japanese"}
    )
    async with serve(server_handler, "127.0.0.1", 0) as server:
        service = _service(server, settings=AssemblyAITTSService.Settings(voice="aai-kanon"))
        down_frames, _ = await run_test(
            service,
            frames_to_send=[
                TTSSpeakFrame(text=text),
                SleepFrame(sleep=0.3),
                BotStoppedSpeakingFrame(),
            ],
        )

    word_frames = [f for f in down_frames if isinstance(f, TTSTextFrame)]
    assert all(f.includes_inter_frame_spaces for f in word_frames)
    assert "".join(f.text for f in word_frames) == text


@pytest.mark.asyncio
async def test_chinese_turn_has_no_space_between_sentences():
    """A Chinese reply's sentences join as written, without a space added between them."""
    captured: dict = {"messages": []}
    sentences = ["我用iPhone15拍照。", "「你好」，他说。"]
    text = "".join(sentences)
    server_handler = _server(captured, split_words=_cjk_units)
    async with serve(server_handler, "127.0.0.1", 0) as server:
        service = _service(server, settings=AssemblyAITTSService.Settings(language=Language.ZH))
        down_frames, _ = await run_test(
            service,
            frames_to_send=[
                LLMFullResponseStartFrame(),
                *[LLMTextFrame(text=ch) for ch in text],
                LLMFullResponseEndFrame(),
                SleepFrame(sleep=0.3),
                BotStoppedSpeakingFrame(),
            ],
        )

    generates = [m["text"] for m in _sent(captured, "Generate")]
    assert generates == sentences
    word_frames = [f for f in down_frames if isinstance(f, TTSTextFrame)]
    assert all(f.includes_inter_frame_spaces for f in word_frames)
    assert "".join(f.text for f in word_frames) == text


@pytest.mark.asyncio
async def test_missing_word_boundaries_still_close_the_context():
    """Without WordBoundaries the context closes after the grace period and keeps its text."""
    captured: dict = {"messages": []}
    # Begin promises WordBoundaries, but none ever arrive.
    server_handler = _server(
        captured, word_boundaries=False, configuration={"word_boundaries": True}
    )
    async with serve(server_handler, "127.0.0.1", 0) as server:
        down_frames, _ = await run_test(
            _service(server),
            frames_to_send=[
                TTSSpeakFrame(text="Hello from AssemblyAI."),
                # The grace period for WordBoundaries is a second.
                SleepFrame(sleep=1.5),
                BotStoppedSpeakingFrame(),
            ],
        )

    assert sum(isinstance(f, TTSStoppedFrame) for f in down_frames) == 1
    # The context closes within the sleep, ahead of the frame sent after it.
    types = [type(f) for f in down_frames]
    assert types.index(TTSStoppedFrame) < types.index(BotStoppedSpeakingFrame)
    text = " ".join(f.text for f in down_frames if isinstance(f, TTSTextFrame))
    assert text == "Hello from AssemblyAI."


@pytest.mark.asyncio
async def test_interruption_cancels_without_reconnecting():
    """An interruption sends Cancel, drops the cancelled audio and reuses the session."""
    captured: dict = {"messages": []}
    async with serve(_server(captured, stall_first_flush=True), "127.0.0.1", 0) as server:
        service = _service(server)
        down_frames, _ = await run_test(
            service,
            frames_to_send=[
                TTSSpeakFrame(text="This reply gets cut off."),
                SleepFrame(sleep=0.2),
                InterruptionFrame(),
                SleepFrame(sleep=0.1),
                TTSSpeakFrame(text="Go ahead."),
                SleepFrame(sleep=0.3),
                BotStoppedSpeakingFrame(),
            ],
        )

    assert len(_sent(captured, "Cancel")) == 1
    assert captured["connections"] == 1
    words = [f.text for f in down_frames if isinstance(f, TTSTextFrame)]
    assert words[-2:] == ["Go", "ahead."]
    assert not service.get_audio_contexts()


@pytest.mark.asyncio
async def test_interruption_after_synthesis_finished_sends_no_cancel():
    """Once every request has been answered there is nothing to cancel on the server."""
    captured: dict = {"messages": []}
    async with serve(_server(captured), "127.0.0.1", 0) as server:
        await run_test(
            _service(server),
            frames_to_send=[
                TTSSpeakFrame(text="Hello from AssemblyAI."),
                SleepFrame(sleep=0.3),
                InterruptionFrame(),
                SleepFrame(sleep=0.1),
            ],
        )

    assert not _sent(captured, "Cancel")


def _error(code: int, error_type: str | None, text: str, **fields) -> dict:
    error = {"error_code": code, "error": text}
    if error_type:
        error.update(error_type=error_type, retryable=False, param=None)
    error.update(fields)
    return error


@pytest.mark.asyncio
async def test_missing_voice_makes_the_service_unusable():
    """A voice that can't be found fails the same way on every retry."""
    captured: dict = {"messages": []}
    error = _error(
        3012,
        "voice_not_found",
        "The requested voice was not found.",
        param="voice_id",
    )
    async with serve(_server(captured, error_before_begin=error), "127.0.0.1", 0) as server:
        service = _service(server, settings=AssemblyAITTSService.Settings(voice="nobody"))
        _, up_frames = await run_test(service, frames_to_send=[SleepFrame(sleep=0.3)])

    assert not service.is_usable
    errors = [f for f in up_frames if isinstance(f, ErrorFrame)]
    assert any("3012 voice_not_found" in f.error for f in errors)
    assert captured["connections"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("model", [None, "assemblyai-tts-1-1"])
async def test_unpaired_voice_suggests_naming_the_model_without_one(model):
    """A custom voice ready only on an older model is refused by the default model."""
    captured: dict = {"messages": []}
    error = _error(
        3014,
        "voice_not_paired",
        "Voice is not ready on model assemblyai-tts-1-1.",
        param="voice_id",
    )
    async with serve(_server(captured, error_before_begin=error), "127.0.0.1", 0) as server:
        service = _service(
            server, settings=AssemblyAITTSService.Settings(voice="my-clone", model=model)
        )
        _, up_frames = await run_test(service, frames_to_send=[SleepFrame(sleep=0.3)])

    errors = [f.error for f in up_frames if isinstance(f, ErrorFrame)]
    assert any("3014 voice_not_paired" in e for e in errors)
    hinted = any('model="assemblyai-tts-1"' in e for e in errors)
    assert hinted is (model is None)


@pytest.mark.asyncio
async def test_unspeakable_text_is_not_permanent():
    """A text the server can't split fails that text only; the service reconnects."""
    captured: dict = {"messages": []}
    error = _error(
        3006,
        "invalid_request",
        "Text contains a 900-character segment too long to synthesize. Add spaces or punctuation.",
    )
    server_handler = _server(captured, error_after_begin=error, error_once=True)
    async with serve(server_handler, "127.0.0.1", 0) as server:
        service = _service(server, reconnect_backoff_min_wait=0, reconnect_backoff_max_wait=0)
        _, up_frames = await run_test(service, frames_to_send=[SleepFrame(sleep=0.3)])

    assert service.is_usable
    assert any(isinstance(f, ErrorFrame) for f in up_frames)
    assert captured["connections"] == 2


@pytest.mark.asyncio
async def test_rejected_key_makes_the_service_unusable():
    """A credential refused before Begin fails the same way on every retry."""
    captured: dict = {"messages": []}
    error = _error(1008, "unauthorized", "Unauthorized: Invalid API key")
    async with serve(_server(captured, error_before_begin=error), "127.0.0.1", 0) as server:
        service = _service(server)
        _, up_frames = await run_test(service, frames_to_send=[SleepFrame(sleep=0.3)])

    assert not service.is_usable
    assert any("1008 unauthorized" in f.error for f in up_frames if isinstance(f, ErrorFrame))
    assert captured["connections"] == 1


@pytest.mark.asyncio
async def test_error_without_error_type_after_begin_is_not_permanent():
    """An error after Begin is reported but left to the reconnect to settle."""
    captured: dict = {"messages": []}
    error = _error(3006, None, "Unsupported preset voice 'nobody'.")
    server_handler = _server(captured, error_after_begin=error, error_once=True)
    async with serve(server_handler, "127.0.0.1", 0) as server:
        service = _service(server)
        _, up_frames = await run_test(service, frames_to_send=[SleepFrame(sleep=0.3)])

    assert service.is_usable
    assert any("error 3006: Unsupported" in f.error for f in up_frames if isinstance(f, ErrorFrame))
    assert captured["connections"] == 2


@pytest.mark.asyncio
async def test_routine_session_end_is_not_an_error():
    """An expired session reconnects without reporting an error."""
    captured: dict = {"messages": []}
    error = _error(
        3008,
        "session_expired",
        "Session reached its maximum duration; open a new connection to continue",
        retryable=True,
    )
    server_handler = _server(captured, error_after_begin=error, error_once=True)
    async with serve(server_handler, "127.0.0.1", 0) as server:
        _, up_frames = await run_test(_service(server), frames_to_send=[SleepFrame(sleep=0.3)])

    assert not any(isinstance(f, ErrorFrame) for f in up_frames)
    assert captured["connections"] == 2


@pytest.mark.asyncio
async def test_reconnect_waits_for_retry_after_seconds():
    """A retryable refusal is retried no sooner than the server asks."""
    captured: dict = {"messages": []}
    error = _error(
        3005,
        "at_capacity",
        "The TTS service is at capacity; please retry in 1 seconds.",
        retryable=True,
        retry_after_seconds=0.4,
    )
    server_handler = _server(captured, error_after_begin=error, error_once=True)
    async with serve(server_handler, "127.0.0.1", 0) as server:
        service = _service(server)
        await run_test(service, frames_to_send=[SleepFrame(sleep=1.5)])

    assert service.is_usable
    assert len(captured["connect_times"]) == 2
    first, second = captured["connect_times"]
    assert second - first >= 0.4


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reconnect_on_error, drops",
    # Three sessions in a row that drop right away make the receive loop give up.
    [(False, 1), (True, 3)],
)
async def test_text_is_spoken_after_the_receive_loop_ended(reconnect_on_error, drops):
    """A session opened after the receive loop ended counts its flushes from 0."""
    captured: dict = {"messages": []}
    async with serve(_server(captured, drop_after_flush=drops), "127.0.0.1", 0) as server:
        service = _service(server, reconnect_on_error=reconnect_on_error)
        async with ServiceRun(service).running() as run:

            def audio_count():
                return len(run.downstream.of_type(TTSAudioRawFrame))

            for drop in range(1, drops + 1):
                await run.worker.queue_frame(TTSSpeakFrame(text="Dropped after this."))
                await wait_until(lambda drop=drop: audio_count() >= 2 * drop, "the audio")
                if drop < drops:
                    await wait_until(
                        lambda drop=drop: captured["connections"] > drop, "a reconnect"
                    )
                await run.worker.queue_frame(BotStoppedSpeakingFrame())
            await run.wait_errors(1)
            await service.set_usable(True)

            await run.worker.queue_frame(TTSSpeakFrame(text="Spoken again."))
            await wait_until(lambda: audio_count() == 2 * drops + 2, "the last audio")

    assert captured["connections"] == drops + 1


@pytest.mark.asyncio
async def test_begin_limits_size_generate_messages():
    """Generate texts are split at the limit Begin reports and joined as sent."""
    captured: dict = {"messages": []}
    limits = {"limits": {"max_generate_text_length": 8}}
    async with serve(_server(captured, configuration=limits), "127.0.0.1", 0) as server:
        await run_test(
            _service(server),
            frames_to_send=[
                SleepFrame(sleep=0.1),
                TTSSpeakFrame(text="Hello from AssemblyAI."),
                SleepFrame(sleep=0.3),
                BotStoppedSpeakingFrame(),
            ],
        )

    generates = [m["text"] for m in _sent(captured, "Generate")]
    assert all(len(text) <= 8 for text in generates)
    assert "".join(generates) == "Hello from AssemblyAI."


@pytest.mark.asyncio
async def test_idle_session_is_kept_alive():
    """An idle session sends KeepAlive every 30 seconds, since the server closes
    sessions that go quiet."""
    captured: dict = {"messages": []}
    # The keepalive loop of the TTS base class keeps time on the clock.
    clock = FakeClock()
    with patch("pipecat.services.tts_service.asyncio", ModuleAsyncio(clock)):
        async with serve(_server(captured), "127.0.0.1", 0) as server:
            async with ServiceRun(_service(server)).running():
                for count in (1, 2):
                    timer = await clock.wait_for("sleep")
                    assert timer.delay == 30.0
                    assert _sent(captured, "KeepAlive") == [{"type": "KeepAlive"}] * (count - 1)
                    clock.advance(30.0)
                    await wait_until(
                        lambda count=count: len(_sent(captured, "KeepAlive")) == count,
                        f"{count} KeepAlives",
                    )

    assert captured["messages"] == [{"type": "KeepAlive"}] * 2


@pytest.mark.asyncio
async def test_expiring_session_is_renewed_between_requests():
    """A session near expires_at is replaced before the next request, keeping the turn."""
    captured: dict = {"messages": []}
    async with serve(_server(captured, expires_in=1.0), "127.0.0.1", 0) as server:
        down_frames, _ = await run_test(
            _service(server),
            frames_to_send=[
                TTSSpeakFrame(text="First reply."),
                SleepFrame(sleep=0.8),
                BotStoppedSpeakingFrame(),
                TTSSpeakFrame(text="Second reply."),
                SleepFrame(sleep=0.3),
                BotStoppedSpeakingFrame(),
            ],
        )

    assert captured["connections"] == 2
    words = [f.text for f in down_frames if isinstance(f, TTSTextFrame)]
    assert words == ["First", "reply.", "Second", "reply."]


@pytest.mark.asyncio
async def test_session_renewed_mid_turn_keeps_word_times():
    """A turn that spans a renewal keeps its word times measured from its first audio."""
    captured: dict = {"messages": []}
    tokens = ["Hi ", "there! ", "Thanks ", "for ", "calling. ", "Bye."]
    async with serve(_server(captured, expires_in=1.0), "127.0.0.1", 0) as server:
        down_frames, _ = await run_test(
            _service(server),
            frames_to_send=[
                LLMFullResponseStartFrame(),
                *[LLMTextFrame(text=token) for token in tokens[:3]],
                # The first sentence is spoken and the session nears expires_at.
                SleepFrame(sleep=0.8),
                *[LLMTextFrame(text=token) for token in tokens[3:]],
                LLMFullResponseEndFrame(),
                SleepFrame(sleep=0.3),
                BotStoppedSpeakingFrame(),
            ],
        )

    assert captured["connections"] == 2
    word_frames = [f for f in down_frames if isinstance(f, TTSTextFrame)]
    assert [f.text for f in word_frames] == [token.strip() for token in tokens]
    # Each sentence's words follow the audio of the sentences before it.
    start = word_frames[0].pts
    offsets_ms = [(f.pts - start) // 1_000_000 for f in word_frames]
    assert offsets_ms == [
        0,
        WORD_MS,
        2 * CHUNK_MS,
        2 * CHUNK_MS + WORD_MS,
        2 * CHUNK_MS + 2 * WORD_MS,
        4 * CHUNK_MS,
    ]


_REPLY = ["Hi there!", "Thanks for calling.", "How can I help?"]


def _reply_frames() -> list:
    tokens = [LLMTextFrame(text=token + " ") for token in " ".join(_REPLY).split(" ")]
    return [LLMFullResponseStartFrame(), *tokens, LLMFullResponseEndFrame()]


@pytest.mark.asyncio
@pytest.mark.parametrize("drops", [(2,), (2, 0)], ids=["reconnects", "refused_once"])
async def test_unfinished_sentences_are_sent_again_after_a_lost_connection(drops):
    """The sentence cut off starts over, and the reply goes on in the same context."""
    captured: dict = {"messages": []}
    async with serve(_server(captured, drop_mid_request=drops), "127.0.0.1", 0) as server:
        down_frames, up_frames = await run_test(
            _service(server),
            frames_to_send=[*_reply_frames(), SleepFrame(sleep=0.5), BotStoppedSpeakingFrame()],
        )

    assert captured["connections"] == len(drops) + 1
    generates = [m["text"] for m in _sent(captured, "Generate")]
    assert generates == [_REPLY[0], _REPLY[1], _REPLY[1], _REPLY[2]]
    assert not any(isinstance(f, ErrorFrame) for f in up_frames)
    assert sum(isinstance(f, TTSStartedFrame) for f in down_frames) == 1
    assert sum(isinstance(f, TTSStoppedFrame) for f in down_frames) == 1
    audio = b"".join(f.audio for f in down_frames if isinstance(f, TTSAudioRawFrame))
    assert audio == AUDIO_CHUNK * 7
    word_frames = [f for f in down_frames if isinstance(f, TTSTextFrame)]
    assert [f.text for f in word_frames] == " ".join(_REPLY).split(" ")
    # The second sentence's words follow the part of it that was cut off.
    assert (word_frames[2].pts - word_frames[0].pts) // 1_000_000 == 3 * CHUNK_MS


@pytest.mark.asyncio
async def test_sentence_that_loses_two_connections_is_skipped():
    """It may be what ends the connection, so only the rest of the reply is spoken."""
    captured: dict = {"messages": []}
    async with serve(_server(captured, drop_mid_request=(2, 1)), "127.0.0.1", 0) as server:
        down_frames, up_frames = await run_test(
            _service(server),
            frames_to_send=[*_reply_frames(), SleepFrame(sleep=0.5), BotStoppedSpeakingFrame()],
        )

    assert captured["connections"] == 3
    generates = [m["text"] for m in _sent(captured, "Generate")]
    assert generates == [_REPLY[0], _REPLY[1], _REPLY[1], _REPLY[2]]
    audio = b"".join(f.audio for f in down_frames if isinstance(f, TTSAudioRawFrame))
    assert audio == AUDIO_CHUNK * 6
    assert sum(isinstance(f, ErrorFrame) for f in up_frames) == 1
    pts = {f.text: f.pts for f in down_frames if isinstance(f, TTSTextFrame)}
    # The third sentence's words follow both parts of the second one that were heard.
    assert (pts["How"] - pts["Hi"]) // 1_000_000 == 4 * CHUNK_MS


@pytest.mark.asyncio
async def test_refused_text_is_not_sent_again():
    """A text the server refuses would be refused on the next connection too."""
    captured: dict = {"messages": []}
    async with serve(_server(captured, refuse_text="Thanks"), "127.0.0.1", 0) as server:
        down_frames, up_frames = await run_test(
            _service(server),
            frames_to_send=[
                *_reply_frames(),
                SleepFrame(sleep=0.5),
                BotStoppedSpeakingFrame(),
                TTSSpeakFrame(text="Go ahead."),
                SleepFrame(sleep=0.3),
                BotStoppedSpeakingFrame(),
            ],
        )

    assert captured["connections"] == 2
    generates = [m["text"] for m in _sent(captured, "Generate")]
    assert generates.count("Thanks for calling.") == 1
    assert any("3006" in f.error for f in up_frames if isinstance(f, ErrorFrame))
    assert [f.text for f in down_frames if isinstance(f, TTSTextFrame)][-2:] == ["Go", "ahead."]


@pytest.mark.asyncio
async def test_interrupted_reply_is_not_sent_again():
    """An interruption during the reconnect drops what the lost connection left over."""
    captured: dict = {"messages": []}
    reconnecting, answer = asyncio.Event(), asyncio.Event()

    async def process_request(connection, request):
        if captured.get("connections"):
            reconnecting.set()
            await answer.wait()

    server_handler = _server(captured, drop_mid_request=(1,))
    async with serve(server_handler, "127.0.0.1", 0, process_request=process_request) as server:
        async with ServiceRun(_service(server)).running() as run:
            for frame in _reply_frames():
                await run.worker.queue_frame(frame)
            await asyncio.wait_for(reconnecting.wait(), 5)
            await run.worker.queue_frame(InterruptionFrame())
            await wait_until(lambda: run.downstream.of_type(InterruptionFrame), "the interruption")
            before = len(_sent(captured, "Generate"))
            answer.set()
            await run.worker.queue_frame(TTSSpeakFrame(text="Go ahead."))
            await wait_until(
                lambda: [f.text for f in run.downstream.of_type(TTSTextFrame)][-1:] == ["ahead."],
                "the next reply",
            )

    assert [m["text"] for m in _sent(captured, "Generate")[before:]] == ["Go ahead."]
    assert not run.errors


@pytest.mark.asyncio
async def test_streamed_turn_goes_on_after_a_lost_connection():
    """Text the server holds until the turn's Flush is sent again, joined as streamed."""
    captured: dict = {"messages": []}
    async with serve(_server(captured), "127.0.0.1", 0) as server:
        service = _service(server, text_aggregation_mode=TextAggregationMode.TOKEN)
        async with ServiceRun(service).running() as run:
            await run.worker.queue_frame(LLMFullResponseStartFrame())
            await run.worker.queue_frame(LLMTextFrame(text="One "))
            await wait_until(lambda: _sent(captured, "Generate"), "the first token")
            await captured["ws"].close(1011, "dropped")
            await run.worker.queue_frame(LLMTextFrame(text="moment."))
            await run.worker.queue_frame(LLMFullResponseEndFrame())
            await wait_until(
                lambda: len(run.downstream.of_type(TTSTextFrame)) == 2, "the turn's words"
            )

    assert captured["connections"] == 2
    generates = [m["text"] for m in _sent(captured, "Generate")]
    assert "".join(generates) == "One One moment."
    assert [f.text for f in run.downstream.of_type(TTSTextFrame)] == ["One", "moment."]


@pytest.mark.asyncio
async def test_streamed_turn_cut_off_while_it_plays_goes_on():
    """What was cut off isn't spoken again, which is reported, and the text after it is spoken."""
    captured: dict = {"messages": []}
    async with serve(_server(captured), "127.0.0.1", 0) as server:
        service = _service(server, text_aggregation_mode=TextAggregationMode.TOKEN)
        async with ServiceRun(service).running() as run:
            await run.worker.queue_frame(LLMFullResponseStartFrame())
            for token in ("Hi ", "there! "):
                await run.worker.queue_frame(LLMTextFrame(text=token))
            await wait_until(lambda: len(_sent(captured, "Generate")) == 2, "the first tokens")
            audio = base64.b64encode(AUDIO_CHUNK).decode()
            await captured["ws"].send(json.dumps({"type": "Audio", "audio": audio, "flush_id": 0}))
            await wait_until(lambda: run.downstream.of_type(TTSAudioRawFrame), "the first audio")
            await captured["ws"].close(1011, "dropped")
            await wait_until(lambda: run.errors, "the error")
            for token in ("How ", "can ", "I ", "help?"):
                await run.worker.queue_frame(LLMTextFrame(text=token))
            await run.worker.queue_frame(LLMFullResponseEndFrame())
            await wait_until(
                lambda: [f.text for f in run.downstream.of_type(TTSTextFrame)][-1:] == ["help?"],
                "the last word",
            )

    generates = [m["text"] for m in _sent(captured, "Generate")]
    assert "".join(generates) == "Hi there! How can I help?"
    assert len(run.errors) == 1
    words = [f.text for f in run.downstream.of_type(TTSTextFrame)]
    assert words[-4:] == ["How", "can", "I", "help?"]


@pytest.mark.asyncio
async def test_context_recreated_after_quiet_timeout_restarts_word_times():
    """Words after a context times out mid-turn are timed from the recreated context's audio."""
    captured: dict = {"messages": []}
    async with serve(_server(captured), "127.0.0.1", 0) as server:
        service = _service(server, stop_frame_timeout_s=0.3)
        word_times = []
        add_word_timestamps = service.add_word_timestamps

        async def record_word_times(times, context_id=None, **kwargs):
            word_times.extend(times)
            await add_word_timestamps(times, context_id, **kwargs)

        service.add_word_timestamps = record_word_times
        down_frames, _ = await run_test(
            service,
            frames_to_send=[
                LLMFullResponseStartFrame(),
                LLMTextFrame(text="Hi there! "),
                LLMTextFrame(text="Thanks "),
                # The turn goes quiet for longer than stop_frame_timeout_s.
                SleepFrame(sleep=0.8),
                LLMTextFrame(text="for calling. "),
                LLMTextFrame(text="Bye."),
                LLMFullResponseEndFrame(),
                SleepFrame(sleep=0.3),
                BotStoppedSpeakingFrame(),
            ],
        )

    assert sum(isinstance(f, TTSStartedFrame) for f in down_frames) == 2
    assert [word for word, _ in word_times] == ["Hi", "there!", "Thanks", "for", "calling.", "Bye."]
    # The recreated context's words start again from zero.
    offsets_ms = [round(time * 1000) for _, time in word_times]
    assert offsets_ms == [0, WORD_MS, 0, WORD_MS, 2 * WORD_MS, 2 * CHUNK_MS]


async def _connect_query(
    settings: AssemblyAITTSService.Settings | None = None, sample_rate: int = 24000
) -> dict[str, list[str]]:
    """Connect to the fake server and return the connect URL's query."""
    captured: dict = {"messages": []}
    async with serve(_server(captured), "127.0.0.1", 0) as server:
        port = next(iter(server.sockets)).getsockname()[1]
        service = AssemblyAITTSService(
            api_key="test-key",
            url=f"ws://127.0.0.1:{port}/v1/ws",
            sample_rate=sample_rate,
            settings=settings,
        )
        await run_test(service, frames_to_send=[])
    return parse_qs(urlparse(captured["path"]).query)


@pytest.mark.asyncio
async def test_language_is_sent_when_set():
    query = await _connect_query(
        AssemblyAITTSService.Settings(voice="aai-jane", language=Language.ES), sample_rate=16000
    )
    assert query["voice_id"] == ["aai-jane"]
    assert query["language"] == ["spanish"]
    assert query["sample_rate"] == ["16000"]


def test_language_enum_maps_to_language_name():
    service = AssemblyAITTSService(
        api_key="test-key",
        settings=AssemblyAITTSService.Settings(language=Language.DE_DE),
    )
    assert service.settings.language == "german"


@pytest.mark.asyncio
async def test_default_voice_is_sent_and_language_is_left_to_the_server():
    query = await _connect_query()
    assert query["voice_id"] == [MONTGOMERY_VOICE_ID]
    assert "language" not in query


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "language",
    [None, Language.EN, Language.EN_GB, "english"],
)
async def test_montgomery_speaks_english_without_a_voice(language):
    query = await _connect_query(AssemblyAITTSService.Settings(voice=None, language=language))
    assert query["voice_id"] == [MONTGOMERY_VOICE_ID]


@pytest.mark.asyncio
@pytest.mark.parametrize("language", [Language.JA, Language.ES, "korean"])
async def test_other_languages_without_a_voice_use_the_language_default_voice(language):
    query = await _connect_query(AssemblyAITTSService.Settings(language=language))
    assert "voice_id" not in query


@pytest.mark.asyncio
async def test_voice_is_sent_in_any_language():
    query = await _connect_query(
        AssemblyAITTSService.Settings(voice="aai-jane", language=Language.JA)
    )
    assert query["voice_id"] == ["aai-jane"]
    assert query["language"] == ["japanese"]


@pytest.mark.parametrize(
    "language,name",
    [
        (Language.AF, "afrikaans"),
        (Language.AR_EG, "arabic"),
        (Language.CA, "catalan"),
        (Language.DA, "danish"),
        (Language.NL_BE, "dutch"),
        (Language.FI, "finnish"),
        (Language.HE, "hebrew"),
        (Language.HI, "hindi"),
        (Language.JA_JP, "japanese"),
        (Language.KO, "korean"),
        (Language.RO, "romanian"),
        (Language.RU, "russian"),
        (Language.SV, "swedish"),
        (Language.TR, "turkish"),
        (Language.UR_PK, "urdu"),
        (Language.VI, "vietnamese"),
        # Mandarin
        (Language.ZH, "chinese"),
        (Language.ZH_CN, "chinese"),
        (Language.ZH_TW, "chinese"),
        (Language.CMN, "chinese"),
        (Language.CMN_CN, "chinese"),
        # Cantonese, including Hong Kong Chinese
        (Language.YUE, "cantonese"),
        (Language.YUE_CN, "cantonese"),
        (Language.ZH_HK, "cantonese"),
        # Bokmål, the only Norwegian the API speaks
        (Language.NO, "norwegian"),
        (Language.NB_NO, "norwegian"),
        (Language.NN, "norwegian"),
    ],
)
def test_assemblyai_tts_1_1_languages_map_to_language_names(language, name):
    assert assemblyai_tts.language_to_assemblyai_tts_language(language) == name


@pytest.mark.asyncio
async def test_cloned_voice_and_model_are_sent():
    query = await _connect_query(
        AssemblyAITTSService.Settings(
            voice="01a142a4-66f3-7315-b15f-668b6edfb595",
            model="assemblyai-tts-1",
        )
    )
    assert query["voice_id"] == ["01a142a4-66f3-7315-b15f-668b6edfb595"]
    assert query["model_id"] == ["assemblyai-tts-1"]
    assert "voice" not in query
    assert "language" not in query


def test_voice_id_key_sets_the_voice():
    """A settings update keyed ``voice_id``, as other services take it, sets the voice."""
    delta = AssemblyAITTSService.Settings.from_mapping({"voice_id": "aai-mary"})
    assert delta.voice == "aai-mary"
