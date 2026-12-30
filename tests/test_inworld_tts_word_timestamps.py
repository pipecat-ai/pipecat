#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for Inworld TTS word-timestamp assembly, flushing, and CJK spacing."""

import asyncio
import base64
import json

import pytest
from websockets.protocol import State

from pipecat.frames.frames import (
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.services.inworld.tts import InworldHttpTTSService, InworldTTSService
from pipecat.tests.utils import run_test
from pipecat.transcriptions.language import Language
from pipecat.utils.time import seconds_to_nanoseconds

_PCM_B64 = base64.b64encode(b"\x00\x01" * 160).decode("ascii")


def _audio_chunk_result(
    words: list[str],
    starts: list[float],
    ends: list[float] | None = None,
) -> dict:
    return {
        "audioChunk": {
            "audioContent": _PCM_B64,
            "timestampInfo": {
                "wordAlignment": {
                    "words": words,
                    "wordStartTimeSeconds": starts,
                    "wordEndTimeSeconds": ends or [s + 0.05 for s in starts],
                }
            },
        }
    }


class _ScriptedInworldWebsocket:
    """Fake Inworld WebSocket replying to each ``send_text`` with scripted server messages."""

    def __init__(self, replies_per_send: list[list[dict]]):
        self.state = State.OPEN
        self._replies = list(replies_per_send)
        self._received: asyncio.Queue[str | None] = asyncio.Queue()

    async def send(self, raw: str):
        message = json.loads(raw)
        ctx_id = message.get("contextId")
        if "create" in message:
            self._push(ctx_id, contextCreated={})
        elif "send_text" in message and message["send_text"]["text"]:
            for result in self._replies.pop(0) if self._replies else []:
                self._push(ctx_id, **result)
        elif "flush_context" in message:
            self._push(ctx_id, flushCompleted={})
        elif "close_context" in message:
            self._push(ctx_id, contextClosed={})

    async def close(self):
        self.state = State.CLOSED
        self._received.put_nowait(None)

    def __aiter__(self):
        return self

    async def __anext__(self):
        message = await self._received.get()
        if message is None:
            raise StopAsyncIteration
        return message

    def _push(self, context_id: str | None, **result):
        self._received.put_nowait(json.dumps({"result": {"contextId": context_id, **result}}))


def _patch_inworld_ws(monkeypatch, replies_per_send: list[list[dict]]):
    async def connect(uri, **kwargs):
        return _ScriptedInworldWebsocket(replies_per_send)

    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", connect)


class _FakeStreamContent:
    def __init__(self, lines: list[dict]):
        self._payload = ("\n".join(json.dumps(line) for line in lines) + "\n").encode("utf-8")

    async def iter_any(self):
        yield self._payload


class _FakeStreamingResponse:
    status = 200

    def __init__(self, lines: list[dict]):
        self.content = _FakeStreamContent(lines)

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


class _FakeJsonResponse:
    status = 200

    def __init__(self, payload: dict):
        self._payload = payload

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def json(self):
        return self._payload


class _FakeHttpSession:
    def __init__(self, responses: list[object]):
        self._responses = list(responses)

    def post(self, url, json=None, headers=None):
        return self._responses.pop(0)


@pytest.mark.asyncio
async def test_inworld_ws_flush_completed_separates_generations_and_keeps_clock_times(monkeypatch):
    """flushCompleted releases a trailing word before the next generation starts."""
    _patch_inworld_ws(
        monkeypatch,
        [
            [
                _audio_chunk_result(["At", " ", "9", ":"], [0.0, 0.1, 0.2, 0.25]),
                _audio_chunk_result(["00", "."], [0.3, 0.35], [0.35, 0.4]),
                {"flushCompleted": {}},
            ],
            [
                _audio_chunk_result(["$", "50", "."], [0.0, 0.1, 0.2], [0.1, 0.2, 0.25]),
            ],
        ],
    )

    down, _ = await run_test(
        InworldTTSService(api_key="test-key", sample_rate=16000),
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame("At 9:00. "),
            LLMTextFrame("$50."),
            LLMFullResponseEndFrame(),
        ],
    )

    text_frames = [f for f in down if isinstance(f, TTSTextFrame)]
    assert [f.text for f in text_frames] == ["At", "9:00.", "$50."]
    assert [f.pts - text_frames[0].pts for f in text_frames] == [
        0,
        seconds_to_nanoseconds(0.2),
        seconds_to_nanoseconds(0.4),
    ]
    assert all(not f.includes_inter_frame_spaces for f in text_frames)

    stop_idx = next(i for i, f in enumerate(down) if isinstance(f, TTSStoppedFrame))
    last_text_idx = max(i for i, f in enumerate(down) if isinstance(f, TTSTextFrame))
    assert last_text_idx < stop_idx


@pytest.mark.asyncio
@pytest.mark.parametrize("language", [Language.JA, None])
async def test_inworld_ws_japanese_preserves_word_timestamps(monkeypatch, language):
    """Japanese streams keep per-word timestamps with explicit Language.JA or default language."""
    _patch_inworld_ws(
        monkeypatch,
        [
            [
                _audio_chunk_result(
                    ["こんにちは", "、", "世界", "。"],
                    [0.0, 0.2, 0.3, 0.5],
                    [0.2, 0.25, 0.5, 0.55],
                ),
            ]
        ],
    )

    kwargs = (
        {"settings": InworldTTSService.Settings(language=language)} if language is not None else {}
    )
    down, _ = await run_test(
        InworldTTSService(api_key="test-key", sample_rate=16000, **kwargs),
        frames_to_send=[TTSSpeakFrame("こんにちは、世界。")],
    )

    text_frames = [f for f in down if isinstance(f, TTSTextFrame)]
    assert [f.text for f in text_frames] == ["こんにちは、", "世界。"]
    assert text_frames[1].pts - text_frames[0].pts == seconds_to_nanoseconds(0.3)
    assert all(f.includes_inter_frame_spaces is (language is not None) for f in text_frames)


@pytest.mark.asyncio
async def test_inworld_http_streaming_flushes_at_response_end():
    """Back-to-back streaming HTTP responses in one context flush before the next sentence."""
    resp1 = _FakeStreamingResponse(
        [
            {
                "result": _audio_chunk_result(
                    ["Meet", " ", "at", " ", "9", ":"],
                    [0.0, 0.1, 0.2, 0.3, 0.4, 0.45],
                    [0.1, 0.2, 0.3, 0.4, 0.45, 0.5],
                )["audioChunk"]
            },
            {
                "result": _audio_chunk_result(
                    ["00", "."],
                    [0.5, 0.55],
                    [0.55, 0.6],
                )["audioChunk"]
            },
        ]
    )
    resp2 = _FakeStreamingResponse(
        [
            {
                "result": _audio_chunk_result(
                    ["$", "50", "."],
                    [0.0, 0.1, 0.2],
                    [0.1, 0.2, 0.25],
                )["audioChunk"]
            }
        ]
    )

    service = InworldHttpTTSService(
        api_key="test-key",
        aiohttp_session=_FakeHttpSession([resp1, resp2]),
        sample_rate=16000,
    )
    down, _ = await run_test(
        service,
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame("Meet at 9:00. "),
            LLMTextFrame("$50."),
            LLMFullResponseEndFrame(),
        ],
    )

    assert any(isinstance(f, TTSAudioRawFrame) for f in down)
    text_frames = [f for f in down if isinstance(f, TTSTextFrame)]
    assert [f.text for f in text_frames] == ["Meet", "at", "9:00.", "$50."]
    assert [f.pts - text_frames[0].pts for f in text_frames] == [
        0,
        seconds_to_nanoseconds(0.2),
        seconds_to_nanoseconds(0.4),
        seconds_to_nanoseconds(0.6),
    ]


@pytest.mark.asyncio
async def test_inworld_http_non_streaming_flushes_before_yielding_audio():
    """Non-streaming HTTP responses flush their final word with its provider PTS before audio."""
    resp = _FakeJsonResponse(
        {
            "audioContent": _PCM_B64,
            "timestampInfo": {
                "wordAlignment": {
                    "words": ["At", " ", "12", ":", "30"],
                    "wordStartTimeSeconds": [0.0, 0.1, 0.2, 0.25, 0.3],
                    "wordEndTimeSeconds": [0.1, 0.2, 0.25, 0.3, 0.4],
                }
            },
        }
    )

    service = InworldHttpTTSService(
        api_key="test-key",
        aiohttp_session=_FakeHttpSession([resp]),
        streaming=False,
        sample_rate=16000,
    )
    down, _ = await run_test(service, frames_to_send=[TTSSpeakFrame("At 12:30")])

    assert any(isinstance(f, TTSAudioRawFrame) for f in down)
    text_frames = [f for f in down if isinstance(f, TTSTextFrame)]
    assert [f.text for f in text_frames] == ["At", "12:30"]
    assert text_frames[1].pts - text_frames[0].pts == seconds_to_nanoseconds(0.2)

    stop_idx = next(i for i, f in enumerate(down) if isinstance(f, TTSStoppedFrame))
    last_text_idx = max(i for i, f in enumerate(down) if isinstance(f, TTSTextFrame))
    assert last_text_idx < stop_idx


@pytest.mark.asyncio
@pytest.mark.parametrize("language", [Language.ZH, None])
async def test_inworld_http_cjk_preserves_word_timestamps(language):
    """HTTP CJK responses preserve per-word timestamps with explicit or default language."""
    resp = _FakeJsonResponse(
        {
            "audioContent": _PCM_B64,
            "timestampInfo": {
                "wordAlignment": {
                    "words": ["你好", "，", "世界", "。"],
                    "wordStartTimeSeconds": [0.0, 0.2, 0.3, 0.5],
                    "wordEndTimeSeconds": [0.2, 0.25, 0.5, 0.55],
                }
            },
        }
    )

    kwargs = (
        {"settings": InworldHttpTTSService.Settings(language=language)}
        if language is not None
        else {}
    )
    service = InworldHttpTTSService(
        api_key="test-key",
        aiohttp_session=_FakeHttpSession([resp]),
        streaming=False,
        sample_rate=16000,
        **kwargs,
    )
    down, _ = await run_test(service, frames_to_send=[TTSSpeakFrame("你好，世界。")])

    text_frames = [f for f in down if isinstance(f, TTSTextFrame)]
    assert [f.text for f in text_frames] == ["你好，", "世界。"]
    assert text_frames[1].pts - text_frames[0].pts == seconds_to_nanoseconds(0.3)
    assert all(f.includes_inter_frame_spaces is (language is not None) for f in text_frames)
