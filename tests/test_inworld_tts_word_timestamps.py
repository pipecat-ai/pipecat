#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for Inworld TTS word-timestamp assembly, flushing, and CJK spacing."""

import base64
import json

import pytest

from pipecat.frames.frames import TTSAudioRawFrame, TTSStoppedFrame
from pipecat.services.inworld.tts import InworldHttpTTSService, InworldTTSService
from pipecat.transcriptions.language import Language
from pipecat.utils.context.word_timestamp_tracker import WordTimestamp

_PCM_B64 = base64.b64encode(b"\x00\x01" * 160).decode("ascii")


def _ws_alignment_msg(
    context_id: str,
    words: list[str],
    starts: list[float],
    ends: list[float] | None = None,
) -> str:
    return json.dumps(
        {
            "result": {
                "contextId": context_id,
                "audioChunk": {
                    "audioContent": _PCM_B64,
                    "timestampInfo": {
                        "wordAlignment": {
                            "words": words,
                            "wordStartTimeSeconds": starts,
                            "wordEndTimeSeconds": ends or [s + 0.05 for s in starts],
                        }
                    },
                },
            }
        }
    )


async def _run_ws_messages(service: InworldTTSService, raw_messages: list[str]) -> list[object]:
    queued: list[object] = []

    async def messages():
        for raw in raw_messages:
            yield raw

    async def append(context_id, frame):
        if isinstance(frame, TTSStoppedFrame) or frame is None:
            await service.flush_word_timestamps(context_id)
        queued.append(frame)

    service._websocket = messages()
    service.audio_context_available = lambda ctx_id: True
    service.append_to_audio_context = append
    service.remove_audio_context = lambda ctx_id: append(ctx_id, None)
    await service._receive_messages()
    return queued


@pytest.mark.asyncio
async def test_inworld_ws_flush_completed_separates_generations_and_keeps_clock_times():
    """flushCompleted releases a trailing word before the next generation starts."""
    service = InworldTTSService(api_key="test-key")
    queued = await _run_ws_messages(
        service,
        [
            _ws_alignment_msg("ctx-1", ["At", " ", "9", ":"], [0.0, 0.1, 0.2, 0.25]),
            _ws_alignment_msg("ctx-1", ["00", "."], [0.3, 0.35], [0.35, 0.4]),
            json.dumps({"result": {"contextId": "ctx-1", "flushCompleted": {}}}),
            _ws_alignment_msg("ctx-1", ["$", "50", "."], [0.0, 0.1, 0.2], [0.1, 0.2, 0.25]),
            json.dumps({"result": {"contextId": "ctx-1", "contextClosed": {}}}),
        ],
    )

    words = [item for item in queued if isinstance(item, WordTimestamp)]
    assert [(w.word, round(w.timestamp, 2)) for w in words] == [
        ("At", 0.0),
        ("9:00.", 0.2),
        ("$50.", 0.4),
    ]
    assert all(not w.includes_inter_frame_spaces for w in words)

    # Final flushed word is queued strictly before TTSStoppedFrame.
    stop_idx = next(i for i, item in enumerate(queued) if isinstance(item, TTSStoppedFrame))
    last_word_idx = max(i for i, item in enumerate(queued) if isinstance(item, WordTimestamp))
    assert last_word_idx < stop_idx


@pytest.mark.asyncio
async def test_inworld_ws_cjk_uses_inter_frame_spaces_without_buffering():
    """Chinese/Japanese streams keep per-token spacing and do not concatenate across tokens."""
    service = InworldTTSService(
        api_key="test-key",
        settings=InworldTTSService.Settings(language=Language.JA),
    )
    queued = await _run_ws_messages(
        service,
        [
            _ws_alignment_msg("ctx-ja", ["こんにちは", "、", "世界", "。"], [0.0, 0.2, 0.3, 0.5]),
        ],
    )

    words = [item for item in queued if isinstance(item, WordTimestamp)]
    assert [w.word for w in words] == ["こんにちは、", "世界。"]
    assert all(w.includes_inter_frame_spaces for w in words)
    assert service._word_token_buffers == {}


class _FakeStreamContent:
    def __init__(self, lines: list[dict]):
        self._payload = ("\n".join(json.dumps(line) for line in lines) + "\n").encode("utf-8")

    async def iter_any(self):
        yield self._payload


class _FakeStreamingResponse:
    def __init__(self, lines: list[dict]):
        self.content = _FakeStreamContent(lines)


class _FakeJsonResponse:
    def __init__(self, payload: dict):
        self._payload = payload

    async def json(self):
        return self._payload


@pytest.mark.asyncio
async def test_inworld_http_streaming_flushes_at_response_end():
    """Back-to-back streaming HTTP responses in one context flush before the next sentence."""
    service = InworldHttpTTSService(api_key="test-key", aiohttp_session=object())
    queued: list[WordTimestamp] = []

    async def append(context_id, frame):
        if isinstance(frame, WordTimestamp):
            queued.append(frame)

    service.audio_context_available = lambda ctx_id: True
    service.append_to_audio_context = append

    resp1 = _FakeStreamingResponse(
        [
            {
                "result": {
                    "audioContent": _PCM_B64,
                    "timestampInfo": {
                        "wordAlignment": {
                            "words": ["Meet", " ", "at", " ", "9", ":"],
                            "wordStartTimeSeconds": [0.0, 0.1, 0.2, 0.3, 0.4, 0.45],
                            "wordEndTimeSeconds": [0.1, 0.2, 0.3, 0.4, 0.45, 0.5],
                        }
                    },
                }
            },
            {
                "result": {
                    "audioContent": _PCM_B64,
                    "timestampInfo": {
                        "wordAlignment": {
                            "words": ["00", "."],
                            "wordStartTimeSeconds": [0.5, 0.55],
                            "wordEndTimeSeconds": [0.55, 0.6],
                        }
                    },
                }
            },
        ]
    )
    resp2 = _FakeStreamingResponse(
        [
            {
                "result": {
                    "audioContent": _PCM_B64,
                    "timestampInfo": {
                        "wordAlignment": {
                            "words": ["$", "50", "."],
                            "wordStartTimeSeconds": [0.0, 0.1, 0.2],
                            "wordEndTimeSeconds": [0.1, 0.2, 0.25],
                        }
                    },
                }
            }
        ]
    )

    frames1 = [f async for f in service._process_streaming_response(resp1, "ctx-http")]
    frames2 = [f async for f in service._process_streaming_response(resp2, "ctx-http")]

    assert any(isinstance(f, TTSAudioRawFrame) for f in frames1)
    assert any(isinstance(f, TTSAudioRawFrame) for f in frames2)
    assert [(w.word, round(w.timestamp, 2)) for w in queued] == [
        ("Meet", 0.0),
        ("at", 0.2),
        ("9:00.", 0.4),
        ("$50.", 0.6),
    ]


@pytest.mark.asyncio
async def test_inworld_http_non_streaming_flushes_before_yielding_audio():
    """Non-streaming HTTP responses flush their final word before yielding audio frames."""
    service = InworldHttpTTSService(
        api_key="test-key", aiohttp_session=object(), streaming=False, sample_rate=16000
    )
    service._sample_rate = 16000
    events: list[str] = []

    async def append(context_id, frame):
        if isinstance(frame, WordTimestamp):
            events.append(f"word:{frame.word}")

    service.audio_context_available = lambda ctx_id: True
    service.append_to_audio_context = append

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

    async for frame in service._process_non_streaming_response(resp, "ctx-http"):
        if isinstance(frame, TTSAudioRawFrame):
            events.append("audio")

    assert events == ["word:At", "word:12:30", "audio"]


@pytest.mark.asyncio
async def test_inworld_http_cjk_uses_inter_frame_spaces():
    """HTTP CJK responses mark tokens with includes_inter_frame_spaces=True."""
    service = InworldHttpTTSService(
        api_key="test-key",
        aiohttp_session=object(),
        streaming=False,
        sample_rate=16000,
        settings=InworldHttpTTSService.Settings(language=Language.ZH),
    )
    service._sample_rate = 16000
    queued: list[WordTimestamp] = []

    async def append(context_id, frame):
        if isinstance(frame, WordTimestamp):
            queued.append(frame)

    service.audio_context_available = lambda ctx_id: True
    service.append_to_audio_context = append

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

    _ = [f async for f in service._process_non_streaming_response(resp, "ctx-zh")]

    assert [w.word for w in queued] == ["你好，", "世界。"]
    assert all(w.includes_inter_frame_spaces for w in queued)
    assert service._word_token_buffers == {}
