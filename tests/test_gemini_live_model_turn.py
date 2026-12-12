#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for multi-part model_turn handling in GeminiLiveLLMService."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from pipecat.frames.frames import (
    LLMFullResponseStartFrame,
    LLMTextFrame,
    LLMThoughtEndFrame,
    LLMThoughtStartFrame,
    LLMThoughtTextFrame,
    TTSAudioRawFrame,
)
from pipecat.services.google.gemini_live.llm import GeminiLiveLLMService


def _make_service(sample_rate: int = 24000) -> GeminiLiveLLMService:
    """Construct a GeminiLiveLLMService with a capturing push_frame stub."""
    service = GeminiLiveLLMService(api_key="test-key")
    service._sample_rate = sample_rate
    service.stop_ttfb_metrics = AsyncMock()  # type: ignore[method-assign]
    service._set_bot_is_responding = AsyncMock(  # type: ignore[method-assign]
        side_effect=lambda value: setattr(service, "_bot_is_responding", value)
    )

    pushed = []

    async def _capture(frame, direction=None):
        pushed.append(frame)

    service.push_frame = _capture  # type: ignore[method-assign]
    service.pushed_frames = pushed  # type: ignore[attr-defined]
    return service


def _part(*, text=None, thought=False, inline_data=None):
    return SimpleNamespace(text=text, thought=thought, inline_data=inline_data)


def _msg(*parts, grounding_metadata=None):
    return SimpleNamespace(
        server_content=SimpleNamespace(
            model_turn=SimpleNamespace(parts=list(parts)),
            grounding_metadata=grounding_metadata,
        )
    )


@pytest.mark.asyncio
async def test_thought_part_followed_by_audio_part_emits_both():
    service = _make_service(sample_rate=24000)
    pcm = b"\x01\x02" * 240
    msg = _msg(
        _part(text="Thinking...", thought=True),
        _part(inline_data=SimpleNamespace(mime_type="audio/pcm;rate=24000", data=pcm)),
    )

    await service._handle_msg_model_turn(msg)

    pushed = service.pushed_frames  # type: ignore[attr-defined]
    assert [type(f) for f in pushed] == [
        LLMFullResponseStartFrame,
        LLMThoughtStartFrame,
        LLMThoughtTextFrame,
        LLMThoughtEndFrame,
        TTSAudioRawFrame,
    ]
    assert pushed[2].text == "Thinking..."
    assert pushed[4].audio == pcm
    assert pushed[4].sample_rate == 24000
    assert bytes(service._bot_audio_buffer) == pcm


@pytest.mark.asyncio
async def test_text_part_and_multiple_audio_parts_are_all_emitted():
    service = _make_service(sample_rate=24000)
    chunk_1 = b"\x01\x00" * 100
    chunk_2 = b"\x02\x00" * 100
    msg = _msg(
        _part(text="Hello!"),
        _part(inline_data=SimpleNamespace(mime_type="audio/pcm;rate=24000", data=chunk_1)),
        _part(inline_data=SimpleNamespace(mime_type="audio/pcm;rate=24000", data=chunk_2)),
    )

    await service._handle_msg_model_turn(msg)

    pushed = service.pushed_frames  # type: ignore[attr-defined]
    texts = [f.text for f in pushed if isinstance(f, LLMTextFrame)]
    audios = [f.audio for f in pushed if isinstance(f, TTSAudioRawFrame)]
    assert texts == ["Hello!"]
    assert audios == [chunk_1, chunk_2]
    assert bytes(service._bot_audio_buffer) == chunk_1 + chunk_2


@pytest.mark.asyncio
async def test_unrecognized_audio_part_does_not_drop_later_valid_part():
    service = _make_service(sample_rate=24000)
    pcm = b"\x03\x00" * 100
    msg = _msg(
        _part(inline_data=SimpleNamespace(mime_type="audio/unknown", data=b"\xff\xff")),
        _part(inline_data=SimpleNamespace(mime_type="audio/pcm;rate=24000", data=pcm)),
    )

    await service._handle_msg_model_turn(msg)

    audios = [f.audio for f in service.pushed_frames if isinstance(f, TTSAudioRawFrame)]  # type: ignore[attr-defined]
    assert audios == [pcm]
