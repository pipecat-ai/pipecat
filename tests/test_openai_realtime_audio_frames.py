#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for audio frame emission in OpenAIRealtimeLLMService.

These tests run the service against a fake Realtime server that sends
scripted server events, and assert on the frames pushed downstream and the
truncation sent on an interruption. They cover single-item responses (the
common case) and multi-item responses (the ``gpt-realtime-2`` pattern), in
both overlapping and non-overlapping orderings of
``response.output_audio.done`` events.
"""

import base64
from typing import Any

import pytest

from pipecat.frames.frames import (
    Frame,
    InterruptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService
from pipecat.tests.utils import SleepFrame
from tests.openai_realtime_helpers import FakeRealtimeServer, ServerEventFrame, run_realtime

# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _audio_delta(
    *,
    response_id: str,
    item_id: str,
    output_index: int,
    content_index: int = 0,
    audio_bytes: bytes = b"\x00" * 480,
) -> dict[str, Any]:
    """Build a ``response.output_audio.delta`` event dict."""
    return {
        "type": "response.output_audio.delta",
        "event_id": f"evt_delta_{item_id}_{len(audio_bytes)}",
        "response_id": response_id,
        "item_id": item_id,
        "output_index": output_index,
        "content_index": content_index,
        "delta": base64.b64encode(audio_bytes).decode("ascii"),
    }


def _audio_done(
    *,
    response_id: str,
    item_id: str,
    output_index: int,
    content_index: int = 0,
) -> dict[str, Any]:
    """Build a ``response.output_audio.done`` event dict."""
    return {
        "type": "response.output_audio.done",
        "event_id": f"evt_done_{item_id}",
        "response_id": response_id,
        "item_id": item_id,
        "output_index": output_index,
        "content_index": content_index,
    }


def _response_done(*, response_id: str) -> dict[str, Any]:
    """Build a ``response.done`` event dict with minimal valid usage stats."""
    return {
        "type": "response.done",
        "event_id": f"evt_response_done_{response_id}",
        "response": {
            "id": response_id,
            "object": "realtime.response",
            "status": "completed",
            "status_details": None,
            "output": [],
            "usage": {
                "total_tokens": 10,
                "input_tokens": 5,
                "output_tokens": 5,
                "input_token_details": {
                    "cached_tokens": 0,
                    "text_tokens": 5,
                    "audio_tokens": 0,
                },
                "output_token_details": {
                    "text_tokens": 5,
                    "audio_tokens": 0,
                },
            },
        },
    }


async def _drive(scripted: list[dict[str, Any]]) -> tuple[list[Frame], FakeRealtimeServer]:
    """Have the server send scripted events, then interrupt the bot.

    The interruption truncates the audio item the service is tracking.
    Returns the frames the service pushed downstream and the server.
    """
    frames: list[Frame] = [ServerEventFrame(event) for event in scripted]
    frames += [SleepFrame(sleep=0.1), InterruptionFrame(), SleepFrame(sleep=0.05)]
    server = FakeRealtimeServer()
    down, _ = await run_realtime(OpenAIRealtimeLLMService(api_key="test-key"), server, frames)
    return down, server


def _of_types(frames: list[Frame], *types) -> list[Frame]:
    return [f for f in frames if isinstance(f, types)]


def _truncates(server: FakeRealtimeServer) -> list[dict[str, Any]]:
    return server.events("conversation.item.truncate")


# ---------------------------------------------------------------------------
# Single-item happy path
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_single_item_response_unchanged():
    """A 1-item response emits exactly one Started/Stopped pair around audio."""
    response_id = "resp_single"
    item_a = "item_A"

    scripted = [
        _audio_delta(response_id=response_id, item_id=item_a, output_index=0),
        _audio_delta(response_id=response_id, item_id=item_a, output_index=0),
        _audio_done(response_id=response_id, item_id=item_a, output_index=0),
        _response_done(response_id=response_id),
    ]
    frames, server = await _drive(scripted)

    started = _of_types(frames, TTSStartedFrame)
    stopped = _of_types(frames, TTSStoppedFrame)
    audio = _of_types(frames, TTSAudioRawFrame)

    assert len(started) == 1, "single-item should push exactly one TTSStartedFrame"
    assert len(stopped) == 1, "single-item should push exactly one TTSStoppedFrame"
    assert len(audio) == 2, "should push one TTSAudioRawFrame per delta"

    # Started precedes all audio; Stopped follows all audio.
    started_idx = frames.index(started[0])
    stopped_idx = frames.index(stopped[0])
    assert all(started_idx < frames.index(f) < stopped_idx for f in audio)

    # Tracking points at the single item.
    assert [t["item_id"] for t in _truncates(server)] == [item_a]


# ---------------------------------------------------------------------------
# Single-item interrupt
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_interrupt_during_single_item_truncates_against_that_item():
    """Interrupting mid-stream sends a truncate event for the active item."""
    response_id = "resp_single_interrupt"
    item_a = "item_A"

    # Interrupt mid-stream (before audio.done / response.done).
    scripted = [
        _audio_delta(response_id=response_id, item_id=item_a, output_index=0),
        _audio_delta(response_id=response_id, item_id=item_a, output_index=0),
    ]
    _, server = await _drive(scripted)

    truncates = _truncates(server)
    assert len(truncates) == 1, "interrupt should send exactly one truncate event"
    assert truncates[0]["item_id"] == item_a
    assert truncates[0]["content_index"] == 0
    assert truncates[0]["audio_end_ms"] >= 0


# ---------------------------------------------------------------------------
# Multi-item: overlapping audio.done (matches gpt-realtime-2 reproductions)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_multi_item_response_overlapping_emits_single_tts_turn():
    """Both audio.done events arrive after item B has started: one TTS pair."""
    response_id = "resp_multi_overlap"
    item_a = "item_A"
    item_b = "item_B"

    scripted = [
        _audio_delta(response_id=response_id, item_id=item_a, output_index=0),
        _audio_delta(response_id=response_id, item_id=item_a, output_index=0),
        # item B begins before item A's audio.done arrives
        _audio_delta(response_id=response_id, item_id=item_b, output_index=1),
        _audio_delta(response_id=response_id, item_id=item_b, output_index=1),
        _audio_done(response_id=response_id, item_id=item_a, output_index=0),
        _audio_done(response_id=response_id, item_id=item_b, output_index=1),
        _response_done(response_id=response_id),
    ]
    frames, server = await _drive(scripted)

    started = _of_types(frames, TTSStartedFrame)
    stopped = _of_types(frames, TTSStoppedFrame)
    audio = _of_types(frames, TTSAudioRawFrame)

    assert len(started) == 1, "multi-item turn should emit exactly one TTSStartedFrame"
    assert len(stopped) == 1, "multi-item turn should emit exactly one TTSStoppedFrame"
    assert len(audio) == 4, "all four audio deltas should be forwarded in order"

    # Stopped is pushed on response.done, after both audio.done events.
    last_audio_idx = max(i for i, f in enumerate(frames) if isinstance(f, TTSAudioRawFrame))
    stopped_idx = frames.index(stopped[0])
    assert stopped_idx > last_audio_idx, (
        "TTSStoppedFrame should be pushed at response.done, after all audio frames"
    )

    # All audio frames fall strictly between the bracketing pair.
    started_idx = frames.index(started[0])
    assert all(started_idx < frames.index(f) < stopped_idx for f in audio)

    # Last-item-wins truncation tracking.
    assert [t["item_id"] for t in _truncates(server)] == [item_b]


# ---------------------------------------------------------------------------
# Multi-item: non-overlapping audio.done (theoretical future-proofing)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_multi_item_response_non_overlapping_emits_single_tts_turn():
    """audio.done A arrives before item B begins: still one TTS pair."""
    response_id = "resp_multi_seq"
    item_a = "item_A"
    item_b = "item_B"

    scripted = [
        _audio_delta(response_id=response_id, item_id=item_a, output_index=0),
        _audio_delta(response_id=response_id, item_id=item_a, output_index=0),
        _audio_done(response_id=response_id, item_id=item_a, output_index=0),
        _audio_delta(response_id=response_id, item_id=item_b, output_index=1),
        _audio_delta(response_id=response_id, item_id=item_b, output_index=1),
        _audio_done(response_id=response_id, item_id=item_b, output_index=1),
        _response_done(response_id=response_id),
    ]
    frames, server = await _drive(scripted)

    started = _of_types(frames, TTSStartedFrame)
    stopped = _of_types(frames, TTSStoppedFrame)
    audio = _of_types(frames, TTSAudioRawFrame)

    assert len(started) == 1, "even with non-overlapping done events, only one Started"
    assert len(stopped) == 1, "even with non-overlapping done events, only one Stopped"
    assert len(audio) == 4

    started_idx = frames.index(started[0])
    stopped_idx = frames.index(stopped[0])
    assert all(started_idx < frames.index(f) < stopped_idx for f in audio)

    assert [t["item_id"] for t in _truncates(server)] == [item_b]


# ---------------------------------------------------------------------------
# Multi-item interrupt: truncates against the active (latest) item
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_interrupt_during_second_item_truncates_against_second_item():
    """Interrupt during item B's audio sends truncate for item B (last-item-wins)."""
    response_id = "resp_multi_interrupt"
    item_a = "item_A"
    item_b = "item_B"

    scripted = [
        _audio_delta(response_id=response_id, item_id=item_a, output_index=0),
        _audio_delta(response_id=response_id, item_id=item_a, output_index=0),
        _audio_delta(response_id=response_id, item_id=item_b, output_index=1),
        _audio_delta(response_id=response_id, item_id=item_b, output_index=1),
    ]
    _, server = await _drive(scripted)

    truncates = _truncates(server)
    assert len(truncates) == 1
    assert truncates[0]["item_id"] == item_b, "must truncate the active (latest) item"
    assert truncates[0]["content_index"] == 0
