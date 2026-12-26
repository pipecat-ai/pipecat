#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for user-audio streaming in GeminiLiveLLMService.

These tests run the service in a pipeline against a fake Live session and
assert on the ``send_realtime_input`` calls the session records.
They cover the server-VAD-disabled activity-window contract (audio is buffered
while the user isn't in a turn and the pre-roll is replayed after activity_start)
and the server-VAD-enabled path (audio is streamed continuously).
"""

import contextlib
from collections.abc import AsyncIterator

import pytest

from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    InputAudioRawFrame,
    LLMContextFrame,
    SpeechControlParamsFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.google.gemini_live.llm import (
    AUTOSIZED_USER_AUDIO_PREROLL_MARGIN_SECS,
    GeminiLiveLLMService,
    GeminiVADParams,
)
from tests.gemini_live_helpers import FakeLiveAPI, FakeLiveSession, LivePipeline

# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _audio_payloads(session: FakeLiveSession) -> list[bytes]:
    return [c["audio"].data for c in session.realtime_inputs() if "audio" in c]


def _kinds(session: FakeLiveSession) -> list[str]:
    """Ordered list of realtime input kinds: 'audio', 'activity_start', 'activity_end'."""
    kinds = []
    for c in session.realtime_inputs():
        if "audio" in c:
            kinds.append("audio")
        elif "activity_start" in c:
            kinds.append("activity_start")
        elif "activity_end" in c:
            kinds.append("activity_end")
    return kinds


@contextlib.asynccontextmanager
async def _running(
    *, vad_disabled: bool, preroll_secs: float | None = None
) -> AsyncIterator[tuple[LivePipeline, FakeLiveSession]]:
    """Run a service connected to a fake session and ready for realtime input.

    The service takes realtime input once its first context has been handled;
    an empty context leaves nothing to seed the session with.
    """
    live = FakeLiveAPI()
    vad = GeminiVADParams(disabled=True) if vad_disabled else None
    service = live.service(
        settings=GeminiLiveLLMService.Settings(vad=vad),
        user_audio_preroll_secs=preroll_secs,
    )
    pipeline = LivePipeline(service)
    async with pipeline.running():
        await live.connected()
        await pipeline.send(LLMContextFrame(context=LLMContext()))
        yield pipeline, live.session


def _audio_frame(
    *, sample_rate: int = 16000, data: bytes = b"\x01\x02" * 160
) -> InputAudioRawFrame:
    return InputAudioRawFrame(audio=data, sample_rate=sample_rate, num_channels=1)


# ---------------------------------------------------------------------------
# Manual-VAD mode: honor the activity-window contract
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_manual_vad_buffers_audio_until_turn_starts():
    """While idle, audio is buffered as pre-roll and not streamed to the service."""
    async with _running(vad_disabled=True) as (pipeline, session):
        await pipeline.send(_audio_frame(data=b"\xaa\xbb"), _audio_frame(data=b"\xcc\xdd"))

        assert _kinds(session) == [], "idle audio must be buffered, not sent"


@pytest.mark.asyncio
async def test_manual_vad_flushes_preroll_after_activity_start():
    """activity_start is followed by a replay of the buffered pre-roll audio."""
    async with _running(vad_disabled=True) as (pipeline, session):
        await pipeline.send(_audio_frame(data=b"\xaa\xbb"), _audio_frame(data=b"\xcc\xdd"))
        await pipeline.send(UserStartedSpeakingFrame())

        # activity_start must come first, immediately followed by the pre-roll audio.
        assert _kinds(session) == ["activity_start", "audio"]
        assert _audio_payloads(session) == [b"\xaa\xbb\xcc\xdd"], (
            "pre-roll must replay buffered onset"
        )


@pytest.mark.asyncio
async def test_manual_vad_streams_audio_during_turn():
    """Once the turn has started, audio is streamed in-band."""
    async with _running(vad_disabled=True) as (pipeline, session):
        await pipeline.send(UserStartedSpeakingFrame())
        # No pre-roll buffered yet, so only activity_start was sent.
        assert _kinds(session) == ["activity_start"]

        await pipeline.send(_audio_frame(data=b"\x11\x22"), _audio_frame(data=b"\x33\x44"))

        assert _kinds(session) == ["activity_start", "audio", "audio"]
        assert _audio_payloads(session) == [b"\x11\x22", b"\x33\x44"]


@pytest.mark.asyncio
async def test_manual_vad_sends_activity_end_on_turn_stop():
    """Turn stop sends activity_end."""
    async with _running(vad_disabled=True) as (pipeline, session):
        await pipeline.send(
            UserStartedSpeakingFrame(),
            _audio_frame(data=b"\x11\x22"),
            UserStoppedSpeakingFrame(),
        )

        assert _kinds(session) == ["activity_start", "audio", "activity_end"]


@pytest.mark.asyncio
async def test_manual_vad_preroll_capped_to_default_window():
    """Before VAD params are known, the pre-roll keeps DEFAULT_USER_AUDIO_PREROLL_SECS."""
    async with _running(vad_disabled=True) as (pipeline, session):
        # One full second of audio at 16kHz mono / 16-bit = 32000 bytes; the
        # pre-roll keeps only the most recent DEFAULT_USER_AUDIO_PREROLL_SECS
        # (0.5s) = 16000 bytes.
        one_second = bytes(32000)
        await pipeline.send(_audio_frame(sample_rate=16000, data=one_second))
        await pipeline.send(UserStartedSpeakingFrame())

        assert sum(len(p) for p in _audio_payloads(session)) == 16000


@pytest.mark.asyncio
async def test_manual_vad_preroll_sized_from_vad_start_secs():
    """A SpeechControlParamsFrame sizes the pre-roll to start_secs + margin."""
    start_secs = 0.5
    async with _running(vad_disabled=True) as (pipeline, session):
        await pipeline.send(SpeechControlParamsFrame(vad_params=VADParams(start_secs=start_secs)))

        # Send 2s of audio, comfortably more than the window, so the pre-roll
        # is capped to (start_secs + margin), not limited by how much we sent.
        await pipeline.send(_audio_frame(sample_rate=16000, data=bytes(64000)))
        await pipeline.send(UserStartedSpeakingFrame())

        # 16kHz mono / 16-bit = 2 bytes/sample.
        expected = int(16000 * 1 * 2 * (start_secs + AUTOSIZED_USER_AUDIO_PREROLL_MARGIN_SECS))
        assert sum(len(p) for p in _audio_payloads(session)) == expected


@pytest.mark.asyncio
async def test_manual_vad_preroll_override_pins_value_and_ignores_vad_params():
    """An explicit user_audio_preroll_secs pins the pre-roll; VAD params don't resize it.

    This is the escape hatch for setups using a non-default turn-start strategy,
    where the onset-to-turn-start gap isn't governed by VAD start_secs.
    """
    async with _running(vad_disabled=True, preroll_secs=0.1) as (pipeline, session):
        # The override must win over an incoming SpeechControlParamsFrame.
        await pipeline.send(SpeechControlParamsFrame(vad_params=VADParams(start_secs=0.5)))

        one_second = bytes(32000)
        await pipeline.send(_audio_frame(sample_rate=16000, data=one_second))
        await pipeline.send(UserStartedSpeakingFrame())

        # 0.1s at 16kHz mono / 16-bit = int(16000 * 1 * 2 * 0.1) = 3200 bytes.
        assert sum(len(p) for p in _audio_payloads(session)) == 3200


# ---------------------------------------------------------------------------
# Server-VAD mode: stream continuously
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_server_vad_streams_audio_when_idle():
    """With server-side VAD, audio is streamed continuously, even while idle."""
    async with _running(vad_disabled=False) as (pipeline, session):
        await pipeline.send(_audio_frame(data=b"\xaa\xbb"), _audio_frame(data=b"\xcc\xdd"))

        assert _kinds(session) == ["audio", "audio"]
        assert _audio_payloads(session) == [b"\xaa\xbb", b"\xcc\xdd"]


@pytest.mark.asyncio
async def test_server_vad_does_not_send_activity_markers():
    """With server-side VAD, the client doesn't send activity_start/_end."""
    async with _running(vad_disabled=False) as (pipeline, session):
        await pipeline.send(UserStartedSpeakingFrame(), UserStoppedSpeakingFrame())

        assert "activity_start" not in _kinds(session)
        assert "activity_end" not in _kinds(session)
