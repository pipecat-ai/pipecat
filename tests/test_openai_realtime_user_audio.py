#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for user-audio streaming in OpenAIRealtimeLLMService.

The service runs in a pipeline against a fake Realtime server, and the tests
check the client events it sends. They cover the manual turn-detection
(server-VAD-disabled) pre-roll behavior, where audio appended to the input
buffer is also kept in a rolling pre-roll that is replayed after an
interruption clears the input buffer; the server-VAD-enabled path, where no
pre-roll is replayed; resampling of pipeline audio to the session's fixed
24 kHz input rate; and the interim transcripts pushed as that audio is
transcribed.
"""

import base64

import pytest

from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    SpeechControlParamsFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.openai.realtime.events import (
    AudioConfiguration,
    AudioInput,
    SessionProperties,
)
from pipecat.services.openai.realtime.llm import (
    AUTOSIZED_USER_AUDIO_PREROLL_MARGIN_SECS,
    OpenAIRealtimeLLMService,
)
from pipecat.tests.utils import SleepFrame, WaitUntilFrame
from tests.openai_realtime_helpers import FakeRealtimeServer, ServerEventFrame, run_realtime
from tests.websocket_service_helpers import FrameCollector

# The session's fixed input rate.
SAMPLE_RATE = 24000

APPEND = "input_audio_buffer.append"
CLEAR = "input_audio_buffer.clear"
CANCEL = "response.cancel"

# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _make_service(*, manual_turn_detection: bool, preroll_secs: float | None = None):
    if manual_turn_detection:
        settings = OpenAIRealtimeLLMService.Settings(
            session_properties=SessionProperties(
                audio=AudioConfiguration(input=AudioInput(turn_detection=False))
            )
        )
    else:
        settings = None

    return OpenAIRealtimeLLMService(
        api_key="test-key",
        settings=settings,
        user_audio_preroll_secs=preroll_secs,
    )


async def _run(service: OpenAIRealtimeLLMService, *frames: Frame) -> FakeRealtimeServer:
    """Run frames through the service and return the server it talked to."""
    server = FakeRealtimeServer()
    await run_realtime(service, server, [*frames, SleepFrame(sleep=0.05)])
    return server


def _audio_frame(*, sample_rate: int = SAMPLE_RATE, data: bytes = b"\x01\x02" * 160):
    return InputAudioRawFrame(audio=data, sample_rate=sample_rate, num_channels=1)


def _appended(server: FakeRealtimeServer) -> list[bytes]:
    """The audio of every append, decoded."""
    return [base64.b64decode(e["audio"]) for e in server.events(APPEND)]


def _audio_kinds(server: FakeRealtimeServer) -> list[str]:
    return server.sent_types(APPEND, CLEAR, CANCEL)


def _one_second(sample_rate: int) -> list[Frame]:
    """1s of audio in 20ms frames, the way an input transport delivers it."""
    frame_bytes = sample_rate * 2 // 50
    return [
        _audio_frame(sample_rate=sample_rate, data=b"\x01\x02" * (frame_bytes // 2))
        for _ in range(50)
    ]


# ---------------------------------------------------------------------------
# Manual turn detection: maintain and replay the pre-roll
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_manual_mode_appends_audio():
    """Audio is appended to the input buffer as it arrives."""
    service = _make_service(manual_turn_detection=True)

    server = await _run(service, _audio_frame(data=b"\xaa\xbb"), _audio_frame(data=b"\xcc\xdd"))

    assert _audio_kinds(server) == [APPEND, APPEND]
    assert _appended(server) == [b"\xaa\xbb", b"\xcc\xdd"]


@pytest.mark.asyncio
async def test_manual_mode_replays_preroll_after_interruption():
    """An interruption clears the input buffer, then replays the buffered onset."""
    service = _make_service(manual_turn_detection=True)

    server = await _run(
        service,
        _audio_frame(data=b"\xaa\xbb"),
        _audio_frame(data=b"\xcc\xdd"),
        InterruptionFrame(),
        InterruptionFrame(),
    )

    # Clear must come before the replay append, and the response cancel after.
    assert _audio_kinds(server) == [APPEND, APPEND, CLEAR, APPEND, CANCEL, CLEAR, APPEND, CANCEL]
    # Each replay re-appends the full buffered onset: the pre-roll is a rolling
    # window, so a later interruption replays it again.
    assert _appended(server)[2:] == [b"\xaa\xbb\xcc\xdd", b"\xaa\xbb\xcc\xdd"]


@pytest.mark.asyncio
async def test_manual_mode_interruption_with_empty_buffer_skips_replay():
    """With nothing buffered, the interruption clears and cancels but replays nothing."""
    service = _make_service(manual_turn_detection=True)

    server = await _run(service, InterruptionFrame())

    assert _audio_kinds(server) == [CLEAR, CANCEL]


@pytest.mark.asyncio
async def test_manual_mode_preroll_capped_to_default_window():
    """Before VAD params are known, the pre-roll keeps DEFAULT_USER_AUDIO_PREROLL_SECS."""
    service = _make_service(manual_turn_detection=True)

    # 1s at 24kHz mono / 16-bit = 48000 bytes; the replay should hold the most
    # recent 0.5s = 24000 bytes.
    server = await _run(service, _audio_frame(data=bytes(48000)), InterruptionFrame())

    assert len(_appended(server)[-1]) == 24000


@pytest.mark.asyncio
async def test_manual_mode_preroll_sized_from_vad_start_secs():
    """A SpeechControlParamsFrame sizes the pre-roll to start_secs + margin."""
    service = _make_service(manual_turn_detection=True)

    start_secs = 0.5
    # Send 2s of audio, comfortably more than the window, so the replay is
    # capped to (start_secs + margin), not limited by how much we sent.
    server = await _run(
        service,
        SpeechControlParamsFrame(vad_params=VADParams(start_secs=start_secs)),
        _audio_frame(data=bytes(96000)),
        InterruptionFrame(),
    )

    # 24kHz mono / 16-bit = 2 bytes/sample.
    expected = int(24000 * 1 * 2 * (start_secs + AUTOSIZED_USER_AUDIO_PREROLL_MARGIN_SECS))
    assert len(_appended(server)[-1]) == expected


@pytest.mark.asyncio
async def test_manual_mode_preroll_override_pins_value_and_ignores_vad_params():
    """An explicit user_audio_preroll_secs pins the pre-roll; VAD params don't resize it."""
    service = _make_service(manual_turn_detection=True, preroll_secs=0.1)

    server = await _run(
        service,
        SpeechControlParamsFrame(vad_params=VADParams(start_secs=0.5)),
        _audio_frame(data=bytes(48000)),
        InterruptionFrame(),
    )

    # 0.1s at 24kHz mono / 16-bit = 4800 bytes.
    assert len(_appended(server)[-1]) == 4800


# ---------------------------------------------------------------------------
# Server-side turn detection: no clear/replay on interruption
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_server_mode_appends_audio():
    """With server-side turn detection, audio is appended to the input buffer."""
    service = _make_service(manual_turn_detection=False)

    server = await _run(service, _audio_frame(data=b"\xaa\xbb"), _audio_frame(data=b"\xcc\xdd"))

    assert _audio_kinds(server) == [APPEND, APPEND]
    assert _appended(server) == [b"\xaa\xbb", b"\xcc\xdd"]


@pytest.mark.asyncio
async def test_server_mode_interruption_does_not_clear_or_replay():
    """With server-side turn detection, an interruption doesn't touch the input buffer."""
    service = _make_service(manual_turn_detection=False)

    server = await _run(service, _audio_frame(data=b"\xaa\xbb"), InterruptionFrame())

    assert _audio_kinds(server) == [APPEND]


# ---------------------------------------------------------------------------
# Resampling to the session's 24 kHz input rate
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pipeline_audio_is_resampled_to_24khz():
    """16 kHz pipeline audio reaches the input buffer as 24 kHz audio."""
    service = _make_service(manual_turn_detection=False)

    server = await _run(service, *_one_second(16000))

    sent = sum(len(audio) for audio in _appended(server))
    # 1s at 24kHz is 48000 bytes, less what the streaming resampler still holds.
    assert 46000 <= sent <= 48000


@pytest.mark.asyncio
async def test_preroll_holds_resampled_audio():
    """The pre-roll holds 24 kHz audio, sized at 24 kHz, whatever the pipeline rate."""
    service = _make_service(manual_turn_detection=True)

    server = await _run(service, *_one_second(16000), InterruptionFrame())

    # The default 0.5s window at 24kHz mono / 16-bit.
    assert len(_appended(server)[-1]) == 24000


# ---------------------------------------------------------------------------
# Transcripts of the user's audio
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_interim_transcripts_hold_the_transcript_so_far():
    """The API sends only the new words, and items can overlap."""

    def event(kind: str, item_id: str, **fields) -> ServerEventFrame:
        event_type = f"conversation.item.input_audio_transcription.{kind}"
        return ServerEventFrame(
            {"type": event_type, "item_id": item_id, "content_index": 0, **fields}
        )

    upstream = FrameCollector(FrameDirection.UPSTREAM)
    await run_realtime(
        Pipeline([upstream, _make_service(manual_turn_detection=False)]),
        FakeRealtimeServer(),
        [
            event("delta", "item_1", delta="Wait,"),
            event("delta", "item_1", delta=" stop"),
            event("delta", "item_2", delta="What"),
            event("delta", "item_1", delta=" there."),
            event("completed", "item_1", transcript="Wait, stop there."),
            event("delta", "item_2", delta=" time"),
            event("failed", "item_2", error={"type": "server_error", "message": "Failed"}),
            event("delta", "item_2", delta="What day"),
            WaitUntilFrame(lambda: len(upstream.of_type(InterimTranscriptionFrame)) == 6),
        ],
    )

    assert [f.text for f in upstream.of_type(InterimTranscriptionFrame)] == [
        "Wait,",
        "Wait, stop",
        "What",
        "Wait, stop there.",
        "What time",
        "What day",
    ]
