#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for parking an idle STT connection and opening it again for speech."""

import asyncio
import math
import struct
from collections.abc import AsyncGenerator

import pytest
from pydantic import ValidationError

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    STTMuteFrame,
    STTUpdateSettingsFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.settings import STTSettings
from pipecat.services.soniox.stt import SonioxSTTService, SonioxSTTSettings
from pipecat.services.stt_idle_parking import STTIdleParkingParams
from pipecat.services.stt_service import WebsocketSTTService
from pipecat.tests.utils import SleepFrame, run_test

SAMPLE_RATE = 16000
CHUNK_SECS = 0.04
FINALIZE = b"FINALIZE"


def _pcm_chunk(tag: int) -> bytes:
    """A chunk of constant PCM, which the speech-onset check reads as silence."""
    return tag.to_bytes(2, "little") * int(SAMPLE_RATE * CHUNK_SECS)


def _audio(tag: int) -> InputAudioRawFrame:
    return InputAudioRawFrame(audio=_pcm_chunk(tag), sample_rate=SAMPLE_RATE, num_channels=1)


def _voiced(freq_hz: float) -> InputAudioRawFrame:
    """A chunk of a loud tone, which the speech-onset check reads as speech."""
    num_samples = int(SAMPLE_RATE * 0.05)
    samples = [
        int(12000 * math.sin(2.0 * math.pi * freq_hz * i / SAMPLE_RATE)) for i in range(num_samples)
    ]
    pcm = struct.pack(f"<{num_samples}h", *samples)
    return InputAudioRawFrame(audio=pcm, sample_rate=SAMPLE_RATE, num_channels=1)


def _params(**overrides) -> STTIdleParkingParams:
    values = {
        "idle_secs": 0.05,
        "listening_secs": 0.05,
        "mute_secs": 0.02,
        "preroll_secs": 0.1,
        "wake_on_bot_stopped_speaking": False,
        "wake_on_speech_onset": False,
    }
    values.update(overrides)
    return STTIdleParkingParams(**values)


class _FakeWebsocketSTT(WebsocketSTTService):
    """A websocket STT with a fake connection that records what reaches it.

    Each connection is numbered from 1 in the order it opened. ``sent`` holds
    ``(connection, audio)`` for each send, with ``FINALIZE`` for a finalize.
    """

    def __init__(
        self,
        *,
        connect_secs: float = 0.0,
        failed_connects: int = 0,
        parkable: bool = True,
        **kwargs,
    ):
        super().__init__(
            sample_rate=SAMPLE_RATE, settings=STTSettings(model=None, language=None), **kwargs
        )
        self.connect_secs = connect_secs
        self.failed_connects = failed_connects
        self.parkable = parkable
        # The connection made at pipeline start, already open.
        self.connection = 0
        self.is_open = True
        self.connections_in_use = 1
        self.most_connections_in_use = 1
        self.connect_calls = 0
        self.disconnect_calls = 0
        self.connection_languages: list = [None]
        self.sent: list[tuple[int, bytes]] = []
        self.sent_while_closed = 0

    @property
    def supports_idle_parking(self) -> bool:
        return self.parkable

    def _is_keepalive_ready(self) -> bool:
        return self.is_open

    async def _connect_websocket(self):
        pass

    async def _disconnect_websocket(self):
        pass

    async def _receive_messages(self):
        pass

    async def _connect(self):
        self.connect_calls += 1
        self.connections_in_use += 1
        self.most_connections_in_use = max(self.most_connections_in_use, self.connections_in_use)
        if self.connect_secs:
            await asyncio.sleep(self.connect_secs)
        if self.failed_connects:
            self.failed_connects -= 1
            self.connections_in_use -= 1
            return
        self.connection += 1
        self.connection_languages.append(self._settings.language)
        self.is_open = True

    async def _disconnect(self):
        if self.is_open:
            self.disconnect_calls += 1
            self.connections_in_use -= 1
        self.is_open = False

    async def _update_settings(self, delta: STTSettings):
        changed = await super()._update_settings(delta)
        if "language" in changed:
            await self._request_reconnect()
        return changed

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, VADUserStoppedSpeakingFrame) and not self._is_holding_audio():
            await self._finalize_held_speech()

    async def _finalize_held_speech(self):
        self._record(FINALIZE)

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        self._record(audio)
        yield None

    def _record(self, data: bytes):
        if not self.is_open:
            self.sent_while_closed += 1
        self.sent.append((self.connection, data))


def _sent_after_wake(stt: _FakeWebsocketSTT) -> list[bytes]:
    return [data for connection, data in stt.sent if connection > 0]


def _assert_no_errors(stt: _FakeWebsocketSTT, up_frames):
    assert not any(isinstance(f, ErrorFrame) for f in up_frames)
    assert stt.sent_while_closed == 0
    assert stt.most_connections_in_use == 1


async def _run(stt: _FakeWebsocketSTT, frames: list[Frame]):
    return await run_test(
        stt,
        frames_to_send=frames,
        pipeline_params=PipelineParams(audio_in_sample_rate=SAMPLE_RATE),
    )


def test_preroll_too_short_for_onset_check_is_rejected():
    with pytest.raises(ValidationError):
        STTIdleParkingParams(preroll_secs=0.05)


@pytest.mark.asyncio
async def test_without_idle_parking_the_connection_stays_open():
    stt = _FakeWebsocketSTT()

    _, up_frames = await _run(stt, [_audio(1), SleepFrame(0.2), _audio(2)])

    _assert_no_errors(stt, up_frames)
    assert stt.sent == [(0, _pcm_chunk(1)), (0, _pcm_chunk(2))]
    assert stt.connect_calls == 0


@pytest.mark.asyncio
async def test_idle_connection_parks_and_sends_nothing_more():
    stt = _FakeWebsocketSTT(idle_parking=_params())

    _, up_frames = await _run(
        stt, [_audio(1), SleepFrame(0.2), _audio(2), _audio(3), _audio(4), SleepFrame(0.1)]
    )

    _assert_no_errors(stt, up_frames)
    assert stt.disconnect_calls == 1
    assert stt.connect_calls == 0
    assert stt.sent == [(0, _pcm_chunk(1))]


@pytest.mark.asyncio
async def test_speech_opens_the_connection_and_sends_the_preroll_first():
    stt = _FakeWebsocketSTT(idle_parking=_params(listening_secs=1.0, idle_secs=1.0))

    _, up_frames = await _run(
        stt,
        [
            BotStartedSpeakingFrame(),
            STTMuteFrame(mute=True),
            SleepFrame(0.1),  # parks after mute_secs
            STTMuteFrame(mute=False),
            _audio(2),
            _audio(3),
            VADUserStartedSpeakingFrame(),
            SleepFrame(0.05),
            _audio(4),
        ],
    )

    _assert_no_errors(stt, up_frames)
    assert stt.connect_calls == 1
    assert _sent_after_wake(stt) == [_pcm_chunk(2), _pcm_chunk(3), _pcm_chunk(4)]


@pytest.mark.asyncio
async def test_muted_audio_is_never_held_or_sent():
    stt = _FakeWebsocketSTT(idle_parking=_params())

    _, up_frames = await _run(
        stt,
        [
            STTMuteFrame(mute=True),
            _audio(5),
            SleepFrame(0.1),
            STTMuteFrame(mute=False),
            VADUserStartedSpeakingFrame(),
            SleepFrame(0.05),
            _audio(6),
        ],
    )

    _assert_no_errors(stt, up_frames)
    assert stt.disconnect_calls >= 1
    assert all(data != _pcm_chunk(5) for _, data in stt.sent)
    assert _sent_after_wake(stt)[-1] == _pcm_chunk(6)


@pytest.mark.asyncio
async def test_settings_changed_while_opening_reopen_before_any_audio_is_sent():
    stt = _FakeWebsocketSTT(connect_secs=0.05, idle_parking=_params(listening_secs=1.0))

    _, up_frames = await _run(
        stt,
        [
            STTMuteFrame(mute=True),
            SleepFrame(0.1),  # parked
            STTMuteFrame(mute=False),
            _audio(2),
            VADUserStartedSpeakingFrame(),
            SleepFrame(0.02),  # the first connection is still opening
            STTUpdateSettingsFrame(delta=STTSettings(language="es")),
            SleepFrame(0.15),
            _audio(3),
        ],
    )

    _assert_no_errors(stt, up_frames)
    assert stt.connect_calls == 2
    language = stt.connection_languages[-1]
    assert language is not None
    # Every send after waking went to the connection opened with the new language.
    assert {connection for connection, _ in stt.sent if connection > 0} == {stt.connection}
    assert _sent_after_wake(stt) == [_pcm_chunk(2), _pcm_chunk(3)]


@pytest.mark.asyncio
async def test_reconnect_waits_for_the_user_turn_and_keeps_its_audio():
    stt = _FakeWebsocketSTT(
        connect_secs=0.05, idle_parking=_params(idle_secs=5.0, listening_secs=5.0)
    )

    _, up_frames = await _run(
        stt,
        [
            VADUserStartedSpeakingFrame(),
            STTUpdateSettingsFrame(delta=STTSettings(language="es")),
            _audio(1),
            SleepFrame(0.1),  # no reconnect while the user speaks
            VADUserStoppedSpeakingFrame(),
            UserStoppedSpeakingFrame(),
            SleepFrame(0.01),
            _audio(2),  # held while reconnecting
            SleepFrame(0.1),
            _audio(3),
        ],
    )

    _assert_no_errors(stt, up_frames)
    assert stt.connect_calls == 1
    assert stt.sent == [
        (0, _pcm_chunk(1)),
        (0, FINALIZE),
        (1, _pcm_chunk(2)),
        (1, _pcm_chunk(3)),
    ]


@pytest.mark.asyncio
async def test_speech_end_while_opening_is_finalized_after_its_audio():
    stt = _FakeWebsocketSTT(connect_secs=0.05, idle_parking=_params(listening_secs=1.0))

    _, up_frames = await _run(
        stt,
        [
            STTMuteFrame(mute=True),
            SleepFrame(0.1),
            STTMuteFrame(mute=False),
            VADUserStartedSpeakingFrame(),
            _audio(2),
            VADUserStoppedSpeakingFrame(),  # the connection is still opening
            SleepFrame(0.1),
            _audio(3),
        ],
    )

    _assert_no_errors(stt, up_frames)
    assert _sent_after_wake(stt) == [_pcm_chunk(2), FINALIZE, _pcm_chunk(3)]


@pytest.mark.asyncio
async def test_failed_open_stays_parked_then_retries_with_the_held_audio():
    stt = _FakeWebsocketSTT(failed_connects=1, idle_parking=_params(listening_secs=1.0))

    _, up_frames = await _run(
        stt,
        [
            STTMuteFrame(mute=True),
            SleepFrame(0.1),
            STTMuteFrame(mute=False),
            _audio(2),
            VADUserStartedSpeakingFrame(),
            SleepFrame(0.8),  # the first open fails; the retry follows 0.5s later
            _audio(3),
        ],
    )

    _assert_no_errors(stt, up_frames)
    assert stt.connect_calls == 2
    assert _sent_after_wake(stt)[-1] == _pcm_chunk(3)


@pytest.mark.asyncio
async def test_end_frame_waits_for_a_reopening_connection_to_send_held_audio():
    stt = _FakeWebsocketSTT(connect_secs=0.1, idle_parking=_params(listening_secs=1.0))

    _, up_frames = await _run(
        stt,
        [
            STTMuteFrame(mute=True),
            SleepFrame(0.1),
            STTMuteFrame(mute=False),
            VADUserStartedSpeakingFrame(),
            _audio(2),
        ],
    )

    _assert_no_errors(stt, up_frames)
    assert _sent_after_wake(stt) == [_pcm_chunk(2)]


@pytest.mark.asyncio
async def test_speech_onset_in_the_audio_opens_the_connection_without_vad():
    stt = _FakeWebsocketSTT(idle_parking=_params(listening_secs=1.0, wake_on_speech_onset=True))
    voiced = [_voiced(440.0), _voiced(520.0)]

    _, up_frames = await _run(
        stt,
        [
            STTMuteFrame(mute=True),
            SleepFrame(0.1),
            STTMuteFrame(mute=False),
            *voiced,
            SleepFrame(0.05),
            _audio(3),
        ],
    )

    _assert_no_errors(stt, up_frames)
    assert stt.connect_calls == 1
    assert _sent_after_wake(stt) == [voiced[0].audio, voiced[1].audio, _pcm_chunk(3)]


@pytest.mark.asyncio
async def test_service_without_parking_support_keeps_its_connection():
    stt = _FakeWebsocketSTT(parkable=False, idle_parking=_params())

    _, up_frames = await _run(stt, [_audio(1), SleepFrame(0.2), _audio(2)])

    _assert_no_errors(stt, up_frames)
    assert stt.connect_calls == 0
    assert stt.sent == [(0, _pcm_chunk(1)), (0, _pcm_chunk(2))]


def test_soniox_parks_only_without_agent_text_input():
    assert not SonioxSTTService(api_key="test").supports_idle_parking
    assert SonioxSTTService(
        api_key="test", settings=SonioxSTTSettings(enable_agent_text_input=False)
    ).supports_idle_parking
