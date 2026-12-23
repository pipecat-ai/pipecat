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
from dataclasses import dataclass

import pytest
from pydantic import ValidationError

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    STTMuteFrame,
    STTUpdateSettingsFrame,
    SystemFrame,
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


def _parked() -> list[Frame]:
    """Frames that park the connection: a mute long enough to park, then an unmute."""
    return [STTMuteFrame(mute=True), SleepFrame(0.1), STTMuteFrame(mute=False)]


@dataclass
class _ProviderTurn(SystemFrame):
    """Opens or closes the fake provider's own turn."""

    open: bool


@dataclass
class _Checkpoint(SystemFrame):
    """Records what the fake has sent so far."""


class _FakeWebsocketSTT(WebsocketSTTService):
    """A websocket STT with a fake connection that records what reaches it.

    Each connection is numbered from 1 in the order it opened. ``sent`` holds
    ``(connection, audio)`` for each send, with ``FINALIZE`` for a finalize.
    """

    def __init__(
        self,
        *,
        connect_secs: float = 0.0,
        disconnect_secs: float = 0.0,
        send_secs: float = 0.0,
        failed_connects: int = 0,
        finalize_error: Exception | None = None,
        parkable: bool = True,
        **kwargs,
    ):
        super().__init__(
            sample_rate=SAMPLE_RATE, settings=STTSettings(model=None, language=None), **kwargs
        )
        self.connect_secs = connect_secs
        self.disconnect_secs = disconnect_secs
        self.send_secs = send_secs
        self.failed_connects = failed_connects
        self.finalize_error = finalize_error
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
        self.turn_open = False
        # What had been sent at each _Checkpoint.
        self.checkpoints: list[list[tuple[int, bytes]]] = []

    @property
    def supports_idle_parking(self) -> bool:
        return self.parkable

    def _is_user_turn_open(self) -> bool:
        return self.turn_open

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
        if self.disconnect_secs:
            await asyncio.sleep(self.disconnect_secs)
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
        if isinstance(frame, _ProviderTurn):
            self.turn_open = frame.open
            return
        if isinstance(frame, _Checkpoint):
            self.checkpoints.append(list(self.sent))
            return
        await super().process_frame(frame, direction)
        if isinstance(frame, VADUserStoppedSpeakingFrame) and not self._is_idle_parking_on():
            await self._finalize_held_speech()

    async def _finalize_held_speech(self):
        if self.finalize_error:
            raise self.finalize_error
        self._record(FINALIZE)

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        if self.send_secs:
            await asyncio.sleep(self.send_secs)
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
            *_parked(),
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
            *_parked(),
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
            *_parked(),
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
async def test_connection_that_opens_after_the_idle_window_sends_its_held_speech():
    stt = _FakeWebsocketSTT(connect_secs=0.15, idle_parking=_params())

    _, up_frames = await _run(
        stt,
        [
            *_parked(),
            VADUserStartedSpeakingFrame(),
            _audio(2),
            VADUserStoppedSpeakingFrame(),  # the idle window ends before the open does
            SleepFrame(0.3),
            _audio(3),
        ],
    )

    _assert_no_errors(stt, up_frames)
    assert stt.connect_calls == 1
    assert _sent_after_wake(stt)[:2] == [_pcm_chunk(2), FINALIZE]


@pytest.mark.asyncio
async def test_mute_while_opening_still_sends_the_speech_before_it():
    stt = _FakeWebsocketSTT(connect_secs=0.1, idle_parking=_params(listening_secs=1.0))

    _, up_frames = await _run(
        stt,
        [
            *_parked(),
            VADUserStartedSpeakingFrame(),
            _audio(2),
            STTMuteFrame(mute=True),  # the connection is still opening
            SleepFrame(0.2),
            _audio(3),
        ],
    )

    _assert_no_errors(stt, up_frames)
    assert _sent_after_wake(stt) == [_pcm_chunk(2)]


@pytest.mark.asyncio
async def test_speech_while_the_connection_closes_is_kept_whole():
    stt = _FakeWebsocketSTT(disconnect_secs=0.3, idle_parking=_params(preroll_secs=0.1))
    speech = [_audio(tag) for tag in range(2, 8)]  # longer than the pre-roll

    _, up_frames = await _run(
        stt,
        [
            _audio(1),
            SleepFrame(0.1),  # parking, and the close takes a while
            VADUserStartedSpeakingFrame(),
            *speech,
            SleepFrame(0.5),
            _audio(8),
        ],
    )

    _assert_no_errors(stt, up_frames)
    assert _sent_after_wake(stt) == [frame.audio for frame in speech] + [_pcm_chunk(8)]


@pytest.mark.asyncio
async def test_end_frame_waits_for_speech_held_while_the_connection_closes():
    stt = _FakeWebsocketSTT(disconnect_secs=0.3, idle_parking=_params())

    _, up_frames = await _run(
        stt,
        [
            _audio(1),
            SleepFrame(0.1),  # parking, and the close takes a while
            VADUserStartedSpeakingFrame(),
            _audio(2),
        ],
    )

    _assert_no_errors(stt, up_frames)
    assert _sent_after_wake(stt) == [_pcm_chunk(2)]


@pytest.mark.asyncio
async def test_connection_is_not_parked_while_held_audio_is_being_sent():
    stt = _FakeWebsocketSTT(send_secs=0.05, idle_parking=_params(preroll_secs=0.2))

    _, up_frames = await _run(
        stt,
        [
            *_parked(),
            _audio(2),
            _audio(3),
            _audio(4),
            VADUserStartedSpeakingFrame(),
            VADUserStoppedSpeakingFrame(),
            SleepFrame(0.05),
            _audio(5),  # sends the held audio, slower than the idle window
        ],
    )

    _assert_no_errors(stt, up_frames)
    assert _sent_after_wake(stt)[:4] == [_pcm_chunk(2), _pcm_chunk(3), _pcm_chunk(4), FINALIZE]


@pytest.mark.asyncio
async def test_reconnect_asked_of_a_parked_connection_is_not_made_of_the_next():
    stt = _FakeWebsocketSTT(idle_parking=_params(idle_secs=5.0, listening_secs=5.0))

    _, up_frames = await _run(
        stt,
        [
            VADUserStartedSpeakingFrame(),
            STTUpdateSettingsFrame(delta=STTSettings(language="es")),  # deferred
            VADUserStoppedSpeakingFrame(),
            *_parked(),
            VADUserStartedSpeakingFrame(),  # opens with the new language
            SleepFrame(0.05),
            _audio(2),
            VADUserStoppedSpeakingFrame(),
            UserStoppedSpeakingFrame(),
            SleepFrame(0.4),
        ],
    )

    _assert_no_errors(stt, up_frames)
    assert stt.connect_calls == 1
    assert stt.connection_languages[-1] is not None


@pytest.mark.asyncio
async def test_reconnect_waits_for_the_provider_turn_to_close():
    stt = _FakeWebsocketSTT(idle_parking=_params(idle_secs=5.0, listening_secs=5.0))

    _, up_frames = await _run(
        stt,
        [
            _ProviderTurn(open=True),
            STTUpdateSettingsFrame(delta=STTSettings(language="es")),
            SleepFrame(0.3),
            _audio(1),  # still on the first connection
            _ProviderTurn(open=False),
            SleepFrame(0.3),
            _audio(2),
        ],
    )

    _assert_no_errors(stt, up_frames)
    assert stt.connect_calls == 1
    assert stt.sent == [(0, _pcm_chunk(1)), (1, _pcm_chunk(2))]


@pytest.mark.asyncio
async def test_speech_is_sent_once_the_connection_opens_without_more_audio():
    stt = _FakeWebsocketSTT(connect_secs=0.05, idle_parking=_params(listening_secs=1.0))

    _, up_frames = await _run(
        stt,
        [
            *_parked(),
            VADUserStartedSpeakingFrame(),
            _audio(2),
            VADUserStoppedSpeakingFrame(),  # the connection is still opening
            SleepFrame(0.2),  # and no more audio arrives
            _Checkpoint(),
        ],
    )

    _assert_no_errors(stt, up_frames)
    assert [data for connection, data in stt.checkpoints[0] if connection > 0] == [
        _pcm_chunk(2),
        FINALIZE,
    ]


@pytest.mark.asyncio
async def test_failed_open_keeps_all_the_speech_for_the_retry():
    stt = _FakeWebsocketSTT(failed_connects=1, idle_parking=_params(listening_secs=1.0))
    speech = [_audio(tag) for tag in range(2, 8)]  # longer than the pre-roll

    _, up_frames = await _run(
        stt,
        [
            *_parked(),
            VADUserStartedSpeakingFrame(),
            *speech,
            SleepFrame(0.8),  # the first open fails; the retry follows 0.5s later
        ],
    )

    _assert_no_errors(stt, up_frames)
    assert stt.connect_calls == 2
    assert _sent_after_wake(stt) == [frame.audio for frame in speech]


@pytest.mark.asyncio
async def test_end_frame_waits_for_audio_that_is_being_sent():
    stt = _FakeWebsocketSTT(send_secs=0.1, idle_parking=_params(listening_secs=5.0))

    _, up_frames = await _run(stt, [_audio(1)])  # still being sent at the EndFrame

    _assert_no_errors(stt, up_frames)
    assert stt.sent == [(0, _pcm_chunk(1))]


@pytest.mark.asyncio
async def test_reconnect_is_not_held_off_by_audio_that_keeps_arriving():
    stt = _FakeWebsocketSTT(send_secs=0.05, idle_parking=_params(idle_secs=5.0, listening_secs=5.0))
    audio = [_audio(tag) for tag in range(1, 16)]
    steady = [frame for chunk in audio for frame in (chunk, SleepFrame(0.02))]

    _, up_frames = await _run(
        stt,
        [
            STTUpdateSettingsFrame(delta=STTSettings(language="es")),
            *steady,  # arrives faster than it is sent
            _Checkpoint(),
        ],
    )

    _assert_no_errors(stt, up_frames)
    assert any(connection == 1 for connection, _ in stt.checkpoints[0])
    assert [data for _, data in stt.sent] == [frame.audio for frame in audio]


@pytest.mark.asyncio
async def test_speech_is_finalized_on_the_connection_that_heard_it():
    stt = _FakeWebsocketSTT(send_secs=0.05, idle_parking=_params(listening_secs=5.0))
    speech = [_audio(tag) for tag in range(1, 4)]

    _, up_frames = await _run(
        stt,
        [
            VADUserStartedSpeakingFrame(),
            *speech,
            STTUpdateSettingsFrame(delta=STTSettings(language="es")),  # deferred
            SleepFrame(0.05),
            VADUserStoppedSpeakingFrame(),  # while the speech is still being sent
            UserStoppedSpeakingFrame(),  # the reconnect is now due
            SleepFrame(0.4),
        ],
    )

    _assert_no_errors(stt, up_frames)
    assert stt.sent == [*((0, frame.audio) for frame in speech), (0, FINALIZE)]


@pytest.mark.asyncio
async def test_failed_queued_finalize_is_reported_upstream():
    stt = _FakeWebsocketSTT(
        finalize_error=RuntimeError("finalize failed"),
        idle_parking=_params(listening_secs=5.0),
    )

    _, up_frames = await _run(
        stt, [VADUserStartedSpeakingFrame(), _audio(1), VADUserStoppedSpeakingFrame()]
    )

    errors = [f for f in up_frames if isinstance(f, ErrorFrame)]
    assert len(errors) == 1
    assert "finalize failed" in errors[0].error
    assert stt.sent == [(0, _pcm_chunk(1))]


@pytest.mark.asyncio
async def test_speech_after_an_unmute_mid_speech_is_kept_whole():
    stt = _FakeWebsocketSTT(idle_parking=_params(preroll_secs=0.1))
    # The first frame alone, like the rest together, is longer than the pre-roll.
    long_frame = InputAudioRawFrame(
        audio=b"".join(_pcm_chunk(tag) for tag in range(2, 8)),
        sample_rate=SAMPLE_RATE,
        num_channels=1,
    )
    speech = [long_frame, *(_audio(tag) for tag in range(8, 14))]

    _, up_frames = await _run(
        stt,
        [
            VADUserStartedSpeakingFrame(),
            *_parked(),  # still speaking when unmuted
            *speech,
            SleepFrame(0.1),
        ],
    )

    _assert_no_errors(stt, up_frames)
    assert _sent_after_wake(stt) == [frame.audio for frame in speech]


@pytest.mark.asyncio
async def test_failed_open_stays_parked_then_retries_with_the_held_audio():
    stt = _FakeWebsocketSTT(failed_connects=1, idle_parking=_params(listening_secs=1.0))

    _, up_frames = await _run(
        stt,
        [
            *_parked(),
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
            *_parked(),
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
            *_parked(),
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
