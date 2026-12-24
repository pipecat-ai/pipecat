#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for audio output to transports that negotiate a fixed channel count."""

import importlib.util
import struct
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pipecat.audio.dtmf.types import KeypadEntry
from pipecat.frames.frames import OutputDTMFFrame, TTSAudioRawFrame, TTSStoppedFrame
from pipecat.tests.utils import run_test

SAMPLE_RATE = 16000
SAMPLES_PER_CHUNK = 320


@pytest.fixture(params=["daily", "livekit", "local", "tk"])
def backend(request):
    def make_output(channels, *, end_silence=0):
        params = dict(
            audio_out_enabled=True,
            audio_out_sample_rate=SAMPLE_RATE,
            audio_out_channels=channels,
            audio_out_10ms_chunks=2,
            audio_out_end_silence_secs=end_silence,
        )
        written = []
        client = AsyncMock()
        if request.param == "daily":
            pytest.importorskip("daily")
            from pipecat.transports.daily.transport import DailyOutputTransport, DailyParams

            def capture(frame):
                written.append((frame.num_channels, frame.audio))
                return True

            client.write_audio_frame.side_effect = capture
            output = DailyOutputTransport(AsyncMock(), client, DailyParams(**params))
        elif request.param == "livekit":
            pytest.importorskip("livekit.rtc")
            from pipecat.transports.livekit.transport import LiveKitOutputTransport, LiveKitParams

            def capture(frame):
                written.append((frame.num_channels, bytes(frame.data)))
                return True

            client.publish_audio.side_effect = capture
            output = LiveKitOutputTransport(AsyncMock(), client, LiveKitParams(**params))
        else:
            # Load an isolated module so this test needs no PortAudio installation.
            module_name = "tk" if request.param == "tk" else "audio"
            spec = importlib.util.find_spec(f"pipecat.transports.local.{module_name}")
            assert spec is not None and spec.loader is not None
            local = importlib.util.module_from_spec(spec)
            modules = {"pyaudio": SimpleNamespace(PyAudio=MagicMock), "tkinter": MagicMock()}
            with patch.dict(sys.modules, modules):
                spec.loader.exec_module(local)
            audio = MagicMock()
            stream = audio.open.return_value

            def capture(pcm):
                written.append((audio.open.call_args.kwargs["channels"], pcm))

            stream.write.side_effect = capture
            if request.param == "tk":
                output = local.TkOutputTransport(
                    MagicMock(), audio, local.TkTransportParams(**params)
                )
            else:
                output = local.LocalAudioOutputTransport(
                    audio, local.LocalAudioTransportParams(**params)
                )
        return output, written

    return make_output


def _pcm(samples, count):
    return struct.pack(f"<{len(samples)}h", *samples) * count


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source_channels", "output_channels", "source_samples", "output_samples"),
    [
        (1, 1, (100, -200), (100, -200)),
        (2, 2, (100, -300, -200, 400), (100, -300, -200, 400)),
        (1, 2, (100, -200), (100, 100, -200, -200)),
        (2, 1, (100, -300, -200, 400), (-100, 100)),
    ],
)
async def test_output_channel_conversion_preserves_pcm_and_duration(
    backend, source_channels, output_channels, source_samples, output_samples
):
    output, written = backend(output_channels)
    source = _pcm(source_samples, 3 * SAMPLES_PER_CHUNK // 2)
    await run_test(
        output,
        frames_to_send=[TTSAudioRawFrame(source, SAMPLE_RATE, source_channels), TTSStoppedFrame()],
    )

    chunk = _pcm(output_samples, SAMPLES_PER_CHUNK // 2)
    assert written == [(output_channels, chunk)] * 3


@pytest.mark.asyncio
async def test_stereo_end_silence_preserves_duration(backend):
    output, written = backend(2, end_silence=1)

    await run_test(output, frames_to_send=[])

    assert written == [(2, bytes(SAMPLE_RATE * 2 * 2))]


@pytest.mark.asyncio
async def test_partial_chunk_can_contain_frames_with_different_channel_counts(backend):
    output, written = backend(2)
    mono = _pcm((1000,), SAMPLES_PER_CHUNK // 2)
    stereo = _pcm((2000, -2000), SAMPLES_PER_CHUNK // 4)
    await run_test(
        output,
        frames_to_send=[
            TTSAudioRawFrame(mono, SAMPLE_RATE, 1),
            TTSAudioRawFrame(stereo, SAMPLE_RATE, 2),
            TTSStoppedFrame(),
        ],
    )

    expected = _pcm((1000, 1000), SAMPLES_PER_CHUNK // 2) + stereo + bytes(SAMPLES_PER_CHUNK)
    assert written == [(2, expected)]


@pytest.mark.asyncio
@pytest.mark.parametrize("source_channels", [1, 2], ids=["mono", "stereo"])
async def test_resampling_keeps_channels_separate(backend, source_channels):
    output, written = backend(2)
    source_samples = (1000,) if source_channels == 1 else (1000, -1000)
    source = _pcm(source_samples, SAMPLES_PER_CHUNK)
    await run_test(
        output,
        frames_to_send=[
            TTSAudioRawFrame(source, SAMPLE_RATE // 2, source_channels),
            TTSStoppedFrame(),
        ],
    )

    assert all(channels == 2 for channels, _ in written)
    pcm = b"".join(audio for _, audio in written)
    samples = list(struct.iter_unpack("<hh", pcm))
    right_sample = 1000 if source_channels == 1 else -1000
    assert samples[200:300] == [(1000, right_sample)] * 100
    tail = samples[2 * SAMPLES_PER_CHUNK :]
    assert len(tail) == SAMPLES_PER_CHUNK
    assert any(left for left, _ in tail)


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["local", "tk"], indirect=True)
async def test_stereo_dtmf_fallback_preserves_duration(backend):
    output, written = backend(2)
    with patch(
        "pipecat.transports.base_output.load_dtmf_audio",
        return_value=_pcm((100, -200), 160),
    ):
        await run_test(output, frames_to_send=[OutputDTMFFrame(button=KeypadEntry.ONE)])

    assert written == [(2, _pcm((100, 100, -200, -200), 160))]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("destination", "microphone_channels", "track_channels"),
    [("music", 2, None), ("screenAudio", 1, 2)],
)
async def test_daily_named_audio_uses_its_own_layout(
    destination, microphone_channels, track_channels
):
    pytest.importorskip("daily")
    from pipecat.transports.daily.transport import (
        DailyCustomAudioTrackParams,
        DailyOutputTransport,
        DailyParams,
    )

    audio_track = (
        {destination: DailyCustomAudioTrackParams(channels=track_channels)}
        if track_channels
        else {}
    )
    params = DailyParams(
        audio_out_enabled=True,
        audio_out_sample_rate=SAMPLE_RATE,
        audio_out_channels=microphone_channels,
        audio_out_destinations=[destination],
        audio_out_10ms_chunks=2,
        audio_out_end_silence_secs=1,
        custom_audio_track_params=audio_track,
    )
    client = AsyncMock()
    written = {}

    def capture(frame):
        written.setdefault(frame.transport_destination, []).append(
            (frame.num_channels, frame.audio)
        )
        return True

    client.write_audio_frame.side_effect = capture
    output = DailyOutputTransport(AsyncMock(), client, params)
    source_samples = (900, -300) if microphone_channels == 2 else (900,)
    frame = TTSAudioRawFrame(
        _pcm(source_samples, SAMPLES_PER_CHUNK * 3), SAMPLE_RATE, microphone_channels
    )
    frame.transport_destination = destination
    await run_test(output, frames_to_send=[frame])

    output_channels = track_channels or 1
    output_samples = (900, 900) if output_channels == 2 else (300,)
    assert written[destination] == [
        (output_channels, _pcm(output_samples, SAMPLES_PER_CHUNK)),
    ] * 3 + [(output_channels, bytes(SAMPLE_RATE * 2 * output_channels))]
    assert written[None] == [(microphone_channels, bytes(SAMPLE_RATE * 2 * microphone_channels))]
