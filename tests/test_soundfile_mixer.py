#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import numpy as np
import pytest
import soundfile as sf

from pipecat.audio.mixers.soundfile_mixer import SoundfileMixer
from pipecat.frames.frames import MixerEnableFrame, MixerUpdateSettingsFrame

SAMPLE_RATE = 16000


def _write_wav(path, samples, sample_rate=SAMPLE_RATE):
    sf.write(str(path), np.asarray(samples, dtype=np.int16), sample_rate, subtype="PCM_16")
    return str(path)


def _pcm(samples):
    return np.asarray(samples, dtype=np.int16).tobytes()


def _samples(audio):
    return np.frombuffer(audio, dtype=np.int16)


async def _started_mixer(sound_files, default_sound, **kwargs):
    mixer = SoundfileMixer(sound_files=sound_files, default_sound=default_sound, **kwargs)
    await mixer.start(SAMPLE_RATE)
    return mixer


@pytest.mark.asyncio
async def test_start_loads_files_matching_sample_rate(tmp_path):
    path = _write_wav(tmp_path / "a.wav", [1, 2, 3])

    mixer = await _started_mixer({"a": path}, "a", volume=1.0)

    mixed = await mixer.mix(_pcm([0, 0, 0]))

    assert _samples(mixed).tolist() == [1, 2, 3]


@pytest.mark.asyncio
async def test_start_skips_file_with_wrong_sample_rate(tmp_path):
    path = _write_wav(tmp_path / "a.wav", [1, 2, 3], sample_rate=8000)

    mixer = await _started_mixer({"a": path}, "a")

    # With nothing loaded, mixing passes the input through untouched.
    audio = _pcm([10, 20, 30])
    assert await mixer.mix(audio) == audio


@pytest.mark.asyncio
async def test_start_ignores_missing_file(tmp_path):
    mixer = await _started_mixer({"a": str(tmp_path / "missing.wav")}, "a")

    # With nothing loaded, mixing passes the input through untouched.
    audio = _pcm([10, 20, 30])
    assert await mixer.mix(audio) == audio


@pytest.mark.asyncio
async def test_mix_adds_sound_scaled_by_volume(tmp_path):
    path = _write_wav(tmp_path / "a.wav", [1000, 1000, 1000])
    mixer = await _started_mixer({"a": path}, "a", volume=0.5)

    mixed = await mixer.mix(_pcm([100, 200, 300]))

    assert _samples(mixed).tolist() == [600, 700, 800]


@pytest.mark.asyncio
@pytest.mark.parametrize("volume", [1, 1.0])
async def test_mix_clips_to_int16_range(tmp_path, volume):
    path = _write_wav(tmp_path / "a.wav", [30000, -30000])
    mixer = await _started_mixer({"a": path}, "a", volume=volume)

    mixed = await mixer.mix(_pcm([30000, -30000]))

    assert _samples(mixed).tolist() == [32767, -32768]


@pytest.mark.asyncio
async def test_mix_consumes_sound_sequentially(tmp_path):
    path = _write_wav(tmp_path / "a.wav", [1, 2, 3, 4])
    mixer = await _started_mixer({"a": path}, "a", volume=1.0)

    first = await mixer.mix(_pcm([0, 0]))
    second = await mixer.mix(_pcm([0, 0]))

    assert _samples(first).tolist() == [1, 2]
    assert _samples(second).tolist() == [3, 4]


@pytest.mark.asyncio
async def test_mix_loops_when_sound_runs_out(tmp_path):
    path = _write_wav(tmp_path / "a.wav", [1, 2, 3, 4])
    mixer = await _started_mixer({"a": path}, "a", volume=1.0, loop=True)

    await mixer.mix(_pcm([0, 0, 0]))
    looped = await mixer.mix(_pcm([0, 0, 0]))

    assert _samples(looped).tolist() == [4, 1, 2]


@pytest.mark.asyncio
async def test_mix_passes_audio_through_when_not_looping(tmp_path):
    path = _write_wav(tmp_path / "a.wav", [1, 2, 3, 4])
    mixer = await _started_mixer({"a": path}, "a", volume=1.0, loop=False)

    await mixer.mix(_pcm([0, 0, 0]))
    audio = _pcm([5, 5, 5])

    assert _samples(await mixer.mix(audio)).tolist() == [9, 5, 5]
    assert await mixer.mix(audio) == audio


@pytest.mark.asyncio
async def test_mixer_enable_frame_toggles_mixing(tmp_path):
    path = _write_wav(tmp_path / "a.wav", [1000, 1000])
    mixer = await _started_mixer({"a": path}, "a", volume=1.0)
    audio = _pcm([1, 1])

    await mixer.process_frame(MixerEnableFrame(enable=False))
    assert await mixer.mix(audio) == audio

    await mixer.process_frame(MixerEnableFrame(enable=True))
    assert _samples(await mixer.mix(audio)).tolist() == [1001, 1001]


@pytest.mark.asyncio
async def test_update_settings_changes_sound_and_restarts_it(tmp_path):
    a = _write_wav(tmp_path / "a.wav", [100, 200, 300, 400])
    b = _write_wav(tmp_path / "b.wav", [5, 6, 7, 8])
    mixer = await _started_mixer({"a": a, "b": b}, "a", volume=1.0)

    await mixer.mix(_pcm([0, 0]))
    await mixer.process_frame(MixerUpdateSettingsFrame(settings={"sound": "b"}))
    mixed = await mixer.mix(_pcm([0, 0]))

    # The new sound starts from its first sample, not from the previous position.
    assert _samples(mixed).tolist() == [5, 6]


@pytest.mark.asyncio
async def test_update_settings_ignores_unknown_sound(tmp_path):
    a = _write_wav(tmp_path / "a.wav", [100, 200, 300, 400])
    mixer = await _started_mixer({"a": a}, "a", volume=1.0)

    await mixer.process_frame(MixerUpdateSettingsFrame(settings={"sound": "nope"}))
    mixed = await mixer.mix(_pcm([0, 0]))

    assert _samples(mixed).tolist() == [100, 200]


@pytest.mark.asyncio
async def test_update_settings_changes_volume_and_loop(tmp_path):
    a = _write_wav(tmp_path / "a.wav", [1000, 1000, 1000, 1000])
    mixer = await _started_mixer({"a": a}, "a", volume=1.0, loop=True)

    await mixer.process_frame(MixerUpdateSettingsFrame(settings={"volume": 0.5, "loop": False}))

    assert _samples(await mixer.mix(_pcm([0, 0]))).tolist() == [500, 500]
    assert _samples(await mixer.mix(_pcm([0, 0]))).tolist() == [500, 500]
    # The sound is exhausted and looping is off, so audio passes through.
    audio = _pcm([7, 7])
    assert await mixer.mix(audio) == audio


@pytest.mark.asyncio
async def test_mix_repeats_short_sound_across_large_chunks(tmp_path):
    path = _write_wav(tmp_path / "short.wav", [10, 20])
    mixer = await _started_mixer({"short": path}, "short", volume=1.0)

    first = await mixer.mix(_pcm([1, 1, 1, 1, 1]))
    second = await mixer.mix(_pcm([1, 1, 1]))

    assert _samples(first).tolist() == [11, 21, 11, 21, 11]
    assert _samples(second).tolist() == [21, 11, 21]


@pytest.mark.asyncio
async def test_mix_non_looping_short_sound_keeps_tail(tmp_path):
    path = _write_wav(tmp_path / "short.wav", [10, 20])
    mixer = await _started_mixer({"short": path}, "short", volume=1.0, loop=False)
    audio = _pcm([1, 1, 1, 1, 1])

    assert _samples(await mixer.mix(audio)).tolist() == [11, 21, 1, 1, 1]
    assert await mixer.mix(audio) == audio


@pytest.mark.asyncio
async def test_mix_empty_sound_passes_audio_through(tmp_path):
    path = _write_wav(tmp_path / "empty.wav", [])
    mixer = await _started_mixer({"empty": path}, "empty", volume=1.0)
    audio = _pcm([1, 2, 3])

    assert await mixer.mix(audio) == audio
