#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

from types import SimpleNamespace

import numpy as np
import pytest
import soxr

from pipecat.audio.resamplers import soxr_stream_resampler
from pipecat.audio.resamplers.soxr_stream_resampler import SOXRStreamAudioResampler


@pytest.mark.asyncio
@pytest.mark.parametrize("wall_jump,elapsed,cleared", [(3600, 0.05, False), (-3600, 0.3, True)])
async def test_resampler_idle_reset_uses_elapsed_time(monkeypatch, wall_jump, elapsed, cleared):
    clock = {"wall": 10000.0, "elapsed": 10.0}
    monkeypatch.setattr(
        soxr_stream_resampler,
        "time",
        SimpleNamespace(time=lambda: clock["wall"], monotonic=lambda: clock["elapsed"]),
    )
    clears = []
    monkeypatch.setattr(soxr.ResampleStream, "clear", lambda stream: clears.append(stream))
    audio = np.zeros(640, dtype=np.int16).tobytes()
    resampler = SOXRStreamAudioResampler(clear_after_secs=0.2)

    await resampler.resample(audio, 16000, 8000)
    clock["wall"] += wall_jump
    clock["elapsed"] += elapsed
    await resampler.resample(audio, 16000, 8000)

    assert bool(clears) == cleared
