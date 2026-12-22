#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests that Smart Turn v3 resamples its input to 16 kHz correctly.

Smart Turn v3 is a binary classifier on Whisper log-mel features at 16 kHz. The
analyzer's resampled waveform should stay close in L2 to soxr's very high
quality one, so model predictions on representative inputs are unchanged.

These tests exist to catch regressions if anyone later changes the resampler.
"""

from unittest.mock import patch

import numpy as np
import pytest

soxr = pytest.importorskip("soxr")
ort = pytest.importorskip("onnxruntime")  # noqa: F841 -- needed by LocalSmartTurnAnalyzerV3

from pipecat.audio.turn.smart_turn import local_smart_turn_v3  # noqa: E402
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import (  # noqa: E402
    LocalSmartTurnAnalyzerV3,
)

MODEL_SAMPLE_RATE = 16_000


def _synthesize_48k_speechlike(duration_secs: float = 3.0) -> np.ndarray:
    """Build a deterministic 48 kHz signal with speech-like spectral content.

    Linear chirp 200 Hz -> 4 kHz + a 1 kHz tone + low-amplitude white noise. No
    real speech is needed; the resampler doesn't care, and we just want a
    repeatable signal that exercises the polyphase filter across the audio
    band.
    """
    rng = np.random.default_rng(seed=42)
    sample_rate = 48_000
    n = int(duration_secs * sample_rate)
    t = np.linspace(0, duration_secs, n, endpoint=False, dtype=np.float64)
    chirp = 0.4 * np.sin(2 * np.pi * (200.0 * t + (4000.0 - 200.0) * t**2 / (2 * duration_secs)))
    tone = 0.2 * np.sin(2 * np.pi * 1000.0 * t)
    noise = 0.02 * rng.standard_normal(n)
    return (chirp + tone + noise).astype(np.float32)


def _to_int16(audio: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(audio * 32768), -32768, 32767).astype(np.int16)


async def _analyze(analyzer: LocalSmartTurnAnalyzerV3, audio_int16: np.ndarray):
    """Analyze the audio as one speech segment.

    Returns the analysis metrics and the 16 kHz waveform the model's features
    were computed from, with the zero padding that fills it to 8 seconds removed.
    """
    with patch.object(
        local_smart_turn_v3,
        "compute_whisper_log_mel_features",
        wraps=local_smart_turn_v3.compute_whisper_log_mel_features,
    ) as features:
        analyzer.append_audio(audio_int16.tobytes(), is_speech=True)
        _, metrics = await analyzer.analyze_end_of_turn()
    await analyzer.cleanup()
    return metrics, np.trim_zeros(features.call_args.args[0], "f")


@pytest.mark.asyncio
async def test_resample_48k_to_16k_close_to_vhq():
    """The analyzer's 16 kHz waveform should be near-identical to soxr VHQ's.

    Both line the output up with the input and keep the speech band flat, so the
    difference comes from the top of the band, where the filters roll off
    differently, and from 16-bit rounding. On a band-limited speech-like signal
    that difference is small.
    """
    audio_int16 = _to_int16(_synthesize_48k_speechlike())
    analyzer = LocalSmartTurnAnalyzerV3()
    analyzer.set_sample_rate(48_000)
    _, resampled = await _analyze(analyzer, audio_int16)
    audio = audio_int16.astype(np.float32) / 32768.0
    vhq = soxr.resample(audio, 48_000, MODEL_SAMPLE_RATE, quality="VHQ")

    assert resampled.shape == vhq.shape
    diff = resampled - vhq
    rms = float(np.sqrt(np.mean(diff**2)))
    peak = float(np.max(np.abs(diff)))

    assert rms < 5e-3, f"resampled vs VHQ RMS error too large: {rms}"
    assert peak < 5e-2, f"resampled vs VHQ peak error too large: {peak}"


@pytest.mark.asyncio
async def test_resample_16k_input_unchanged():
    """When input is already 16 kHz the model gets the samples as they are."""
    analyzer = LocalSmartTurnAnalyzerV3()
    analyzer.set_sample_rate(MODEL_SAMPLE_RATE)
    audio_int16 = _to_int16(np.linspace(-0.5, 0.5, 16_000, dtype=np.float32))
    _, model_input = await _analyze(analyzer, audio_int16)

    np.testing.assert_array_equal(model_input, audio_int16.astype(np.float32) / 32768.0)


@pytest.mark.asyncio
async def test_analyze_48k_input_runs():
    """End-to-end smoke: 48 kHz input -> resample -> features -> ONNX.

    We don't assert a specific prediction value (the model can move; the test
    would become noise). We only assert the analysis returns well-formed
    metrics, which proves the resampler produces a 16 kHz waveform that the
    Whisper feature extractor accepts.
    """
    analyzer = LocalSmartTurnAnalyzerV3()
    analyzer.set_sample_rate(48_000)
    metrics, _ = await _analyze(analyzer, _to_int16(_synthesize_48k_speechlike()))

    assert metrics.is_complete in (True, False)
    assert 0.0 <= metrics.probability <= 1.0
