#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Numerical-equivalence tests for the Whisper log-mel features Smart Turn v3 computes.

The analyzer computes the features with a vendored numpy implementation of
``transformers.WhisperFeatureExtractor``. These tests record the features the
analyzer gives its ONNX model and compare them with transformers' own.
"""

from unittest.mock import patch

import numpy as np
import onnxruntime as ort
import pytest

transformers = pytest.importorskip("transformers")

from transformers.audio_utils import spectrogram, window_function  # noqa: E402

from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import (  # noqa: E402
    LocalSmartTurnAnalyzerV3,
)

SAMPLE_RATE = 16_000
N_SAMPLES = 128_000  # 8 seconds at 16 kHz


class RecordingSession(ort.InferenceSession):
    """The model's ONNX session, recording the features it is given."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.features: list[np.ndarray] = []

    def run(self, output_names, input_feed, run_options=None):
        self.features.append(input_feed["input_features"])
        return super().run(output_names, input_feed, run_options)


@pytest.fixture(scope="module")
def reference_extractor():
    return transformers.WhisperFeatureExtractor(chunk_length=8)


@pytest.fixture(scope="module")
def analyzer_and_session():
    sessions = []

    def create_session(*args, **kwargs):
        sessions.append(RecordingSession(*args, **kwargs))
        return sessions[-1]

    with patch.object(ort, "InferenceSession", create_session):
        analyzer = LocalSmartTurnAnalyzerV3()
    analyzer.set_sample_rate(SAMPLE_RATE)
    return analyzer, sessions[0]


async def model_features(analyzer_and_session, audio: np.ndarray) -> np.ndarray:
    """The features the analyzer gives its model for one turn of int16 ``audio``."""
    analyzer, session = analyzer_and_session
    analyzer.clear()
    analyzer.append_audio(audio.tobytes(), is_speech=True)
    await analyzer.analyze_end_of_turn()
    await analyzer.cleanup()
    return session.features[-1]


def to_int16(audio: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(audio * 32768), -32768, 32767).astype(np.int16)


def model_waveform(audio: np.ndarray) -> np.ndarray:
    """The 8 s waveform the analyzer computes features of: silence first, then the audio."""
    waveform = audio.astype(np.float32) / 32768.0
    return np.pad(waveform, (N_SAMPLES - waveform.size, 0))


def numpy_reference(extractor, waveform: np.ndarray) -> np.ndarray:
    """transformers' numpy feature extraction, built from its public functions."""
    x = ((waveform - waveform.mean()) / np.sqrt(waveform.var() + 1e-7)).astype(np.float32)
    log_spec = spectrogram(
        x,
        window_function(extractor.n_fft, "hann"),
        frame_length=extractor.n_fft,
        hop_length=extractor.hop_length,
        power=2.0,
        dither=extractor.dither,
        mel_filters=extractor.mel_filters,
        log_mel="log10",
    )
    log_spec = log_spec[:, :-1]
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    return (log_spec + 4.0) / 4.0


def silence():
    return np.zeros(N_SAMPLES, dtype=np.int16)


def noise():
    rng = np.random.default_rng(0xC0FFEE)
    return to_int16(rng.standard_normal(N_SAMPLES) * 0.1)


def sweep():
    t = np.linspace(0, 8, N_SAMPLES, endpoint=False, dtype=np.float32)
    return to_int16(0.5 * np.sin(2 * np.pi * (200 + (4000 - 200) * t / 8) * t))


def partial():
    rng = np.random.default_rng(0xC0FFEE)
    return np.concatenate(
        [np.zeros(120_000, dtype=np.int16), to_int16(rng.standard_normal(8_000) * 0.1)]
    )


def short():
    """3 s of audio, which the analyzer pads to 8 s."""
    rng = np.random.default_rng(0xC0FFEE)
    return to_int16(rng.standard_normal(3 * SAMPLE_RATE) * 0.1)


FIXTURES = [
    pytest.param(silence, id="silence"),
    pytest.param(noise, id="noise"),
    pytest.param(sweep, id="sweep"),
    pytest.param(partial, id="partial"),
    pytest.param(short, id="short"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("audio_factory", FIXTURES)
async def test_matches_transformers_numpy_path(
    analyzer_and_session, reference_extractor, audio_factory
):
    """The model's features match transformers' numpy code path tightly.

    Both implementations are pure numpy, so the comparison is apples-to-apples.
    """
    audio = audio_factory()

    got = await model_features(analyzer_and_session, audio)
    expected = numpy_reference(reference_extractor, model_waveform(audio))

    assert got.shape == (1, 80, 800)
    assert got.dtype == np.float32
    np.testing.assert_allclose(got[0], expected, rtol=1e-5, atol=1e-5)


@pytest.mark.asyncio
@pytest.mark.parametrize("audio_factory", FIXTURES)
async def test_matches_transformers_public_call(
    analyzer_and_session, reference_extractor, audio_factory
):
    """The model's features match the public WhisperFeatureExtractor call.

    The public ``__call__`` dispatches to the torch path when torch is installed,
    which diverges from the numpy path by up to ~1e-4 on high-amplitude inputs
    purely due to ``torch.stft`` vs ``numpy.fft.rfft`` rounding (the divergence
    is internal to transformers, not introduced by this port). A looser tolerance
    is required here than in the numpy-vs-numpy test above.
    """
    audio = audio_factory()

    got = await model_features(analyzer_and_session, audio)
    out = reference_extractor(
        model_waveform(audio),
        sampling_rate=SAMPLE_RATE,
        return_tensors="np",
        padding="max_length",
        max_length=N_SAMPLES,
        truncation=True,
        do_normalize=True,
    )
    expected = out.input_features.astype(np.float32)

    assert got.shape == expected.shape == (1, 80, 800)
    np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-4)
