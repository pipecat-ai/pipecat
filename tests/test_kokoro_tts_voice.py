#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for KokoroTTSService voice validation at construction.

The service module is imported with ``pytest.importorskip`` so the suite is
skipped when the kokoro extra is not installed. The model and voices files are
empty stand-ins and the model is a mock, so nothing is downloaded or loaded.
"""

from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("pipecat.services.kokoro.tts", exc_type=ImportError)

from pipecat.services.kokoro.tts import KokoroTTSService  # noqa: E402


@pytest.fixture
def build(tmp_path):
    model = tmp_path / "kokoro-v1.0.onnx"
    voices = tmp_path / "voices-v1.0.bin"
    model.touch()
    voices.touch()

    def _build(**settings):
        with patch("pipecat.services.kokoro.tts.Kokoro") as mock_kokoro:
            mock_kokoro.return_value = MagicMock(voices={"af_heart": object()})
            return KokoroTTSService(
                model_path=str(model),
                voices_path=str(voices),
                settings=KokoroTTSService.Settings(**settings),
            )

    return _build


def test_a_known_voice_constructs(build):
    assert build(voice="af_heart").settings.voice == "af_heart"


@pytest.mark.parametrize("voice", [None, ""], ids=["none", "blank"])
def test_missing_or_blank_voice_is_rejected(build, voice):
    with pytest.raises(ValueError, match="Kokoro TTS voice must be specified"):
        build(voice=voice)


def test_unknown_voice_is_rejected_at_construction(build):
    with pytest.raises(ValueError, match="'af_nope' is not in the voices file"):
        build(voice="af_nope")
