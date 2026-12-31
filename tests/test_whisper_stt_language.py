#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for Whisper STT model/language compatibility checking.

The service module is imported with ``pytest.importorskip`` so the suite is
skipped rather than failing collection when the optional Whisper dependencies
aren't installed.
"""

from unittest.mock import MagicMock, patch

import pytest

# The service raises ImportError (not ModuleNotFoundError) when its extra is absent.
pytest.importorskip("pipecat.services.whisper.stt", exc_type=ImportError)

from pipecat.frames.frames import ErrorFrame, STTUpdateSettingsFrame  # noqa: E402
from pipecat.services.whisper.stt import WhisperSTTService  # noqa: E402
from pipecat.tests.utils import run_test  # noqa: E402
from pipecat.transcriptions.language import Language  # noqa: E402


def _build(supported, **settings):
    """Construct the service against a stand-in model, so nothing is downloaded."""
    with patch("pipecat.services.whisper.stt.WhisperModel") as mock_model:
        mock_model.return_value = MagicMock(supported_languages=supported)
        return WhisperSTTService(settings=WhisperSTTService.Settings(**settings))


def test_english_only_model_rejects_another_language():
    """The English-only models transcribe as English rather than refusing."""
    with pytest.raises(ValueError) as excinfo:
        _build(["en"], model="distil-medium.en", language=Language.ES)
    message = str(excinfo.value)
    assert "distil-medium.en" in message
    assert "large-v3-turbo" in message  # names a model that would work


def test_multilingual_model_accepts_the_language():
    service = _build(["en", "es", "zh"], model="large-v3-turbo", language=Language.ES)
    assert service.settings.language == "es"


@pytest.mark.parametrize(
    ("language", "code"),
    [
        (Language.NB, "no"),
        (Language.NB_NO, "no"),
        (Language.FIL, "tl"),
        (Language.JV, "jw"),
        (Language.CMN, "zh"),
        (Language.MY_MR, "my"),
    ],
)
def test_language_that_whisper_names_differently_is_accepted(language, code):
    service = _build(
        ["en", "jw", "my", "no", "tl", "zh"], model="large-v3-turbo", language=language
    )
    assert service.settings.language == code


def test_english_only_model_without_a_language_is_fine():
    """The default pairing — an English-only model left at its English default."""
    service = _build(["en"], model="distil-medium.en")
    assert service.settings.language == "en"


def test_no_language_means_auto_detect_on_a_multilingual_model():
    """``language=None`` hands language detection to Whisper rather than naming one."""
    service = _build(["en", "es", "zh"], model="small", language=None)
    assert service.settings.language is None


def test_no_language_means_auto_detect_on_an_english_only_model():
    service = _build(["en"], model="distil-medium.en", language=None)
    assert service.settings.language is None


def test_model_that_does_not_publish_languages_is_not_second_guessed():
    service = _build(None, model="custom", language=Language.ES)
    assert service.settings.language == "es"


@pytest.mark.parametrize("model", [None, ""], ids=["none", "blank"])
def test_missing_or_blank_model_is_rejected_before_loading(model):
    with pytest.raises(ValueError, match="Whisper model must be specified"):
        _build(["en"], model=model)


@pytest.mark.parametrize("model", [None, ""], ids=["none", "blank"])
def test_mlx_missing_or_blank_model_is_rejected_at_construction(model):
    from pipecat.services.whisper.stt import WhisperSTTServiceMLX

    with pytest.raises(ValueError, match="Whisper model must be specified"):
        WhisperSTTServiceMLX(settings=WhisperSTTServiceMLX.Settings(model=model))


@pytest.mark.asyncio
async def test_mlx_accepts_a_runtime_language_change():
    from pipecat.services.whisper.stt import WhisperSTTServiceMLX

    service = WhisperSTTServiceMLX()

    _, received_up = await run_test(
        service,
        frames_to_send=[
            STTUpdateSettingsFrame(delta=WhisperSTTServiceMLX.Settings(language=Language.FR))
        ],
    )

    assert service.settings.language == "fr"
    assert not any(isinstance(frame, ErrorFrame) for frame in received_up)
