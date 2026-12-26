#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for Google HTTP TTS's SSML construction."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

pytest.importorskip("pipecat.services.google.tts", exc_type=ImportError)

from pipecat.frames.frames import TTSSpeakFrame  # noqa: E402
from pipecat.services.google.tts import GoogleHttpTTSService  # noqa: E402
from pipecat.tests.utils import run_test  # noqa: E402


@pytest.mark.asyncio
async def test_text_is_escaped_inside_ssml():
    client = MagicMock()
    # A 44-byte WAV header followed by a little silence.
    client.synthesize_speech = AsyncMock(
        return_value=SimpleNamespace(audio_content=b"\x00" * 44 + b"\x00\x00" * 160)
    )
    with (
        patch("pipecat.services.google.tts.default", return_value=(MagicMock(), "project")),
        patch(
            "pipecat.services.google.tts.texttospeech_v1.TextToSpeechAsyncClient",
            return_value=client,
        ),
    ):
        service = GoogleHttpTTSService(
            settings=GoogleHttpTTSService.Settings(voice="en-US-Neural2-A")
        )

    await run_test(service, frames_to_send=[TTSSpeakFrame(text="Q&A: is 3 < 5 > 2?")])

    request = client.synthesize_speech.call_args.kwargs["request"]
    assert "Q&amp;A: is 3 &lt; 5 &gt; 2?" in request.input.ssml
