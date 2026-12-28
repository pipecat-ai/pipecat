#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for runtime settings updates applied by GoogleSTTService."""

import asyncio

import pytest

from pipecat.frames.frames import InputAudioRawFrame, STTUpdateSettingsFrame
from pipecat.services.google.stt import GoogleSTTService
from pipecat.services.settings import STTSettings
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transcriptions.language import Language


class FakeSpeechClient:
    """Stands in for ``SpeechAsyncClient``, recording the languages of each stream."""

    def __init__(self):
        self.codes: list[list[str]] = []

    async def streaming_recognize(self, requests=None, **kwargs):
        first = await anext(requests)
        self.codes.append(list(first.streaming_config.config.language_codes))
        return self.responses(requests)

    async def responses(self, requests):
        # Keep reading audio until the stream is torn down; nothing comes back.
        async for _ in requests:
            pass
        await asyncio.Event().wait()
        yield


@pytest.fixture
def client(monkeypatch):
    fake = FakeSpeechClient()
    monkeypatch.setattr("pipecat.services.google.stt.default", lambda scopes: (object(), "project"))
    monkeypatch.setattr("google.cloud.speech_v2.SpeechAsyncClient", lambda **kwargs: fake)
    return fake


def audio():
    return InputAudioRawFrame(audio=b"\x01\x02" * 160, sample_rate=16000, num_channels=1)


async def update(service, delta):
    """Open a stream, apply the delta, then send audio on whatever stream follows."""
    await run_test(
        service,
        frames_to_send=[
            audio(),
            SleepFrame(sleep=0.05),
            STTUpdateSettingsFrame(delta=delta),
            SleepFrame(sleep=0.05),
            audio(),
            SleepFrame(sleep=0.05),
        ],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("language", [Language.ES, "es-ES"])
async def test_base_settings_delta_changes_the_languages(client, language):
    delta = STTSettings(language=language)

    await update(GoogleSTTService(sample_rate=16000), delta)

    assert client.codes == [["en-US"], ["es-ES"]]
    # A switcher hands this same delta to its other services.
    assert delta.language == language
    assert not hasattr(delta, "languages")


@pytest.mark.asyncio
async def test_base_settings_delta_changes_the_model(client):
    service = GoogleSTTService(sample_rate=16000)

    await update(service, STTSettings(model="telephony"))

    assert service.settings.model == "telephony"


@pytest.mark.asyncio
async def test_none_language_leaves_the_languages_unchanged(client):
    await update(GoogleSTTService(sample_rate=16000), STTSettings(language=None))

    assert client.codes == [["en-US"]]
