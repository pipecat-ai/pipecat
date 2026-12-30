#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the language carried by transcription frames from Whisper API services."""

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    STTUpdateSettingsFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.groq.stt import GroqSTTService
from pipecat.services.openai.stt import OpenAISTTService
from pipecat.services.whisper.base_stt import BaseWhisperSTTService
from pipecat.tests.utils import run_test
from pipecat.transcriptions.language import Language

SAMPLE_RATE = 16000
AUDIO_CHUNK = b"\x00\x00" * 160
EVENT_TIMEOUT_SECONDS = 5.0


class RecordingOpenAIClient:
    """Fake AsyncOpenAI client that records transcription kwargs and optionally gates completion."""

    def __init__(
        self,
        *,
        started_event: asyncio.Event | None = None,
        release_event: asyncio.Event | None = None,
    ) -> None:
        self.requests: list[dict[str, Any]] = []
        self.started_event = started_event if started_event is not None else asyncio.Event()
        if release_event is not None:
            self.release_event = release_event
        else:
            default_release = asyncio.Event()
            default_release.set()
            self.release_event = default_release
        self.audio = SimpleNamespace(transcriptions=SimpleNamespace(create=self.create))

    async def create(self, **kwargs: Any) -> SimpleNamespace:
        self.requests.append({key: value for key, value in kwargs.items() if key != "file"})
        self.started_event.set()
        await asyncio.wait_for(self.release_event.wait(), timeout=EVENT_TIMEOUT_SECONDS)
        return SimpleNamespace(text="Bonjour")


def make_whisper_service(
    monkeypatch: pytest.MonkeyPatch,
    service_cls: type[BaseWhisperSTTService],
    language: Language | str | None,
    *,
    client: RecordingOpenAIClient | None = None,
) -> tuple[BaseWhisperSTTService, RecordingOpenAIClient]:
    recording_client = client if client is not None else RecordingOpenAIClient()
    monkeypatch.setattr(
        "pipecat.services.whisper.base_stt.AsyncOpenAI",
        lambda **kwargs: recording_client,
    )
    service = service_cls(
        api_key="test-key",
        trailing_silence_secs=0,
        settings=service_cls.Settings(language=language),
    )
    return service, recording_client


async def run_spoken_turn(service: BaseWhisperSTTService) -> list[TranscriptionFrame]:
    frames_to_send: list[Frame] = [
        VADUserStartedSpeakingFrame(),
        InputAudioRawFrame(audio=AUDIO_CHUNK, sample_rate=SAMPLE_RATE, num_channels=1),
        VADUserStoppedSpeakingFrame(),
    ]
    received_down, _ = await run_test(service, frames_to_send=frames_to_send)
    return [frame for frame in received_down if isinstance(frame, TranscriptionFrame)]


async def collect_run_stt_transcriptions(
    service: BaseWhisperSTTService,
) -> list[TranscriptionFrame]:
    frames = [frame async for frame in service.run_stt(AUDIO_CHUNK)]
    return [frame for frame in frames if isinstance(frame, TranscriptionFrame)]


@pytest.mark.asyncio
async def test_transcription_frame_carries_the_configured_language(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, _ = make_whisper_service(monkeypatch, OpenAISTTService, Language.FR)

    frames = await collect_run_stt_transcriptions(service)

    assert [frame.language for frame in frames] == [Language.FR], (
        "base language should be preserved on TranscriptionFrame"
    )


@pytest.mark.parametrize("service_cls", [OpenAISTTService, GroqSTTService])
@pytest.mark.parametrize(
    ("configured_language", "expected_frame_language", "expected_api_language"),
    [
        (Language.PT_BR, Language.PT_BR, "pt"),
        (Language.EN_GB, Language.EN_GB, "en"),
        (Language.ES_MX, Language.ES_MX, "es"),
        (Language.FR_CA, Language.FR_CA, "fr"),
        ("pt-BR", Language.PT_BR, "pt"),
    ],
)
@pytest.mark.asyncio
async def test_transcription_frame_preserves_regional_language_and_sends_base_code(
    monkeypatch: pytest.MonkeyPatch,
    service_cls: type[BaseWhisperSTTService],
    configured_language: Language | str,
    expected_frame_language: Language,
    expected_api_language: str,
) -> None:
    service, client = make_whisper_service(monkeypatch, service_cls, configured_language)

    frames = await run_spoken_turn(service)

    assert [frame.language for frame in frames] == [expected_frame_language], (
        "TranscriptionFrame.language must keep the configured regional variant"
    )
    assert [request.get("language") for request in client.requests] == [expected_api_language], (
        "Whisper API request must receive the ISO-639-1 base language code"
    )


@pytest.mark.parametrize("service_cls", [OpenAISTTService, GroqSTTService])
@pytest.mark.asyncio
async def test_runtime_language_update_preserves_regional_variant_and_same_base_switch(
    monkeypatch: pytest.MonkeyPatch,
    service_cls: type[BaseWhisperSTTService],
) -> None:
    service, client = make_whisper_service(monkeypatch, service_cls, Language.FR)
    update_to_brazil = STTUpdateSettingsFrame(delta=service_cls.Settings(language=Language.PT_BR))
    update_to_portugal = STTUpdateSettingsFrame(delta=service_cls.Settings(language=Language.PT_PT))

    await service.process_frame(update_to_brazil, FrameDirection.DOWNSTREAM)
    brazil_frames = await collect_run_stt_transcriptions(service)
    await service.process_frame(update_to_portugal, FrameDirection.DOWNSTREAM)
    portugal_frames = await collect_run_stt_transcriptions(service)

    assert [frame.language for frame in brazil_frames] == [Language.PT_BR], (
        "runtime update to PT_BR must be reflected on TranscriptionFrame"
    )
    assert [frame.language for frame in portugal_frames] == [Language.PT_PT], (
        "switching regional variants sharing the same base code must update TranscriptionFrame"
    )
    assert [request.get("language") for request in client.requests] == ["pt", "pt"], (
        "both regional variants must send base code 'pt' to the Whisper API"
    )


@pytest.mark.parametrize("service_cls", [OpenAISTTService, GroqSTTService])
@pytest.mark.asyncio
async def test_runtime_unrelated_update_keeps_regional_language_and_none_clears_it(
    monkeypatch: pytest.MonkeyPatch,
    service_cls: type[BaseWhisperSTTService],
) -> None:
    service, client = make_whisper_service(monkeypatch, service_cls, Language.PT_BR)
    prompt_update = STTUpdateSettingsFrame(delta=service_cls.Settings(prompt="keep dialect"))
    clear_language_update = STTUpdateSettingsFrame(delta=service_cls.Settings(language=None))

    await service.process_frame(prompt_update, FrameDirection.DOWNSTREAM)
    prompt_frames = await collect_run_stt_transcriptions(service)
    await service.process_frame(clear_language_update, FrameDirection.DOWNSTREAM)
    cleared_frames = await collect_run_stt_transcriptions(service)

    assert [frame.language for frame in prompt_frames] == [Language.PT_BR], (
        "updating a non-language setting must preserve the regional frame language"
    )
    assert [frame.language for frame in cleared_frames] == [None], (
        "updating language to None must clear TranscriptionFrame.language"
    )
    assert client.requests[0].get("language") == "pt", (
        "non-language update must preserve base language code in API requests"
    )
    assert "language" not in client.requests[1], (
        "updating language to None must omit language from API requests"
    )


@pytest.mark.asyncio
async def test_inflight_regional_language_update_keeps_original_frame_language(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started_event = asyncio.Event()
    release_event = asyncio.Event()
    client = RecordingOpenAIClient(started_event=started_event, release_event=release_event)
    service, _ = make_whisper_service(monkeypatch, OpenAISTTService, Language.PT_BR, client=client)
    update_to_uk = STTUpdateSettingsFrame(delta=OpenAISTTService.Settings(language=Language.EN_GB))

    first_task = asyncio.create_task(collect_run_stt_transcriptions(service))
    await asyncio.wait_for(started_event.wait(), timeout=EVENT_TIMEOUT_SECONDS)
    await service.process_frame(update_to_uk, FrameDirection.DOWNSTREAM)
    release_event.set()
    first_frames = await asyncio.wait_for(first_task, timeout=EVENT_TIMEOUT_SECONDS)
    second_frames = await collect_run_stt_transcriptions(service)

    assert [frame.language for frame in first_frames] == [Language.PT_BR], (
        "in-flight request must retain the regional language active when it started"
    )
    assert [frame.language for frame in second_frames] == [Language.EN_GB], (
        "subsequent request must carry the updated regional language"
    )
    assert [request.get("language") for request in client.requests] == ["pt", "en"], (
        "each request must send its own ISO-639-1 base code to the Whisper API"
    )
