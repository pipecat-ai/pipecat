#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for Gemini Live STT transcription handling and config building."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from google.genai.types import (
    LiveConnectConfig,
    LiveServerContent,
    LiveServerMessage,
    Modality,
    Transcription,
)

from pipecat.frames.frames import (
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    STTUpdateSettingsFrame,
    TranscriptionFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.services.google.gemini_live.stt import GeminiSTTService
from pipecat.tests.utils import SleepFrame, WaitUntilFrame, run_test
from pipecat.transcriptions.language import Language
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup


class FakeSession:
    """A Live session that records what is sent and replies to audio."""

    def __init__(self, live: "FakeLive"):
        self.live = live
        self.sent: list[dict] = []
        self.messages: asyncio.Queue = asyncio.Queue()
        self.fail_sends = live.fail_sends
        self.waiting = False

    async def send_realtime_input(self, **kwargs):
        self.sent.append(kwargs)
        if self.fail_sends:
            raise RuntimeError("gone")
        if "audio" in kwargs and self.live.replies:
            for message in self.live.replies.pop(0):
                self.messages.put_nowait(message)

    def receive(self):
        return self.turn()

    async def turn(self):
        while True:
            self.waiting = True
            message = await self.messages.get()
            self.waiting = False
            yield message

    def answered(self, chunks: int) -> bool:
        """Whether ``chunks`` audio chunks arrived and the service handled their replies."""
        return len(self.audio) == chunks and self.messages.empty() and self.waiting

    @property
    def audio(self) -> list[bytes]:
        return [call["audio"].data for call in self.sent if "audio" in call]


class FakeLive:
    """Stands in for ``client.aio.live``, recording each session it opens.

    ``replies`` holds, per audio chunk sent, the server messages to answer with.
    Only the first session fails its sends when ``fail_sends`` is set.
    """

    def __init__(self):
        self.configs: list[LiveConnectConfig] = []
        self.sessions: list[FakeSession] = []
        self.replies: list[list[LiveServerMessage]] = []
        self.fail_sends = False

    @asynccontextmanager
    async def connect(self, *, model, config):
        self.configs.append(config)
        session = FakeSession(self)
        self.fail_sends = False
        self.sessions.append(session)
        yield session


@pytest.fixture
def live():
    fake = FakeLive()
    client = SimpleNamespace(aio=SimpleNamespace(live=fake))
    with patch("pipecat.services.google.gemini_live.stt.Client", lambda **kwargs: client):
        yield fake


def make_service(**settings_kwargs):
    return GeminiSTTService(
        api_key="test-key",
        sample_rate=16000,
        settings=GeminiSTTService.Settings(**settings_kwargs),
    )


async def connected_config(**settings_kwargs) -> LiveConnectConfig:
    """Connect a service and return the config its session was opened with."""
    live = FakeLive()
    client = SimpleNamespace(aio=SimpleNamespace(live=live))
    with patch("pipecat.services.google.gemini_live.stt.Client", lambda **kwargs: client):
        service = make_service(**settings_kwargs)
    await service.setup(frame_processor_setup(TaskManager()))
    await service.cleanup()
    return live.configs[0]


def interim_message(*, text: str, language_code: str | None = None):
    transcription = Transcription(text=text, language_code=language_code)
    return LiveServerMessage(
        server_content=LiveServerContent(interim_input_transcription=transcription)
    )


def final_message(*, text: str, language_code: str | None = None):
    transcription = Transcription(text=text, language_code=language_code)
    return LiveServerMessage(server_content=LiveServerContent(input_transcription=transcription))


def audio(data: bytes = b"\x01\x02"):
    return InputAudioRawFrame(audio=data, sample_rate=16000, num_channels=1)


async def transcribe(live: FakeLive) -> list:
    """Send one audio chunk per reply and return the transcription frames pushed."""
    frames = []
    for chunks in range(1, len(live.replies) + 1):
        answered = WaitUntilFrame(condition=lambda n=chunks: live.sessions[0].answered(n))
        frames += [audio(), answered]
    downstream, _ = await run_test(make_service(), frames_to_send=frames)
    return [f for f in downstream if isinstance(f, (InterimTranscriptionFrame, TranscriptionFrame))]


@pytest.mark.asyncio
async def test_interim_transcriptions_emit_interim_frames(live):
    live.replies = [[interim_message(text="hello")], [interim_message(text="hello there")]]

    frames = await transcribe(live)

    assert all(isinstance(f, InterimTranscriptionFrame) for f in frames)
    assert [f.text for f in frames] == ["hello", "hello there"]


@pytest.mark.asyncio
async def test_input_transcription_emits_finalized_frame(live):
    live.replies = [
        [interim_message(text="hello")],
        [final_message(text="hello there")],
        [final_message(text="again")],
    ]

    frames = await transcribe(live)

    assert isinstance(frames[0], InterimTranscriptionFrame)
    assert isinstance(frames[1], TranscriptionFrame)
    assert frames[1].text == "hello there"
    assert frames[1].finalized is True
    assert isinstance(frames[2], TranscriptionFrame)
    assert frames[2].text == "again"


@pytest.mark.asyncio
async def test_empty_and_missing_transcriptions_are_ignored(live):
    live.replies = [
        [interim_message(text="")],
        [final_message(text="")],
        [LiveServerMessage(server_content=None)],
    ]

    frames = await transcribe(live)

    assert frames == []


@pytest.mark.asyncio
async def test_language_code_mapping(live):
    live.replies = [
        [final_message(text="hola", language_code="es-ES")],
        [final_message(text="??", language_code="not-a-language")],
    ]

    frames = await transcribe(live)

    assert frames[0].language == Language.ES_ES
    assert frames[1].language is None


@pytest.mark.asyncio
async def test_config_defaults_to_language_auto():
    config = await connected_config()

    assert config.response_modalities == [Modality.TEXT]
    assert config.input_audio_transcription.language_auto is not None
    assert config.input_audio_transcription.language_hints is None
    assert config.input_audio_transcription.adaptation_phrases is None


@pytest.mark.asyncio
async def test_config_languages_become_hints():
    config = await connected_config(languages=[Language.ES_ES, Language.EN_US])

    assert config.input_audio_transcription.language_auto is None
    assert config.input_audio_transcription.language_hints.language_codes == ["es-ES", "en-US"]


@pytest.mark.asyncio
async def test_config_single_language_becomes_hint():
    config = await connected_config(language="fr-FR")

    assert config.input_audio_transcription.language_auto is None
    assert config.input_audio_transcription.language_hints.language_codes == ["fr-FR"]


@pytest.mark.asyncio
async def test_config_hints_win_over_explicit_auto():
    config = await connected_config(languages=[Language.ES_ES], language_auto=True)

    assert config.input_audio_transcription.language_auto is None
    assert config.input_audio_transcription.language_hints.language_codes == ["es-ES"]


@pytest.mark.asyncio
async def test_config_auto_disabled_without_hints():
    config = await connected_config(language_auto=False)

    assert config.input_audio_transcription.language_auto is None
    assert config.input_audio_transcription.language_hints is None


@pytest.mark.asyncio
async def test_config_adaptation_phrases():
    config = await connected_config(adaptation_phrases=["oatmilk"])

    assert config.input_audio_transcription.adaptation_phrases == ["oatmilk"]


@pytest.mark.asyncio
async def test_config_keeps_automatic_activity_detection():
    config = await connected_config()

    assert config.realtime_input_config is None


@pytest.mark.asyncio
async def test_streams_audio_continuously(live):
    await run_test(make_service(), frames_to_send=[audio(b"\x01\x02"), audio(b"\x03\x04")])

    assert live.sessions[0].audio == [b"\x01\x02", b"\x03\x04"]


@pytest.mark.asyncio
async def test_finalization_signal_sends_audio_stream_end(live):
    await run_test(
        make_service(),
        frames_to_send=[
            audio(b"speech"),
            SleepFrame(sleep=0.02),
            VADUserStoppedSpeakingFrame(),
            SleepFrame(sleep=0.02),
            audio(b"more speech"),
        ],
    )

    sent = live.sessions[0].sent
    assert sent[0]["audio"].data == b"speech"
    assert sent[1] == {"audio_stream_end": True}
    assert sent[2]["audio"].data == b"more speech"


@pytest.mark.asyncio
async def test_finalization_signal_failure_reconnects(live):
    live.fail_sends = True

    await run_test(
        make_service(),
        frames_to_send=[VADUserStoppedSpeakingFrame(), SleepFrame(sleep=0.05), audio(b"speech")],
    )

    assert live.sessions[0].sent == [{"audio_stream_end": True}]
    assert len(live.sessions) == 2
    assert live.sessions[1].audio == [b"speech"]


@pytest.mark.asyncio
async def test_audio_send_failure_reconnects(live):
    live.fail_sends = True

    await run_test(
        make_service(),
        frames_to_send=[audio(b"one"), SleepFrame(sleep=0.05), audio(b"two")],
    )

    assert live.sessions[0].audio == [b"one"]
    assert len(live.sessions) == 2
    assert live.sessions[1].audio == [b"two"]


@pytest.mark.asyncio
async def test_audio_after_a_send_failure_is_not_retried_on_the_dead_session(live):
    live.fail_sends = True

    # While the user speaks, the reconnect waits for the end of the turn.
    await run_test(
        make_service(),
        frames_to_send=[
            VADUserStartedSpeakingFrame(),
            SleepFrame(sleep=0.02),
            audio(b"one"),
            audio(b"two"),
            VADUserStoppedSpeakingFrame(),
            SleepFrame(sleep=0.05),
            UserStoppedSpeakingFrame(),
            SleepFrame(sleep=0.05),
            audio(b"three"),
        ],
    )

    # Neither the second chunk nor the stream end reach the dead session.
    assert live.sessions[0].audio == [b"one"]
    assert len(live.sessions[0].sent) == 1
    assert len(live.sessions) == 2
    assert live.sessions[1].audio == [b"three"]


@pytest.mark.asyncio
async def test_update_settings_reconnects_only_on_change(live):
    await run_test(
        make_service(),
        frames_to_send=[
            STTUpdateSettingsFrame(delta=GeminiSTTService.Settings(languages=[Language.FR_FR])),
            SleepFrame(sleep=0.05),
            STTUpdateSettingsFrame(delta=GeminiSTTService.Settings(languages=[Language.FR_FR])),
            SleepFrame(sleep=0.05),
        ],
    )

    assert len(live.configs) == 2
    assert live.configs[1].input_audio_transcription.language_hints.language_codes == ["fr-FR"]
