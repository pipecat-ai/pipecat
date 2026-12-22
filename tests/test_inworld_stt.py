#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the Inworld streaming STT service."""

import asyncio
import json
from collections.abc import Callable
from contextlib import asynccontextmanager

import pytest
from websockets.asyncio.server import serve

from pipecat.frames.frames import (
    EndFrame,
    ErrorFrame,
    Frame,
    InterimTranscriptionFrame,
    StartFrame,
    STTUpdateSettingsFrame,
    TranscriptionFrame,
    UserAudioRawFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.inworld.stt import InworldSTTService
from pipecat.transcriptions.language import Language
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.utils.errors import ErrorCategory
from tests.frame_processor_helpers import frame_processor_setup


class Capture(FrameProcessor):
    """Records the frames that reach it, in either direction, and passes them on."""

    def __init__(self):
        super().__init__(enable_direct_mode=True)
        self.frames: list[Frame] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        self.frames.append(frame)
        await self.push_frame(frame, direction)

    def of(self, *types: type) -> list:
        return [f for f in self.frames if isinstance(f, types)]

    async def wait_for(self, cls: type, count: int = 1) -> list:
        await eventually(lambda: len(self.of(cls)) >= count)
        return self.of(cls)


async def eventually(condition: Callable[[], object], timeout: float = 2.0):
    """Wait until the condition holds."""
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.005)


@asynccontextmanager
async def started(service: FrameProcessor):
    """Set the service up between two captures and start it.

    Yields the capture before the service, which receives the frames it pushes
    upstream, and the one after it, which receives those it pushes downstream.
    """
    manager = TaskManager()
    setup = frame_processor_setup(manager)
    upstream, downstream = Capture(), Capture()
    upstream.link(service)
    service.link(downstream)
    processors = [upstream, service, downstream]
    try:
        for processor in processors:
            await processor.setup(setup)
        await upstream.process_frame(StartFrame(), FrameDirection.DOWNSTREAM)
        await downstream.wait_for(StartFrame)
        yield upstream, downstream
    finally:
        for processor in processors:
            await processor.cleanup()
        for task in list(manager.current_tasks()):
            await manager.cancel_task(task)


async def send(service: FrameProcessor, *frames: Frame):
    for frame in frames:
        await service.process_frame(frame, FrameDirection.DOWNSTREAM)


def audio() -> UserAudioRawFrame:
    return UserAudioRawFrame(
        audio=b"\x01\x00" * 160, sample_rate=16000, num_channels=1, user_id="session-user"
    )


def transcription(text: str, *, is_final: bool = False, words: list | None = None) -> dict:
    return {
        "result": {
            "transcription": {
                "transcript": text,
                "isFinal": is_final,
                "wordTimestamps": words or [],
                "voiceProfile": None,
                "silenceDurationMs": 0,
            }
        }
    }


class FakeInworld:
    """A local stand-in for Inworld's bidirectional STT WebSocket API.

    Records each connection's headers and what the service sends on it, and
    sends the service the messages the test gives it.
    """

    def __init__(self):
        self.url = ""
        self.headers: list = []
        self.connections: list = []
        self.configs: list[dict] = []
        self.control: list[dict] = []
        self.audio_chunks = 0
        self.reject_with: dict | None = None

    @asynccontextmanager
    async def serving(self):
        async with serve(self.handle, "127.0.0.1", 0, process_request=self.record) as server:
            self.url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            yield self

    def record(self, connection, request):
        self.headers.append(request.headers)

    async def handle(self, websocket):
        self.connections.append(websocket)
        if self.reject_with is not None:
            # Inworld rejects a session it won't serve as soon as it opens.
            await websocket.send(json.dumps({"error": self.reject_with}))
            await websocket.close()
            return
        async for message in websocket:
            if isinstance(message, bytes):
                self.audio_chunks += 1
                continue
            data = json.loads(message)
            if "transcribeConfig" in data:
                self.configs.append(data)
            else:
                self.control.append(data)

    async def send(self, message: dict):
        """Send a message to the service on its latest connection."""
        await eventually(lambda: self.connections)
        await self.connections[-1].send(json.dumps(message))


def service(server: FakeInworld, **kwargs) -> InworldSTTService:
    return InworldSTTService(api_key="test-key", sample_rate=16000, url=server.url, **kwargs)


@pytest.mark.asyncio
async def test_session_opens_with_its_configuration_and_credentials():
    async with FakeInworld().serving() as server:
        stt = service(server)
        async with started(stt):
            await eventually(lambda: server.configs)
            await send(stt, audio())
            await eventually(lambda: server.audio_chunks)

    assert server.configs == [
        {
            "transcribeConfig": {
                "modelId": "inworld/inworld-stt-1.5",
                "audioEncoding": "LINEAR16",
                "sampleRateHertz": 16000,
                "numberOfChannels": 1,
                "language": "en",
            },
            "audioProtocol": "BINARY",
        }
    ]
    assert server.headers[0]["Authorization"] == "Basic test-key"


@pytest.mark.asyncio
async def test_settings_are_sent_in_the_configuration():
    settings = InworldSTTService.Settings(
        language=Language.PT_BR,
        prompts=["Pipecat"],
        end_of_turn_confidence_threshold=0.7,
        min_end_of_turn_silence_when_confident=300,
        max_turn_silence=1200,
        diarize=True,
        extra={"user": "end-user-1"},
    )
    async with FakeInworld().serving() as server:
        async with started(service(server, settings=settings)):
            await eventually(lambda: server.configs)

    assert server.configs[0]["transcribeConfig"] == {
        "modelId": "inworld/inworld-stt-1.5",
        "audioEncoding": "LINEAR16",
        "sampleRateHertz": 16000,
        "numberOfChannels": 1,
        "language": "pt",
        "prompts": ["Pipecat"],
        "endOfTurnConfidenceThreshold": 0.7,
        "includeWordTimestamps": True,
        "enableSpeakerDiarization": True,
        "inworldSttV1Config": {"minEndOfTurnSilenceWhenConfident": 300, "maxTurnSilence": 1200},
        "user": "end-user-1",
    }


@pytest.mark.asyncio
async def test_no_language_leaves_detection_to_inworld():
    settings = InworldSTTService.Settings(language=None)
    async with FakeInworld().serving() as server:
        async with started(service(server, settings=settings)):
            await eventually(lambda: server.configs)

    assert "language" not in server.configs[0]["transcribeConfig"]


@pytest.mark.asyncio
async def test_interims_then_the_server_final():
    async with FakeInworld().serving() as server:
        stt = service(server)
        async with started(stt) as (_, downstream):
            await send(stt, audio())
            await server.send(transcription("Hi there."))
            await server.send(transcription("Hi there, I would like"))
            await server.send(transcription("Hi there, I would like a table.", is_final=True))
            await downstream.wait_for(TranscriptionFrame)

    frames = downstream.of(InterimTranscriptionFrame, TranscriptionFrame)
    assert [(type(f), f.text) for f in frames] == [
        (InterimTranscriptionFrame, "Hi there."),
        (InterimTranscriptionFrame, "Hi there, I would like"),
        (TranscriptionFrame, "Hi there, I would like a table."),
    ]
    assert all(f.user_id == "session-user" for f in frames)
    assert frames[-1].language == Language.EN
    # Inworld ended the turn on its own, without being asked.
    assert frames[-1].finalized is False


@pytest.mark.asyncio
async def test_user_stopping_mid_turn_ends_it_and_finalizes_its_transcript():
    async with FakeInworld().serving() as server:
        stt = service(server)
        async with started(stt) as (_, downstream):
            await send(stt, VADUserStartedSpeakingFrame(), audio())
            await server.send(transcription("Yes"))
            await downstream.wait_for(InterimTranscriptionFrame)
            await send(stt, VADUserStoppedSpeakingFrame())
            await eventually(lambda: server.control)
            await server.send(transcription("Yes, please.", is_final=True))
            await downstream.wait_for(TranscriptionFrame)

    assert server.control[0] == {"endTurn": {}}
    (final,) = downstream.of(TranscriptionFrame)
    assert (final.text, final.finalized) == ("Yes, please.", True)


@pytest.mark.asyncio
async def test_user_stopping_after_the_turn_ended_sends_nothing():
    """Inworld doesn't answer an end-of-turn request for a turn with no text."""
    async with FakeInworld().serving() as server:
        stt = service(server)
        async with started(stt) as (_, downstream):
            await send(stt, VADUserStartedSpeakingFrame(), audio())
            await server.send(transcription("Yes"))
            await server.send(transcription("Yes, please.", is_final=True))
            await downstream.wait_for(TranscriptionFrame)
            await send(stt, VADUserStoppedSpeakingFrame(), EndFrame())
            await eventually(lambda: {"closeStream": {}} in server.control)

    assert server.control == [{"closeStream": {}}]


@pytest.mark.asyncio
async def test_diarized_final_emits_one_frame_per_speaker_run():
    words = [
        {"word": "Hello", "startTimeMs": 0, "endTimeMs": 300, "speaker": 0},
        {"word": "hi", "startTimeMs": 400, "endTimeMs": 600, "speaker": 1},
        {"word": "there", "startTimeMs": 600, "endTimeMs": 900, "speaker": 1},
    ]
    settings = InworldSTTService.Settings(diarize=True, speaker_format="{speaker}: {text}")
    async with FakeInworld().serving() as server:
        stt = service(server, settings=settings)
        async with started(stt) as (_, downstream):
            await server.send(transcription("Hello. Hi there.", is_final=True, words=words))
            await downstream.wait_for(TranscriptionFrame)
            # "Hi" is capitalized in the transcript, so the words don't match it
            # and the result is pushed unsplit.
            await server.send(
                transcription("Hello. hi there.", is_final=True, words=words),
            )
            await downstream.wait_for(TranscriptionFrame, 3)

    frames = downstream.of(TranscriptionFrame)
    assert [(f.text, f.speaker.label if f.speaker else None) for f in frames] == [
        ("Hello. Hi there.", None),
        ("0: Hello.", "0"),
        ("1: hi there.", "1"),
    ]


@pytest.mark.asyncio
async def test_an_error_message_is_reported_with_its_category():
    async with FakeInworld().serving() as server:
        stt = service(server)
        async with started(stt) as (upstream, _):
            await server.send({"error": {"code": 3, "message": "invalid prompts", "details": []}})
            (error,) = await upstream.wait_for(ErrorFrame)

    assert "invalid prompts" in error.error
    assert error.category == ErrorCategory.INVALID_REQUEST
    assert not stt.is_usable


@pytest.mark.asyncio
async def test_a_rejected_session_reports_inworlds_error():
    async with FakeInworld().serving() as server:
        server.reject_with = {"code": 16, "message": "Invalid authorization credentials"}
        stt = service(server)
        async with started(stt) as (upstream, _):
            errors = await upstream.wait_for(ErrorFrame)

    assert "Invalid authorization credentials" in errors[0].error
    assert errors[0].category == ErrorCategory.AUTHENTICATION
    assert not stt.is_usable
    assert len(server.connections) == 1


@pytest.mark.asyncio
async def test_a_session_setting_reconnects_with_the_new_configuration():
    Settings = InworldSTTService.Settings
    async with FakeInworld().serving() as server:
        stt = service(server)
        async with started(stt):
            await eventually(lambda: server.configs)
            await send(stt, STTUpdateSettingsFrame(delta=Settings(speaker_format="{text}")))
            await send(stt, STTUpdateSettingsFrame(delta=Settings(language=Language.ES)))
            await eventually(lambda: len(server.configs) >= 2)
            await asyncio.sleep(0.1)

    assert len(server.configs) == 2
    assert server.configs[1]["transcribeConfig"]["language"] == "es"
    assert stt.settings.speaker_format == "{text}"


@pytest.mark.asyncio
async def test_a_setting_changed_mid_turn_reconnects_after_the_user_stops():
    async with FakeInworld().serving() as server:
        stt = service(server)
        async with started(stt):
            await eventually(lambda: server.configs)
            await send(stt, VADUserStartedSpeakingFrame())
            await send(
                stt, STTUpdateSettingsFrame(delta=InworldSTTService.Settings(max_turn_silence=900))
            )
            await asyncio.sleep(0.1)
            assert len(server.configs) == 1
            await send(stt, VADUserStoppedSpeakingFrame(), UserStoppedSpeakingFrame())
            await eventually(lambda: len(server.configs) == 2)

    assert server.configs[1]["transcribeConfig"]["inworldSttV1Config"] == {"maxTurnSilence": 900}


@pytest.mark.asyncio
async def test_audio_arriving_during_settings_replay_keeps_its_wire_order(monkeypatch):
    from websockets.asyncio.client import ClientConnection

    from pipecat.frames.frames import InputAudioRawFrame

    a, b, c = [bytes([n, 0]) * 160 for n in (1, 2, 3)]
    configuring, resume, first_sent, drain = [asyncio.Event() for _ in range(4)]
    received = []

    class Recorder(FakeInworld):
        async def handle(self, websocket):
            async for message in websocket:
                if isinstance(message, bytes):
                    received.append(message)

    async with asyncio.timeout(8), Recorder().serving() as server:
        stt = service(server)
        async with started(stt):
            original_send = ClientConnection.send

            async def gated_send(connection, message, *args, **kwargs):
                if isinstance(message, str) and "transcribeConfig" in message:
                    configuring.set()
                    await resume.wait()
                await original_send(connection, message, *args, **kwargs)
                if message == a:
                    first_sent.set()
                    await drain.wait()

            async def deliver(pcm):
                processed = asyncio.Event()

                async def acknowledge(*args):
                    processed.set()

                await stt.queue_frame(InputAudioRawFrame(pcm, 16000, 1), callback=acknowledge)
                await processed.wait()

            monkeypatch.setattr(ClientConnection, "send", gated_send)
            await stt.queue_frame(STTUpdateSettingsFrame(delta=stt.Settings(language=Language.ES)))
            await configuring.wait()
            await deliver(a)
            await deliver(b)
            resume.set()
            await first_sent.wait()
            await deliver(c)
            drain.set()
            await eventually(lambda: len(received) == 3)

    assert [chunk[0] for chunk in received] == [1, 2, 3]
    assert received == [a, b, c]
