#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Deepgram STT on SageMaker against a fake BiDi client."""

import asyncio
import json
from urllib.parse import parse_qs

import pytest

pytest.importorskip("pipecat.services.deepgram.sagemaker.stt", exc_type=ImportError)

from aws_sdk_sagemaker_runtime_http2.models import (  # noqa: E402
    ResponsePayloadPart,
    ResponseStreamEventPayloadPart,
)

from pipecat.frames.frames import (  # noqa: E402
    InterimTranscriptionFrame,
    STTUpdateSettingsFrame,
    TranscriptionFinalizedFrame,
    TranscriptionFrame,
    TranscriptionSpeaker,
    VADUserStoppedSpeakingFrame,
)
from pipecat.services.deepgram.sagemaker.stt import DeepgramSageMakerSTTService  # noqa: E402
from tests.test_deepgram_stt import audio, eventually, send, started  # noqa: E402


class FakeEndpoint:
    """The SageMaker endpoint: every BiDi client the service creates, and whether it accepts."""

    def __init__(self):
        self.clients: list[FakeBidiClient] = []
        self.accepting = asyncio.Event()
        self.accepting.set()

    async def session(self, index: int = 0) -> "FakeBidiClient":
        """Wait for the service's session with the given index to start."""
        await eventually(lambda: len(self.clients) > index and self.clients[index].is_active)
        return self.clients[index]


class FakeBidiClient:
    """A SageMaker BiDi client the test drives."""

    def __init__(self, endpoint: FakeEndpoint, *, model_query_string: str, **kwargs):
        self.endpoint = endpoint
        self.query = parse_qs(model_query_string)
        self.is_active = False
        self.audio: list[bytes] = []
        self.sent: list[dict] = []
        self.responses: asyncio.Queue = asyncio.Queue()
        endpoint.clients.append(self)

    async def start_session(self):
        await self.endpoint.accepting.wait()
        self.is_active = True

    async def close_session(self):
        self.is_active = False

    async def send_audio_chunk(self, audio: bytes):
        self.audio.append(audio)

    async def send_json(self, data: dict):
        self.sent.append(data)
        if data.get("type") == "CloseStream":
            self.responses.put_nowait(None)

    async def receive_response(self):
        return await self.responses.get()

    async def respond(self, message: dict):
        """Send a response from Deepgram to the service."""
        payload = json.dumps(message).encode("utf-8")
        await self.responses.put(
            ResponseStreamEventPayloadPart(value=ResponsePayloadPart(bytes_=payload))
        )


@pytest.fixture
def endpoint(monkeypatch) -> FakeEndpoint:
    endpoint = FakeEndpoint()
    monkeypatch.setattr(
        "pipecat.services.deepgram.sagemaker.stt.SageMakerBidiClient",
        lambda **kwargs: FakeBidiClient(endpoint, **kwargs),
    )
    return endpoint


def service(**kwargs) -> DeepgramSageMakerSTTService:
    return DeepgramSageMakerSTTService(
        endpoint_name="endpoint", region="us-east-1", sample_rate=16000, **kwargs
    )


async def query(endpoint: FakeEndpoint, settings: DeepgramSageMakerSTTService.Settings) -> dict:
    """The query string the service connects with."""
    async with started(service(settings=settings)):
        client = await endpoint.session()
    return client.query


def response(transcript: str, *, is_final: bool = True, from_finalize: bool = False) -> dict:
    return {
        "is_final": is_final,
        "from_finalize": from_finalize,
        "channel": {"alternatives": [{"transcript": transcript}]},
    }


@pytest.mark.asyncio
async def test_list_settings_become_one_parameter_per_item(endpoint):
    q = await query(endpoint, DeepgramSageMakerSTTService.Settings(keyterm=["pipecat", "daily"]))

    assert q["keyterm"] == ["pipecat", "daily"]


@pytest.mark.asyncio
async def test_values_are_url_encoded(endpoint):
    q = await query(
        endpoint,
        DeepgramSageMakerSTTService.Settings(
            keyterm=["Q&A session"], extra={"tag": "a:b c", "flag": True}
        ),
    )

    assert q["keyterm"] == ["Q&A session"]
    assert q["tag"] == ["a:b c"]
    assert q["flag"] == ["true"]


@pytest.mark.asyncio
async def test_speaker_format_is_not_sent(endpoint):
    q = await query(
        endpoint, DeepgramSageMakerSTTService.Settings(speaker_format="{speaker}: {text}")
    )

    assert q["sample_rate"] == ["16000"]
    assert "speaker_format" not in q


@pytest.mark.asyncio
async def test_diarized_final_response_emits_one_frame_per_speaker_run(endpoint):
    stt = service(settings=DeepgramSageMakerSTTService.Settings(diarize=True))

    async with started(stt) as (_, downstream):
        client = await endpoint.session()
        await send(stt, audio(user_id="session-user"))
        await client.respond(
            {
                "is_final": True,
                "channel": {
                    "alternatives": [
                        {
                            "transcript": "Hi. Hello.",
                            "words": [
                                {"word": "hi", "punctuated_word": "Hi.", "speaker": 0},
                                {"word": "hello", "punctuated_word": "Hello.", "speaker": 1},
                            ],
                        }
                    ]
                },
            }
        )
        frames = await downstream.wait_for(TranscriptionFrame, count=2)

    assert [(f.speaker, f.text, f.user_id) for f in frames] == [
        (TranscriptionSpeaker("0", 1), "Hi.", "session-user"),
        (TranscriptionSpeaker("1", 2), "Hello.", "session-user"),
    ]


@pytest.mark.asyncio
async def test_empty_finalize_response_finalizes_the_transcript_before_it(endpoint):
    """Deepgram's endpointing can send the transcript before it is asked to finalize."""
    stt = service()

    async with started(stt) as (_, downstream):
        client = await endpoint.session()
        await send(stt, audio(user_id="session-user"))
        await client.respond(response("Hello there."))
        await downstream.wait_for(TranscriptionFrame)
        # The VAD stop asks Deepgram to finalize.
        await send(stt, VADUserStoppedSpeakingFrame())
        await client.respond(response("", from_finalize=True))
        await downstream.wait_for(TranscriptionFinalizedFrame)

    assert {"type": "Finalize"} in client.sent
    transcript, confirmation = downstream.of(TranscriptionFrame, TranscriptionFinalizedFrame)
    assert isinstance(transcript, TranscriptionFrame)
    assert (transcript.text, transcript.finalized) == ("Hello there.", False)
    assert isinstance(confirmation, TranscriptionFinalizedFrame)
    assert confirmation.user_id == "session-user"


@pytest.mark.asyncio
async def test_empty_finalize_response_nobody_asked_for_finalizes_nothing(endpoint):
    """A confirmation that arrives after the user spoke again belongs to no utterance."""
    stt = service()

    async with started(stt) as (_, downstream):
        client = await endpoint.session()
        await client.respond(response("", from_finalize=True))
        # Responses are handled in order, so this one marks the one before handled.
        await client.respond(response("later", is_final=False))
        await downstream.wait_for(InterimTranscriptionFrame)

    assert downstream.of(TranscriptionFrame, TranscriptionFinalizedFrame) == []


@pytest.mark.asyncio
async def test_only_connection_settings_reconnect(endpoint):
    stt = service()
    Settings = DeepgramSageMakerSTTService.Settings

    async with started(stt):
        await endpoint.session()
        await send(stt, STTUpdateSettingsFrame(delta=Settings(speaker_format="{speaker}: {text}")))
        assert len(endpoint.clients) == 1

        await send(stt, STTUpdateSettingsFrame(delta=Settings(language="es")))
        client = await endpoint.session(1)
        assert client.query["language"] == ["es"]


@pytest.mark.asyncio
async def test_audio_during_a_reconnect_reaches_the_new_session(endpoint):
    """A reconnect returns once the new session is active, so the buffered audio goes to it."""
    stt = service()
    chunk = audio()

    async with started(stt):
        await endpoint.session()
        endpoint.accepting.clear()
        updating = asyncio.create_task(
            send(
                stt,
                STTUpdateSettingsFrame(delta=DeepgramSageMakerSTTService.Settings(language="es")),
            )
        )
        try:
            await eventually(lambda: len(endpoint.clients) == 2)
            await send(stt, chunk)
            endpoint.accepting.set()
            await asyncio.wait_for(updating, 2)
        finally:
            updating.cancel()
            await asyncio.gather(updating, return_exceptions=True)

    assert endpoint.clients[1].audio == [chunk.audio]
