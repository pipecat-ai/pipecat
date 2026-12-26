#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from openai.types.audio import Transcription, TranscriptionDiarized
from websockets.protocol import State

from pipecat.frames.frames import (
    InputAudioRawFrame,
    MetricsFrame,
    STTUpdateSettingsFrame,
    TranscriptionFrame,
    TranscriptionSpeaker,
    UserAudioRawFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import STTUsageMetricsData
from pipecat.pipeline.worker import PipelineParams
from pipecat.services.openai.stt import OpenAIRealtimeSTTService, OpenAISTTService
from pipecat.tests.utils import WaitUntilFrame, run_test
from pipecat.transcriptions.language import Language
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies

SAMPLE_RATE = 16000


class FakeOpenAIClient:
    """Stands in for ``AsyncOpenAI``: records each transcription request."""

    def __init__(self):
        self.requests: list[dict] = []
        self.response = Transcription(text="hello world")
        self.audio = SimpleNamespace(transcriptions=SimpleNamespace(create=self.create))

    async def create(self, **kwargs):
        self.requests.append(kwargs)
        return self.response


@pytest.fixture
def openai_client():
    client = FakeOpenAIClient()
    with patch("pipecat.services.whisper.base_stt.AsyncOpenAI", lambda **kwargs: client):
        yield client


async def transcribe(service: OpenAISTTService, audio: bytes = b"\x01\x02") -> list:
    """The transcriptions the service yields for one audio segment."""
    return [f async for f in service.run_stt(audio) if isinstance(f, TranscriptionFrame)]


@pytest.mark.asyncio
async def test_segment_emits_usage_and_transcription(openai_client):
    # No trailing padding, so usage equals the buffered audio.
    service = OpenAISTTService(api_key="test-key", trailing_silence_secs=0)

    pcm = b"\x01\x02" * SAMPLE_RATE  # 1s of 16-bit mono audio
    received_down, _ = await run_test(
        service,
        frames_to_send=[
            VADUserStartedSpeakingFrame(),
            InputAudioRawFrame(audio=pcm, sample_rate=SAMPLE_RATE, num_channels=1),
            VADUserStoppedSpeakingFrame(),
        ],
        pipeline_params=PipelineParams(enable_usage_metrics=True),
    )

    transcripts = [f for f in received_down if isinstance(f, TranscriptionFrame)]
    assert len(transcripts) == 1
    assert transcripts[0].text == "hello world"
    assert transcripts[0].finalized is True

    usage_indexes = [
        i
        for i, f in enumerate(received_down)
        if isinstance(f, MetricsFrame) and any(isinstance(d, STTUsageMetricsData) for d in f.data)
    ]
    assert len(usage_indexes) == 1
    usage_frame = received_down[usage_indexes[0]]
    usage = next(d for d in usage_frame.data if isinstance(d, STTUsageMetricsData))
    assert usage.value.audio_seconds == pytest.approx(len(pcm) / (SAMPLE_RATE * 2))

    # Usage precedes the transcript so tracing attaches it to the span the
    # finalized TranscriptionFrame closes.
    assert usage_indexes[0] < received_down.index(transcripts[0])


@pytest.mark.parametrize(
    ("languages", "expected"),
    [
        ([Language.EN], ["en"]),
        ([Language.FR], ["en", "fr"]),
        ([Language.FR, Language.ES], ["en", "es"]),
    ],
)
@pytest.mark.asyncio
async def test_realtime_settings_changed_before_first_ack(languages, expected):
    service = OpenAIRealtimeSTTService(api_key="test-key")
    socket = AsyncMock(state=State.OPEN)
    settings_applied = asyncio.Event()
    ack_processed = asyncio.Event()

    async def server_events():
        yield json.dumps({"type": "session.created"})
        await settings_applied.wait()
        yield json.dumps({"type": "session.updated"})
        ack_processed.set()
        await asyncio.Event().wait()

    socket.__aiter__.side_effect = server_events
    updates = [STTUpdateSettingsFrame(delta=service.Settings(language=lang)) for lang in languages]

    @service.event_handler("on_after_process_frame")
    async def on_processed(processor, frame):
        if frame is updates[-1]:
            settings_applied.set()

    with patch(
        "pipecat.services.websocket_service.websocket_connect", AsyncMock(return_value=socket)
    ):
        await run_test(
            service,
            frames_to_send=[
                WaitUntilFrame(condition=lambda: socket.send.await_count == 1),
                *updates,
                WaitUntilFrame(condition=ack_processed.is_set),
            ],
        )

    requests = [json.loads(call.args[0]) for call in socket.send.await_args_list]
    assert [
        r["session"]["audio"]["input"]["transcription"]["language"] for r in requests
    ] == expected


def test_openai_realtime_should_interrupt_rides_on_recommended_strategies():
    # should_interrupt configures the strategies the service recommends via its
    # metadata frame; the service never broadcasts the interruption itself.
    for should_interrupt in (True, False):
        service = OpenAIRealtimeSTTService(
            api_key="test-key",
            turn_detection={"type": "server_vad"},
            should_interrupt=should_interrupt,
        )
        strategies = service.service_metadata_frame().user_turn_strategies
        assert isinstance(strategies, ExternalUserTurnStrategies)
        assert strategies.enable_interruptions is should_interrupt


def test_openai_realtime_server_defaults_recommend_strategies():
    """``turn_detection=None`` omits the field, so the session's own default stands.

    That default detects turns, so the recommendation applies just as it does
    for an explicit configuration.
    """
    service = OpenAIRealtimeSTTService(api_key="test-key", turn_detection=None)
    strategies = service.service_metadata_frame().user_turn_strategies
    assert isinstance(strategies, ExternalUserTurnStrategies)


def test_openai_realtime_local_vad_mode_recommends_no_strategies():
    """With turn detection off the server reports no boundaries to propose."""
    service = OpenAIRealtimeSTTService(api_key="test-key")
    assert service.service_metadata_frame().user_turn_strategies is None


@pytest.mark.parametrize(
    "model, expected",
    [
        ("gpt-transcribe", {"response_format": "json", "include": ["logprobs"]}),
        ("whisper-1", {"response_format": "verbose_json"}),
        ("gpt-4o-transcribe-diarize", {"response_format": "diarized_json"}),
    ],
)
@pytest.mark.asyncio
async def test_prob_metrics_request_shape(openai_client, model, expected):
    """Probability metrics are requested in the form each model family accepts."""
    service = OpenAISTTService(
        api_key="test-key",
        settings=OpenAISTTService.Settings(model=model),
        include_prob_metrics=True,
    )

    await transcribe(service)

    [captured] = openai_client.requests
    assert captured["model"] == model
    assert {k: captured[k] for k in ("response_format", "include") if k in captured} == expected


@pytest.mark.asyncio
async def test_diarization_model_requests_speaker_segments(openai_client):
    service = OpenAISTTService(
        api_key="test-key", settings=OpenAISTTService.Settings(model="gpt-4o-transcribe-diarize")
    )

    await transcribe(service)

    [captured] = openai_client.requests
    assert captured["response_format"] == "diarized_json"
    assert captured["chunking_strategy"] == "auto"


def _diarized(text: str, segments: list[tuple[str, str]]) -> TranscriptionDiarized:
    return TranscriptionDiarized.model_validate(
        {
            "duration": 1.0,
            "task": "transcribe",
            "text": text,
            "segments": [
                {
                    "id": str(index),
                    "type": "transcript.text.segment",
                    "start": 0.0,
                    "end": 0.5,
                    "text": segment_text,
                    "speaker": speaker,
                }
                for index, (segment_text, speaker) in enumerate(segments)
            ],
        }
    )


@pytest.mark.asyncio
async def test_diarized_response_emits_one_frame_per_speaker_run(openai_client):
    service = OpenAISTTService(
        api_key="test-key",
        settings=OpenAISTTService.Settings(
            model="gpt-4o-transcribe-diarize", speaker_format="{speaker}: {text}"
        ),
    )
    openai_client.response = _diarized(
        "Hi there. How are you? Fine.",
        [(" Hi there.", "A"), (" How are you?", "A"), (" Fine.", "B")],
    )

    received_down, _ = await run_test(
        service,
        frames_to_send=[
            VADUserStartedSpeakingFrame(),
            UserAudioRawFrame(
                audio=b"\x01\x02" * 160,
                sample_rate=SAMPLE_RATE,
                num_channels=1,
                user_id="session-user",
            ),
            VADUserStoppedSpeakingFrame(),
        ],
    )

    frames = [f for f in received_down if isinstance(f, TranscriptionFrame)]

    assert [(f.speaker, f.text) for f in frames] == [
        (TranscriptionSpeaker("A", 1), "A: Hi there. How are you?"),
        (TranscriptionSpeaker("B", 2), "B: Fine."),
    ]
    assert all(f.user_id == "session-user" for f in frames)


@pytest.mark.asyncio
async def test_segments_without_speakers_are_not_split(openai_client):
    """Whisper's verbose segments carry no speaker, so the result is one unlabelled frame."""
    service = OpenAISTTService(
        api_key="test-key", settings=OpenAISTTService.Settings(model="whisper-1")
    )
    openai_client.response = SimpleNamespace(
        text="Hi there. Hello.",
        segments=[SimpleNamespace(text="Hi there."), SimpleNamespace(text="Hello.")],
    )

    frames = await transcribe(service)

    assert [(f.speaker, f.text) for f in frames] == [(None, "Hi there. Hello.")]
