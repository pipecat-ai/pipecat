#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for Google STT streaming responses and adaptation handling."""

import asyncio
from unittest.mock import patch

import pytest
from google.api_core.exceptions import ServiceUnavailable
from google.cloud.speech_v2.types import cloud_speech

import pipecat.services.google.stt as google_stt
from pipecat.frames.frames import (
    ErrorFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    STTUpdateSettingsFrame,
    TranscriptionFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.google.stt import GoogleSTTService
from pipecat.tests.utils import SleepFrame, WaitUntilFrame, run_test
from pipecat.transcriptions.language import Language


def response(*, transcript: str, is_final: bool):
    return cloud_speech.StreamingRecognizeResponse(
        results=[
            cloud_speech.StreamingRecognitionResult(
                alternatives=[cloud_speech.SpeechRecognitionAlternative(transcript=transcript)],
                is_final=is_final,
            )
        ]
    )


class FakeStream:
    """A StreamingRecognize call that records its config and audio.

    It answers each audio chunk with the client's ``reply``, and once the
    request stream half-closes, with the client's ``on_close`` before ending.
    An exception in a reply fails the call there. An ``on_close`` of ``None``
    leaves the call open for good.
    """

    def __init__(self, client: "FakeSpeechClient", requests):
        self.client = client
        self.config: cloud_speech.RecognitionConfig | None = None
        self.chunks = 0
        self.failed = False
        self.responses: asyncio.Queue = asyncio.Queue()
        self.reader = asyncio.ensure_future(self.read(requests))

    @property
    def codes(self) -> list[str]:
        assert self.config is not None
        return list(self.config.language_codes)

    async def read(self, requests):
        async for request in requests:
            if "streaming_config" in request:
                self.config = request.streaming_config.config
            elif request.audio:
                self.chunks += 1
                for item in self.client.reply(self):
                    self.responses.put_nowait(item)
        closing = self.client.on_close(self)
        if closing is None:
            return
        for item in closing:
            self.responses.put_nowait(item)
        self.responses.put_nowait(None)

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            item = await self.responses.get()
        except asyncio.CancelledError:
            self.reader.cancel()
            raise
        if item is None:
            raise StopAsyncIteration
        if isinstance(item, Exception):
            self.failed = True
            raise item
        return item


class FakeSpeechClient:
    """Stands in for ``SpeechAsyncClient``, recording each stream it opens."""

    def __init__(self, *, reply=None, on_close=None):
        self.streams: list[FakeStream] = []
        self.reply = reply or (lambda stream: [])
        self.on_close = on_close or (lambda stream: [])

    async def streaming_recognize(self, requests=None, **kwargs):
        stream = FakeStream(self, requests)
        self.streams.append(stream)
        return stream


def make_service(client: FakeSpeechClient, **kwargs) -> GoogleSTTService:
    with (
        patch.object(google_stt, "default", lambda **kwargs: (object(), "test-project")),
        patch.object(google_stt.speech_v2, "SpeechAsyncClient", lambda **kwargs: client),
    ):
        return GoogleSTTService(sample_rate=16000, **kwargs)


def audio():
    return InputAudioRawFrame(audio=b"\x01\x02" * 160, sample_rate=16000, num_channels=1)


def transcriptions(frames):
    return [f for f in frames if isinstance(f, (InterimTranscriptionFrame, TranscriptionFrame))]


@pytest.mark.asyncio
async def test_google_final_result_emits_finalized_transcription_frame():
    replies = [
        [response(transcript="hel", is_final=False)],
        [response(transcript="hello", is_final=True)],
    ]
    client = FakeSpeechClient(reply=lambda stream: replies[stream.chunks - 1])

    downstream, _ = await run_test(
        make_service(client),
        frames_to_send=[audio(), SleepFrame(sleep=0.05), audio(), SleepFrame(sleep=0.05)],
    )

    frames = transcriptions(downstream)
    assert isinstance(frames[0], InterimTranscriptionFrame)
    assert isinstance(frames[1], TranscriptionFrame)
    assert frames[1].text == "hello"
    assert frames[1].finalized is True
    assert frames[1].language == Language.EN_US


@pytest.mark.asyncio
async def test_google_results_past_the_streaming_limit_reach_the_pipeline():
    """Everything Google delivers is pushed, including past the streaming limit.

    The final is produced by the request stream half-closing at the limit, so it
    arrives after the limit and behind any interim still in flight.
    """

    def on_close(stream):
        if stream is not client.streams[0]:
            return []
        return [
            response(transcript="hel", is_final=False),
            response(transcript="hello there", is_final=True),
        ]

    client = FakeSpeechClient(on_close=on_close)

    with patch.object(GoogleSTTService, "STREAMING_LIMIT", 200):
        downstream, _ = await run_test(
            make_service(client),
            frames_to_send=[audio(), SleepFrame(sleep=0.3), audio(), SleepFrame(sleep=0.1)],
        )

    frames = transcriptions(downstream)
    assert [f.text for f in frames] == ["hel", "hello there"]
    assert frames[1].finalized is True


@pytest.mark.asyncio
async def test_google_audio_after_a_failed_stream_reaches_the_next_one():
    """A stream that has failed takes no more audio, so none is lost."""

    def reply(stream):
        return [ServiceUnavailable("down")] if stream is client.streams[0] else []

    client = FakeSpeechClient(reply=reply)

    await run_test(
        make_service(client),
        frames_to_send=[
            audio(),
            WaitUntilFrame(condition=lambda: client.streams and client.streams[0].failed),
            audio(),
            audio(),
            WaitUntilFrame(condition=lambda: len(client.streams) == 2 and client.streams[1].chunks),
            SleepFrame(sleep=0.05),
        ],
    )

    assert [stream.chunks for stream in client.streams] == [1, 2]


@pytest.mark.asyncio
async def test_google_stream_that_never_closes_at_the_limit_is_replaced():
    """The service stops waiting for a half-closed stream that Google leaves open."""
    client = FakeSpeechClient(on_close=lambda stream: None)

    with (
        patch.object(GoogleSTTService, "STREAMING_LIMIT", 100),
        patch.object(GoogleSTTService, "STREAM_CLOSE_TIMEOUT", 0.1),
    ):
        _, upstream = await run_test(
            make_service(client),
            frames_to_send=[
                audio(),
                SleepFrame(sleep=0.2),
                audio(),
                WaitUntilFrame(
                    condition=lambda: len(client.streams) == 2 and client.streams[1].chunks
                ),
            ],
        )

    assert not any(isinstance(f, ErrorFrame) for f in upstream)


@pytest.mark.asyncio
async def test_google_final_received_at_the_limit_survives_a_slow_transform():
    """Handling a received final can outlast the wait for Google to end the stream."""

    async def slow_transform(text, text_type):
        await asyncio.sleep(0.3)
        return text.upper()

    client = FakeSpeechClient(
        on_close=lambda stream: (
            [response(transcript="last words", is_final=True)]
            if stream is client.streams[0]
            else []
        )
    )

    with (
        patch.object(GoogleSTTService, "STREAMING_LIMIT", 100),
        patch.object(GoogleSTTService, "STREAM_CLOSE_TIMEOUT", 0.1),
    ):
        downstream, _ = await run_test(
            make_service(client, text_transforms=[("*", slow_transform)]),
            frames_to_send=[audio(), SleepFrame(sleep=0.2), audio(), SleepFrame(sleep=0.6)],
        )

    assert [f.text for f in transcriptions(downstream)] == ["LAST WORDS"]


def test_adaptation_accepts_native_message():
    adaptation = cloud_speech.SpeechAdaptation()

    service = make_service(
        FakeSpeechClient(), settings=GoogleSTTService.Settings(adaptation=adaptation)
    )

    assert service.settings.adaptation is adaptation


def adaptation_for(adaptation) -> cloud_speech.SpeechAdaptation:
    """The adaptation a service keeps after normalizing the given setting."""
    service = make_service(
        FakeSpeechClient(), settings=GoogleSTTService.Settings(adaptation=adaptation)
    )
    return service.settings.adaptation


def test_adaptation_accepts_single_phrase_set_string():
    phrase_set = "projects/test/locations/global/phraseSets/support-terms"

    normalized = adaptation_for({"phrase_sets": phrase_set})

    assert len(normalized.phrase_sets) == 1
    assert normalized.phrase_sets[0].phrase_set == phrase_set


def test_adaptation_accepts_single_inline_phrase_set():
    normalized = adaptation_for({"phrase_sets": {"phrases": [{"value": "pipecat"}]}})

    assert len(normalized.phrase_sets) == 1
    assert normalized.phrase_sets[0].inline_phrase_set.phrases[0].value == "pipecat"


def test_adaptation_converts_string_and_inline_phrase_sets():
    normalized = adaptation_for(
        {
            "phrase_sets": [
                "projects/test/locations/global/phraseSets/catalog",
                {
                    "phrases": [
                        {"value": "pipecat", "boost": 15.0},
                        {"value": "voice pipeline"},
                    ]
                },
            ]
        }
    )

    assert normalized.phrase_sets[0].phrase_set == (
        "projects/test/locations/global/phraseSets/catalog"
    )
    assert normalized.phrase_sets[1].inline_phrase_set.phrases[0].value == "pipecat"
    assert normalized.phrase_sets[1].inline_phrase_set.phrases[0].boost == 15.0
    assert normalized.phrase_sets[1].inline_phrase_set.phrases[1].value == "voice pipeline"


def test_adaptation_rejects_invalid_phrase_set_entries():
    with pytest.raises(ValueError, match="Invalid Google SpeechAdaptation phrase_set entry"):
        adaptation_for({"phrase_sets": [123]})


def test_google_stt_rejects_invalid_adaptation_during_initialization():
    settings = GoogleSTTService.Settings(adaptation={"phrase_sets": [{"phrases": ["hello"]}]})

    with pytest.raises(TypeError, match="expected.*Phrase.*got.*str"):
        GoogleSTTService(settings=settings)


@pytest.mark.asyncio
async def test_google_stt_rejects_invalid_runtime_adaptation_before_commit():
    service = make_service(FakeSpeechClient())
    delta = GoogleSTTService.Settings(adaptation={"phrase_sets": [{"phrases": ["hello"]}]})

    _, upstream = await run_test(
        service, frames_to_send=[STTUpdateSettingsFrame(delta=delta), SleepFrame(sleep=0.05)]
    )

    assert any(isinstance(f, ErrorFrame) for f in upstream)
    assert service.settings.adaptation is None


async def connected_recognition_config(
    adaptation,
    model="latest_long",
    denoiser_config=None,
    encoding="LINEAR16",
) -> cloud_speech.RecognitionConfig:
    """Open a stream and return the recognition config it was opened with."""
    client = FakeSpeechClient()
    settings = GoogleSTTService.Settings(
        model=model,
        denoiser_config=denoiser_config,
        enable_automatic_punctuation=True,
        enable_spoken_punctuation=False,
        enable_spoken_emojis=False,
        profanity_filter=False,
        enable_word_time_offsets=False,
        enable_word_confidence=False,
        enable_interim_results=True,
        enable_voice_activity_events=False,
        adaptation=adaptation,
    )
    service = make_service(client, settings=settings, encoding=encoding)

    await run_test(service, frames_to_send=[audio(), SleepFrame(sleep=0.05)])

    config = client.streams[0].config
    assert config is not None
    return config


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["latest_long", "short", "chirp_2", "telephony_short"])
async def test_google_connect_sends_adaptation_for_supporting_models(model):
    phrase_set = "projects/test/locations/global/phraseSets/catalog"

    config = await connected_recognition_config({"phrase_sets": [phrase_set]}, model=model)

    assert config.model == model
    assert config.adaptation.phrase_sets[0].phrase_set == phrase_set


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["telephony", "TELEPHONY"])
async def test_google_connect_omits_adaptation_for_the_telephony_model(model):
    phrase_set = "projects/test/locations/global/phraseSets/catalog"

    config = await connected_recognition_config({"phrase_sets": [phrase_set]}, model=model)

    assert "adaptation" not in config


@pytest.mark.asyncio
async def test_google_connect_sends_the_configured_encoding():
    config = await connected_recognition_config(None, encoding="MULAW")

    mulaw = cloud_speech.ExplicitDecodingConfig.AudioEncoding.MULAW
    assert config.explicit_decoding_config.encoding == mulaw


def test_google_stt_rejects_an_unknown_encoding():
    with pytest.raises(ValueError, match="Unsupported Google STT audio encoding: 'mulaw'"):
        GoogleSTTService(encoding="mulaw")


@pytest.mark.asyncio
async def test_google_connect_sends_denoiser_config():
    config = await connected_recognition_config(
        None, model="chirp_3", denoiser_config={"denoise_audio": True}
    )

    assert config.denoiser_config.denoise_audio is True


@pytest.mark.asyncio
async def test_google_connect_leaves_denoiser_config_unset_when_not_configured():
    config = await connected_recognition_config(None)

    assert "denoiser_config" not in config


@pytest.mark.asyncio
async def test_google_connect_leaves_adaptation_unset_when_not_configured():
    config = await connected_recognition_config(None)

    assert "adaptation" not in config


@pytest.mark.asyncio
async def test_google_stt_defers_settings_reconnect_until_user_stops_speaking():
    client = FakeSpeechClient()
    service = make_service(client)

    await run_test(
        service,
        frames_to_send=[
            VADUserStartedSpeakingFrame(start_secs=0.2),
            audio(),
            SleepFrame(sleep=0.05),
            STTUpdateSettingsFrame(delta=GoogleSTTService.Settings(languages=[Language.ES_ES])),
            SleepFrame(sleep=0.05),
            audio(),
            SleepFrame(sleep=0.05),
            UserStoppedSpeakingFrame(),
            SleepFrame(sleep=0.05),
            audio(),
            SleepFrame(sleep=0.05),
        ],
    )

    assert service.settings.languages == [Language.ES_ES]
    assert [s.codes for s in client.streams] == [["en-US"], ["es-ES"]]
    assert [s.chunks for s in client.streams] == [2, 1]


@pytest.mark.asyncio
async def test_google_stt_does_not_reconnect_once_the_stream_is_gone():
    client = FakeSpeechClient()
    service = make_service(client)

    await run_test(service, frames_to_send=[audio(), SleepFrame(sleep=0.05)])
    assert len(client.streams) == 1

    # The service is stopped: a settings change must not bring a stream back.
    await service.process_frame(
        STTUpdateSettingsFrame(delta=GoogleSTTService.Settings(languages=[Language.ES_ES])),
        FrameDirection.DOWNSTREAM,
    )
    await service.process_frame(audio(), FrameDirection.DOWNSTREAM)
    await asyncio.sleep(0.05)

    assert len(client.streams) == 1


@pytest.mark.asyncio
async def test_google_stt_keeps_the_utterance_on_one_stream_across_a_settings_update():
    """A mid-turn settings update must not split the turn or relabel its transcript."""

    def reply(stream):
        return [response(transcript=f"chunk-{stream.chunks}", is_final=stream.chunks == 10)]

    client = FakeSpeechClient(reply=reply)
    service = make_service(client)

    frames = [SleepFrame(sleep=0.05), VADUserStartedSpeakingFrame(start_secs=0.2)]
    for _ in range(5):
        frames += [audio(), SleepFrame(sleep=0.01)]
    frames += [
        STTUpdateSettingsFrame(delta=GoogleSTTService.Settings(languages=[Language.ES_ES])),
        SleepFrame(sleep=0.02),
    ]
    for _ in range(5):
        frames += [audio(), SleepFrame(sleep=0.01)]
    frames += [SleepFrame(sleep=0.1), UserStoppedSpeakingFrame(), SleepFrame(sleep=0.2)]

    downstream, _ = await run_test(service, frames_to_send=frames, send_end_frame=True)

    assert len(client.streams) == 1
    assert client.streams[0].codes == ["en-US"]
    assert client.streams[0].chunks == 10

    # Transcripts keep the language their own stream was opened with.
    finals = [f for f in downstream if isinstance(f, TranscriptionFrame)]
    assert [f.text for f in finals] == ["chunk-10"]
    assert {f.language for f in finals} == {Language.EN_US}
    assert {f.language for f in downstream if isinstance(f, InterimTranscriptionFrame)} == {
        Language.EN_US
    }
