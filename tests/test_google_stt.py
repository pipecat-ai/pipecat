#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for Google STT streaming responses and adaptation handling."""

import asyncio
from unittest.mock import patch

import pytest
from google.cloud.speech_v2.types import cloud_speech

import pipecat.services.google.stt as google_stt
from pipecat.frames.frames import (
    ErrorFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    STTUpdateSettingsFrame,
    TranscriptionFinalizedFrame,
    TranscriptionFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.google.stt import GoogleSTTService
from pipecat.tests.utils import SleepFrame, run_test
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
    """

    def __init__(self, client: "FakeSpeechClient", requests):
        self.client = client
        self.config: cloud_speech.RecognitionConfig | None = None
        self.chunks = 0
        self.closed = asyncio.Event()
        self.release_close: asyncio.Event | None = None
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
        self.closed.set()
        if self.release_close is not None:
            await self.release_close.wait()
        for item in self.client.on_close(self):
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


@pytest.mark.asyncio
async def test_google_finalize_on_vad_stop_half_closes_and_confirms_after_all_finals():
    """A half-closed stream may yield multiple finals; finalize confirms only when it ends."""

    def on_close(stream):
        return [
            response(transcript="first part", is_final=True),
            response(transcript="second part", is_final=True),
        ]

    client = FakeSpeechClient(on_close=on_close)
    service = make_service(client, finalize_on_vad_stop=True)

    downstream, _ = await run_test(
        service,
        frames_to_send=[
            VADUserStartedSpeakingFrame(start_secs=0.2),
            audio(),
            SleepFrame(sleep=0.05),
            VADUserStoppedSpeakingFrame(stop_secs=0.4),
            SleepFrame(sleep=0.1),
        ],
    )

    events = [
        f
        for f in downstream
        if isinstance(
            f,
            (VADUserStoppedSpeakingFrame, TranscriptionFrame, TranscriptionFinalizedFrame),
        )
    ]
    assert isinstance(events[0], VADUserStoppedSpeakingFrame)
    assert isinstance(events[1], TranscriptionFrame)
    assert events[1].text == "first part"
    assert events[1].finalized is False
    assert isinstance(events[2], TranscriptionFrame)
    assert events[2].text == "second part"
    assert events[2].finalized is False
    assert isinstance(events[3], TranscriptionFinalizedFrame)
    assert len(events) == 4


@pytest.mark.asyncio
async def test_google_finalize_on_vad_stop_confirms_when_final_already_arrived():
    """When Google already sent the final before VAD stop, closing emits TranscriptionFinalizedFrame."""
    client = FakeSpeechClient(
        reply=lambda stream: (
            [response(transcript="already done", is_final=True)] if stream.chunks == 1 else []
        )
    )
    service = make_service(client, finalize_on_vad_stop=True)

    downstream, _ = await run_test(
        service,
        frames_to_send=[
            VADUserStartedSpeakingFrame(start_secs=0.2),
            audio(),
            SleepFrame(sleep=0.05),
            VADUserStoppedSpeakingFrame(stop_secs=0.4),
            SleepFrame(sleep=0.1),
        ],
    )

    finals = [f for f in downstream if isinstance(f, TranscriptionFrame)]
    finalized_markers = [f for f in downstream if isinstance(f, TranscriptionFinalizedFrame)]
    assert [f.text for f in finals] == ["already done"]
    assert finals[0].finalized is False
    assert len(finalized_markers) == 1


@pytest.mark.asyncio
async def test_google_finalize_on_vad_stop_drains_old_stream_while_new_stream_runs():
    """New audio opens a second stream while the first closed stream is still draining.

    Only the latest closed stream confirms finalization; an older stream finishing
    after a newer VAD stop must not confirm.
    """
    stream_gates: list[asyncio.Event] = []

    class GatedSpeechClient(FakeSpeechClient):
        async def streaming_recognize(self, requests=None, **kwargs):
            stream = await super().streaming_recognize(requests=requests, **kwargs)
            gate = asyncio.Event()
            stream.release_close = gate
            stream_gates.append(gate)
            return stream

    def on_close(stream):
        idx = client.streams.index(stream)
        return [response(transcript=f"turn-{idx + 1}", is_final=True)]

    client = GatedSpeechClient(on_close=on_close)
    service = make_service(client, finalize_on_vad_stop=True)

    async def release_in_stale_first_order():
        # Wait until both streams have been half-closed.
        while len(client.streams) < 2:
            await asyncio.sleep(0.01)
        await client.streams[0].closed.wait()
        await client.streams[1].closed.wait()
        # Release the older stream first: it must push its text but NOT finalize.
        stream_gates[0].set()
        await asyncio.sleep(0.05)
        # Now release the latest closed stream: it pushes text AND confirms finalization.
        stream_gates[1].set()

    releaser = asyncio.create_task(release_in_stale_first_order())
    try:
        downstream, _ = await run_test(
            service,
            frames_to_send=[
                VADUserStartedSpeakingFrame(start_secs=0.2),
                audio(),
                SleepFrame(sleep=0.05),
                VADUserStoppedSpeakingFrame(stop_secs=0.4),
                SleepFrame(sleep=0.05),
                VADUserStartedSpeakingFrame(start_secs=0.2),
                audio(),
                SleepFrame(sleep=0.05),
                VADUserStoppedSpeakingFrame(stop_secs=0.4),
                SleepFrame(sleep=0.2),
            ],
        )
    finally:
        await releaser

    assert len(client.streams) == 2
    assert [s.chunks for s in client.streams] == [1, 1]
    events = [
        f for f in downstream if isinstance(f, (TranscriptionFrame, TranscriptionFinalizedFrame))
    ]
    assert len(events) == 3
    assert isinstance(events[0], TranscriptionFrame) and events[0].text == "turn-1"
    assert events[0].finalized is False
    assert isinstance(events[1], TranscriptionFrame) and events[1].text == "turn-2"
    assert events[1].finalized is False
    assert isinstance(events[2], TranscriptionFinalizedFrame)


@pytest.mark.asyncio
async def test_google_finalize_on_vad_stop_does_not_confirm_after_vad_restart():
    """If the user starts speaking again before the closed stream finishes, do not finalize."""
    gate = asyncio.Event()

    class GatedSpeechClient(FakeSpeechClient):
        async def streaming_recognize(self, requests=None, **kwargs):
            stream = await super().streaming_recognize(requests=requests, **kwargs)
            if len(self.streams) == 1:
                stream.release_close = gate
            return stream

    client = GatedSpeechClient(
        on_close=lambda stream: (
            [response(transcript="late final", is_final=True)]
            if stream is client.streams[0]
            else []
        )
    )
    service = make_service(client, finalize_on_vad_stop=True)

    async def release_after_restart():
        async with asyncio.timeout(2):
            while len(client.streams) < 2:
                await asyncio.sleep(0.01)
        gate.set()

    releaser = asyncio.create_task(release_after_restart())
    try:
        downstream, _ = await run_test(
            service,
            frames_to_send=[
                VADUserStartedSpeakingFrame(start_secs=0.2),
                audio(),
                SleepFrame(sleep=0.03),
                VADUserStoppedSpeakingFrame(stop_secs=0.4),
                SleepFrame(sleep=0.03),
                # User resumes speaking before stream 0 finishes draining.
                VADUserStartedSpeakingFrame(start_secs=0.2),
                audio(),
                SleepFrame(sleep=0.15),
            ],
        )
    finally:
        await releaser

    finals = [f for f in downstream if isinstance(f, TranscriptionFrame)]
    finalized_markers = [f for f in downstream if isinstance(f, TranscriptionFinalizedFrame)]
    assert [f.text for f in finals] == ["late final"]
    assert finals[0].finalized is False
    assert finalized_markers == []


@pytest.mark.asyncio
async def test_google_finalize_on_vad_stop_ignores_vad_stop_without_active_stream():
    """VAD stop before any audio arrives does not open a stream or emit a finalized marker."""
    client = FakeSpeechClient()
    service = make_service(client, finalize_on_vad_stop=True)

    downstream, _ = await run_test(
        service,
        frames_to_send=[
            VADUserStoppedSpeakingFrame(stop_secs=0.4),
            SleepFrame(sleep=0.05),
        ],
    )

    assert client.streams == []
    assert not any(isinstance(f, TranscriptionFinalizedFrame) for f in downstream)


@pytest.mark.asyncio
async def test_google_finalize_on_vad_stop_streaming_limit_does_not_confirm_finalize():
    """A 4-minute streaming-limit rollover must not emit TranscriptionFinalizedFrame."""

    def on_close(stream):
        if stream is not client.streams[0]:
            return []
        return [response(transcript="before rollover", is_final=True)]

    client = FakeSpeechClient(on_close=on_close)
    service = make_service(client, finalize_on_vad_stop=True)

    with patch.object(GoogleSTTService, "STREAMING_LIMIT", 150):
        downstream, _ = await run_test(
            service,
            frames_to_send=[
                VADUserStartedSpeakingFrame(start_secs=0.2),
                audio(),
                SleepFrame(sleep=0.25),
                audio(),
                SleepFrame(sleep=0.1),
            ],
        )

    assert len(client.streams) == 2
    finals = [f for f in downstream if isinstance(f, TranscriptionFrame)]
    assert [f.text for f in finals] == ["before rollover"]
    assert finals[0].finalized is False
    assert not any(isinstance(f, TranscriptionFinalizedFrame) for f in downstream)


@pytest.mark.asyncio
async def test_google_finalize_on_vad_stop_preserves_order_when_newer_stream_finishes_first():
    """Concurrent streams release transcripts and finalization in stream creation order."""
    stream_gates: list[asyncio.Event] = []

    class GatedSpeechClient(FakeSpeechClient):
        async def streaming_recognize(self, requests=None, **kwargs):
            stream = await super().streaming_recognize(requests=requests, **kwargs)
            gate = asyncio.Event()
            stream.release_close = gate
            stream_gates.append(gate)
            return stream

    def on_close(stream):
        idx = client.streams.index(stream)
        return [response(transcript=f"turn-{idx + 1}", is_final=True)]

    client = GatedSpeechClient(on_close=on_close)
    service = make_service(client, finalize_on_vad_stop=True)

    async def release_newer_first():
        async with asyncio.timeout(2):
            while len(client.streams) < 2:
                await asyncio.sleep(0.01)
            await client.streams[0].closed.wait()
            await client.streams[1].closed.wait()
        # Let stream 2 finish completely before stream 1 produces its final.
        stream_gates[1].set()
        await asyncio.sleep(0.05)
        stream_gates[0].set()

    releaser = asyncio.create_task(release_newer_first())
    try:
        downstream, _ = await run_test(
            service,
            frames_to_send=[
                VADUserStartedSpeakingFrame(start_secs=0.2),
                audio(),
                SleepFrame(sleep=0.05),
                VADUserStoppedSpeakingFrame(stop_secs=0.4),
                SleepFrame(sleep=0.05),
                VADUserStartedSpeakingFrame(start_secs=0.2),
                audio(),
                SleepFrame(sleep=0.05),
                VADUserStoppedSpeakingFrame(stop_secs=0.4),
                SleepFrame(sleep=0.2),
            ],
        )
    finally:
        await releaser

    events = [
        f for f in downstream if isinstance(f, (TranscriptionFrame, TranscriptionFinalizedFrame))
    ]
    assert len(events) == 3
    assert isinstance(events[0], TranscriptionFrame) and events[0].text == "turn-1"
    assert isinstance(events[1], TranscriptionFrame) and events[1].text == "turn-2"
    assert isinstance(events[2], TranscriptionFinalizedFrame)


@pytest.mark.asyncio
async def test_google_preserves_unsent_audio_when_streaming_recognize_fails():
    """Queued audio is retried on the next stream when streaming_recognize fails."""
    received_chunks: list[list[bytes]] = []
    attempts = 0

    class RecordingStream(FakeStream):
        def __init__(self, client, requests):
            self.payloads: list[bytes] = []
            super().__init__(client, requests)

        async def read(self, requests):
            async for request in requests:
                if "streaming_config" in request:
                    self.config = request.streaming_config.config
                elif request.audio:
                    self.chunks += 1
                    self.payloads.append(request.audio)
            self.closed.set()
            self.responses.put_nowait(None)

    class FailOnceClient(FakeSpeechClient):
        async def streaming_recognize(self, requests=None, **kwargs):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("transient connect failure")
            stream = RecordingStream(self, requests)
            self.streams.append(stream)
            received_chunks.append(stream.payloads)
            return stream

    client = FailOnceClient()
    service = make_service(client)
    chunk1 = InputAudioRawFrame(audio=b"\x01\x01" * 160, sample_rate=16000, num_channels=1)
    chunk2 = InputAudioRawFrame(audio=b"\x02\x02" * 160, sample_rate=16000, num_channels=1)

    real_sleep = asyncio.sleep

    async def fast_sleep(delay, *args, **kwargs):
        await real_sleep(0.01 if delay == 1 else delay, *args, **kwargs)

    with patch.object(google_stt.asyncio, "sleep", side_effect=fast_sleep):
        _, upstream = await run_test(
            service,
            frames_to_send=[chunk1, chunk2, SleepFrame(sleep=0.1)],
        )

    assert attempts == 2
    assert any(isinstance(f, ErrorFrame) for f in upstream)
    assert received_chunks == [[chunk1.audio, chunk2.audio]]


@pytest.mark.asyncio
async def test_google_preserves_unconsumed_audio_without_replaying_on_drain_error():
    """On mid-stream failure, unconsumed queued audio is preserved without replaying sent audio."""
    first_chunk_consumed = asyncio.Event()
    allow_second_read = asyncio.Event()
    received_chunks: list[list[bytes]] = []

    class FailAfterFirstChunkStream:
        def __init__(self, requests):
            self.payloads: list[bytes] = []
            self._requests = requests
            self._reader = asyncio.ensure_future(self._consume_first())

        async def _consume_first(self):
            async for request in self._requests:
                if request.audio:
                    self.payloads.append(request.audio)
                    first_chunk_consumed.set()
                    await allow_second_read.wait()
                    break

        def __aiter__(self):
            return self

        async def __anext__(self):
            await first_chunk_consumed.wait()
            # Yield control so chunk2 is queued before raising mid-stream failure.
            await real_sleep(0.05)
            raise RuntimeError("mid-stream failure")

    class RecordingStream(FakeStream):
        def __init__(self, client, requests):
            self.payloads: list[bytes] = []
            super().__init__(client, requests)

        async def read(self, requests):
            async for request in requests:
                if "streaming_config" in request:
                    self.config = request.streaming_config.config
                elif request.audio:
                    self.chunks += 1
                    self.payloads.append(request.audio)
            self.closed.set()
            self.responses.put_nowait(None)

    class FailFirstDrainClient(FakeSpeechClient):
        async def streaming_recognize(self, requests=None, **kwargs):
            if not received_chunks:
                stream = FailAfterFirstChunkStream(requests)
                received_chunks.append(stream.payloads)
                return stream
            stream = RecordingStream(self, requests)
            self.streams.append(stream)
            received_chunks.append(stream.payloads)
            return stream

    client = FailFirstDrainClient()
    service = make_service(client)
    chunk1 = InputAudioRawFrame(audio=b"\x01\x01" * 160, sample_rate=16000, num_channels=1)
    chunk2 = InputAudioRawFrame(audio=b"\x02\x02" * 160, sample_rate=16000, num_channels=1)

    real_sleep = asyncio.sleep

    async def fast_sleep(delay, *args, **kwargs):
        await real_sleep(0.01 if delay == 1 else delay, *args, **kwargs)

    try:
        with patch.object(google_stt.asyncio, "sleep", side_effect=fast_sleep):
            _, upstream = await run_test(
                service,
                frames_to_send=[
                    chunk1,
                    SleepFrame(sleep=0.02),
                    chunk2,
                    SleepFrame(sleep=0.15),
                ],
            )
    finally:
        allow_second_read.set()

    assert any(isinstance(f, ErrorFrame) for f in upstream)
    assert received_chunks == [[chunk1.audio], [chunk2.audio]]
