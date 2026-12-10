#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for Google STT streaming responses and adaptation handling."""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from google.cloud.speech_v2.types import cloud_speech

from pipecat.frames.frames import (
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.google.stt import (
    GoogleSTTService,
    _normalize_speech_adaptation,
)
from pipecat.transcriptions.language import Language
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup


class AsyncResponses:
    """Minimal async iterator for Google streaming responses."""

    def __init__(self, responses):
        self._responses = iter(responses)

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self._responses)
        except StopIteration as exc:
            raise StopAsyncIteration from exc


def result(*, transcript: str, is_final: bool):
    return SimpleNamespace(
        alternatives=[SimpleNamespace(transcript=transcript)],
        is_final=is_final,
    )


def stt_service(*, elapsed_ms: int = 0):
    """A service whose stream started ``elapsed_ms`` ago."""
    service = object.__new__(GoogleSTTService)
    service._stream_start_time = int(time.time() * 1000) - elapsed_ms
    service._user_id = "user"
    service._last_transcript_was_final = False
    service._stream_language_codes = ["en-US"]
    service._stt_usage_pending_seconds = 0.0
    service._setup = frame_processor_setup(TaskManager(), enable_usage_metrics=False)

    frames = []
    transcriptions = []

    async def push_frame(frame):
        frames.append(frame)

    async def handle_transcription(transcript, is_final, language=None):
        transcriptions.append((transcript, is_final, language))

    service.push_frame = push_frame
    service._handle_transcription = handle_transcription
    return service, frames, transcriptions


@pytest.mark.asyncio
async def test_google_final_result_emits_finalized_transcription_frame():
    service, frames, transcriptions = stt_service()

    responses = AsyncResponses(
        [
            SimpleNamespace(results=[result(transcript="hel", is_final=False)]),
            SimpleNamespace(results=[result(transcript="hello", is_final=True)]),
        ]
    )

    await service._process_responses(responses)

    assert isinstance(frames[0], InterimTranscriptionFrame)
    assert isinstance(frames[1], TranscriptionFrame)
    assert frames[1].finalized is True
    assert transcriptions == [("hello", True, "en-US")]


@pytest.mark.asyncio
async def test_google_results_past_the_streaming_limit_reach_the_pipeline():
    """Everything Google delivers is pushed, including past the streaming limit.

    The final is produced by the request stream half-closing at the limit, so it
    arrives after the limit and behind any interim still in flight.
    """
    service, frames, _ = stt_service(elapsed_ms=GoogleSTTService.STREAMING_LIMIT + 1)

    responses = AsyncResponses(
        [
            SimpleNamespace(results=[result(transcript="hel", is_final=False)]),
            SimpleNamespace(results=[result(transcript="hello there", is_final=True)]),
        ]
    )

    await service._process_responses(responses)

    assert [f.text for f in frames] == ["hel", "hello there"]
    assert frames[1].finalized is True


def test_normalize_speech_adaptation_accepts_native_message():
    adaptation = cloud_speech.SpeechAdaptation()

    normalized = _normalize_speech_adaptation(adaptation)

    assert normalized is adaptation


def test_normalize_speech_adaptation_accepts_single_phrase_set_string():
    phrase_set = "projects/test/locations/global/phraseSets/support-terms"

    normalized = _normalize_speech_adaptation({"phrase_sets": phrase_set})

    assert len(normalized.phrase_sets) == 1
    assert normalized.phrase_sets[0].phrase_set == phrase_set


def test_normalize_speech_adaptation_accepts_single_inline_phrase_set():
    normalized = _normalize_speech_adaptation({"phrase_sets": {"phrases": [{"value": "pipecat"}]}})

    assert len(normalized.phrase_sets) == 1
    assert normalized.phrase_sets[0].inline_phrase_set.phrases[0].value == "pipecat"


def test_normalize_speech_adaptation_converts_string_and_inline_phrase_sets():
    normalized = _normalize_speech_adaptation(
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


def test_normalize_speech_adaptation_rejects_invalid_phrase_set_entries():
    with pytest.raises(ValueError, match="Invalid Google SpeechAdaptation phrase_set entry"):
        _normalize_speech_adaptation({"phrase_sets": [123]})


def test_google_stt_rejects_invalid_adaptation_during_initialization():
    settings = GoogleSTTService.Settings(adaptation={"phrase_sets": [{"phrases": ["hello"]}]})

    with pytest.raises(TypeError, match="expected.*Phrase.*got.*str"):
        GoogleSTTService(settings=settings)


@pytest.mark.asyncio
async def test_google_stt_rejects_invalid_runtime_adaptation_before_commit():
    service = object.__new__(GoogleSTTService)
    service._settings = GoogleSTTService.Settings(adaptation=None)
    delta = GoogleSTTService.Settings(adaptation={"phrase_sets": [{"phrases": ["hello"]}]})

    with pytest.raises(TypeError, match="expected.*Phrase.*got.*str"):
        await service._update_settings(delta)

    assert service._settings.adaptation is None


async def connected_recognition_config(
    adaptation,
    model="latest_long",
    denoiser_config=None,
    encoding=cloud_speech.ExplicitDecodingConfig.AudioEncoding.LINEAR16,
):
    """Run _connect() on a bare service and return the config it built."""
    service = object.__new__(GoogleSTTService)
    service._encoding = encoding
    service._settings = GoogleSTTService.Settings(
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
    service._sample_rate = 16000
    service._get_language_codes = lambda: ["en-US"]
    service._call_event_handler = lambda *args, **kwargs: asyncio.sleep(0)

    def create_task(coro):
        coro.close()

    service.create_task = create_task

    await service._connect()

    return service._config.config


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
    mulaw = cloud_speech.ExplicitDecodingConfig.AudioEncoding.MULAW

    config = await connected_recognition_config(None, encoding=mulaw)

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


def reconnect_test_service():
    """Build a bare service with just the state the reconnect path reads."""
    service = object.__new__(GoogleSTTService)
    service._name = "GoogleSTTService#0"
    service._is_usable = True
    service._settings = GoogleSTTService.Settings(languages=[Language.EN_US])
    service._streaming_task = object()
    service._can_reconnect = True
    service._need_reconnect = False
    service._reconnect_audio_buffer = []

    calls = []

    async def record(name):
        calls.append(name)

    service._disconnect = lambda: record("disconnect")
    service._connect = lambda: record("connect")

    return service, calls


@pytest.mark.asyncio
async def test_google_stt_defers_settings_reconnect_until_user_stops_speaking():
    service, calls = reconnect_test_service()
    service._can_reconnect = False  # user is speaking

    await service._update_settings(GoogleSTTService.Settings(languages=[Language.ES_ES]))

    # Settings apply eagerly; only the reconnect that carries them waits.
    assert service._settings.languages == [Language.ES_ES]
    assert calls == []
    assert service._need_reconnect

    await service._maybe_reconnect_on_user_stopped_speaking()

    assert calls == ["disconnect", "connect"]


@pytest.mark.asyncio
async def test_google_stt_does_not_reconnect_once_the_stream_is_gone():
    service, calls = reconnect_test_service()
    service._streaming_task = None  # stopped, cancelled or cleaned up

    await service._update_settings(GoogleSTTService.Settings(languages=[Language.ES_ES]))

    assert calls == []


class FakeStreamingRecognize:
    """Minimal stand-in for a StreamingRecognize call.

    Records the language codes each stream is opened with, counts the audio it
    receives, and returns a final on the tenth chunk.
    """

    def __init__(self, requests, opened):
        self._opened = opened
        self._responses = asyncio.Queue()
        self._writer = asyncio.ensure_future(self._read(requests))

    async def _read(self, requests):
        async for request in requests:
            config = getattr(request, "streaming_config", None)
            if config is not None and config.config.language_codes:
                self._opened.append(
                    SimpleNamespace(codes=list(config.config.language_codes), chunks=0)
                )
                continue
            if request.audio:
                stream = self._opened[-1]
                stream.chunks += 1
                await self._responses.put(
                    SimpleNamespace(
                        results=[
                            result(
                                transcript=f"chunk-{stream.chunks}", is_final=stream.chunks == 10
                            )
                        ]
                    )
                )

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return await self._responses.get()
        except asyncio.CancelledError:
            self._writer.cancel()
            raise


@pytest.mark.asyncio
async def test_google_stt_keeps_the_utterance_on_one_stream_across_a_settings_update():
    """A mid-turn settings update must not split the turn or relabel its transcript."""
    import pipecat.services.google.stt as google_stt
    from pipecat.frames.frames import (
        InputAudioRawFrame,
        STTUpdateSettingsFrame,
        UserStoppedSpeakingFrame,
        VADUserStartedSpeakingFrame,
    )
    from pipecat.tests.utils import SleepFrame, run_test

    opened = []

    class FakeClient:
        async def streaming_recognize(self, requests=None, **kwargs):
            return FakeStreamingRecognize(requests, opened)

    with (
        patch.object(google_stt, "default", lambda **kwargs: (object(), "test-project")),
        patch.object(google_stt.speech_v2, "SpeechAsyncClient", lambda **kwargs: FakeClient()),
    ):
        service = GoogleSTTService(sample_rate=16000)

        def audio():
            return InputAudioRawFrame(audio=b"\x01\x02" * 160, sample_rate=16000, num_channels=1)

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

    assert len(opened) == 1
    assert opened[0].codes == ["en-US"]
    assert opened[0].chunks == 10

    # Transcripts keep the language their own stream was opened with.
    finals = [f for f in downstream if isinstance(f, TranscriptionFrame)]
    assert [f.text for f in finals] == ["chunk-10"]
    assert {f.language for f in finals} == {Language.EN_US}
    assert {f.language for f in downstream if isinstance(f, InterimTranscriptionFrame)} == {
        Language.EN_US
    }


@pytest.mark.asyncio
async def test_google_reconnect_buffers_and_replays_audio(monkeypatch):
    """Audio arriving during _reconnect() is buffered and replayed on the new stream."""
    monkeypatch.setattr("pipecat.services.google.stt.default", lambda scopes: (object(), "project"))
    monkeypatch.setattr("google.cloud.speech_v2.SpeechAsyncClient", lambda **kwargs: object())

    service = GoogleSTTService(sample_rate=16000)
    service._setup = frame_processor_setup(TaskManager(), enable_usage_metrics=False)
    service._sample_rate = 16000
    service._request_queue = asyncio.Queue()
    service._streaming_task = asyncio.create_task(asyncio.sleep(10))

    async def fake_disconnect():
        if service._streaming_task:
            service._streaming_task.cancel()
            try:
                await service._streaming_task
            except asyncio.CancelledError:
                pass
            service._streaming_task = None
        await asyncio.sleep(0.05)

    async def fake_connect():
        service._request_queue = asyncio.Queue()
        service._streaming_task = asyncio.create_task(asyncio.sleep(10))

    service._disconnect = fake_disconnect
    service._connect = fake_connect

    reconnect_task = asyncio.create_task(service._reconnect())
    await asyncio.sleep(0.01)

    audio_frame = InputAudioRawFrame(audio=b"\x01\x02" * 160, sample_rate=16000, num_channels=1)
    await service.process_audio_frame(audio_frame, FrameDirection.DOWNSTREAM)
    await reconnect_task

    try:
        assert service._request_queue.qsize() == 1
        assert await service._request_queue.get() == audio_frame.audio
    finally:
        if service._streaming_task:
            service._streaming_task.cancel()
            try:
                await service._streaming_task
            except asyncio.CancelledError:
                pass


@pytest.mark.asyncio
async def test_google_streaming_limit_preserves_order_and_replays_unfinalized_audio(monkeypatch):
    """At STREAMING_LIMIT, unfinalized audio is replayed and the boundary chunk stays in order."""
    monkeypatch.setattr("pipecat.services.google.stt.default", lambda scopes: (object(), "project"))
    monkeypatch.setattr("google.cloud.speech_v2.SpeechAsyncClient", lambda **kwargs: object())

    service = GoogleSTTService(sample_rate=16000)
    service._setup = frame_processor_setup(TaskManager(), enable_usage_metrics=False)
    service._sample_rate = 16000
    service._stream_language_codes = ["en-US"]
    service._request_queue = asyncio.Queue()
    service._config = cloud_speech.StreamingRecognitionConfig()
    service.push_frame = lambda frame, direction=FrameDirection.DOWNSTREAM: asyncio.sleep(0)
    service._handle_transcription = lambda *args, **kwargs: asyncio.sleep(0)

    streams_audio: list[list[bytes]] = []

    class FakeClient:
        async def streaming_recognize(self, requests):
            recorded: list[bytes] = []
            streams_audio.append(recorded)
            stream_index = len(streams_audio)

            async def drain():
                async for req in requests:
                    if req.audio:
                        recorded.append(req.audio)
                        if stream_index == 1 and req.audio == b"chunk1":
                            # Force STREAMING_LIMIT on the next chunk while chunk3 is queued.
                            service._stream_start_time = 0
                            await service._request_queue.put(b"chunk3")
                        elif stream_index == 2 and len(recorded) >= 3:
                            break
                if stream_index == 1:
                    yield SimpleNamespace(results=[result(transcript="hel", is_final=False)])
                else:
                    yield SimpleNamespace(results=[result(transcript="hello", is_final=True)])

            return drain()

    service._client = FakeClient()
    service._stream_start_time = int(time.time() * 1000)
    await service._request_queue.put(b"chunk1")
    await service._request_queue.put(b"chunk2")

    await asyncio.wait_for(service._stream_audio(), timeout=2.0)

    assert streams_audio[0] == [b"chunk1"]
    assert streams_audio[1] == [b"chunk1", b"chunk2", b"chunk3"]


@pytest.mark.asyncio
async def test_google_streaming_limit_skips_replay_when_last_transcript_was_final(monkeypatch):
    """At STREAMING_LIMIT, finalized audio is not replayed on the new stream."""
    monkeypatch.setattr("pipecat.services.google.stt.default", lambda scopes: (object(), "project"))
    monkeypatch.setattr("google.cloud.speech_v2.SpeechAsyncClient", lambda **kwargs: object())

    service = GoogleSTTService(sample_rate=16000)
    service._setup = frame_processor_setup(TaskManager(), enable_usage_metrics=False)
    service._sample_rate = 16000
    service._stream_language_codes = ["en-US"]
    service._request_queue = asyncio.Queue()
    service._config = cloud_speech.StreamingRecognitionConfig()
    service.push_frame = lambda frame, direction=FrameDirection.DOWNSTREAM: asyncio.sleep(0)
    service._handle_transcription = lambda *args, **kwargs: asyncio.sleep(0)

    streams_audio: list[list[bytes]] = []

    class FakeClient:
        async def streaming_recognize(self, requests):
            recorded: list[bytes] = []
            streams_audio.append(recorded)
            stream_index = len(streams_audio)

            async def drain():
                async for req in requests:
                    if req.audio:
                        recorded.append(req.audio)
                        if stream_index == 1 and req.audio == b"chunk1":
                            service._stream_start_time = 0
                            await service._request_queue.put(b"chunk3")
                        elif stream_index == 2 and len(recorded) >= 2:
                            break
                yield SimpleNamespace(results=[result(transcript="hello", is_final=True)])

            return drain()

    service._client = FakeClient()
    service._stream_start_time = int(time.time() * 1000)
    await service._request_queue.put(b"chunk1")
    await service._request_queue.put(b"chunk2")

    await asyncio.wait_for(service._stream_audio(), timeout=2.0)

    assert streams_audio[0] == [b"chunk1"]
    assert streams_audio[1] == [b"chunk2", b"chunk3"]
