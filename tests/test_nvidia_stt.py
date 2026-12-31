#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import io
import queue
import threading
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from loguru import logger

pytest.importorskip("riva.client")

from pipecat.frames.frames import (
    ErrorFrame,
    InterimTranscriptionFrame,
    MetricsFrame,
    StartFrame,
    STTUpdateSettingsFrame,
    TranscriptionFrame,
    TranscriptionSpeaker,
    UserAudioRawFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import ProcessingMetricsData, STTUsageMetricsData
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.nvidia.stt import NvidiaSegmentedSTTService, NvidiaSTTService
from pipecat.tests.utils import run_test
from pipecat.transcriptions.language import Language
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.utils.string import TextPartForConcatenation, concatenate_aggregated_text
from tests.frame_processor_helpers import frame_processor_setup

# 10 ms of 16 kHz mono 16-bit audio.
AUDIO = b"\x01\x00" * 160


class FakeStream:
    """One streaming recognition call: its config, its audio and the responses the test sends."""

    def __init__(self, audio_chunks, config):
        self.audio_chunks = audio_chunks
        self.config = config
        self.pending = queue.Queue()
        self.finished = threading.Event()

    def send(self, response):
        self.pending.put(response)

    def responses(self):
        # Runs in the service's worker thread and ends once the service closes its audio.
        try:
            while not self.audio_chunks.closed:
                try:
                    yield self.pending.get(timeout=0.01)
                except queue.Empty:
                    continue
        finally:
            self.finished.set()


class FakeASRService:
    """Stands in for ``riva.client.ASRService``, recording each client and call."""

    def __init__(self):
        self.clients = 0
        self.streams: list[FakeStream] = []
        self.opened: asyncio.Queue[FakeStream] = asyncio.Queue()
        self.loop: asyncio.AbstractEventLoop | None = None
        self.offline_configs = []
        self.offline_response = None
        self.offline_error: Exception | None = None

    def create(self, auth):
        self.clients += 1
        return self

    def streaming_response_generator(self, audio_chunks, streaming_config):
        stream = FakeStream(audio_chunks, streaming_config)
        self.streams.append(stream)
        assert self.loop is not None
        self.loop.call_soon_threadsafe(self.opened.put_nowait, stream)
        return stream.responses()

    def offline_recognize(self, audio, config, future=False):
        self.offline_configs.append(config)
        if self.offline_error is not None:
            raise self.offline_error
        return self.offline_response


@pytest.fixture
def riva(monkeypatch):
    fake = FakeASRService()
    monkeypatch.setattr("riva.client.Auth", MagicMock())
    monkeypatch.setattr("riva.client.ASRService", fake.create)
    return fake


class Capture(FrameProcessor):
    def __init__(self):
        super().__init__(enable_direct_mode=True)
        self.frames = []
        self.changed = asyncio.Event()

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        self.frames.append(frame)
        self.changed.set()
        await self.push_frame(frame, direction)

    @property
    def transcriptions(self):
        types = (TranscriptionFrame, InterimTranscriptionFrame)
        return [f for f in self.frames if isinstance(f, types)]

    async def wait_for_transcriptions(self, count):
        async with asyncio.timeout(2):
            while len(self.transcriptions) < count:
                self.changed.clear()
                await self.changed.wait()
        return self.transcriptions


class Harness:
    def __init__(self, service, riva, capture):
        self.service = service
        self.riva = riva
        self.capture = capture

    @property
    def stream(self) -> FakeStream:
        return self.riva.streams[-1]

    async def send(self, *frames):
        for frame in frames:
            await self.service.process_frame(frame, FrameDirection.DOWNSTREAM)

    async def next_stream(self) -> FakeStream:
        return await asyncio.wait_for(self.riva.opened.get(), timeout=2)

    async def respond(self, response, *, count=1) -> list:
        """Send a response on the open stream and return the ``count`` frames it produces."""
        start = len(self.capture.transcriptions)
        self.stream.send(response)
        frames = await self.capture.wait_for_transcriptions(start + count)
        return frames[start:]

    async def transcribe_segment(self, response, *, count=1) -> list:
        """Speak one segment to a segmented service and return its transcriptions."""
        self.riva.offline_response = response
        start = len(self.capture.transcriptions)
        await self.send(
            VADUserStartedSpeakingFrame(),
            UserAudioRawFrame(AUDIO, 16000, 1, user_id="session-user"),
            VADUserStoppedSpeakingFrame(),
        )
        frames = await self.capture.wait_for_transcriptions(start + count)
        return frames[start:]


@asynccontextmanager
async def harness(service, riva, *, user_audio=True, tracing=False):
    """Start ``service`` against the fake NVIDIA client, with a capture after it."""
    riva.loop = asyncio.get_running_loop()
    manager = TaskManager()
    setup = frame_processor_setup(manager, enable_usage_metrics=True, enable_tracing=tracing)
    before, after = Capture(), Capture()
    before.link(service)
    service.link(after)
    processors = [before, service, after]
    for processor in processors:
        await processor.setup(setup)
    h = Harness(service, riva, after)
    try:
        await before.process_frame(StartFrame(), FrameDirection.DOWNSTREAM)
        async with asyncio.timeout(2):
            while not any(isinstance(f, StartFrame) for f in after.frames):
                await asyncio.sleep(0)
        if isinstance(service, NvidiaSTTService):
            await h.next_stream()
        if user_audio:
            await h.send(UserAudioRawFrame(AUDIO, 16000, 1, user_id="session-user"))
        yield h
    finally:
        for processor in processors:
            await processor.cleanup()
        for stream in riva.streams:
            await asyncio.to_thread(stream.finished.wait, 2)
        for task in list(manager.current_tasks()):
            await manager.cancel_task(task)


def _make_service(**kwargs) -> NvidiaSTTService:
    return NvidiaSTTService(api_key="test-key", **kwargs)


def _diarized_service(**kwargs) -> NvidiaSTTService:
    return _make_service(settings=NvidiaSTTService.Settings(speaker_diarization=True, **kwargs))


def _word(text: str, speaker_tag: int = 0) -> SimpleNamespace:
    # Riva's ``speaker_tag`` is a proto3 int: speakers are numbered from 1, and an
    # untagged word reads as 0.
    return SimpleNamespace(word=text, speaker_tag=speaker_tag)


def _streaming_response(
    transcript: str,
    *,
    words: list[SimpleNamespace] | None = None,
    is_final: bool = True,
) -> SimpleNamespace:
    alternative = SimpleNamespace(transcript=transcript, words=words or [])
    result = SimpleNamespace(alternatives=[alternative], is_final=is_final)
    return SimpleNamespace(results=[result])


def _aggregate(frames) -> str:
    return concatenate_aggregated_text(
        [
            TextPartForConcatenation(
                frame.text,
                includes_inter_part_spaces=frame.includes_inter_frame_spaces,
            )
            for frame in frames
        ]
    )


@pytest.mark.asyncio
async def test_idle_stream_gets_keepalive_silence(monkeypatch, riva):
    """After 30 s without audio the stream is sent silence, checked every 5 s."""
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(
        "pipecat.services.stt_service.time",
        SimpleNamespace(monotonic=lambda: clock.now, time=time.time),
    )
    real_sleep = asyncio.sleep

    async def sleep(delay, *args, **kwargs):
        # Run the 5 s keepalive checks back to back.
        await real_sleep(0.01 if delay == 5.0 else delay, *args, **kwargs)

    monkeypatch.setattr(asyncio, "sleep", sleep)

    async def next_chunk(stream):
        return await asyncio.wait_for(asyncio.to_thread(next, stream.audio_chunks, None), 2)

    async with harness(_make_service(), riva, user_audio=False) as h:
        clock.now = 29.0
        await real_sleep(0.1)
        await h.send(UserAudioRawFrame(AUDIO, 16000, 1))
        assert await next_chunk(h.stream) == AUDIO

        clock.now = 59.0
        # 100 ms of 16 kHz mono 16-bit silence.
        assert await next_chunk(h.stream) == b"\x00" * 3200


@pytest.mark.asyncio
async def test_update_settings_reconnects_so_the_stream_uses_them(riva):
    """A settings change must reach the gRPC stream, not just the local config.

    streaming_response_generator() is handed streaming_config once, when the
    stream is opened, so rebuilding the config without reconnecting leaves the
    live stream transcribing with the previous settings and nothing logs.
    """
    async with harness(_make_service(), riva) as h:
        assert h.stream.config.config.language_code == Language.EN_US

        await h.send(STTUpdateSettingsFrame(delta=NvidiaSTTService.Settings(language=Language.ES)))
        stream = await h.next_stream()

    assert h.service.settings.language == Language.ES
    assert riva.clients == 2
    assert stream.config.config.language_code == Language.ES


@pytest.mark.asyncio
async def test_update_settings_without_changes_does_not_reconnect(riva):
    """A no-op delta must not tear down a healthy stream."""
    async with harness(_make_service(), riva) as h:
        await h.send(STTUpdateSettingsFrame(delta=NvidiaSTTService.Settings()))

    assert riva.clients == 1


@pytest.mark.asyncio
async def test_speaker_format_update_does_not_reconnect(riva):
    """Local speaker text formatting does not restart the NVIDIA stream."""
    async with harness(_make_service(), riva) as h:
        await h.send(
            STTUpdateSettingsFrame(
                delta=NvidiaSTTService.Settings(speaker_format="Speaker {speaker}: {text}")
            )
        )

    assert h.service.settings.speaker_format == "Speaker {speaker}: {text}"
    assert riva.clients == 1


@pytest.mark.asyncio
async def test_speaker_format_update_applies_to_next_result(riva):
    """A speaker format update keeps the stream and labels later results."""
    async with harness(_diarized_service(), riva) as h:
        await h.send(
            STTUpdateSettingsFrame(
                delta=NvidiaSTTService.Settings(speaker_format="[{speaker}] {text}")
            )
        )
        frames = await h.respond(_streaming_response("Hello", words=[_word("Hello", 1)]))

    assert riva.clients == 1
    assert frames[0].text == "[1] Hello"


@pytest.mark.asyncio
async def test_speaker_format_with_server_setting_still_reconnects(riva):
    """A delta mixing local and server settings still reconnects."""
    async with harness(_make_service(), riva) as h:
        await h.send(
            STTUpdateSettingsFrame(
                delta=NvidiaSTTService.Settings(
                    speaker_format="{speaker}: {text}", language=Language.ES
                )
            )
        )
        stream = await h.next_stream()

    assert stream.config.config.language_code == Language.ES


@pytest.mark.asyncio
async def test_max_speakers_reaches_recognition_config(riva):
    """The configured speaker limit is sent with the diarization config."""
    async with harness(_diarized_service(max_speakers=3), riva) as h:
        config = h.stream.config

    assert config.config.diarization_config.max_speaker_count == 3


@pytest.mark.asyncio
async def test_deprecated_diarization_max_speakers_sets_max_speakers(riva):
    """The old setting name still works, with a deprecation warning."""
    with pytest.warns(DeprecationWarning, match="diarization_max_speakers"):
        service = _diarized_service(diarization_max_speakers=3)

    async with harness(service, riva) as h:
        config = h.stream.config

    assert service.settings.max_speakers == 3
    assert config.config.diarization_config.max_speaker_count == 3


def test_max_speakers_wins_over_deprecated_diarization_max_speakers():
    with pytest.warns(DeprecationWarning, match="diarization_max_speakers"):
        service = _make_service(
            settings=NvidiaSTTService.Settings(max_speakers=2, diarization_max_speakers=5)
        )

    assert service.settings.max_speakers == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("service_class", [NvidiaSTTService, NvidiaSegmentedSTTService])
async def test_deprecated_diarization_max_speakers_update(riva, service_class):
    """A runtime update with the old name changes max_speakers."""
    async with harness(service_class(api_key="test-key"), riva) as h:
        with pytest.warns(DeprecationWarning, match="diarization_max_speakers"):
            await h.send(
                STTUpdateSettingsFrame(delta=service_class.Settings(diarization_max_speakers=4))
            )

    assert h.service.settings.max_speakers == 4


@pytest.mark.asyncio
async def test_diarization_does_not_change_word_time_offsets(riva):
    """Diarization leaves the word time offset setting as configured."""
    async with harness(_diarized_service(word_time_offsets=False), riva) as h:
        config = h.stream.config

    assert config.config.enable_word_time_offsets is False
    assert config.config.diarization_config.enable_speaker_diarization


@pytest.mark.asyncio
async def test_diarization_off_emits_one_unlabelled_frame(riva):
    """Speaker metadata has no effect unless diarization is enabled."""
    response = _streaming_response("Hi there", words=[_word("Hi", 1), _word("there", 2)])

    async with harness(_make_service(), riva) as h:
        frames = await h.respond(response)

    assert len(frames) == 1
    assert frames[0].text == "Hi there"
    assert frames[0].user_id == "session-user"
    assert frames[0].speaker is None


@pytest.mark.asyncio
async def test_tagged_final_result_carries_speaker(riva):
    """A single-speaker final result carries the speaker tag as its label."""
    response = _streaming_response(" Hello there", words=[_word("Hello", 1), _word("there", 1)])

    async with harness(_diarized_service(), riva) as h:
        frames = await h.respond(response)

    assert len(frames) == 1
    assert isinstance(frames[0], TranscriptionFrame)
    assert frames[0].text == "Hello there"
    assert frames[0].speaker.label == "1"
    assert frames[0].user_id == "session-user"
    assert frames[0].result is response.results[0]
    assert frames[0].finalized


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "words",
    [
        [],
        [_word("Hi", 1), _word("there", 1), _word("hello", 2)],
    ],
)
async def test_interim_results_are_not_split_by_speaker(riva, words):
    """Interim results are emitted whole, unlabelled, with the session user."""
    service = _diarized_service(speaker_format="Speaker {speaker}: {text}")
    response = _streaming_response(" Hi there hello", words=words, is_final=False)

    async with harness(service, riva) as h:
        frames = await h.respond(response)

    assert len(frames) == 1
    assert isinstance(frames[0], InterimTranscriptionFrame)
    assert frames[0].text == " Hi there hello"
    assert frames[0].user_id == "session-user"
    assert frames[0].speaker is None


@pytest.mark.asyncio
async def test_mixed_speakers_emit_contiguous_run_frames(riva):
    """A mixed-speaker NVIDIA result becomes one frame per contiguous run."""
    response = _streaming_response(
        "Hi there hello again",
        words=[_word("Hi", 1), _word("there", 1), _word("hello", 2), _word("again", 1)],
    )

    async with harness(_diarized_service(), riva) as h:
        frames = await h.respond(response, count=3)

    assert [frame.text for frame in frames] == ["Hi there", "hello", "again"]
    assert [frame.speaker.label for frame in frames] == ["1", "2", "1"]
    assert [frame.speaker.number for frame in frames] == [1, 2, 1]
    assert all(frame.user_id == "session-user" for frame in frames)
    assert len({frame.timestamp for frame in frames}) == 1
    assert all(isinstance(frame, TranscriptionFrame) for frame in frames)
    assert [frame.finalized for frame in frames] == [False, False, True]
    assert not any(frame.includes_inter_frame_spaces for frame in frames)
    assert _aggregate(frames) == "Hi there hello again"


@pytest.mark.asyncio
async def test_split_result_reports_usage_once_before_its_frames(riva):
    """Usage metrics see one report per result, not one per run, ahead of the frames."""
    response = _streaming_response(
        "Hi there hello", words=[_word("Hi", 1), _word("there", 1), _word("hello", 2)]
    )

    async with harness(_diarized_service(), riva) as h:
        await h.respond(response, count=2)

    pushed = [
        "usage" if isinstance(f, MetricsFrame) else f.text
        for f in h.capture.frames
        if isinstance(f, TranscriptionFrame)
        or (isinstance(f, MetricsFrame) and any(isinstance(d, STTUsageMetricsData) for d in f.data))
    ]
    assert pushed == ["usage", "Hi there", "hello"]


@pytest.mark.asyncio
async def test_split_result_is_traced_as_one_span_with_the_full_transcript(riva):
    """Tracing sees one STT span per result, holding every run's text."""
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    processor = SimpleSpanProcessor(exporter)
    provider = trace.get_tracer_provider()
    if not isinstance(provider, TracerProvider):
        provider = TracerProvider()
        trace.set_tracer_provider(provider)
    provider.add_span_processor(processor)
    response = _streaming_response(
        "Hi there hello", words=[_word("Hi", 1), _word("there", 1), _word("hello", 2)]
    )

    try:
        async with harness(_diarized_service(), riva, tracing=True) as h:
            await h.respond(response, count=2)
    finally:
        processor.shutdown()

    (span,) = [span for span in exporter.get_finished_spans() if span.name == "stt"]
    assert span.attributes["transcript"] == "Hi there hello"
    assert span.attributes["is_final"] is True


@pytest.mark.asyncio
async def test_each_result_in_a_response_is_split_and_finalized(riva):
    """Every final result in one response finalizes its own last run."""
    first = _streaming_response("Hi there", words=[_word("Hi", 1), _word("there", 2)])
    second = _streaming_response("Bye", words=[_word("Bye", 2)])
    response = SimpleNamespace(results=first.results + second.results)

    async with harness(_diarized_service(), riva) as h:
        frames = await h.respond(response, count=3)

    assert [frame.text for frame in frames] == ["Hi", "there", "Bye"]
    assert [frame.finalized for frame in frames] == [False, True, True]
    assert frames[0].result is first.results[0]
    assert frames[2].result is second.results[0]


@pytest.mark.asyncio
async def test_separate_results_keep_joining_spaces(riva):
    """Split runs and separate results are both joined by the aggregator."""
    split = _streaming_response(
        "Hi there hello",
        words=[_word("Hi", 1), _word("there", 1), _word("hello", 2)],
    )
    single = _streaming_response("Again", words=[_word("Again", 2)])

    async with harness(_diarized_service(), riva) as h:
        frames = await h.respond(split, count=2)
        frames += await h.respond(single)

    assert not any(frame.includes_inter_frame_spaces for frame in frames)
    assert _aggregate(frames) == "Hi there hello Again"


@pytest.mark.asyncio
async def test_consecutive_mixed_speaker_results_keep_result_spacing(riva):
    """Consecutive split results join cleanly with or without a leading space."""
    first = _streaming_response(
        "Hi there hello",
        words=[_word("Hi", 1), _word("there", 1), _word("hello", 2)],
    )
    second = _streaming_response(
        "Hello again friend.",
        words=[_word("Hello", 2), _word("again", 2), _word("friend", 1)],
    )
    third = _streaming_response(
        " Goodnight moon.",
        words=[_word("Goodnight", 1), _word("moon", 2)],
    )

    async with harness(_diarized_service(), riva) as h:
        frames = await h.respond(first, count=2)
        frames += await h.respond(second, count=2)
        frames += await h.respond(third, count=2)

    assert [frame.text for frame in frames] == [
        "Hi there",
        "hello",
        "Hello again",
        "friend.",
        "Goodnight",
        "moon.",
    ]
    assert _aggregate(frames) == "Hi there hello Hello again friend. Goodnight moon."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("transcript", "words", "expected", "aggregated"),
    [
        (
            "Hi, hello!",
            [_word("Hi", 1), _word("hello", 2)],
            ["Hi,", "hello!"],
            "Hi, hello!",
        ),
        (
            "你好世界",
            [_word("你好", 1), _word("世界", 2)],
            ["你好", "世界"],
            "你好 世界",
        ),
    ],
)
async def test_speaker_runs_preserve_provider_text(riva, transcript, words, expected, aggregated):
    """Splitting speaker runs preserves punctuation and CJK text within each run."""
    async with harness(_diarized_service(), riva) as h:
        frames = await h.respond(_streaming_response(transcript, words=words), count=2)

    assert [frame.text for frame in frames] == expected
    assert _aggregate(frames) == aggregated


@pytest.mark.asyncio
async def test_speaker_format_labels_speaker_and_strips_whitespace(riva):
    """Speaker formatting labels the run and strips provider whitespace."""
    service = _diarized_service(speaker_format="Speaker {speaker}: {text}")

    async with harness(service, riva) as h:
        frames = await h.respond(_streaming_response(" Hello", words=[_word("Hello", 1)]))

    assert frames[0].text == "Speaker 1: Hello"
    assert frames[0].speaker.label == "1"


@pytest.mark.asyncio
async def test_speaker_format_labels_each_run(riva):
    """Each speaker run gets its own label."""
    service = _diarized_service(speaker_format="Speaker {speaker}: {text}")
    response = _streaming_response(
        "Hi there hello",
        words=[_word("Hi", 1), _word("there", 1), _word("hello", 2)],
    )

    async with harness(service, riva) as h:
        frames = await h.respond(response, count=2)

    assert [frame.text for frame in frames] == ["Speaker 1: Hi there", "Speaker 2: hello"]


@pytest.mark.asyncio
async def test_speaker_format_is_not_applied_to_unsplit_fallback(riva):
    """A result that can't be split is emitted unlabelled."""
    service = _diarized_service(speaker_format="Speaker {speaker}: {text}")
    response = _streaming_response("No speaker", words=[_word("No", 1), _word("missing", 2)])

    async with harness(service, riva) as h:
        frames = await h.respond(response)

    assert [frame.text for frame in frames] == ["No speaker"]
    assert frames[0].user_id == "session-user"
    assert frames[0].speaker is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "words",
    [
        [],
        [_word("No", 1), _word("missing", 2), _word("metadata", 1)],
    ],
)
async def test_unsplittable_result_falls_back_to_full_transcript(riva, words):
    """No word information, or a word not in the transcript, keeps the transcript whole."""
    response = _streaming_response("No speaker metadata", words=words)

    async with harness(_diarized_service(), riva) as h:
        frames = await h.respond(response)

    assert len(frames) == 1
    assert frames[0].text == "No speaker metadata"
    assert frames[0].user_id == "session-user"
    assert frames[0].speaker is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "words",
    [
        [_word("No"), _word("speaker"), _word("tags")],
        [_word("No", 1), _word("speaker"), _word("tags", 2)],
    ],
)
async def test_untagged_words_are_not_labelled(riva, words):
    """A result with a word the server did not tag (speaker 0) is not split."""
    service = _diarized_service(speaker_format="Speaker {speaker}: {text}")

    async with harness(service, riva) as h:
        frames = await h.respond(_streaming_response("No speaker tags", words=words))

    assert [frame.text for frame in frames] == ["No speaker tags"]
    assert frames[0].user_id == "session-user"
    assert frames[0].speaker is None


@pytest.mark.asyncio
async def test_deferred_diarization_update_uses_active_stream_config(riva):
    """A reconnect deferred while the user speaks keeps the open stream's diarization."""
    response = _streaming_response("Hello", words=[_word("Hello", 1)])

    async with harness(_make_service(), riva) as h:
        old_stream = h.stream
        await h.send(
            VADUserStartedSpeakingFrame(),
            STTUpdateSettingsFrame(delta=NvidiaSTTService.Settings(speaker_diarization=True)),
        )
        assert riva.clients == 1
        assert not old_stream.config.config.diarization_config.enable_speaker_diarization

        frames = await h.respond(response)
        assert frames[0].speaker is None

        await h.send(UserStoppedSpeakingFrame())
        new_stream = await h.next_stream()
        assert new_stream.config.config.diarization_config.enable_speaker_diarization

        frames = await h.respond(response)

    assert frames[0].speaker.label == "1"
    assert frames[0].user_id == "session-user"


@pytest.mark.asyncio
async def test_segmented_diarization_reaches_recognition_config(riva):
    service = NvidiaSegmentedSTTService(
        api_key="test-key",
        settings=NvidiaSegmentedSTTService.Settings(speaker_diarization=True, max_speakers=2),
    )

    async with harness(service, riva) as h:
        await h.transcribe_segment(_streaming_response("Hi"))

    config = riva.offline_configs[-1]
    assert config.diarization_config.enable_speaker_diarization
    assert config.diarization_config.max_speaker_count == 2


@pytest.mark.asyncio
async def test_segmented_diarized_result_yields_one_frame_per_speaker_run(riva):
    service = NvidiaSegmentedSTTService(
        api_key="test-key",
        settings=NvidiaSegmentedSTTService.Settings(
            speaker_diarization=True, speaker_format="Speaker {speaker}: {text}"
        ),
    )
    response = _streaming_response(
        "Hi there hello", words=[_word("Hi", 1), _word("there", 1), _word("hello", 2)]
    )

    async with harness(service, riva) as h:
        frames = await h.transcribe_segment(response, count=2)

    assert [(f.speaker, f.text) for f in frames] == [
        (TranscriptionSpeaker("1", 1), "Speaker 1: Hi there"),
        (TranscriptionSpeaker("2", 2), "Speaker 2: hello"),
    ]
    assert all(f.user_id == "session-user" for f in frames)


@pytest.mark.asyncio
async def test_segmented_result_without_words_is_not_split(riva):
    """A model that returns no words yields each segment whole."""
    service = NvidiaSegmentedSTTService(
        api_key="test-key",
        settings=NvidiaSegmentedSTTService.Settings(speaker_diarization=True),
    )
    sink = io.StringIO()
    handler_id = logger.add(sink, level="DEBUG", format="{message}")
    try:
        async with harness(service, riva) as h:
            frames = await h.transcribe_segment(_streaming_response("Hi there"))
    finally:
        logger.remove(handler_id)

    assert [(f.speaker, f.text) for f in frames] == [(None, "Hi there")]
    assert "could not split" not in sink.getvalue()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [RuntimeError("riva failed"), AttributeError("bad response")],
    ids=["runtime", "attribute"],
)
async def test_segmented_stops_processing_metrics_on_failure(riva, error):
    riva.offline_error = error
    service = NvidiaSegmentedSTTService(api_key="test-key", trailing_silence_secs=0)

    received_down, received_up = await run_test(
        service,
        frames_to_send=[
            VADUserStartedSpeakingFrame(),
            UserAudioRawFrame(AUDIO, 16000, 1, user_id="session-user"),
            VADUserStoppedSpeakingFrame(),
        ],
        pipeline_params=PipelineParams(enable_metrics=True),
    )

    assert any(isinstance(f, ErrorFrame) and str(error) in f.error for f in received_up)
    assert not any(isinstance(f, TranscriptionFrame) for f in received_down)
    processing_metrics = [
        f.data[0]
        for f in received_down
        if isinstance(f, MetricsFrame)
        and len(f.data) == 1
        and isinstance(f.data[0], ProcessingMetricsData)
    ]
    assert len(processing_metrics) == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
