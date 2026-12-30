#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the AWS Polly TTS service's audio streaming.

Polly's ``SynthesizeSpeech`` returns a body that carries PCM as the sentence is
synthesized, long before it is finished. The service has to play each chunk as
it arrives: reading the whole body first held the first frame, and with it
TTFB, until the last byte of the sentence had been downloaded.
"""

import asyncio
from contextlib import asynccontextmanager

import pytest

pytest.importorskip("aiobotocore")

from pipecat.frames.frames import (  # noqa: E402
    StartFrame,
    TTSAudioRawFrame,
)
from pipecat.processors.frame_processor import FrameDirection  # noqa: E402
from pipecat.services.aws.tts import AWSPollyTTSService  # noqa: E402
from pipecat.utils.asyncio.task_manager import TaskManager  # noqa: E402
from tests.frame_processor_helpers import frame_processor_setup  # noqa: E402

SAMPLE_RATE = 16000
# Each chunk is 0.5 s of 16-bit mono audio, which is the service's chunk size.
PCM_CHUNKS = [bytes([level, level]) * (SAMPLE_RATE // 2) for level in (1, 2, 3, 4)]


class _FakeAudioStream:
    """A Polly ``AudioStream`` that records how the service reads it.

    Every chunk handed over is logged to a shared ``events`` list, the same list
    the test logs each audio frame to, so a test can tell whether frames were
    played as the chunks arrived or only after the whole sentence was read.
    """

    def __init__(self, chunks, events):
        self._chunks = chunks
        self.events = events
        self.chunk_size = 0
        self.closed = False

    async def read(self, amt=None):
        # The whole sentence in one call, which is what the service used to do.
        for index in range(len(self._chunks)):
            self.events.append(f"chunk-{index}")
        return b"".join(self._chunks)

    async def iter_chunks(self, chunk_size):
        self.chunk_size = chunk_size
        for index, chunk in enumerate(self._chunks):
            self.events.append(f"chunk-{index}")
            for start in range(0, len(chunk), chunk_size):
                yield chunk[start : start + chunk_size]

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        self.closed = True


class _FakePollyClient:
    def __init__(self, response):
        self._response = response
        self.calls: list[dict] = []

    async def synthesize_speech(self, **kwargs):
        self.calls.append(kwargs)
        return self._response


class _FakeSession:
    """Stands in for the aiobotocore session that creates the Polly client."""

    def __init__(self, client):
        self._client = client

    def create_client(self, service_name, **kwargs):
        client = self._client

        class _ClientContext:
            async def __aenter__(self):
                return client

            async def __aexit__(self, *exc_info):
                return False

        return _ClientContext()


def _make_service(response):
    service = AWSPollyTTSService(
        aws_access_key_id="test-access-key",
        api_key="test-secret-key",
        region="us-east-1",
    )
    service._aws_session = _FakeSession(_FakePollyClient(response))
    return service


@asynccontextmanager
async def _started(service):
    await service.setup(frame_processor_setup(TaskManager(), audio_out_sample_rate=SAMPLE_RATE))
    try:
        await service.process_frame(StartFrame(), FrameDirection.DOWNSTREAM)
        yield
    finally:
        await service.cleanup()


async def _run(service, events):
    """Drain run_tts, logging each audio frame to the stream's event list."""
    frames = []
    async for frame in service.run_tts("Hello there.", "test-context"):
        if isinstance(frame, TTSAudioRawFrame):
            events.append("frame")
        frames.append(frame)
    return frames


@pytest.mark.asyncio
async def test_audio_plays_before_the_whole_sentence_arrives():
    """The first frame is played from the first chunk, not after the last one."""
    events: list[str] = []
    stream = _FakeAudioStream(PCM_CHUNKS, events)
    service = _make_service({"AudioStream": stream})

    async with _started(service):
        await asyncio.wait_for(_run(service, events), timeout=5)

    assert events.count("frame") == len(PCM_CHUNKS)
    first_frame = events.index("frame")
    last_chunk = max(index for index, event in enumerate(events) if event.startswith("chunk"))
    assert first_frame < last_chunk
    assert stream.chunk_size == service.chunk_size
    assert stream.closed


@pytest.mark.asyncio
async def test_streamed_chunks_arrive_as_whole_16_bit_samples():
    """Every byte of the body is played, and no frame splits a sample."""
    events: list[str] = []
    stream = _FakeAudioStream(PCM_CHUNKS, events)
    service = _make_service({"AudioStream": stream})

    async with _started(service):
        frames = await asyncio.wait_for(_run(service, events), timeout=5)

    audio_frames = [frame for frame in frames if isinstance(frame, TTSAudioRawFrame)]
    assert audio_frames
    assert all(frame.sample_rate == SAMPLE_RATE for frame in audio_frames)
    assert all(len(frame.audio) % 2 == 0 for frame in audio_frames)
    assert b"".join(frame.audio for frame in audio_frames) == b"".join(PCM_CHUNKS)


@pytest.mark.asyncio
async def test_a_missing_audio_stream_yields_no_frames():
    """A response without an audio stream is reported and plays nothing."""
    service = _make_service({})

    async with _started(service):
        frames = [frame async for frame in service.run_tts("Hello there.", "test-context")]

    assert frames == []
