#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the rate the AWS speech services send the user's audio at."""

import asyncio
import base64
import contextlib
import json
import types
from collections.abc import AsyncIterator, Iterator
from unittest.mock import patch

import numpy as np
import pytest
from websockets.protocol import State

from pipecat.audio.utils import create_stream_resampler
from pipecat.frames.frames import InputAudioRawFrame, LLMContextFrame, StartFrame
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.aws.stt import AWSTranscribeSTTService
from pipecat.tests.utils import WaitUntilFrame, run_test
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup

NOVA_SONIC_MODULE = "pipecat.services.aws.nova_sonic.llm"


def _tone(rate: int, samples: int) -> bytes:
    t = np.arange(samples) / rate
    return (np.sin(2 * np.pi * 220 * t) * 8000).astype(np.int16).tobytes()


async def _resampled(audio: bytes, in_rate: int, out_rate: int) -> bytes:
    return await create_stream_resampler().resample(audio, in_rate, out_rate)


class FakeTranscribeConnection:
    """An AWS Transcribe connection that records the audio it is sent."""

    def __init__(self):
        self.state = State.OPEN
        self.audio: list[bytes] = []
        self.closed = asyncio.Event()

    async def send(self, message: str | bytes):
        if isinstance(message, bytes):
            self.audio.append(message)

    async def close(self):
        self.state = State.CLOSED
        self.closed.set()

    async def __aiter__(self):
        await self.closed.wait()
        return
        yield


async def _transcribe_sends(monkeypatch, sample_rate: int, audio: bytes) -> list[bytes]:
    """Run AWS Transcribe on one frame of ``audio``; return the audio it sent."""
    connection = FakeTranscribeConnection()

    async def websocket_connect(url, **kwargs):
        return connection

    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", websocket_connect)
    # Leave the audio unwrapped, so the connection sees what was sent.
    monkeypatch.setattr("pipecat.services.aws.stt.build_event_message", lambda chunk: chunk)
    service = AWSTranscribeSTTService(api_key="secret", aws_access_key_id="key")

    await run_test(
        service,
        frames_to_send=[
            InputAudioRawFrame(audio=audio, sample_rate=sample_rate, num_channels=1),
            WaitUntilFrame(condition=lambda: connection.audio),
        ],
        pipeline_params=PipelineParams(audio_in_sample_rate=sample_rate),
    )
    return connection.audio


@pytest.mark.asyncio
async def test_transcribe_resamples_a_rate_it_does_not_take_to_16_khz(monkeypatch):
    clip = _tone(24000, 4800)

    sent = await _transcribe_sends(monkeypatch, 24000, clip)

    assert sent == [await _resampled(clip, 24000, 16000)]


@pytest.mark.asyncio
@pytest.mark.parametrize("rate", [8000, 16000])
async def test_transcribe_sends_8_and_16_khz_as_is(monkeypatch, rate):
    clip = _tone(rate, rate // 10)

    sent = await _transcribe_sends(monkeypatch, rate, clip)

    assert sent == [clip]


class FakeNovaSonicStream:
    """A Nova Sonic bidirectional stream that records the user audio it is sent."""

    def __init__(self):
        self.input_stream = types.SimpleNamespace(send=self.send)
        self.audio: list[bytes] = []
        self.output: asyncio.Queue[None] = asyncio.Queue()

    async def send(self, chunk):
        event = json.loads(chunk.value.bytes_)["event"]
        if "audioInput" in event:
            self.audio.append(base64.b64decode(event["audioInput"]["content"]))

    async def await_output(self):
        return None, self

    async def receive(self):
        return await self.output.get()

    async def close(self):
        self.output.put_nowait(None)


@contextlib.contextmanager
def _instant_sleeps() -> Iterator[None]:
    """Make every sleep in the Nova Sonic module return at once."""
    sleep = asyncio.sleep

    async def instant_sleep(delay, *args, **kwargs):
        await sleep(0)

    fake_asyncio = types.SimpleNamespace(**vars(asyncio))
    fake_asyncio.sleep = instant_sleep
    with patch(f"{NOVA_SONIC_MODULE}.asyncio", fake_asyncio):
        yield


@contextlib.asynccontextmanager
async def _nova_sonic_session(**settings) -> AsyncIterator[tuple]:
    """A Nova Sonic session on a fake stream, its audio input started."""
    nova_sonic = pytest.importorskip(NOVA_SONIC_MODULE)
    stream = FakeNovaSonicStream()

    class FakeStreamNovaSonic(nova_sonic.AWSNovaSonicLLMService):
        def create_client(self):
            async def invoke_model_with_bidirectional_stream(_):
                return stream

            return types.SimpleNamespace(
                invoke_model_with_bidirectional_stream=invoke_model_with_bidirectional_stream
            )

    service = FakeStreamNovaSonic(
        secret_access_key="test",
        access_key_id="test",
        region="us-east-1",
        settings=nova_sonic.AWSNovaSonicLLMService.Settings(**settings) if settings else None,
    )
    with _instant_sleeps():
        await service.setup(frame_processor_setup(TaskManager()))
        try:
            await service.process_frame(StartFrame(), FrameDirection.DOWNSTREAM)
            await service.process_frame(
                LLMContextFrame(context=LLMContext()), FrameDirection.DOWNSTREAM
            )
            yield service, stream
        finally:
            await service.cleanup()


@pytest.mark.asyncio
async def test_nova_sonic_sends_user_audio_at_the_declared_input_rate():
    clip = _tone(24000, 4800)

    async with _nova_sonic_session() as (service, stream):
        await service.process_frame(InputAudioRawFrame(clip, 24000, 1), FrameDirection.DOWNSTREAM)

    assert stream.audio == [await _resampled(clip, 24000, 16000)]


@pytest.mark.asyncio
async def test_nova_sonic_user_audio_after_the_trigger_is_a_new_stream():
    before, after = _tone(24000, 4800), _tone(24000, 4800)

    # Only the first-generation model needs the trigger.
    async with _nova_sonic_session(model="amazon.nova-sonic-v1:0") as (service, stream):
        await service.process_frame(InputAudioRawFrame(before, 24000, 1), FrameDirection.DOWNSTREAM)
        await service.trigger_assistant_response()
        await service.process_frame(InputAudioRawFrame(after, 24000, 1), FrameDirection.DOWNSTREAM)

    # The user's audio, then the trigger, then the user's audio resampled afresh.
    assert stream.audio[0] == await _resampled(before, 24000, 16000)
    assert len(stream.audio) > 2
    assert stream.audio[-1] == await _resampled(after, 24000, 16000)
