#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for how the realtime LLM services encode the video they send."""

import base64
import io
import threading
from contextlib import contextmanager
from unittest.mock import patch

import pytest
from PIL import Image

from pipecat.frames.frames import InputImageRawFrame, LLMContextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService
from pipecat.tests.utils import SleepFrame
from tests.gemini_live_helpers import FakeLiveAPI, LivePipeline
from tests.openai_realtime_helpers import FakeRealtimeServer, run_realtime

SIZE = (64, 48)


def _video_frame(format: str = "RGB") -> InputImageRawFrame:
    image = Image.new(format, SIZE)
    return InputImageRawFrame(image=image.tobytes(), size=SIZE, format=format)


@contextmanager
def _encoding_threads(while_encoding=lambda: None):
    """Record the thread each image is encoded on, running ``while_encoding`` there."""
    threads = []
    save = Image.Image.save

    def recording_save(image, *args, **kwargs):
        threads.append(threading.current_thread())
        while_encoding()
        return save(image, *args, **kwargs)

    with patch.object(Image.Image, "save", recording_save):
        yield threads


def _decoded(data: bytes) -> tuple[str | None, tuple[int, int]]:
    with Image.open(io.BytesIO(data)) as image:
        return image.format, image.size


async def _send_to_openai(
    frame: InputImageRawFrame, service: OpenAIRealtimeLLMService | None = None
) -> list[str]:
    """The image URL of every picture the OpenAI service sends for a video frame."""
    server = FakeRealtimeServer()
    service = service or OpenAIRealtimeLLMService(api_key="test-key")
    await run_realtime(service, server, [SleepFrame(sleep=0.05), frame, SleepFrame(sleep=0.2)])
    return [
        content["image_url"]
        for event in server.events("conversation.item.create")
        for content in event["item"]["content"]
        if content["type"] == "input_image"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("format", ["RGB", "RGBA"])
async def test_openai_realtime_encodes_video_off_the_event_loop(format):
    with _encoding_threads() as threads:
        urls = await _send_to_openai(_video_frame(format))

    prefix = "data:image/jpeg;base64,"
    assert len(urls) == 1 and urls[0].startswith(prefix)
    assert _decoded(base64.b64decode(urls[0].removeprefix(prefix))) == ("JPEG", SIZE)
    assert threads and threading.main_thread() not in threads


@pytest.mark.asyncio
@pytest.mark.parametrize("format", ["RGB", "RGBA"])
async def test_gemini_live_encodes_video_off_the_event_loop(format):
    api = FakeLiveAPI()
    pipeline = LivePipeline(api.service())

    with _encoding_threads() as threads:
        async with pipeline.running():
            await api.connected()
            # The session takes realtime input once a first context has been handled.
            await pipeline.send(LLMContextFrame(context=LLMContext()))
            await pipeline.send(_video_frame(format))

    videos = [sent["video"] for sent in api.session.realtime_inputs() if "video" in sent]
    assert len(videos) == 1 and videos[0].mime_type == "image/jpeg"
    assert _decoded(videos[0].data) == ("JPEG", SIZE)
    assert threads and threading.main_thread() not in threads


@pytest.mark.asyncio
async def test_openai_realtime_drops_a_frame_when_video_is_paused_while_it_encodes():
    service = OpenAIRealtimeLLMService(api_key="test-key")

    with _encoding_threads(lambda: service.set_video_input_paused(True)) as threads:
        urls = await _send_to_openai(_video_frame(), service)

    assert threads and urls == []


@pytest.mark.asyncio
async def test_gemini_live_drops_a_frame_when_video_is_paused_while_it_encodes():
    api = FakeLiveAPI()
    service = api.service()
    pipeline = LivePipeline(service)

    with _encoding_threads(lambda: service.set_video_input_paused(True)) as threads:
        async with pipeline.running():
            await api.connected()
            await pipeline.send(LLMContextFrame(context=LLMContext()))
            await pipeline.send(_video_frame())

    assert threads
    assert not [sent for sent in api.session.realtime_inputs() if "video" in sent]
