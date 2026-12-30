#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for how services decode the images their models return."""

import io
import threading
from contextlib import contextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from google.genai.types import Blob, Candidate, Content, GenerateContentResponse, Part
from PIL import Image

from pipecat.frames.frames import AssistantImageRawFrame, LLMContextFrame, URLImageRawFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.azure.image import AzureImageGenServiceREST
from pipecat.tests.utils import run_test
from pipecat.utils.image import decode_image
from tests.google_llm_helpers import FakeGenaiModels, chunks, google_llm_service

SIZE = (64, 32)


def _png(mode: str) -> bytes:
    buffer = io.BytesIO()
    Image.new(mode, SIZE, "red").save(buffer, "PNG")
    return buffer.getvalue()


@contextmanager
def _decoding_threads():
    """Record the thread each image's pixels are read on."""
    threads = []
    tobytes = Image.Image.tobytes

    def recording_tobytes(image, *args, **kwargs):
        threads.append(threading.current_thread())
        return tobytes(image, *args, **kwargs)

    with patch.object(Image.Image, "tobytes", recording_tobytes):
        yield threads


def _context_manager(value) -> MagicMock:
    manager = MagicMock()
    manager.__aenter__ = AsyncMock(return_value=value)
    manager.__aexit__ = AsyncMock(return_value=None)
    return manager


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode,format,expected", [("RGBA", None, "RGBA"), ("RGBA", "RGB", "RGB"), ("L", "RGB", "RGB")]
)
async def test_decode_image_returns_pixels_in_the_asked_format(mode, format, expected):
    with _decoding_threads() as threads:
        pixels, size, decoded = await decode_image(_png(mode), format)

    assert size == SIZE and decoded == expected
    assert len(pixels) == SIZE[0] * SIZE[1] * len(expected)
    assert threads and threading.main_thread() not in threads


@pytest.mark.asyncio
async def test_azure_image_is_decoded_off_the_event_loop():
    session = MagicMock()
    session.post.return_value = _context_manager(
        MagicMock(headers={"operation-location": "https://example.com/operation"})
    )
    status = MagicMock()
    status.json = AsyncMock(
        return_value={
            "status": "succeeded",
            "result": {"data": [{"url": "https://example.com/image.png"}]},
        }
    )
    download = MagicMock()
    download.content.read = AsyncMock(return_value=_png("RGB"))
    # The service awaits the status request and enters the download as a context.
    session.get = MagicMock(
        side_effect=[AsyncMock(return_value=status)(), _context_manager(download)]
    )
    service = AzureImageGenServiceREST(
        api_key="test-key",
        endpoint="https://example.com/",
        aiohttp_session=session,
        settings=AzureImageGenServiceREST.Settings(model="dall-e-3"),
    )

    with _decoding_threads() as threads, patch("asyncio.sleep", AsyncMock()):
        frames = [frame async for frame in service.run_image_gen("a red square")]

    assert [type(f) for f in frames] == [URLImageRawFrame]
    assert frames[0].size == SIZE and frames[0].format == "RGB"
    assert threads and threading.main_thread() not in threads


@pytest.mark.asyncio
async def test_google_llm_inline_image_is_decoded_to_rgb_off_the_event_loop():
    part = Part(inline_data=Blob(data=_png("RGBA"), mime_type="image/png"))
    response = GenerateContentResponse(
        candidates=[Candidate(content=Content(role="model", parts=[part]))]
    )
    service = google_llm_service(FakeGenaiModels(chunks(response)))

    with _decoding_threads() as threads:
        down, _ = await run_test(service, frames_to_send=[LLMContextFrame(context=LLMContext())])

    images = [f for f in down if isinstance(f, AssistantImageRawFrame)]
    assert len(images) == 1
    assert images[0].format == "RGB"
    assert len(images[0].image) == SIZE[0] * SIZE[1] * 3
    assert threads and threading.main_thread() not in threads
