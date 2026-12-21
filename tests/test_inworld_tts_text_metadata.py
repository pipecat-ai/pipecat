#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the text metadata Inworld TTS carries when it reports text without timestamps."""

import base64

import pytest

from pipecat.frames.frames import (
    Frame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TextType,
    TTSTextFrame,
)
from pipecat.services.inworld.tts import InworldHttpTTSService, InworldTTSService
from pipecat.tests.utils import run_test
from tests.inworld_tts_helpers import fake_inworld

M1 = {"source": {"message_id": "m1"}}
M2 = {"source": {"message_id": "m2"}}


def _response(*chunks: tuple[str, dict]) -> list[Frame]:
    frames: list[Frame] = [LLMFullResponseStartFrame()]
    for text, metadata in chunks:
        frame = LLMTextFrame(text)
        frame.metadata.update(metadata)
        frames.append(frame)
    return [*frames, LLMFullResponseEndFrame()]


def _reported(frames: list[Frame]) -> list[tuple[str, dict]]:
    """The text the service reports itself as spoken, without timestamps."""
    return [
        (f.text, f.metadata)
        for f in frames
        if isinstance(f, TTSTextFrame) and f.text_type == TextType.SENTENCE
    ]


class _Response:
    """A non-streaming Inworld answer: audio, without timestamps."""

    status = 200

    async def json(self):
        return {"audioContent": base64.b64encode(b"\x00\x00" * 480).decode()}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


class _Session:
    def post(self, url, json=None, headers=None):
        return _Response()


def _http_service(**kwargs) -> InworldHttpTTSService:
    return InworldHttpTTSService(
        api_key="key", aiohttp_session=_Session(), streaming=False, **kwargs
    )


@pytest.mark.asyncio
async def test_websocket_text_without_timestamps_is_reported_per_source(monkeypatch):
    fake_inworld(monkeypatch)

    down, _ = await run_test(
        InworldTTSService(api_key="key", text_metadata_keys=["source"]),
        frames_to_send=_response(("Hello there. ", M1), ("How are ", M2), ("you? ", M2)),
    )

    assert _reported(down) == [("Hello there.", M1), ("How are you?", M2)]


@pytest.mark.asyncio
async def test_websocket_text_without_timestamps_is_one_frame_by_default(monkeypatch):
    fake_inworld(monkeypatch)

    down, _ = await run_test(
        InworldTTSService(api_key="key"),
        frames_to_send=_response(("Hello there. ", M1), ("How are ", M2), ("you? ", M2)),
    )

    assert _reported(down) == [("Hello there. How are you?", {})]


@pytest.mark.asyncio
async def test_http_text_without_timestamps_carries_its_source():
    down, _ = await run_test(
        _http_service(text_metadata_keys=["source"]),
        frames_to_send=_response(("Hello there. ", M1), ("How are ", M2), ("you?", M2)),
    )

    assert _reported(down) == [("Hello there.", M1), ("How are you?", M2)]


@pytest.mark.asyncio
async def test_http_text_without_timestamps_carries_no_metadata_by_default():
    down, _ = await run_test(
        _http_service(),
        frames_to_send=_response(("Hello there. ", M1), ("How are ", M2), ("you?", M2)),
    )

    assert _reported(down) == [("Hello there.", {}), ("How are you?", {})]
