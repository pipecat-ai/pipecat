#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for PiperTTSService."""

import asyncio
import subprocess
import sys
import threading
import unittest
from unittest.mock import MagicMock, patch

import aiohttp
import pytest
from aiohttp import web

from pipecat.frames.frames import (
    AggregatedTextFrame,
    ErrorFrame,
    LLMAssistantPushAggregationFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.services.piper.tts import PiperHttpTTSService
from pipecat.tests.utils import run_test


@pytest.mark.asyncio
async def test_run_piper_tts_success(aiohttp_client):
    """Test successful TTS generation with chunked audio data.

    Checks frames for TTSStartedFrame -> TTSAudioRawFrame -> TTSStoppedFrame.
    """

    async def handler(request):
        # The service expects a /?text= param
        # Here we're just returning dummy chunked bytes to simulate an audio response
        text_query = request.rel_url.query.get("text", "")
        print(f"Mock server received text param: {text_query}")

        # Prepare a StreamResponse with chunked data
        resp = web.StreamResponse(
            status=200,
            reason="OK",
            headers={"Content-Type": "audio/raw"},
        )
        await resp.prepare(request)

        # Write out some chunked byte data
        # In reality, you’d return WAV data or similar
        CHUNK_SIZE = 24000
        data_chunk_1 = b"\x00\x01\x02\x03" * CHUNK_SIZE  # 4xTTSAudioRawFrame
        data_chunk_2 = b"\x04\x05\x06\x07" * CHUNK_SIZE  # another chunk
        await resp.write(data_chunk_1)
        await asyncio.sleep(0.01)  # simulate async chunk delay
        await resp.write(data_chunk_2)
        await resp.write_eof()

        return resp

    # Create an aiohttp test server
    app = web.Application()
    app.router.add_post("/", handler)
    client = await aiohttp_client(app)

    # Remove trailing slash if present in the test URL
    base_url = str(client.make_url("")).rstrip("/")

    async with aiohttp.ClientSession() as session:
        # Instantiate PiperHttpTTSService with our mock server
        tts_service = PiperHttpTTSService(
            base_url=base_url, aiohttp_session=session, sample_rate=24000
        )

        frames_to_send = [
            TTSSpeakFrame(text="Hello world."),
        ]

        frames_received = await run_test(
            tts_service,
            frames_to_send=frames_to_send,
        )
        down_frames = frames_received[0]
        frame_types = [type(f) for f in down_frames]

        # Verify key frames are present
        assert AggregatedTextFrame in frame_types
        assert TTSStartedFrame in frame_types
        assert TTSStoppedFrame in frame_types
        assert TTSTextFrame in frame_types

        # Verify ordering: Started → audio → Stopped → Text
        started_idx = frame_types.index(TTSStartedFrame)
        stopped_idx = frame_types.index(TTSStoppedFrame)
        text_idx = frame_types.index(TTSTextFrame)
        assert started_idx < text_idx < stopped_idx, (
            "Expected: TTSStartedFrame < TTSTextFrame < TTSStoppedFrame"
        )

        # Frames between Started and Stopped must all be audio or text. A
        # LLMAssistantPushAggregationFrame is also expected here: TTSSpeakFrame
        # defaults to append_to_context=True, so the service emits one at the end
        # of the utterance to commit the spoken text to the LLM context.
        for i in range(started_idx + 1, stopped_idx):
            assert frame_types[i] in (
                TTSAudioRawFrame,
                TTSTextFrame,
                LLMAssistantPushAggregationFrame,
            ), f"Unexpected frame type between Started and Stopped: {frame_types[i]}"

        # All audio frames have correct sample rate
        audio_frames = [f for f in down_frames if isinstance(f, TTSAudioRawFrame)]
        assert len(audio_frames) >= 1, "Expected at least one audio frame"
        for a_frame in audio_frames:
            assert a_frame.sample_rate == 24000, "Sample rate should match the default (24000)"


@pytest.mark.asyncio
async def test_run_piper_tts_error(aiohttp_client):
    """Test how the service handles a non-200 response from the server.

    Expects an ErrorFrame to be returned.
    """

    async def handler(_request):
        # Return an error status for any request
        return web.Response(status=404, text="Not found")

    app = web.Application()
    app.router.add_post("/", handler)
    client = await aiohttp_client(app)
    base_url = str(client.make_url("")).rstrip("/")

    async with aiohttp.ClientSession() as session:
        tts_service = PiperHttpTTSService(
            base_url=base_url, aiohttp_session=session, sample_rate=24000
        )

        frames_to_send = [
            TTSSpeakFrame(text="Error case.", append_to_context=False),
        ]

        expected_down_frames = [AggregatedTextFrame, TTSStartedFrame, TTSStoppedFrame]

        # The 404, then the context completing with no audio.
        expected_up_frames = [ErrorFrame, ErrorFrame]

        frames_received = await run_test(
            tts_service,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
            expected_up_frames=expected_up_frames,
        )
        up_frames = frames_received[1]

        assert isinstance(up_frames[0], ErrorFrame), "Must receive an ErrorFrame for 404"
        assert "status: 404" in up_frames[0].error, (
            "ErrorFrame should contain details about the 404"
        )


if __name__ == "__main__":
    unittest.main()


def test_local_piper_imports_piper_tts_not_the_deprecated_piper_alias():
    """piper-tts 1.9 renamed its package to ``piper_tts``; ``import piper`` warns.

    Checked in a subprocess for a fresh import.
    """
    pytest.importorskip("piper_tts")
    script = "import sys\nimport pipecat.services.piper.tts\nsys.exit('piper' in sys.modules)\n"
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, "pipecat.services.piper.tts imported the `piper` alias"


@pytest.mark.parametrize("voice", [None, ""], ids=["none", "blank"])
def test_local_piper_rejects_a_missing_or_blank_voice_before_downloading(voice):
    pytest.importorskip("piper_tts")
    from pipecat.services.piper.tts import PiperTTSService

    with pytest.raises(ValueError, match="Piper TTS voice must be specified"):
        PiperTTSService(settings=PiperTTSService.Settings(voice=voice))


SYNTHESIS_SETTINGS = {
    "speaker_id": 2,
    "length_scale": 1.3,
    "noise_scale": 0.5,
    "noise_w_scale": 0.6,
}


@pytest.mark.asyncio
@pytest.mark.parametrize("synthesis", [SYNTHESIS_SETTINGS, {}], ids=["set", "unset"])
async def test_http_piper_sends_synthesis_settings_only_when_set(aiohttp_client, synthesis):
    bodies = []

    async def handler(request):
        bodies.append(await request.json())
        return web.Response(status=200, body=b"\x00\x00" * 2400)

    app = web.Application()
    app.router.add_post("/synthesize", handler)
    client = await aiohttp_client(app)

    async with aiohttp.ClientSession() as session:
        tts_service = PiperHttpTTSService(
            base_url=str(client.make_url("/synthesize")),
            aiohttp_session=session,
            sample_rate=24000,
            settings=PiperHttpTTSService.Settings(voice="en_US-ryan-high", **synthesis),
        )
        await run_test(
            tts_service, frames_to_send=[TTSSpeakFrame(text="Hello.", append_to_context=False)]
        )

    assert bodies == [{"text": "Hello.", "voice": "en_US-ryan-high", **synthesis}]


@pytest.mark.asyncio
@pytest.mark.parametrize("synthesis", [SYNTHESIS_SETTINGS, {}], ids=["set", "unset"])
async def test_local_piper_passes_synthesis_settings_to_the_voice(tmp_path, synthesis):
    pytest.importorskip("piper_tts")
    from pipecat.services.piper.tts import PiperTTSService

    (tmp_path / "en_US-ryan-high.onnx").touch()
    voice = MagicMock()
    voice.config.sample_rate = 22050
    voice.synthesize.return_value = iter([])

    with patch("pipecat.services.piper.tts.PiperVoice.load", return_value=voice):
        tts_service = PiperTTSService(
            download_dir=tmp_path,
            settings=PiperTTSService.Settings(voice="en_US-ryan-high", **synthesis),
        )
        await run_test(
            tts_service,
            frames_to_send=[TTSSpeakFrame(text="Hello.", append_to_context=False)],
        )

    syn_config = voice.synthesize.call_args.kwargs["syn_config"]
    for name in ("speaker_id", "length_scale", "noise_scale", "noise_w_scale"):
        assert getattr(syn_config, name) == synthesis.get(name)


@pytest.mark.asyncio
async def test_local_piper_loads_the_voice_during_setup_off_the_event_loop(tmp_path):
    pytest.importorskip("piper_tts")
    from pipecat.services.piper.tts import PiperTTSService

    (tmp_path / "en_US-ryan-high.onnx").touch()
    loading_threads: list[int] = []

    def load_voice(*args, **kwargs):
        loading_threads.append(threading.get_ident())
        return MagicMock()

    with patch("pipecat.services.piper.tts.PiperVoice.load", side_effect=load_voice):
        tts_service = PiperTTSService(
            download_dir=tmp_path,
            settings=PiperTTSService.Settings(voice="en_US-ryan-high"),
        )
        assert loading_threads == []
        await run_test(tts_service, frames_to_send=[])

    assert len(loading_threads) == 1
    assert loading_threads[0] != threading.get_ident()
