"""Gemini Live model turns process every part, not only the first."""

import pytest
from google.genai.types import Blob, Content, LiveServerContent, LiveServerMessage, Part

from pipecat.frames.frames import LLMThoughtStartFrame, TTSAudioRawFrame
from tests.gemini_live_helpers import FakeLiveAPI, LivePipeline, wait_until


@pytest.mark.asyncio
async def test_model_turn_processes_audio_after_a_thought_part():
    live = FakeLiveAPI()
    service = live.service()
    pipeline = LivePipeline(service)
    async with pipeline.running():
        await live.connected()
        thought = Part(thought=True, text="Thinking...")
        audio = Part(
            inline_data=Blob(data=b"\0\0" * 2400, mime_type="audio/pcm;rate=24000")
        )
        live.session.deliver(
            LiveServerMessage(
                server_content=LiveServerContent(
                    model_turn=Content(parts=[thought, audio])
                )
            )
        )
        await wait_until(
            lambda: pipeline.downstream.count(TTSAudioRawFrame) == 1,
            "audio frame from the second part",
        )

    assert pipeline.downstream.count(LLMThoughtStartFrame) == 1
    assert pipeline.downstream.count(TTSAudioRawFrame) == 1
