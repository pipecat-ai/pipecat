#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A VoiceAgent that records the call, keeps a transcript and can hang up.

Three features are turned on:

- ``recording``: the agent passes the call's audio, both sides mixed, to
  ``on_recording`` when the call ends.
- ``transcript``: the agent passes each line, user and bot, to
  ``on_transcript``.
- ``end_call``: a tool the LLM calls to hang up once the user says goodbye.

The event handlers here save each call to ``recordings/<call>.wav`` and
``recordings/<call>.txt``.

Try: "what's the capital of France?", then "that's all, goodbye".

Requirements:

- DEEPGRAM_API_KEY
- CARTESIA_API_KEY
- OPENAI_API_KEY
"""

import asyncio
import datetime
import os
import wave

from dotenv import load_dotenv
from loguru import logger

from pipecat.agents import (
    CascadeServices,
    EndCall,
    Features,
    FirstTurn,
    TranscriptMessage,
    VoiceAgent,
)
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.workers.runner import WorkerRunner

load_dotenv(override=True)

RECORDINGS_DIR = "recordings"


def append_line(path: str, line: str):
    """Append a line to a text file."""
    with open(path, "a", encoding="utf-8") as f:
        f.write(line)


def write_wav(path: str, audio: bytes, sample_rate: int, num_channels: int):
    """Save 16-bit audio to a WAV file."""
    with wave.open(path, "wb") as wf:
        wf.setsampwidth(2)
        wf.setnchannels(num_channels)
        wf.setframerate(sample_rate)
        wf.writeframes(audio)


async def bot(runner_args: RunnerArguments):
    """Main bot entry point compatible with Pipecat Cloud."""
    transport = await create_transport(runner_args)

    # Unique per call, so calls running at the same time don't share files.
    os.makedirs(RECORDINGS_DIR, exist_ok=True)
    call = os.path.join(RECORDINGS_DIR, datetime.datetime.now().strftime("call_%Y%m%d_%H%M%S_%f"))

    agent = VoiceAgent(
        transport=transport,
        services=CascadeServices(
            stt=DeepgramSTTService(api_key=os.environ["DEEPGRAM_API_KEY"]),
            llm=OpenAILLMService(api_key=os.environ["OPENAI_API_KEY"]),
            tts=CartesiaTTSService(
                api_key=os.environ["CARTESIA_API_KEY"],
                settings=CartesiaTTSService.Settings(voice="86e30c1d-714b-4074-a1f2-1cb6b552fb49"),
            ),
        ),
        system_instruction="You are a helpful assistant in a voice conversation. Your responses will be spoken aloud, so avoid emojis, bullet points, or other formatting that can't be spoken. Keep answers brief. When the user is done, say goodbye and end the call.",
        first_turn=FirstTurn.llm("Please introduce yourself to the user."),
        features=Features(
            recording=True,
            transcript=True,
            end_call=EndCall(),
        ),
    )

    @agent.event_handler("on_transcript")
    async def on_transcript(agent: VoiceAgent, message: TranscriptMessage):
        line = f"{message.timestamp} {message.role}: {message.content}\n"
        await asyncio.to_thread(append_line, f"{call}.txt", line)

    @agent.event_handler("on_recording")
    async def on_recording(agent: VoiceAgent, audio: bytes, sample_rate: int, num_channels: int):
        await asyncio.to_thread(write_wav, f"{call}.wav", audio, sample_rate, num_channels)
        logger.info(f"Recording saved to {call}.wav")

    @agent.event_handler("on_client_disconnected")
    async def on_client_disconnected(agent: VoiceAgent, client):
        logger.info("Call ended")

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(agent)
    await runner.run()


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
