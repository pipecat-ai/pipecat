#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A VoiceAgent that records the call, keeps a transcript and can hang up.

Three features are turned on:

- ``recording``: both sides of the call, saved to ``recordings/<call>.wav``.
- ``transcript``: every line, user and bot, saved to ``recordings/<call>.txt``
  and passed to ``on_transcript``.
- ``end_call``: a tool the LLM calls to hang up once the user says goodbye.

The agent's events report what happens; here they're logged.

Try: "what's the capital of France?", then "that's all, goodbye".

Requirements:

- DEEPGRAM_API_KEY
- CARTESIA_API_KEY
- OPENAI_API_KEY
"""

import os

from dotenv import load_dotenv
from loguru import logger

from pipecat.agents import (
    CascadeServices,
    EndCall,
    Features,
    FirstTurn,
    Recording,
    Transcript,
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


async def bot(runner_args: RunnerArguments):
    """Main bot entry point compatible with Pipecat Cloud."""
    transport = await create_transport(runner_args)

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
            recording=Recording(save_to="recordings"),
            transcript=Transcript(save_to="recordings"),
            end_call=EndCall(),
        ),
    )

    @agent.event_handler("on_transcript")
    async def on_transcript(agent: VoiceAgent, message: TranscriptMessage):
        logger.info(f"{message.role}: {message.content}")

    @agent.event_handler("on_client_disconnected")
    async def on_client_disconnected(agent: VoiceAgent, client):
        logger.info("Call ended")

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(agent)
    await runner.run()


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
