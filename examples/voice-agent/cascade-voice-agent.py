#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A voice bot built with CascadeVoiceAgent.

The agent builds the STT → LLM → TTS pipeline and chooses the recommended
defaults: Silero VAD, smart turn with incomplete user turns filtered, Krisp
noise reduction when it's installed, and ending the call when a service
stops working. It logs each choice and its reason when it starts.

Requirements:

- CARTESIA_API_KEY
- OPENAI_API_KEY
- Optional: krisp_audio and KRISP_VIVA_FILTER_MODEL_PATH, for noise reduction
"""

import os

from dotenv import load_dotenv
from loguru import logger

from pipecat.agents import CascadeVoiceAgent
from pipecat.frames.frames import LLMRunFrame
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.cartesia.stt import CartesiaSTTService
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.transports.base_transport import BaseTransport
from pipecat.workers.runner import WorkerRunner

load_dotenv(override=True)


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    logger.info("Starting bot")

    agent = CascadeVoiceAgent(
        transport=transport,
        stt=CartesiaSTTService(api_key=os.environ["CARTESIA_API_KEY"]),
        llm=OpenAILLMService(
            api_key=os.environ["OPENAI_API_KEY"],
            settings=OpenAILLMService.Settings(
                system_instruction="You are a helpful assistant in a voice conversation. Your responses will be spoken aloud, so avoid emojis, bullet points, or other formatting that can't be spoken. Respond to what the user said in a creative, helpful, and brief way.",
            ),
        ),
        tts=CartesiaTTSService(
            api_key=os.environ["CARTESIA_API_KEY"],
            settings=CartesiaTTSService.Settings(voice="86e30c1d-714b-4074-a1f2-1cb6b552fb49"),
        ),
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
    )

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("Client connected")
        agent.context.add_message(
            {"role": "developer", "content": "Please introduce yourself to the user."}
        )
        await agent.queue_frames([LLMRunFrame()])

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(agent)
    await runner.run()


async def bot(runner_args: RunnerArguments):
    """Main bot entry point compatible with Pipecat Cloud."""
    transport = await create_transport(runner_args)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
