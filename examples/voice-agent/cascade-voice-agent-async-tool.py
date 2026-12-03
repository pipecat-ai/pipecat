#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A CascadeVoiceAgent with a slow tool that runs in the background.

The weather lookup takes about fifteen seconds and doesn't hold the
conversation: it is asynchronous (``cancel_on_interruption=False``), so the
LLM keeps talking and gives the result when it arrives. With an asynchronous
tool, the agent adds a wait reassurance, so the bot says it's still working
instead of going quiet.

Try: "what's the weather in San Francisco?", then wait.

Requirements:

- DEEPGRAM_API_KEY
- CARTESIA_API_KEY
- OPENAI_API_KEY
"""

import asyncio
import os

from dotenv import load_dotenv

from pipecat.agents import CascadeServices, CascadeVoiceAgent, FirstTurn
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.workers.runner import WorkerRunner

load_dotenv(override=True)


async def bot(runner_args: RunnerArguments):
    """Main bot entry point compatible with Pipecat Cloud."""
    transport = await create_transport(runner_args)

    agent = CascadeVoiceAgent(
        transport=transport,
        services=CascadeServices(
            stt=DeepgramSTTService(api_key=os.environ["DEEPGRAM_API_KEY"]),
            llm=OpenAILLMService(api_key=os.environ["OPENAI_API_KEY"]),
            tts=CartesiaTTSService(
                api_key=os.environ["CARTESIA_API_KEY"],
                settings=CartesiaTTSService.Settings(voice="86e30c1d-714b-4074-a1f2-1cb6b552fb49"),
            ),
        ),
        system_instruction="You are a helpful assistant in a voice conversation. Your responses will be spoken aloud, so avoid emojis, bullet points, or other formatting that can't be spoken. Keep answers brief.",
        first_turn=FirstTurn.llm("Please introduce yourself to the user."),
    )

    @agent.tool(cancel_on_interruption=False)
    async def get_current_weather(params: FunctionCallParams, location: str):
        """Get the current weather in a place. Takes about fifteen seconds.

        Args:
            location: The city, e.g. "San Francisco".
        """
        await asyncio.sleep(15)
        await params.result_callback(
            {"location": location, "conditions": "sunny", "fahrenheit": 75}
        )

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(agent)
    await runner.run()


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
