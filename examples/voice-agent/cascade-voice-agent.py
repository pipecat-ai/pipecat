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

Try: "what's the weather in Lisbon?"

Requirements:

- DEEPGRAM_API_KEY
- CARTESIA_API_KEY
- OPENAI_API_KEY
- Optional: krisp_audio and KRISP_VIVA_FILTER_MODEL_PATH, for noise reduction
"""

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


async def get_current_weather(params: FunctionCallParams, location: str):
    """Get the current weather in a place.

    Args:
        location: The city, e.g. "Lisbon".
    """
    await params.result_callback({"location": location, "conditions": "sunny", "celsius": 24})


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
        system_instruction="You are a helpful assistant in a voice conversation. Your responses will be spoken aloud, so avoid emojis, bullet points, or other formatting that can't be spoken. Respond to what the user said in a creative, helpful, and brief way.",
        first_turn=FirstTurn.llm("Please introduce yourself to the user."),
        tools=[get_current_weather],
    )

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(agent)
    await runner.run()


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
