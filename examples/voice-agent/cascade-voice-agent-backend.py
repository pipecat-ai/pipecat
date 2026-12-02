#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A CascadeVoiceAgent whose LLM hands slow work to a backend.

The frontend LLM keeps the conversation going and has no tools of its own;
``LLMWithBackend`` gives it a ``delegate`` tool and runs the backend, which
has the tools, as a worker of its own. The agent adds what a backend needs:
a wait reassurance on the frontend, so the bot says something while the
backend works, and RTVI reports of the backend's function calls instead of
the ``delegate`` call. It logs each choice and its reason when it starts.

Try: "what's the weather in Lisbon?", then keep talking while it looks.

Requirements:

- CARTESIA_API_KEY
- OPENAI_API_KEY
"""

import asyncio
import os

from dotenv import load_dotenv
from loguru import logger

from pipecat.adapters.llm.schemas.direct_function import tool_options
from pipecat.agents import CascadeVoiceAgent
from pipecat.frames.frames import LLMRunFrame
from pipecat.pipeline.llm_with_backend import LLMWithBackend
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.cartesia.stt import CartesiaSTTService
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.transports.base_transport import BaseTransport
from pipecat.workers.llm import BackendLLMWorker
from pipecat.workers.runner import WorkerRunner

load_dotenv(override=True)

FRONTEND_INSTRUCTIONS = """You are a helpful assistant in a voice conversation. Your
responses will be spoken aloud, so avoid emojis, bullet points, or other formatting
that can't be spoken. Keep answers brief. You have a backend that can look up the
current weather anywhere."""

BACKEND_INSTRUCTIONS = """You look up the current weather with your tools and report
it in one or two plain sentences."""


@tool_options(cancel_on_interruption=False)
async def get_current_weather(params: FunctionCallParams, location: str):
    """Get the current weather in a place. Takes a few seconds.

    Args:
        location: The city, e.g. "Lisbon".
    """
    await asyncio.sleep(5)
    await params.result_callback({"location": location, "conditions": "sunny", "celsius": 24})


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    logger.info("Starting bot")

    agent = CascadeVoiceAgent(
        transport=transport,
        stt=CartesiaSTTService(api_key=os.environ["CARTESIA_API_KEY"]),
        llm=LLMWithBackend(
            frontend=OpenAILLMService(
                api_key=os.environ["OPENAI_API_KEY"],
                settings=OpenAILLMService.Settings(system_instruction=FRONTEND_INSTRUCTIONS),
            ),
            backend=BackendLLMWorker(
                llm=OpenAILLMService(
                    api_key=os.environ["OPENAI_API_KEY"],
                    settings=OpenAILLMService.Settings(system_instruction=BACKEND_INSTRUCTIONS),
                ),
                context=LLMContext(tools=[get_current_weather]),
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
            {"role": "developer", "content": "Greet the user and ask how you can help."}
        )
        await agent.queue_frame(LLMRunFrame())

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
