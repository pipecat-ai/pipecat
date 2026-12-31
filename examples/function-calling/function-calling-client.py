#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Function calling with a function the client runs.

The bot's LLM can ask for the local time on the user's device, which only the
client knows. ``register_client_function()`` sends the call to the client as
RTVI ``llm-function-call-in-progress`` and waits for the client to answer with
``llm-function-call-result``. A client that never answers lets the call time
out after 5 seconds, and the bot goes on without the time.

The bot needs a client that runs ``get_local_time``. The prebuilt UI doesn't,
so with it every call times out. The release evals play that client
(``evals/release/scenarios/scripted/client_function_call.yaml``): one scenario
answers the call, and the other leaves it unanswered.
"""

import os

from dotenv import load_dotenv
from loguru import logger

from pipecat.adapters.schemas.function_schema import FunctionSchema
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.openai.stt import OpenAIRealtimeSTTService
from pipecat.services.openai.tts import OpenAIRealtimeTTSService
from pipecat.transports.base_transport import BaseTransport
from pipecat.workers.runner import WorkerRunner

load_dotenv(override=True)


# The client runs this function, so the bot has only its schema.
get_local_time = FunctionSchema(
    name="get_local_time",
    description="Get the current local time and time zone on the user's device.",
    properties={},
    required=[],
)


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    logger.info("Starting bot")

    stt = OpenAIRealtimeSTTService(api_key=os.environ["OPENAI_API_KEY"])

    tts = OpenAIRealtimeTTSService(
        api_key=os.environ["OPENAI_API_KEY"],
        settings=OpenAIRealtimeTTSService.Settings(
            instructions="Please speak clearly and at a moderate pace.",
            voice="ballad",
        ),
    )

    llm = OpenAILLMService(
        api_key=os.environ["OPENAI_API_KEY"],
        settings=OpenAILLMService.Settings(
            system_instruction="You are a helpful assistant in a voice conversation. Your responses will be spoken aloud, so avoid emojis, bullet points, or other formatting that can't be spoken. Respond to what the user said in a creative, helpful, and brief way. When the user asks about the time, call get_local_time rather than guessing.",
        ),
    )

    # The client answers each call; without an answer within 5 seconds the call
    # is cancelled and the LLM runs on without the time.
    llm.register_client_function("get_local_time", timeout_secs=5)

    context = LLMContext(tools=[get_local_time])
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer()),
    )

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            user_aggregator,
            llm,
            tts,
            transport.output(),
            assistant_aggregator,
        ]
    )

    worker = PipelineWorker(
        pipeline,
        processor_unusable_policy=ProcessorUnusablePolicy.END,
    )

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)

    await runner.add_workers(worker)

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("Client connected")
        # Kick off the conversation.
        context.add_message(
            {"role": "developer", "content": "Please introduce yourself to the user."}
        )
        await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Client disconnected")
        await runner.cancel()

    await runner.run()


async def bot(runner_args: RunnerArguments):
    """Main bot entry point compatible with Pipecat Cloud."""
    transport = await create_transport(runner_args)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
