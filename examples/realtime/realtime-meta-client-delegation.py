#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Meta Muse Realtime Voice with client delegation to an Anthropic backend.

The voice model handles the spoken conversation and hands work that needs
tools or careful reasoning to a ``BackendLLMWorker`` running Claude, with its
own context and tools. What the backend says is returned to the voice model to
relay to the user.
"""

import os
from datetime import datetime

from dotenv import load_dotenv
from loguru import logger

from pipecat.frames.frames import LLMRunFrame
from pipecat.observers.loggers.transcription_log_observer import TranscriptionLogObserver
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    AssistantTurnStoppedMessage,
    LLMContextAggregatorPair,
    UserTurnMessageAddedMessage,
)
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.anthropic.llm import AnthropicLLMService
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.meta.realtime.llm import MetaRealtimeLLMService
from pipecat.transports.base_transport import BaseTransport
from pipecat.workers.llm import BackendLLMWorker
from pipecat.workers.runner import WorkerRunner

load_dotenv(override=True)

# The voice model only needs to know how to converse. Which requests it
# delegates comes from the delegation instructions below; task knowledge,
# tools and business rules belong to the backend prompt.
FRONTEND_INSTRUCTIONS = """## Role and speaking style
You are a friendly, concise voice assistant. Speak naturally, in one or two
sentences at a time, and let the user finish before responding.

## Delegation
The backend reads the conversation, so hand off as soon as you know the
request is for it. While the delegated work runs, keep the conversation going
and relay the result once it arrives; ignore results the conversation has
already moved past.

## Interruptions
Stop speaking when the user interrupts and listen to the new request. If the
user changes an earlier detail, use their latest correction."""

# What the backend can do, in the format the API documents, so the voice model
# hands those requests over and answers the rest itself. Meta's server can't
# see the backend's tools, so keep this in step with them.
DELEGATION_INSTRUCTIONS = """## Delegated Backend Capabilities

The backend can use these tools:
- `get_current_weather`: Get the current weather.
- `get_restaurant_recommendation`: Get a restaurant recommendation."""

# The backend sees the voice conversation as labelled transcript text; its
# own replies are the only assistant messages in its context.
BACKEND_INSTRUCTIONS = """You are the backend of a voice assistant. Each message you receive
is the recent voice conversation between the user and the assistant, as a
transcript. Work out what is being asked from it and answer that. The
transcript may contain transcription errors; use the most likely intent.

Use the available tools to answer questions about the weather and
restaurants. Never claim an action completed without a tool result
confirming it.

The assistant has already acknowledged the request out loud, so don't
acknowledge it again: start anything meant for the user with its substance,
the result or the question you need answered."""


async def get_current_weather(params: FunctionCallParams, location: str, format: str):
    """Get the current weather.

    Args:
        location: The city and state, e.g. "San Francisco, CA".
        format: The temperature unit to use. Must be either "celsius" or "fahrenheit". Infer this from the user's location.
    """
    # Uncomment to exercise longer-running backend work.
    # import asyncio
    # await asyncio.sleep(6)
    temperature = 75 if format == "fahrenheit" else 24
    await params.result_callback(
        {
            "conditions": "nice",
            "temperature": temperature,
            "format": format,
            "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        }
    )


async def get_restaurant_recommendation(params: FunctionCallParams, location: str):
    """Get a restaurant recommendation.

    Args:
        location: The city and state, e.g. "San Francisco, CA".
    """
    await params.result_callback({"name": "The Golden Dragon"})


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    logger.info("Starting bot")

    # The backend: any LLM service, with its own context and tools. The voice
    # service registers it with the runner as a child of the pipeline worker.
    backend = BackendLLMWorker(
        # Reasoning summaries reach the voice model as silent instructions.
        llm=AnthropicLLMService(
            api_key=os.environ["ANTHROPIC_API_KEY"],
            settings=AnthropicLLMService.Settings(
                system_instruction=BACKEND_INSTRUCTIONS,
                thinking=AnthropicLLMService.ThinkingConfig(type="adaptive", display="summarized"),
            ),
        ),
        context=LLMContext(tools=[get_current_weather, get_restaurant_recommendation]),
    )

    llm = MetaRealtimeLLMService(
        api_key=os.environ["META_API_KEY"],
        settings=MetaRealtimeLLMService.Settings(
            system_instruction=FRONTEND_INSTRUCTIONS,
            delegation_instructions=DELEGATION_INSTRUCTIONS,
        ),
        delegation=MetaRealtimeLLMService.ClientDelegation(backend=backend),
    )

    # The voice model's own context: no tools here, they belong to the backend.
    context = LLMContext(
        # A trailing developer message asks the model to open the conversation.
        # Comment it out to have the bot wait for the user to speak first.
        [{"role": "developer", "content": "Greet the user and ask how you can help."}],
    )

    # Muse Realtime Voice detects the user's turns and handles being
    # interrupted itself, so the pipeline needs no VAD analyzer.
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(context)

    pipeline = Pipeline(
        [
            transport.input(),  # Transport user input
            user_aggregator,
            llm,  # LLM
            transport.output(),  # Transport bot output
            assistant_aggregator,
        ]
    )

    worker = PipelineWorker(
        pipeline,
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
        observers=[TranscriptionLogObserver()],
        processor_unusable_policy=ProcessorUnusablePolicy.END,
    )

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)

    await runner.add_workers(worker)

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("Client connected")
        # Start the session from the context.
        await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Client disconnected")
        await runner.cancel()

    @llm.event_handler("on_delegation_created")
    async def on_delegation_created(llm, delegation):
        logger.info(f"Delegated to the backend: {delegation.delegation_id}")

    @backend.assistant_aggregator.event_handler("on_assistant_turn_stopped")
    async def on_backend_turn_stopped(aggregator, message: AssistantTurnStoppedMessage):
        logger.info(f"Backend wrote: {message.content}")

    @user_aggregator.event_handler("on_user_turn_message_added")
    async def on_user_turn_message_added(aggregator, message: UserTurnMessageAddedMessage):
        logger.info(f"Transcript: user: {message.content}")

    @assistant_aggregator.event_handler("on_assistant_turn_stopped")
    async def on_assistant_turn_stopped(aggregator, message: AssistantTurnStoppedMessage):
        logger.info(f"Transcript: assistant: {message.content}")

    await runner.run()


async def bot(runner_args: RunnerArguments):
    """Main bot entry point compatible with Pipecat Cloud."""
    transport = await create_transport(runner_args)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
