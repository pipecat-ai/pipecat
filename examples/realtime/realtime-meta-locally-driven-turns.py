#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Meta Muse Realtime Voice with locally-driven turn detection.

By default Muse Realtime Voice drives the conversation with its own
server-side turn detection (see `realtime-meta-responses-delegation.py`). This
variant switches it to push-to-talk endpointing
(``turn_detection="manual_endpointing"``) and instead drives turn boundaries
locally with ``SileroVADAnalyzer`` wired into the user aggregator. This is the
path to take if you want a turn analyzer like ``LocalSmartTurnV3`` to decide
when the user is done speaking, or if you need ``UserStartedSpeakingFrame`` /
``UserStoppedSpeakingFrame`` to fire from the same source as
``InterruptionFrame``.

Caveat: locally-generated turn boundaries are a heuristic and may not match
the provider's actual server-side turn decisions. Prefer server-emitted turn
frames (i.e. the base `realtime-meta-responses-delegation.py` example) unless
you have a specific reason to drive turn detection locally.
"""

import os
from datetime import datetime

from dotenv import load_dotenv
from loguru import logger

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import LLMRunFrame
from pipecat.observers.loggers.transcription_log_observer import TranscriptionLogObserver
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    AssistantTurnStoppedMessage,
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
    UserTurnMessageAddedMessage,
)
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.meta.realtime.llm import MetaRealtimeLLMService
from pipecat.transports.base_transport import BaseTransport
from pipecat.workers.runner import WorkerRunner

load_dotenv(override=True)

# The voice model only needs to know how to converse. Which requests it
# delegates comes from the delegation instructions, which the server writes
# from the tools' names and descriptions; task knowledge, tools and business
# rules belong to the backend prompt.
FRONTEND_INSTRUCTIONS = """## Role and speaking style
You are a friendly, concise voice assistant. Speak naturally, in one or two
sentences at a time, and let the user finish before responding.

## Delegation
While delegated work runs, keep the conversation going and relay the result
once it arrives; ignore results the conversation has already moved past.

## Interruptions
Stop speaking when the user interrupts and listen to the new request. If the
user changes an earlier detail, use their latest correction."""

BACKEND_INSTRUCTIONS = """You are helping an assistant during a live voice
conversation. The request may contain transcription errors; use the most
likely intent. Use the available tools to answer questions about the weather
and restaurants. Return the verified result in concise, conversational plain
text — no Markdown, no raw JSON — and never claim an action completed without
a tool result confirming it.

The assistant has already acknowledged the request out loud, so don't
acknowledge it again: start anything meant for the user with its substance,
the result or the question you need answered."""


async def get_current_weather(params: FunctionCallParams, location: str, format: str):
    """Get the current weather.

    Args:
        location: The city and state, e.g. "San Francisco, CA".
        format: The temperature unit to use. Must be either "celsius" or "fahrenheit". Infer this from the user's location.
    """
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

    llm = MetaRealtimeLLMService(
        api_key=os.environ["META_API_KEY"],
        settings=MetaRealtimeLLMService.Settings(system_instruction=FRONTEND_INSTRUCTIONS),
        # Delegation buys the conversation a heavier model than a voice one can
        # be: the backend thinks and calls tools while the voice model keeps
        # talking, so its latency is spent off the critical path.
        delegation=MetaRealtimeLLMService.ResponsesDelegation(
            model="muse-spark-1.3",
            instructions=BACKEND_INSTRUCTIONS,
            reasoning_effort="low",
        ),
        # Pipecat ends each turn: the service commits the user's audio and
        # asks for the reply when the user aggregator's turn strategies end it.
        turn_detection="manual_endpointing",
    )

    # The context's tools are the backend model's tools; their handlers run
    # here. The trailing developer message seeds the session so the model
    # speaks first.
    context = LLMContext(
        [{"role": "developer", "content": "Greet the user and ask how you can help."}],
        [get_current_weather, get_restaurant_recommendation],
    )

    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        # Drive turn detection locally via SileroVAD wired into the user
        # aggregator. Realtime-service mode is auto-detected and (by default)
        # drops the transcript wait on turn-end, so local VAD can drive turn
        # boundaries on the latency critical path.
        user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer()),
    )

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
