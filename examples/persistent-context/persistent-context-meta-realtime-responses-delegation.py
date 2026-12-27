#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Meta Muse Realtime Voice with Responses delegation and a persisted context.

The conversation recorded in the ``LLMContext`` can be saved to a file and
loaded back with tools the backend model calls. Loading opens a new Muse
Realtime Voice session with the restored conversation as its history, since a
session only takes history when it opens.
"""

import asyncio
import glob
import json
import os
from datetime import datetime

from dotenv import load_dotenv
from loguru import logger

from pipecat.frames.frames import LLMRunFrame
from pipecat.observers.loggers.transcription_log_observer import TranscriptionLogObserver
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.meta.realtime.llm import MetaRealtimeLLMService
from pipecat.transports.base_transport import BaseTransport
from pipecat.workers.runner import WorkerRunner

load_dotenv(override=True)

BASE_FILENAME = "/tmp/pipecat_conversation_"

# Which requests the voice model delegates comes from the delegation
# instructions, which the server writes from the tools' names and descriptions.
FRONTEND_INSTRUCTIONS = """## Role and speaking style
You are a friendly, concise voice assistant. Speak naturally, in one or two
sentences at a time, and let the user finish before responding.

## Delegation
While delegated work runs, keep the conversation going and relay the result
once it arrives; ignore results the conversation has already moved past.

## Interruptions
Stop speaking when the user interrupts and listen to the new request."""

BACKEND_INSTRUCTIONS = """You are helping an assistant during a live voice
conversation. The request may contain transcription errors; use the most
likely intent. Use the available tools to answer questions about the weather
and to save, list and load conversations. Return the verified result in
concise, conversational plain text — no Markdown, no raw JSON.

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


async def get_saved_conversation_filenames(params: FunctionCallParams):
    """Get a list of saved conversation histories. Returns a list of filenames. Each filename includes a date and timestamp. Each file is conversation history that can be loaded into this session."""
    matching_files = glob.glob(f"{BASE_FILENAME}*.json")
    logger.debug(f"matching files: {matching_files}")
    await params.result_callback({"filenames": matching_files})


async def save_conversation(params: FunctionCallParams):
    """Save the current conversation. Use this function to persist the current conversation to external storage."""
    timestamp = datetime.now().strftime("%Y-%m-%d_%H:%M:%S")
    filename = f"{BASE_FILENAME}{timestamp}.json"
    # The context holds the conversation as recorded from the session's
    # transcripts, plus the backend's tool calls. Its last message is the
    # user's request to save, which a restored conversation shouldn't act on.
    messages = params.context.get_messages()[:-1]
    logger.debug(f"writing conversation to {filename}\n{json.dumps(messages, indent=4)}")
    try:
        with open(filename, "w") as file:
            json.dump(messages, file, indent=2)
        await params.result_callback({"success": True, "filename": filename})
    except Exception as e:
        await params.result_callback({"success": False, "error": str(e)})


async def load_conversation(params: FunctionCallParams, filename: str):
    """Load a conversation history. Use this function to load a conversation history into the current session.

    Args:
        filename: The filename of the conversation history to load.
    """

    async def _reset():
        logger.debug(f"loading conversation from {filename}")
        try:
            with open(filename) as file:
                params.context.set_messages(json.load(file))
            # A trailing developer message has the bot speak first in the new session.
            params.context.add_message(
                {
                    "role": "developer",
                    "content": "The saved conversation above has just been restored. Briefly "
                    "tell the user it's loaded and that you're ready to continue.",
                }
            )
            assert isinstance(params.llm, MetaRealtimeLLMService)
            # The new session takes the restored context as its history. The
            # result of this tool call is deliberately not reported: the call
            # belonged to the session that just ended.
            await params.llm.reset_conversation()
        except Exception as e:
            await params.result_callback({"success": False, "error": str(e)})

    asyncio.create_task(_reset())


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    logger.info("Starting bot")

    llm = MetaRealtimeLLMService(
        api_key=os.environ["META_API_KEY"],
        settings=MetaRealtimeLLMService.Settings(system_instruction=FRONTEND_INSTRUCTIONS),
        delegation=MetaRealtimeLLMService.ResponsesDelegation(
            model="muse-spark-1.3",
            instructions=BACKEND_INSTRUCTIONS,
            reasoning_effort="low",
        ),
    )

    context = LLMContext(
        [{"role": "developer", "content": "Greet the user and ask how you can help."}],
        [
            get_current_weather,
            save_conversation,
            get_saved_conversation_filenames,
            load_conversation,
        ],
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

    await runner.run()


async def bot(runner_args: RunnerArguments):
    """Main bot entry point compatible with Pipecat Cloud."""
    transport = await create_transport(runner_args)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
