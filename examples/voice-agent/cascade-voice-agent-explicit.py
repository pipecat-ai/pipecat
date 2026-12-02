#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The bot of ``cascade-voice-agent.py``, written without CascadeVoiceAgent.

Every default the agent chooses with the recommended profile is written out
here, with a comment saying where it comes from. Start from this file to
change something the agent doesn't take as an argument.

Requirements:

- CARTESIA_API_KEY
- OPENAI_API_KEY
- Optional: krisp_audio and KRISP_VIVA_FILTER_MODEL_PATH, for noise reduction
"""

import os

from dotenv import load_dotenv
from loguru import logger

from pipecat.audio.filters.krisp_viva_availability import krisp_viva_filter_if_available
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
from pipecat.services.cartesia.stt import CartesiaSTTService
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.transports.base_transport import BaseTransport
from pipecat.turns.user_turn_strategies import (
    FilterIncompleteUserTurnStrategies,
    MergeMode,
    UserTurnStrategiesParams,
)
from pipecat.workers.runner import WorkerRunner

load_dotenv(override=True)


async def get_current_weather(params: FunctionCallParams, location: str):
    """Get the current weather in a place.

    Args:
        location: The city, e.g. "Lisbon".
    """
    await params.result_callback({"location": location, "conditions": "sunny", "celsius": 24})


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    logger.info("Starting bot")

    # Noise filter: Krisp when it's installed and has a model file, unless the
    # transport params already set an input filter.
    if transport.input().audio_in_filter is None:
        transport.input().audio_in_filter = krisp_viva_filter_if_available()

    stt = CartesiaSTTService(api_key=os.environ["CARTESIA_API_KEY"])

    # instructions=: the agent adds them to the LLM's system instruction.
    llm = OpenAILLMService(
        api_key=os.environ["OPENAI_API_KEY"],
        settings=OpenAILLMService.Settings(
            system_instruction="You are a helpful assistant in a voice conversation. Your responses will be spoken aloud, so avoid emojis, bullet points, or other formatting that can't be spoken. Respond to what the user said in a creative, helpful, and brief way.",
        ),
    )

    tts = CartesiaTTSService(
        api_key=os.environ["CARTESIA_API_KEY"],
        settings=CartesiaTTSService.Settings(voice="86e30c1d-714b-4074-a1f2-1cb6b552fb49"),
    )

    # tools=: direct functions in the context's tools, registered with the
    # LLM automatically.
    context = LLMContext(tools=[get_current_weather])

    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            # VAD: the aggregator's default when none is given; written out here.
            vad_analyzer=SileroVADAnalyzer(),
            # Turn detection: smart turn, with incomplete user turns filtered.
            user_turn_strategies=FilterIncompleteUserTurnStrategies(),
            # An STT service with its own turn detection keeps it, with the
            # incomplete-turn filter added to it.
            user_turn_strategies_params=UserTurnStrategiesParams(
                start_merge_mode=MergeMode.EXTEND, stop_merge_mode=MergeMode.EXTEND
            ),
        ),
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
        # End the call when a service stops working, instead of going silent.
        processor_unusable_policy=ProcessorUnusablePolicy.END,
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
    )

    # greeting=: an instruction for the LLM's first reply when the client connects.
    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        context.add_message(
            {"role": "developer", "content": "Please introduce yourself to the user."}
        )
        await worker.queue_frame(LLMRunFrame())

    # The agent ends when the client disconnects.
    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        await worker.cancel(reason="client disconnected")

    runner = WorkerRunner(
        handle_sigint=runner_args.handle_sigint, handle_sigterm=runner_args.handle_sigterm
    )
    await runner.add_workers(worker)
    await runner.run()


async def bot(runner_args: RunnerArguments):
    """Main bot entry point compatible with Pipecat Cloud."""
    # Audio in and out on every transport: create_transport's default.
    transport = await create_transport(runner_args)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
