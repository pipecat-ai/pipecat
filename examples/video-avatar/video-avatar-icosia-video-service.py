#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Example Pipecat bot using ICOSIA (ICO-1) real-time avatar video service.

Required environment variables:
- ``ICOSIA_API_KEY``: ICOSIA API key (https://console.icosia.ai/platform/keys)
- ``ICOSIA_AVATAR_ID``: Optional avatar ID (defaults to first ready avatar)
- ``DEEPGRAM_API_KEY``: Deepgram STT API key
- ``CARTESIA_API_KEY``: Cartesia TTS API key
- ``GOOGLE_API_KEY``: Google Gemini LLM API key

Optional LiveKit media output environment variables (to receive avatar video
and audio frames back into the Pipecat pipeline):
- ``LIVEKIT_URL``: LiveKit server URL (``wss://...``)
- ``LIVEKIT_API_KEY``: LiveKit API key
- ``LIVEKIT_API_SECRET``: LiveKit API secret
- ``LIVEKIT_ROOM_NAME``: LiveKit room name (defaults to ``icosia-avatar``)
"""

import os

import aiohttp
from dotenv import load_dotenv
from loguru import logger

from pipecat.evals.transport import EvalTransportParams
from pipecat.frames.frames import LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.google.llm import GoogleLLMService
from pipecat.services.icosia import (
    IcosiaLiveKitConfig,
    IcosiaSessionParams,
    IcosiaVideoService,
)
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.transports.daily.transport import DailyParams, DailyTransport
from pipecat.transports.livekit.transport import LiveKitParams
from pipecat.workers.runner import WorkerRunner

load_dotenv(override=True)

# Defer transport parameter creation until the transport type is selected at runtime.
transport_params = {
    "eval": lambda: EvalTransportParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
    ),
    "daily": lambda: DailyParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
        video_out_enabled=True,
        video_out_is_live=True,
        video_out_width=1280,
        video_out_height=720,
        video_out_bitrate=2_000_000,
    ),
    "livekit": lambda: LiveKitParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
        video_out_enabled=True,
        video_out_is_live=True,
        video_out_width=1280,
        video_out_height=720,
    ),
    "webrtc": lambda: TransportParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
        video_out_enabled=True,
        video_out_is_live=True,
        video_out_width=1280,
        video_out_height=720,
    ),
}


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    """Run the conversational bot pipeline with ICOSIA avatar output."""
    logger.info("Starting ICOSIA avatar bot")
    async with aiohttp.ClientSession() as session:
        stt = DeepgramSTTService(api_key=os.environ["DEEPGRAM_API_KEY"])

        tts = CartesiaTTSService(
            api_key=os.environ["CARTESIA_API_KEY"],
            settings=CartesiaTTSService.Settings(
                voice="00967b2f-88a6-4a31-8153-110a92134b9f",
            ),
        )

        llm = GoogleLLMService(
            api_key=os.environ["GOOGLE_API_KEY"],
            settings=GoogleLLMService.Settings(
                system_instruction=(
                    "You are a helpful assistant. Your output will be spoken aloud, so "
                    "avoid special characters that can't easily be spoken, such as emojis "
                    "or bullet points. Be succinct and respond to what the user said in a "
                    "creative and helpful way."
                ),
            ),
        )

        livekit_config = None
        if (
            os.getenv("LIVEKIT_URL")
            and os.getenv("LIVEKIT_API_KEY")
            and os.getenv("LIVEKIT_API_SECRET")
        ):
            livekit_config = IcosiaLiveKitConfig(
                url=os.environ["LIVEKIT_URL"],
                room_name=os.getenv("LIVEKIT_ROOM_NAME", "icosia-avatar"),
                api_key=os.environ["LIVEKIT_API_KEY"],
                api_secret=os.environ["LIVEKIT_API_SECRET"],
            )

        icosia = IcosiaVideoService(
            api_key=os.environ["ICOSIA_API_KEY"],
            session=session,
            session_params=IcosiaSessionParams(
                avatar_id=os.getenv("ICOSIA_AVATAR_ID") or None,
                quality="720p",
                aspect_ratio="16:9",
                livekit_config=livekit_config,
            ),
        )

        context = LLMContext()
        user_aggregator, assistant_aggregator = LLMContextAggregatorPair(context)

        pipeline = Pipeline(
            [
                transport.input(),  # Transport user input
                stt,  # STT
                user_aggregator,  # User responses
                llm,  # LLM
                tts,  # TTS
                icosia,  # ICOSIA real-time avatar
                transport.output(),  # Transport bot output
                assistant_aggregator,  # Assistant spoken responses
            ]
        )

        worker = PipelineWorker(
            pipeline,
            idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
            processor_unusable_policy=ProcessorUnusablePolicy.END,
        )

        runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
        await runner.add_workers(worker)

        @transport.event_handler("on_client_connected")
        async def on_client_connected(transport, client):
            logger.info("Client connected")
            if isinstance(transport, DailyTransport):
                await transport.update_publishing(
                    publishing_settings={
                        "camera": {
                            "sendSettings": {
                                "allowAdaptiveLayers": True,
                            }
                        }
                    }
                )

            context.add_message(
                {
                    "role": "developer",
                    "content": "Start by saying 'Hello' and then a short greeting.",
                }
            )
            await worker.queue_frames([LLMRunFrame()])

        @transport.event_handler("on_client_disconnected")
        async def on_client_disconnected(transport, client):
            logger.info("Client disconnected")
            await runner.cancel()

        await runner.run()


async def bot(runner_args: RunnerArguments):
    """Main bot entry point compatible with Pipecat Cloud."""
    transport = await create_transport(runner_args, transport_params)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
