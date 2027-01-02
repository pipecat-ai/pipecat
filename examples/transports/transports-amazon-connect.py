#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""An external AI agent for Amazon Connect, on voice (audio streaming) and chat contacts.

Run it with the API key that Connect sends as a bearer token, and expose it at a public
``wss://`` URL, which is the URL of the A2A application registered in Amazon Connect::

    AMAZON_CONNECT_A2A_API_KEY=... python transports-amazon-connect.py -t amazon_connect

The agent is on a voice contact when Connect negotiates audio, and on a chat contact otherwise.
When Connect's own AI agent delegates a request to it instead (``call.is_delegated``), the agent
answers that one request with a result and never talks to the customer.
"""

import os
from typing import cast

from dotenv import load_dotenv
from loguru import logger

from pipecat.adapters.llm.schemas.direct_function import DirectFunction
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.frames.frames import (
    BotSpeakingFrame,
    FunctionCallResultProperties,
    InterimTranscriptionFrame,
    LLMMessagesAppendFrame,
    LLMRunFrame,
    LLMTextFrame,
    TranscriptionFrame,
    UserSpeakingFrame,
    UserStartedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.dtmf_aggregator import DTMFAggregator
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.runner.types import AmazonConnectCallData, RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.serializers.amazon_connect import (
    ConnectA2ASerializer,
    finish_message,
    history_to_messages,
)
from pipecat.services.deepgram.flux.stt import DeepgramFluxSTTService
from pipecat.services.deepgram.llm import DeepgramLLMService
from pipecat.services.deepgram.tts import DeepgramTTSService
from pipecat.services.llm_service import FunctionCallParams
from pipecat.transports.base_transport import BaseTransport
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams, FastAPIWebsocketTransport
from pipecat.workers.runner import WorkerRunner

load_dotenv(override=True)

INSTRUCTIONS = (
    "You are a friendly assistant for a contact center. Keep replies to one or two short "
    "sentences of plain language, without lists or markdown. You can look up the weather with "
    "get_weather. If the customer asks about an account, ask for their account number, which "
    "they can say or enter on the keypad, and read it back to confirm. When the customer is "
    "done, or asks for a person, call end_call."
)

DELEGATE_INSTRUCTIONS = (
    "You handle requests that a contact center assistant passes to you. Each message is a "
    "request, not a customer. Look up the weather with get_weather when asked, and reply with "
    "only the result in one short sentence of plain language, without lists or markdown."
)

# The runner turns on audio and sets up the serializer from Connect's INIT_SESSION.
transport_params = {"amazon_connect": lambda: FastAPIWebsocketParams()}


async def get_weather(params: FunctionCallParams, city: str):
    """Get the current weather for a city.

    Args:
        city: The city to look up, for example "Seattle".
    """
    # A stand-in for a real weather API.
    await params.result_callback({"city": city, "conditions": "partly cloudy", "temperature_f": 61})


async def run_bot(transport: FastAPIWebsocketTransport, runner_args: RunnerArguments):
    call = cast(AmazonConnectCallData, runner_args.call_data)
    serializer = cast(ConnectA2ASerializer, transport.serializer)

    # A delegate answers one request and returns; only an agent that talks to the customer
    # decides when to hand the conversation back.
    instructions = DELEGATE_INSTRUCTIONS if call.is_delegated else INSTRUCTIONS

    async def end_call(params: FunctionCallParams, outcome: str, reason: str):
        """End the conversation and hand control back to the contact center.

        Args:
            outcome: COMPLETE if the customer's request is done, ESCALATE if they need a person.
            reason: One short sentence explaining why.
        """
        outcome = outcome.upper()
        supported = call.supported_finish_types
        if supported and outcome not in supported:
            # The conversation goes on, so the agent can tell the customer what it can do.
            await params.result_callback(
                {"error": f"{outcome} is not available here; the options are {supported}."}
            )
            return
        # FINISH goes first so it closes the reply itself; a tool result sent first would close
        # the reply as plain COMPLETED and FINISH would arrive in a task of its own.
        await params.llm.push_frame(finish_message(outcome, reason))
        # No answer follows: the hand-back ends the conversation.
        await params.result_callback(
            {"status": "handing back"}, properties=FunctionCallResultProperties(run_llm=False)
        )

    tools: list[FunctionSchema | DirectFunction] = (
        [get_weather] if call.is_delegated else [get_weather, end_call]
    )

    llm = DeepgramLLMService(
        api_key=os.environ["DEEPGRAM_API_KEY"],
        settings=DeepgramLLMService.Settings(system_instruction=instructions),
    )
    # Connect re-sends the conversation so far on every connection.
    context = LLMContext(history_to_messages(call.history), tools=tools)
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(context)

    if call.is_audio:
        pipeline = Pipeline(
            [
                transport.input(),
                DeepgramFluxSTTService(api_key=os.environ["DEEPGRAM_API_KEY"]),
                # Keypad entries arrive as one InputDTMFFrame per key.
                DTMFAggregator(prefix="The caller entered on the keypad: "),
                user_aggregator,
                llm,
                DeepgramTTSService(api_key=os.environ["DEEPGRAM_API_KEY"]),
                transport.output(),
                assistant_aggregator,
            ]
        )
    else:
        pipeline = Pipeline(
            [
                transport.input(),
                user_aggregator,
                llm,
                transport.output(),
                assistant_aggregator,
            ]
        )

    worker = PipelineWorker(
        pipeline,
        processor_unusable_policy=ProcessorUnusablePolicy.END,
        # A chat has no audio, so its messages and replies count as activity.
        idle_timeout_frames=(
            BotSpeakingFrame,
            InterimTranscriptionFrame,
            LLMMessagesAppendFrame,
            LLMTextFrame,
            TranscriptionFrame,
            UserSpeakingFrame,
            UserStartedSpeakingFrame,
        ),
    )
    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)

    @serializer.event_handler("on_ready")
    async def on_ready(serializer):
        # On chat the customer speaks first; on voice the agent greets the caller.
        if call.is_audio and not call.history:
            context.add_message({"role": "user", "content": "(The call has just connected.)"})
            await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Connect disconnected")
        await runner.cancel()

    await runner.run()


async def bot(runner_args: RunnerArguments):
    """Main bot entry point compatible with the Pipecat runner."""
    transport: BaseTransport = await create_transport(runner_args, transport_params)
    await run_bot(transport, runner_args)  # type: ignore[arg-type]


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
