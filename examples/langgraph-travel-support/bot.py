#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A voice agent for Wayfare Travel: a fast LLM that talks, a LangGraph agent that knows.

The fast LLM holds the conversation. Any question about bookings or policies it
hands to the LangGraph support agent in ``travel_graph.py`` through the
``ask_travel_support`` tool, along with the recent conversation, and reads back
what the graph answers. The tool keeps running when the user talks over the
bot, so the caller can keep chatting while the graph works.

The fast LLM is an ``LLMSwitcher`` over Claude Haiku and GPT-4.1 sharing one
``LLMContext``: the caller can ask to switch models mid-call, and the new model
picks up the conversation where the old one left off.

Architecture::

    transport -> Deepgram STT -> fast LLM -> Deepgram Flux TTS -> transport
                                 (Haiku | GPT-4.1, one shared context)
                                    |
                                    +-- ask_travel_support (tool, with the conversation)
                                          -> LangGraph: retrieve -> answer (slow LLM)

Requirements:

- ANTHROPIC_API_KEY
- OPENAI_API_KEY
- DEEPGRAM_API_KEY
"""

import os
from typing import Any

from dotenv import load_dotenv
from loguru import logger
from travel_graph import ask

from pipecat.adapters.llm.schemas.direct_function import tool_options
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.evals.transport import EvalTransportParams
from pipecat.frames.frames import LLMRunFrame, ManuallySwitchServiceFrame, TTSSpeakFrame
from pipecat.pipeline.llm_switcher import LLMSwitcher
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.anthropic.llm import AnthropicLLMService
from pipecat.services.deepgram.flux.tts import DeepgramFluxTTSService
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.llm_service import FunctionCallParams, LLMService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.transports.daily.transport import DailyParams
from pipecat.turns.wait_reassurance.llm_extension import WaitReassuranceLLMExtension
from pipecat.workers.runner import WorkerRunner

load_dotenv(override=True)

SYSTEM_INSTRUCTION = """\
You are the voice assistant for Wayfare Travel, a travel booking website. Your
replies are spoken aloud, so keep them short and plain: no lists, emojis, or
formatting.

Handle greetings and small talk yourself: if the customer asks how you are or
chats, answer warmly in kind before offering help. For any question about
bookings, cancellations, refunds, baggage, changing dates, check-in, payments,
insurance, confirmation emails, or contacting support, call
ask_travel_support. It takes no arguments: the support agent reads the
conversation and answers the customer's latest question. Never answer those
from your own knowledge, even if you think you know. Call it only once the
customer has asked a question: if they only tell you something, like their
fare or destination, acknowledge it and ask how you can help. If they ask a
new support question while an earlier one is still being checked, call it
again.

While you call ask_travel_support, the customer hears "Let me check that for
you." automatically, so don't say it yourself. The answer takes a while. Until
the tool's result arrives, you do not know the answer: never guess it, never
say the support team has answered, and never describe the policy, even in
general terms. If the customer asks something else while you wait, answer only
that question in one or two sentences, then stop.

When the tool's result arrives, tell the customer what it says right away, in
your own words, without adding anything to it.

The customer can ask you to switch to another model: call switch_model with
"claude" or "gpt". After a switch, carry on the conversation as before.
"""

# How many recent conversation messages go to the LangGraph agent.
HISTORY_MESSAGES = 12


def conversation_history(context: LLMContext) -> list[dict[str, str]]:
    """Return the recent user and assistant turns, as plain role/content dicts.

    The system instruction, developer messages and tool calls stay behind:
    the LangGraph agent only needs what the customer and the bot said.

    Args:
        context: The conversation's shared LLM context.
    """
    history = []
    for message in context.get_messages():
        if not isinstance(message, dict) or message.get("role") not in ("user", "assistant"):
            continue
        content = message.get("content")
        if isinstance(content, list):
            content = " ".join(part.get("text", "") for part in content if isinstance(part, dict))
        if isinstance(content, str) and content.strip():
            history.append({"role": message["role"], "content": content})
    return history[-HISTORY_MESSAGES:]


def build_support_tool(delay_secs: float):
    """Build the tool that hands a question to the LangGraph support agent.

    Args:
        delay_secs: Extra seconds the graph waits before answering.
    """

    @tool_options(cancel_on_interruption=False, timeout_secs=60)
    async def ask_travel_support(params: FunctionCallParams):
        """Hand the conversation to Wayfare Travel's support agent.

        The agent reads the conversation and answers the customer's latest
        question about bookings or policies.
        """
        # The customer's latest message is the question, and everything
        # before it is the history the LangGraph agent answers it in light of.
        history = conversation_history(params.context)
        last_user = max(
            (i for i, message in enumerate(history) if message["role"] == "user"), default=None
        )
        if last_user is None:
            await params.result_callback({"error": "The customer hasn't asked anything yet."})
            return
        question = history[last_user]["content"]
        history = history[:last_user]
        logger.info(
            f"Asking the LangGraph support agent: {question} "
            f"(sharing {len(history)} earlier conversation messages)"
        )
        answer = await ask(question, history=history, delay_secs=delay_secs)
        logger.info(f"LangGraph support agent answered: {answer}")
        await params.result_callback({"answer": answer})

    return ask_travel_support


# We use lambdas to defer transport parameter creation until the transport
# type is selected at runtime.
transport_params = {
    "eval": lambda: EvalTransportParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
    ),
    "daily": lambda: DailyParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
    ),
    "webrtc": lambda: TransportParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
    ),
}


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    logger.info("Starting bot")

    # Extra seconds the LangGraph agent waits before answering, to make the
    # slow path obvious: "slow_delay_secs" in the session's start body, or the
    # SLOW_DELAY_SECS environment variable. Set either to 0 for no delay.
    body = runner_args.body if isinstance(runner_args.body, dict) else {}
    delay_secs = float(body.get("slow_delay_secs", os.getenv("SLOW_DELAY_SECS", "10")))

    stt = DeepgramSTTService(api_key=os.environ["DEEPGRAM_API_KEY"])

    tts = DeepgramFluxTTSService(
        api_key=os.environ["DEEPGRAM_API_KEY"],
        settings=DeepgramFluxTTSService.Settings(voice="flux-hannah-en"),
    )

    # Two fast LLMs from different providers. Each gets its own reassurance
    # extension: after 5 quiet seconds with the LangGraph agent still working,
    # the active LLM says a brief word that it's still on it, or stays silent.
    # Haiku's thinking and effort are left unset: Pipecat then sends its
    # fastest setting that keeps it from narrating before tool calls.
    claude = AnthropicLLMService(
        api_key=os.environ["ANTHROPIC_API_KEY"],
        settings=AnthropicLLMService.Settings(
            model="claude-haiku-5-5",
            system_instruction=SYSTEM_INSTRUCTION + "\nYou are running on Claude Haiku.",
            extensions=[WaitReassuranceLLMExtension(interval_secs=5.0)],
        ),
    )
    gpt = OpenAILLMService(
        api_key=os.environ["OPENAI_API_KEY"],
        settings=OpenAILLMService.Settings(
            model="gpt-4.1",
            system_instruction=SYSTEM_INSTRUCTION + "\nYou are running on GPT-4.1.",
            extensions=[WaitReassuranceLLMExtension(interval_secs=5.0)],
        ),
    )
    models = {"claude": claude, "gpt": gpt}

    # Both LLMs read and write the same LLMContext, so a switch keeps the
    # whole conversation. Only the active one sees frames.
    members: list[LLMService[Any]] = [claude, gpt]
    llm = LLMSwitcher(llms=members)

    async def on_function_calls_started(service, function_calls):
        # A fixed line while the LangGraph agent works, so the caller isn't
        # left in silence. Kept out of the context: the LLM is told it's said.
        if any(call.function_name == "ask_travel_support" for call in function_calls):
            await tts.queue_frame(
                TTSSpeakFrame("Let me check that for you.", append_to_context=False)
            )

    for service in models.values():
        service.add_event_handler("on_function_calls_started", on_function_calls_started)

    async def switch_model(params: FunctionCallParams, model: str):
        """Switch the assistant to another language model.

        Args:
            model: The model to switch to: "claude" or "gpt".
        """
        target = models.get(model.strip().lower())
        if target is None:
            await params.result_callback({"error": 'Choose "claude" or "gpt".'})
            return
        if llm.active_llm is not target:
            logger.info(f"Switching the fast LLM to {model}")
            # Pushed upstream from the assistant aggregator, so the switch
            # lands before the LLM runs again with this tool's result.
            await assistant_aggregator.push_frame(
                ManuallySwitchServiceFrame(service=target), FrameDirection.UPSTREAM
            )
        await params.result_callback({"active_model": model})

    context = LLMContext(tools=[build_support_tool(delay_secs), switch_model])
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
        params=PipelineParams(
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
        processor_unusable_policy=ProcessorUnusablePolicy.END,
    )

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)

    await runner.add_workers(worker)

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("Client connected")
        context.add_message(
            {
                "role": "developer",
                "content": "Greet the customer as Wayfare Travel's assistant and ask how you can help.",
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
