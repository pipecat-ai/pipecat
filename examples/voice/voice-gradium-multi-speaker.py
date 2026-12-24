#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A live two-host show voiced by Gradium's multi-speaker TTS model.

Say a topic and the hosts, Harper and Nolan, talk about it for a minute. The
LLM writes both hosts' lines in one response, opening each with the host's
tag, ``<s0>`` for Harper or ``<s1>`` for Nolan, and the TTS service voices each
line as its speaker; clients get each line's speaker, by name, with its text.
The LLM is taught those tags from the names the service declares. With expressive
conversation on, the LLM is
also taught the expression tags, such as ``<<amused>>``, ``[[laugh]]`` and the
listener's reactions, ``[[react: mm-hmm]]``, which the service performs in
Gradium's markup. So the prompt only describes the show.
One response is one Gradium request, so the hosts hear each other and overlap
the way people in a conversation do.
"""

import os

from dotenv import load_dotenv
from loguru import logger

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.expressive.expression import ExpressionDelivery, ExpressionSound
from pipecat.expressive.policy import ExpressionPolicy
from pipecat.frames.frames import LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.gradium.stt import GradiumSTTService
from pipecat.services.gradium.tts import GradiumMultiSpeakerTTSService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.transports.base_transport import BaseTransport
from pipecat.workers.runner import WorkerRunner

load_dotenv(override=True)

HARPER = "4SZHfMpw-p46Ywgs"
NOLAN = "ShNU5dzYbQnT1B5z"

SYSTEM_INSTRUCTION = """\
You write and perform a short live talk show with two hosts, Harper and Nolan.
Every line you write is spoken aloud by a text-to-speech model that voices both
hosts.

When the listener names a topic, write a conversation about it of 12 to 18
lines, about a minute long. Otherwise, greet the listener briefly in both
voices and ask what the show should talk about.

Write the lines the way people talk:
- Alternate the hosts. Most lines are one to three sentences, none over 35 words.
- Make every short reply add something: a question, a doubt or a detail.
- Use only the punctuation . , ? ! with no quote marks, colons, semicolons,
  parentheses, emojis or markdown.
- Write numbers as a transcript shows them: three teams, 12,000, $50, 15%, 2026.
- Four or five times in the conversation, have the listening host react briefly.
- Never write um, uh or stutters.
- End plainly, without a punchline.
"""

# The deliveries and sounds the hosts are offered. Gradium performs many more,
# but offered too many, an LLM starts inventing names of its own.
EXPRESSION_POLICY = ExpressionPolicy(
    guidance=["Laugh at most once in a conversation."],
    delivery=[
        ExpressionDelivery.AMUSED,
        ExpressionDelivery.CURIOUS,
        ExpressionDelivery.SURPRISED,
        ExpressionDelivery.EXCITED,
        ExpressionDelivery.PLAYFUL,
        ExpressionDelivery.CALM,
    ],
    sounds=[ExpressionSound.LAUGH, ExpressionSound.BREATH],
)


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    logger.info("Starting bot")

    stt = GradiumSTTService(api_key=os.environ["GRADIUM_API_KEY"])

    tts = GradiumMultiSpeakerTTSService(
        api_key=os.environ["GRADIUM_API_KEY"],
        # The service tells the LLM how to mark who speaks, by these names.
        speaker_names=["Harper", "Nolan"],
        settings=GradiumMultiSpeakerTTSService.Settings(
            voices=[HARPER, NOLAN],
            padding_bonus=-0.75,
            # Let the next host wait up to about a second (12 x 80 ms) before
            # answering, for a less hurried exchange.
            turn_gap=12,
        ),
    )

    llm = OpenAILLMService(
        api_key=os.environ["OPENAI_API_KEY"],
        settings=OpenAILLMService.Settings(system_instruction=SYSTEM_INSTRUCTION),
    )

    context = LLMContext()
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
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
        params=PipelineParams(
            # The LLM writes expression tags, and Gradium performs them.
            enable_expressive_conversation=True,
            expression_policy=EXPRESSION_POLICY,
        ),
        processor_unusable_policy=ProcessorUnusablePolicy.END,
    )

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)

    await runner.add_workers(worker)

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("Client connected")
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
