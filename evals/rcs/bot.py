#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""RCS eval bot: one LLM service taught RCS, text in and out.

The suite spawns this bot once per model and scenario. The runner body (the
manifest entry's ``runner_body.data``) names the LLM service class, its
constructor arguments, the model and its settings::

    service: pipecat.services.openai.llm.OpenAILLMService   # dotted class path
    kwargs: {api_key: $OPENAI_API_KEY}   # constructor arguments; $NAME reads the environment
    model: gpt-4.1
    settings: {extra: {reasoning_effort: none}}   # extra Settings(...) fields

Every model is taught the same RCS instruction: the readings of Pipecat Tone
and Pipecat Voice Reader, and the tags Eleven v3 and v4 perform, offered as
``examples/expressive-conversation/expressive-conversation-voice-reader.py``
offers them. There is no STT, perception model or TTS: the bot declares what
they would, and the scenarios' tag checks list the names offered here. The
harness sends text turns, each starting with the reading a scenario gives it,
and reads the LLM's raw text back.
"""

import importlib
import os
from typing import Any

from dotenv import load_dotenv
from loguru import logger

from pipecat.adapters.tts.services.elevenlabs_adapter import ElevenLabsAudioTagExpressionAdapter
from pipecat.evals.transport import EvalTransportParams
from pipecat.expressive.expression import ExpressionDelivery, ExpressionSound
from pipecat.expressive.perception import PerceptionCapabilities, PerceptionTerm
from pipecat.expressive.policy import ExpressionGuidance, ExpressionPolicy
from pipecat.frames.frames import PerceptionMetadataFrame, TTSMetadataFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.transports.base_transport import BaseTransport
from pipecat.workers.runner import WorkerRunner

load_dotenv(override=True)

SYSTEM_INSTRUCTION = (
    "You are a warm, expressive assistant in a voice conversation. Your responses will be "
    "spoken aloud, so avoid emojis, bullet points, or other formatting that can't be spoken. "
    "Keep your responses brief."
)

# The signals Pipecat Tone (emotion, sarcasm) and Pipecat Voice Reader (the
# rest) declare, as their models do.
PERCEPTION = PerceptionCapabilities(
    signals=[
        PerceptionTerm(
            "emotion",
            "The feeling the words show. Read from the words alone, so neutral means they show "
            "no strong feeling, not that the user feels none: go by what they say.",
            [
                "neutral",
                "happy",
                "amused",
                "angry",
                "sad",
                "afraid",
                "surprised",
                "disgusted",
                "contemptuous",
            ],
        ),
        PerceptionTerm(
            "sarcasm",
            "The chance the turn is sarcastic, from 0 to 1. Read the emotion together with it: "
            "a sarcastic turn can read happy.",
        ),
        PerceptionTerm(
            "tone",
            "How the user's voice sounds, from the audio alone, not the words: positive (warm, "
            "bright, pleased), neutral, sad (low, deflated), frustrated (tense, irritated, "
            "clipped). Read it with the emotion the words show.",
            ["positive", "neutral", "sad", "frustrated"],
        ),
        PerceptionTerm(
            "arousal",
            "How activated the voice sounds, from 0 (flat, low energy) to 1 (highly animated).",
        ),
        PerceptionTerm("laughter", "The chance the turn has laughter in it, from 0 to 1."),
        PerceptionTerm(
            "speech_rate",
            "Speaking rate in syllables per second; relaxed conversation is about 4, slow "
            "deliberate speech under 3.",
        ),
        PerceptionTerm(
            "sarcasm_voice",
            "The chance the delivery alone sounds sarcastic, from 0 to 1: flat or drawn-out "
            "while the words are bright, or a mock-cheerful lift. Weak on its own: weigh it with "
            "sarcasm from the words, and act when both point the same way or the words are "
            "plainly positive while the voice is flat or frustrated.",
        ),
    ]
)

EXPRESSION_POLICY = ExpressionPolicy(
    guidance=[
        ExpressionGuidance.MATCH_STYLE,
        ExpressionGuidance.SLOW_FOR_DETAILS,
        "If the user's tone is frustrated or their emotion angry at 0.7 or above, apologize "
        "once, then focus on helping.",
        "If sarcasm is 0.7 or above, the user means the opposite of their words: "
        "answer what they mean.",
        "If laughter is 0.5 or above, the user is laughing: keep your reply light.",
    ],
    delivery=[
        ExpressionDelivery.SLOW,
        ExpressionDelivery.HAPPY,
        ExpressionDelivery.EXCITED,
        ExpressionDelivery.CURIOUS,
        ExpressionDelivery.THOUGHTFUL,
        ExpressionDelivery.WARM,
        ExpressionDelivery.SYMPATHETIC,
        ExpressionDelivery.REASSURING,
        ExpressionDelivery.NERVOUS,
        ExpressionDelivery.SAD,
        ExpressionDelivery.FRUSTRATED,
        ExpressionDelivery.SARCASTIC,
        ExpressionDelivery.DEADPAN,
        ExpressionDelivery.MISCHIEVOUS,
        ExpressionDelivery.WHISPERING,
    ],
    sounds=[
        ExpressionSound.LAUGH,
        ExpressionSound.CHUCKLE,
        ExpressionSound.GIGGLE,
        ExpressionSound.SIGH,
        ExpressionSound.EXHALE,
        ExpressionSound.LIGHT_BREATH,
        ExpressionSound.CLEAR_THROAT,
        ExpressionSound.GULP,
    ],
)

transport_params = {
    "eval": lambda: EvalTransportParams(),
}


def _env_subst(value: Any) -> Any:
    if isinstance(value, str) and value.startswith("$"):
        return os.environ[value[1:]]
    if isinstance(value, dict):
        return {k: _env_subst(v) for k, v in value.items()}
    return value


def build_llm(body: dict[str, Any]):
    """The LLM service the body describes, with the eval's system instruction."""
    module_name, _, attr = str(body["service"]).rpartition(".")
    cls = getattr(importlib.import_module(module_name), attr)
    fields = dict(body.get("settings") or {})
    # `extra` is the pass-through bag of provider request parameters; keep it
    # out of from_mapping, which would nest it as an unknown field.
    extra = fields.pop("extra", {})
    settings = cls.Settings.from_mapping(
        {"model": body["model"], "system_instruction": SYSTEM_INSTRUCTION, **fields}
    )
    if extra:
        settings.extra = {**(settings.extra or {}), **extra}
    return cls(settings=settings, **_env_subst(body.get("kwargs") or {}))


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    body = runner_args.body
    if not body or "service" not in body:
        raise ValueError(
            "this bot needs a runner body naming the service and model (see module doc)"
        )
    logger.info(f"Starting RCS bot: {body['service']} {body['model']}")

    llm = build_llm(body)
    context = LLMContext()
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(context)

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
        params=PipelineParams(
            enable_metrics=True,
            enable_expressive_conversation=True,
            expression_policy=EXPRESSION_POLICY,
        ),
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
        processor_unusable_policy=ProcessorUnusablePolicy.END,
    )
    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)

    # What the perception producers and the TTS service would declare at start,
    # which the LLM builds its RCS instruction from.
    await worker.queue_frames(
        [
            PerceptionMetadataFrame(service_name="RCSEvalPerception", perception=PERCEPTION),
            TTSMetadataFrame(
                service_name="RCSEvalTTS",
                expression=ElevenLabsAudioTagExpressionAdapter().capabilities(),
            ),
        ]
    )

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        await runner.cancel()

    await runner.run()


async def bot(runner_args: RunnerArguments):
    """Main bot entry point."""
    transport = await create_transport(runner_args, transport_params)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
