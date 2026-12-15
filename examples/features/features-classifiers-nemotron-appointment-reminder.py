#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""An outbound appointment reminder that makes its decisions with NVIDIA Nemotron Decision.

The bot calls a patient to confirm a dentist appointment. Three classifiers
share one connection to Nemotron Decision, each making one decision:

- voicemail: ``VoicemailDetector`` decides whether a person or an answering
  machine picked up. On a machine, the bot leaves a message and hangs up.
- turn completion: ``ClassifierUserTurnStrategies`` decides whether the
  patient is done talking. "Let me check my calendar" or "Thursday at, um"
  leaves the turn open, so the bot doesn't talk over them.
- outcome: after each of the bot's replies, the call's outcome so far:
  confirmed, rescheduled, cancelled, or undecided. Once it is settled and the
  bot has said goodbye, the call ends and the outcome is logged.

Run it, then open http://localhost:7860 and allow the microphone. Answer as the
patient, or read out a voicemail greeting such as "Hi, you've reached Dana,
leave a message after the beep"::

    DEEPGRAM_API_KEY=... OPENAI_API_KEY=... NVIDIA_API_KEY=... \\
        python features-classifiers-nemotron-appointment-reminder.py

To use a model you run yourself instead of NVIDIA's API catalog, set
``NEMOTRON_DECISION_BASE_URL`` to its base URL; no ``NVIDIA_API_KEY`` is needed.
For example, with llama.cpp's ``llama-server`` on port 8080::

    NEMOTRON_DECISION_BASE_URL=http://localhost:8080/v1 \\
        python features-classifiers-nemotron-appointment-reminder.py

``NEMOTRON_DECISION_MODEL`` names the model, for servers that check it.
"""

import os

from dotenv import load_dotenv
from loguru import logger

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.classifiers.base_classifier import (
    ChoiceQuestion,
    ChoiceResult,
    ClassifierError,
    YesNoQuestion,
    YesNoResult,
)
from pipecat.classifiers.nvidia.nemotron_decision.classifier import NemotronDecisionClassifier
from pipecat.classifiers.nvidia.nemotron_decision.client import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    NemotronDecisionClient,
)
from pipecat.extensions.voicemail.voicemail_detector import VoicemailDetector
from pipecat.frames.frames import EndWorkerFrame, LLMRunFrame, TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    AssistantTurnStoppedMessage,
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
    UserTurnStoppedMessage,
)
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.deepgram.tts import DeepgramTTSService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.transports.base_transport import BaseTransport
from pipecat.turns.user_turn_strategies import ClassifierUserTurnStrategies
from pipecat.workers.runner import WorkerRunner

load_dotenv(override=True)

APPOINTMENT = "a dental cleaning with Dr. Patel on Tuesday at 3 PM"

SYSTEM_INSTRUCTION = f"""You are calling from Bright Smile Dental to confirm {APPOINTMENT}.
Ask the patient to confirm, reschedule, or cancel. To reschedule, offer Wednesday at 10 AM or
Thursday at 2 PM. Once the patient has decided, repeat the outcome back and say goodbye.
Your responses will be spoken aloud, so keep them brief and avoid any formatting."""

VOICEMAIL_MESSAGE = (
    f"Hello, this is Bright Smile Dental calling to confirm {APPOINTMENT}. "
    "Please call us back at 555-0123 to confirm or reschedule. Thank you!"
)

#: Asked after each of the bot's replies.
OUTCOME_QUESTIONS = {
    "outcome": ChoiceQuestion(
        instructions=f"The assistant called the patient to confirm {APPOINTMENT}. "
        "What has the patient decided?",
        options={
            "confirmed": "keeps the appointment as booked",
            "rescheduled": "agreed on a new day and time",
            "cancelled": "does not want the appointment",
            "undecided": "has not decided yet, or is still choosing a new time",
        },
    ),
    "finished": YesNoQuestion(
        instructions="Has the assistant wrapped up the call?",
        yes="the outcome is settled and the assistant has said goodbye",
        no="the conversation is still going",
    ),
}


def nemotron_client() -> NemotronDecisionClient:
    """A client asking NVIDIA's API catalog, or the server in ``NEMOTRON_DECISION_BASE_URL``."""
    return NemotronDecisionClient(
        api_key=os.getenv("NVIDIA_API_KEY"),
        base_url=os.getenv("NEMOTRON_DECISION_BASE_URL", DEFAULT_BASE_URL),
        model=os.getenv("NEMOTRON_DECISION_MODEL", DEFAULT_MODEL),
    )


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    logger.info("Starting bot")

    # One connection, shared by every classifier below. The classifiers leave a
    # client they didn't create open, so it is closed once the call is over.
    nemotron = nemotron_client()

    stt = DeepgramSTTService(api_key=os.environ["DEEPGRAM_API_KEY"])

    llm = OpenAILLMService(
        api_key=os.environ["OPENAI_API_KEY"],
        settings=OpenAILLMService.Settings(system_instruction=SYSTEM_INSTRUCTION),
    )

    tts = DeepgramTTSService(api_key=os.environ["DEEPGRAM_API_KEY"])

    voicemail = VoicemailDetector(classifier=NemotronDecisionClassifier(client=nemotron))

    context = LLMContext()
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(),
            user_turn_strategies=ClassifierUserTurnStrategies(
                classifier=NemotronDecisionClassifier(client=nemotron), context=context
            ),
        ),
    )

    outcome_classifier = NemotronDecisionClassifier(client=nemotron, name="outcome")

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            voicemail.detector(),  # Voicemail detection, between STT and the user aggregator
            user_aggregator,
            llm,
            tts,
            voicemail.gate(),  # Holds the bot's speech until a person is detected
            transport.output(),
            assistant_aggregator,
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
        logger.info("Client connected: the call is answered")
        context.add_message(
            {
                "role": "developer",
                "content": "The call was just answered. Introduce yourself and ask whether the "
                "patient can still make the appointment.",
            }
        )
        await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Client disconnected")
        await runner.cancel()

    @voicemail.event_handler("on_conversation_detected")
    async def on_conversation_detected(processor):
        logger.info("A person answered")

    @voicemail.event_handler("on_voicemail_detected")
    async def on_voicemail_detected(processor):
        logger.info("Voicemail: leaving a message")
        await processor.push_frame(TTSSpeakFrame(VOICEMAIL_MESSAGE))
        await processor.push_frame(EndWorkerFrame(reason="left a voicemail"))

    @user_aggregator.event_handler("on_user_turn_stopped")
    async def on_user_turn_stopped(aggregator, strategy, message: UserTurnStoppedMessage):
        logger.info(f"Patient: {message.content}")

    @assistant_aggregator.event_handler("on_assistant_turn_stopped")
    async def on_assistant_turn_stopped(aggregator, message: AssistantTurnStoppedMessage):
        logger.info(f"Bot: {message.content}")
        state = [
            {"role": role, "content": content}
            for m in context.get_messages()
            if isinstance(m, dict)
            and (role := m.get("role")) in ("user", "assistant")
            and isinstance(content := m.get("content"), str)
        ]
        if not any(turn["role"] == "user" for turn in state):
            return
        try:
            results = await outcome_classifier.ask(state, OUTCOME_QUESTIONS)
        except ClassifierError as e:
            logger.warning(f"No outcome decision: {e}")
            return
        outcome = results["outcome"]
        finished = results["finished"]
        assert isinstance(outcome, ChoiceResult) and isinstance(finished, YesNoResult)
        logger.info(
            f"Outcome so far: {outcome.choice} ({outcome.confidence:.2f}), "
            f"finished={finished.probability:.2f}"
        )
        if outcome.choice != "undecided" and finished.is_yes:
            logger.info(f"Call outcome: {outcome.choice}. Hanging up.")
            await worker.queue_frames([EndWorkerFrame(reason=f"appointment {outcome.choice}")])

    try:
        await runner.run()
    finally:
        await nemotron.close()


async def bot(runner_args: RunnerArguments):
    """Main bot entry point compatible with Pipecat Cloud."""
    transport = await create_transport(runner_args)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
