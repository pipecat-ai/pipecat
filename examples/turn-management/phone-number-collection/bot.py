#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Phone Number Collection: turn-taking for callers who read out digits.

A support agent asks the caller for their mobile number. People read numbers in
groups with pauses between them ("zero one two... three four five..."), and a
turn detector that ends the turn at the first pause makes the bot answer half a
number. This bot runs the same conversation with four ways of deciding when
the caller has finished, so they can be compared, in English or Malay.

The runner body picks both (the defaults are shown)::

    {"language": "en", "turn": "smart_turn"}

- ``language``: ``en`` or ``ms`` (Malaysian Malay).
- ``turn``:
    - ``smart_turn``: Nova-3 STT, and the Smart Turn model decides (the
      default turn stop strategy).
    - ``filter_incomplete``: Nova-3 STT, Smart Turn, then the LLM checks that
      the caller finished the thought before the bot answers.
    - ``speech_timeout``: Nova-3 STT, and a fixed silence timeout decides.
    - ``flux``: Deepgram Flux STT decides with its own end-of-turn model. Uses
      Flux STT 41 (Early Access, which covers Malay) on Deepgram's preview host.

Malay speech goes to Nova-3 multilingual with ``ms`` and ``en`` language hints,
since callers in Malaysia switch between the two.

Flux TTS has no text normalization for Malay, so it reads digits as written.
The system prompt asks the LLM to write numbers out in Malay words.

Required environment variables: ``DEEPGRAM_API_KEY`` and ``ANTHROPIC_API_KEY``.
"""

import os

from dotenv import load_dotenv
from loguru import logger

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import LLMRunFrame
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
from pipecat.services.anthropic.llm import AnthropicLLMService
from pipecat.services.deepgram.flux.stt import DeepgramFluxSTTService
from pipecat.services.deepgram.flux.tts import DeepgramFluxTTSService
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.llm_service import FunctionCallParams
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import BaseTransport
from pipecat.turns.user_stop import SpeechTimeoutUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import (
    FilterIncompleteUserTurnStrategies,
    UserTurnStrategies,
)
from pipecat.workers.runner import WorkerRunner

load_dotenv(override=True)

# Flux STT 41, the Early Access Flux model with Malay, is served only here until GA.
FLUX_PREVIEW_URL = "wss://api.preview.deepgram.com/v2/listen"

TURN_SETUPS = ("smart_turn", "filter_incomplete", "speech_timeout", "flux")

COMMON_INSTRUCTIONS = """\
You are a customer support agent for Acme Mobile, on a phone call. Your replies \
are spoken aloud, so use plain sentences with no lists, symbols, or formatting, \
and keep each reply to one or two short sentences.

Your first job is to get the caller's mobile phone number so you can find their \
account. A Malaysian mobile number has 10 or 11 digits and starts with 01, or \
with +60 1 in international format. A number that starts with 60 has its country \
code at the front, even if you didn't hear "plus": save it with 0 in place of 60.

As soon as the caller has given a number, call record_phone_number. If the caller \
corrects a digit, call it again with the corrected number. Then read the number \
back one digit at a time and ask the caller to confirm it. If the number is too \
short to be a mobile number, ask for the rest of it."""

LANGUAGES = {
    "en": {
        "instructions": COMMON_INSTRUCTIONS + "\n\nSpeak English.",
        "greeting": (
            "Greet the caller as Acme Mobile support in English, then ask for the "
            "mobile number on their account."
        ),
        "tts_voice": "flux-heather-en",
        "flux_hints": [Language.EN],
    },
    "ms": {
        "instructions": COMMON_INSTRUCTIONS
        + "\n\nSpeak Bahasa Melayu (Malaysian Malay), even when the caller mixes in "
        "English. Your voice reads digits exactly as written, so write every number "
        "in Malay words, one digit at a time (kosong, satu, dua, tiga, empat, lima, "
        "enam, tujuh, lapan, sembilan). The record_phone_number argument is the "
        "exception: it is digits only.",
        "greeting": (
            "Greet the caller as Acme Mobile support in Bahasa Melayu, then ask for "
            "the mobile number on their account."
        ),
        "tts_voice": "flux-izzah-ms",
        "flux_hints": [Language.MS, Language.EN],
    },
}


async def record_phone_number(params: FunctionCallParams, phone_number: str):
    """Save the caller's mobile phone number to look up their account.

    Args:
        phone_number: The full number as digits only, in national format with
            the leading 0 (e.g. "0123456789" for +60 12-345 6789).
    """
    logger.info(f"Recorded phone number: {phone_number}")
    await params.result_callback({"saved": True, "phone_number": phone_number})


def create_stt(language: str, turn: str):
    """The STT for a language and turn setup."""
    api_key = os.environ["DEEPGRAM_API_KEY"]
    if turn == "flux":
        return DeepgramFluxSTTService(
            api_key=api_key,
            url=FLUX_PREVIEW_URL,
            settings=DeepgramFluxSTTService.Settings(
                model="flux-general-multi",
                language_hints=LANGUAGES[language]["flux_hints"],
            ),
        )
    if language == "ms":
        # Deepgram honors language_hint only with model="nova-3" and language="multi".
        return DeepgramSTTService(
            api_key=api_key,
            settings=DeepgramSTTService.Settings(
                model="nova-3",
                language="multi",
                language_hint=["ms", "en"],
            ),
        )
    return DeepgramSTTService(api_key=api_key)


def create_user_turn_strategies(turn: str) -> UserTurnStrategies | None:
    """The user turn strategies for a turn setup, or None for the defaults.

    ``smart_turn`` uses the default strategies, and ``flux`` the ones the Flux STT
    service asks for.
    """
    if turn == "filter_incomplete":
        return FilterIncompleteUserTurnStrategies()
    if turn == "speech_timeout":
        return UserTurnStrategies(stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=1.5)])
    return None


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    body = runner_args.body or {}
    language = body.get("language", "en")
    turn = body.get("turn", "smart_turn")
    if language not in LANGUAGES:
        raise ValueError(f"Unknown language {language!r}; expected one of {list(LANGUAGES)}")
    if turn not in TURN_SETUPS:
        raise ValueError(f"Unknown turn setup {turn!r}; expected one of {TURN_SETUPS}")
    logger.info(f"Starting bot: language={language}, turn={turn}")

    config = LANGUAGES[language]

    stt = create_stt(language, turn)

    # Pipecat sends Haiku 5.5's lowest documented thinking setting (low effort)
    # when neither thinking nor effort is set. Sampling settings such as
    # temperature are left unset: Haiku 5.5 rejects non-default values.
    llm = AnthropicLLMService(
        api_key=os.environ["ANTHROPIC_API_KEY"],
        settings=AnthropicLLMService.Settings(
            model="claude-haiku-5-5",
            system_instruction=config["instructions"],
            enable_prompt_caching=True,
        ),
    )

    tts = DeepgramFluxTTSService(
        api_key=os.environ["DEEPGRAM_API_KEY"],
        settings=DeepgramFluxTTSService.Settings(voice=config["tts_voice"]),
    )

    context = LLMContext(tools=[record_phone_number])
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            user_turn_strategies=create_user_turn_strategies(turn),
            # Flux decides its own turns, so no VAD runs by default. One given
            # here still reports when the caller pauses (the evals measure
            # silence from it) while Flux keeps deciding when the turn ends.
            vad_analyzer=SileroVADAnalyzer() if turn == "flux" else None,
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
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
        processor_unusable_policy=ProcessorUnusablePolicy.END,
    )

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)

    await runner.add_workers(worker)

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("Client connected")
        context.add_message({"role": "developer", "content": config["greeting"]})
        await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Client disconnected")
        await runner.cancel()

    @user_aggregator.event_handler("on_user_turn_stopped")
    async def on_user_turn_stopped(aggregator, strategy, message: UserTurnStoppedMessage):
        logger.info(f"Transcript: user: {message.content}")

    @assistant_aggregator.event_handler("on_assistant_turn_stopped")
    async def on_assistant_turn_stopped(aggregator, message: AssistantTurnStoppedMessage):
        logger.info(f"Transcript: assistant: {message.content}")

    await runner.run()


def krisp_filter():
    """Krisp VIVA noise and voice isolation on Pipecat Cloud, None elsewhere.

    Pipecat Cloud provides the Krisp model when pcc-deploy.toml has a
    ``[krisp_viva]`` block. The development runner sets ``ENV=local``.
    """
    if os.environ.get("ENV") == "local":
        return None
    from pipecat.audio.filters.krisp_viva_filter import KrispVivaFilter

    return KrispVivaFilter()


def eval_transport_params():
    """Parameters for the eval harness's transport, imported only when an eval connects."""
    from pipecat.evals.transport import EvalTransportParams

    return EvalTransportParams(audio_in_enabled=True, audio_out_enabled=True)


async def bot(runner_args: RunnerArguments):
    """Main bot entry point compatible with Pipecat Cloud."""
    from pipecat.transports.daily.transport import DailyParams

    transport_params = {
        "daily": lambda: DailyParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_filter=krisp_filter(),
        ),
        "eval": eval_transport_params,
    }
    transport = await create_transport(runner_args, transport_params)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
