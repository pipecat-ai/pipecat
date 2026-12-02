#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Hosted services for the eval harness, named by ``factory:`` in the scenario files.

The harness runs the judge, the simulated caller, the caller's voice and the
transcription of the bot's voice on local models by default. These factories
put them on OpenAI and Deepgram instead, so the evals need only the two keys
the bot already uses. Run the evals from this directory with
``python -m pipecat.evals`` so the harness can import this module.
"""

import os

import aiohttp

from pipecat.services.deepgram.stt import DeepgramSegmentedSTTService
from pipecat.services.deepgram.tts import DeepgramHttpTTSService
from pipecat.services.openai.llm import OpenAILLMService


def openai_llm(config: dict) -> OpenAILLMService:
    """An OpenAI LLM for the judge, its explainer, or the simulated caller.

    Args:
        config: The ``judge.eval``, ``explainer`` or ``simulator`` block, with
            an optional ``model``.
    """
    return OpenAILLMService(
        api_key=os.environ["OPENAI_API_KEY"],
        settings=OpenAILLMService.Settings(model=config.get("model") or "gpt-4.1"),
    )


def deepgram_tts(config: dict) -> DeepgramHttpTTSService:
    """Deepgram's HTTP TTS for the simulated caller's voice.

    The harness caches each utterance it synthesizes, which only works with an
    HTTP service, so this uses ``DeepgramHttpTTSService``.

    Args:
        config: The ``user.speech`` block, with an optional ``voice``.
    """
    return DeepgramHttpTTSService(
        api_key=os.environ["DEEPGRAM_API_KEY"],
        aiohttp_session=aiohttp.ClientSession(),
        settings=DeepgramHttpTTSService.Settings(
            voice=config.get("voice") or "aura-2-thalia-en",
        ),
    )


def deepgram_stt(config: dict) -> DeepgramSegmentedSTTService:
    """Deepgram's segmented STT, which transcribes the bot's voice for the judge.

    Args:
        config: The ``judge.transcription`` block.
    """
    return DeepgramSegmentedSTTService(
        api_key=os.environ["DEEPGRAM_API_KEY"],
        aiohttp_session=aiohttp.ClientSession(),
    )
