#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Eval services for the phone number scenarios, named by ``factory:`` in them.

``voice`` speaks the caller's turns with a Deepgram Flux TTS voice,
``transcriber`` transcribes the bot's replies with Deepgram Nova-3, and
``judge`` decides the ``eval:`` checks with Claude Haiku 5.5. The eval harness
drives the voice and the transcriber outside a pipeline, so each one opens its
own HTTP session when it starts and closes it when it is cleaned up.

The suite imports this module from the working directory, so run it from this
folder (see ``run_evals.sh``).
"""

import os
from typing import cast

import aiohttp

from pipecat.frames.frames import StartFrame
from pipecat.services.anthropic.llm import AnthropicLLMService
from pipecat.services.deepgram.flux.tts import DeepgramFluxHttpTTSService
from pipecat.services.deepgram.stt import DeepgramSegmentedSTTService


class _FluxCallerVoice(DeepgramFluxHttpTTSService):
    """Flux HTTP TTS that owns its HTTP session."""

    def __init__(self, voice: str):
        super().__init__(
            api_key=os.environ["DEEPGRAM_API_KEY"],
            # A session needs a running event loop, so start() opens it.
            aiohttp_session=cast(aiohttp.ClientSession, None),
            settings=DeepgramFluxHttpTTSService.Settings(voice=voice),
        )

    async def start(self, frame: StartFrame):
        self._session = aiohttp.ClientSession()
        await super().start(frame)

    async def cleanup(self):
        await super().cleanup()
        if self._session:
            await self._session.close()


class _NovaTranscriber(DeepgramSegmentedSTTService):
    """Deepgram pre-recorded STT that owns its HTTP session."""

    def __init__(self, language: str):
        super().__init__(
            api_key=os.environ["DEEPGRAM_API_KEY"],
            # A session needs a running event loop, so start() opens it.
            aiohttp_session=cast(aiohttp.ClientSession, None),
            settings=DeepgramSegmentedSTTService.Settings(model="nova-3", language=language),
        )

    async def start(self, frame: StartFrame):
        self._session = aiohttp.ClientSession()
        await super().start(frame)

    async def cleanup(self):
        await super().cleanup()
        if self._session:
            await self._session.close()


def voice(config: dict) -> DeepgramFluxHttpTTSService:
    """The caller's voice: a Flux TTS voice from the ``user.speech`` block's ``voice``."""
    return _FluxCallerVoice(voice=config["voice"])


def transcriber(config: dict) -> DeepgramSegmentedSTTService:
    """The bot's transcriber: Nova-3 in the ``judge.transcription`` block's ``language``."""
    return _NovaTranscriber(language=config.get("language", "en"))


def judge(config: dict) -> AnthropicLLMService:
    """The judge: Claude Haiku 5.5, which also explains each verdict."""
    return AnthropicLLMService(
        api_key=os.environ["ANTHROPIC_API_KEY"],
        settings=AnthropicLLMService.Settings(model="claude-haiku-5-5"),
    )
