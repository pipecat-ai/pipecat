#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Gemini Live sessions for text-to-speech.

Gemini 3.8 TTS models run over the Gemini Live API. A bot turn is one Live
session: the turn's text streams in as it is produced and audio streams back
while later text is still arriving, so the model delivers the whole reply as one
continuous utterance instead of one independent request per sentence.
``GeminiLiveTTSSessions`` manages those sessions for a TTS service, one per
audio context.
"""

import asyncio
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass

from loguru import logger

from pipecat.frames.frames import TTSAudioRawFrame, TTSStoppedFrame
from pipecat.services.tts_service import TTSService

try:
    from google.genai import Client
    from google.genai.live import AsyncSession
    from google.genai.types import Content, LiveConnectConfig
except ModuleNotFoundError as e:
    logger.error(f"Exception: {e}")
    logger.error('In order to use Google AI, you need to `uv add "pipecat-ai[google]"`.')
    raise ImportError(f"Missing module: {e}") from e

# Gemini TTS always outputs 24 kHz mono L16 PCM.
LIVE_TTS_SAMPLE_RATE = 24000

# A Live handshake normally completes in about 0.2 s but occasionally stalls
# until the SDK's 10 s limit, so a stalled attempt is abandoned early and retried.
CONNECT_TIMEOUT_S = 3.0
CONNECT_ATTEMPTS = 2


@dataclass
class _LiveTurn:
    """The Live session that carries one audio context."""

    context_manager: AbstractAsyncContextManager[AsyncSession]
    session: AsyncSession
    receive_task: asyncio.Task | None = None


class GeminiLiveTTSSessions:
    """Live sessions of a TTS service, one per audio context.

    A Live TTS session serves a single turn: text is sent as parts of an open
    turn, :meth:`flush` closes the turn so the model finishes speaking, and the
    session ends with it. The next audio context opens a new session.

    Audio is routed into the service's audio contexts as it arrives, followed
    by a ``TTSStoppedFrame`` when the turn ends.
    """

    def __init__(self, service: TTSService, client: Client):
        """Initialize the sessions.

        Args:
            service: The TTS service whose audio contexts receive the audio.
            client: The google-genai client sessions are opened with.
        """
        self._service = service
        self._client = client
        self._turns: dict[str, _LiveTurn] = {}
        # Contexts whose session failed: the rest of their text is dropped
        # rather than opening a session whose audio has no context to join.
        self._failed: set[str] = set()

    def has_failed(self, context_id: str) -> bool:
        """Whether a context's session failed, so its remaining text is dropped.

        Args:
            context_id: The audio context.

        Returns:
            True if the context's session failed.
        """
        return context_id in self._failed

    def forget(self, context_id: str):
        """Clear a context's failure state once the context is over.

        Args:
            context_id: The audio context.
        """
        self._failed.discard(context_id)

    @property
    def open_contexts(self) -> list[str]:
        """The contexts that have an open session."""
        return list(self._turns)

    async def send(
        self, context_id: str, content: Content, *, model: str, config: LiveConnectConfig
    ):
        """Send a piece of the turn, opening the context's session on first use.

        On failure the context is marked failed and its session closed, so the
        rest of its text is dropped.

        Args:
            context_id: The audio context the text belongs to.
            content: The text, with any style, as one part of the turn.
            model: The model to open the session with.
            config: The connection config to open the session with.

        Raises:
            Exception: If the session could not be opened or written to.
        """
        try:
            turn = self._turns.get(context_id) or await self._open(context_id, model, config)
            await turn.session.send_client_content(turns=content, turn_complete=False)
        except Exception:
            self._failed.add(context_id)
            await self.close(context_id)
            raise

    async def flush(self, context_id: str):
        """Close the model's turn so it finishes speaking the text sent so far.

        Args:
            context_id: The audio context to flush.
        """
        turn = self._turns.get(context_id)
        if not turn:
            return
        try:
            await turn.session.send_client_content(turn_complete=True)
        except Exception as e:
            self._failed.add(context_id)
            await self._service.push_error(
                error_msg=f"Gemini Live TTS flush error: {e}", exception=e
            )
            await self.close(context_id)

    async def close(self, context_id: str, *, cancel_receive: bool = True):
        """Close a context's session.

        Args:
            context_id: The audio context.
            cancel_receive: Whether to cancel the context's receive task.
        """
        turn = self._turns.pop(context_id, None)
        if not turn:
            return
        if cancel_receive and turn.receive_task:
            await self._service.cancel_task(turn.receive_task)
        try:
            await turn.context_manager.__aexit__(None, None, None)
        except Exception:
            # The session is going away either way.
            pass

    async def close_all(self):
        """Close every open session."""
        for context_id in list(self._turns):
            await self.close(context_id)

    async def _open(self, context_id: str, model: str, config: LiveConnectConfig) -> _LiveTurn:
        for attempt in range(1, CONNECT_ATTEMPTS + 1):
            context_manager = self._client.aio.live.connect(model=model, config=config)
            try:
                session = await asyncio.wait_for(
                    context_manager.__aenter__(), timeout=CONNECT_TIMEOUT_S
                )
                break
            except TimeoutError:
                if attempt == CONNECT_ATTEMPTS:
                    raise
                logger.warning(f"{self._service}: Live handshake timed out, retrying")
        turn = _LiveTurn(context_manager=context_manager, session=session)
        self._turns[context_id] = turn
        turn.receive_task = self._service.create_task(
            self._receive(context_id, turn), name=f"receive-{context_id}"
        )
        return turn

    async def _receive(self, context_id: str, turn: _LiveTurn):
        """Turn the session's audio into frames until the model's turn ends."""
        service = self._service
        try:
            async for message in turn.session.receive():
                content = message.server_content
                if not content:
                    continue
                if content.model_turn and content.model_turn.parts:
                    for part in content.model_turn.parts:
                        if part.inline_data and part.inline_data.data:
                            await service.stop_ttfb_metrics()
                            await service.append_to_audio_context(
                                context_id,
                                TTSAudioRawFrame(
                                    audio=part.inline_data.data,
                                    sample_rate=LIVE_TTS_SAMPLE_RATE,
                                    num_channels=1,
                                    context_id=context_id,
                                ),
                            )
                if content.turn_complete:
                    break
            await service.append_to_audio_context(
                context_id, TTSStoppedFrame(context_id=context_id)
            )
            await service.remove_audio_context(context_id)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self._failed.add(context_id)
            await service.stop_all_metrics()
            await service.push_error(error_msg=f"Gemini Live TTS error: {e}", exception=e)
            await service.append_to_audio_context(
                context_id, TTSStoppedFrame(context_id=context_id)
            )
            await service.remove_audio_context(context_id)
        finally:
            await self.close(context_id, cancel_receive=False)
