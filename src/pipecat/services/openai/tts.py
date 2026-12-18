#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""OpenAI text-to-speech service implementations.

Provides two TTS services:

- ``OpenAIRealtimeTTSService``: WebSocket-based streaming synthesis using the
  Realtime API.
- ``OpenAITTSService``: HTTP synthesis using the Speech API. Deprecated, since
  OpenAI shuts down its Speech API models on January 6, 2027.
- ``OpenAICompatibleTTSService``: HTTP synthesis through any server that
  implements the Speech API, such as a self-hosted TTS server.
"""

import base64
import json
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any, Literal

from loguru import logger
from openai import APIError, AsyncOpenAI, BadRequestError
from pydantic import BaseModel
from websockets.protocol import State

from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    StartFrame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
)
from pipecat.processors.frame_processor import FrameProcessorSetup
from pipecat.services.openai._constants import OPENAI_SAMPLE_RATE
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService, WebsocketTTSService
from pipecat.utils.deprecation import deprecated
from pipecat.utils.http import AsyncHTTPClient
from pipecat.utils.tracing.service_decorators import traced_tts
from pipecat.utils.types import NOT_GIVEN, NotGiven, assert_given

ValidVoice = Literal[
    "alloy",
    "ash",
    "ballad",
    "cedar",
    "coral",
    "echo",
    "fable",
    "marin",
    "nova",
    "onyx",
    "sage",
    "shimmer",
    "verse",
]

VALID_VOICES: dict[str, ValidVoice] = {
    "alloy": "alloy",
    "ash": "ash",
    "ballad": "ballad",
    "cedar": "cedar",
    "coral": "coral",
    "echo": "echo",
    "fable": "fable",
    "marin": "marin",
    "nova": "nova",
    "onyx": "onyx",
    "sage": "sage",
    "shimmer": "shimmer",
    "verse": "verse",
}


@dataclass
class OpenAITTSSettings(TTSSettings):
    """Settings for OpenAITTSService.

    Parameters:
        instructions: Instructions to guide voice synthesis behavior.
        speed: Voice speed control (0.25 to 4.0, default 1.0).
    """

    instructions: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    speed: float | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)


@deprecated(
    "`OpenAITTSService` is deprecated since 1.18.0 and will be removed in 2.0.0. "
    "Use `OpenAIRealtimeTTSService` instead."
)
class OpenAITTSService(TTSService):
    """OpenAI Text-to-Speech service that generates audio from text.

    This service uses the OpenAI TTS API to generate PCM-encoded audio at 24kHz.
    Supports multiple voice models and configurable parameters for high-quality
    speech synthesis with streaming audio output.

    .. deprecated:: 1.18.0
        Use :class:`OpenAIRealtimeTTSService` instead. OpenAI shuts down every
        Speech API model (``gpt-4o-mini-tts``, ``tts-1`` and ``tts-1-hd``) on
        January 6, 2027. Will be removed in 2.0.0 or in the first release after
        January 6, 2027, whichever comes first. For a self-hosted or third-party
        server that implements the Speech API, use
        :class:`OpenAICompatibleTTSService`.
    """

    Settings = OpenAITTSSettings
    _settings: Settings

    @deprecated(
        "`OpenAITTSService.InputParams` is deprecated since 0.0.105 and will be removed in 2.0.0. "
        "Use `OpenAITTSService.Settings` instead."
    )
    class InputParams(BaseModel):
        """Input parameters for OpenAI TTS configuration.

        .. deprecated:: 0.0.105
            Use ``settings=OpenAITTSService.Settings(...)`` instead.
            Will be removed in 2.0.0.

        Parameters:
            instructions: Instructions to guide voice synthesis behavior.
            speed: Voice speed control (0.25 to 4.0, default 1.0).
        """

        instructions: str | None = None
        speed: float | None = None

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        http_client: AsyncHTTPClient | None = None,
        voice: str | None = None,
        model: str | None = None,
        sample_rate: int | None = None,
        instructions: str | None = None,
        speed: float | None = None,
        params: InputParams | None = None,
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize OpenAI TTS service.

        Args:
            api_key: OpenAI API key for authentication. If None, uses environment variable.
            base_url: Custom base URL for OpenAI API. If None, uses default.
            http_client: Custom async HTTP client for API requests, e.g. one with a
                longer request timeout. Prefer ``openai.DefaultAsyncHttpxClient``, which
                keeps the SDK's connection limits and redirect handling; a bare client
                uses its own defaults instead. The SDK's HTTP client family follows the
                installed ``openai`` version, so build any ``Timeout`` you pass it from
                that same family. Defaults to None, which lets the SDK build its own
                client.
            voice: Voice ID to use for synthesis. Defaults to "alloy".

                .. deprecated:: 0.0.105
                    Use ``settings=OpenAITTSService.Settings(voice=...)`` instead.
                    Will be removed in 2.0.0.

            model: TTS model to use. Defaults to "gpt-4o-mini-tts".

                .. deprecated:: 0.0.105
                    Use ``settings=OpenAITTSService.Settings(model=...)`` instead.
                    Will be removed in 2.0.0.

            sample_rate: Output audio sample rate in Hz. OpenAI's 24 kHz audio is
                resampled to it. If None, uses the pipeline's output rate.
            instructions: Optional instructions to guide voice synthesis behavior.

                .. deprecated:: 0.0.105
                    Use ``settings=OpenAITTSService.Settings(instructions=...)`` instead.
                    Will be removed in 2.0.0.

            speed: Voice speed control (0.25 to 4.0, default 1.0).

                .. deprecated:: 0.0.105
                    Use ``settings=OpenAITTSService.Settings(speed=...)`` instead.
                    Will be removed in 2.0.0.

            params: Optional synthesis controls (acting instructions, speed, ...).

                .. deprecated:: 0.0.105
                    Use ``settings=OpenAITTSService.Settings(...)`` instead.
                    Will be removed in 2.0.0.

            settings: Runtime-updatable settings. When provided alongside deprecated
                parameters, ``settings`` values take precedence.
            **kwargs: Additional keyword arguments passed to TTSService.
        """
        # 1. Initialize default_settings with hardcoded defaults
        default_settings = self.Settings(
            model="gpt-4o-mini-tts",
            voice="alloy",
            language=None,
            instructions=None,
            speed=None,
        )

        # 2. Apply direct init arg overrides (deprecated)
        if voice is not None:
            self._warn_init_param_moved_to_settings("voice", "voice")
            default_settings.voice = voice
        if model is not None:
            self._warn_init_param_moved_to_settings("model", "model")
            default_settings.model = model
        if instructions is not None:
            self._warn_init_param_moved_to_settings("instructions", "instructions")
            default_settings.instructions = instructions
        if speed is not None:
            self._warn_init_param_moved_to_settings("speed", "speed")
            default_settings.speed = speed

        # 3. Apply params overrides — only if settings not provided
        if params is not None:
            self._warn_init_param_moved_to_settings("params")
            if not settings:
                if params.instructions is not None:
                    default_settings.instructions = params.instructions
                if params.speed is not None:
                    default_settings.speed = params.speed

        # 4. Apply settings delta (canonical API, always wins)
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            sample_rate=sample_rate,
            push_start_frame=True,
            push_stop_frames=True,
            settings=default_settings,
            **kwargs,
        )

        self._client = AsyncOpenAI(api_key=api_key, base_url=base_url, http_client=http_client)

    def can_generate_metrics(self) -> bool:
        """Check if this service can generate processing metrics.

        Returns:
            True, as OpenAI TTS service supports metrics generation.
        """
        return True

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        """Generate speech from text using OpenAI's TTS API.

        Args:
            text: The text to synthesize into speech.
            context_id: The context ID for tracking audio frames.

        Yields:
            Frame: Audio frames containing the synthesized speech data.
        """
        voice = assert_given(self._settings.voice)
        if voice is None:
            yield ErrorFrame(error="OpenAI TTS voice must be specified")
            return
        if voice not in VALID_VOICES:
            yield ErrorFrame(
                error=f"OpenAI TTS voice {voice!r} is not supported "
                f"(must be one of: {', '.join(sorted(VALID_VOICES))})"
            )
            return
        try:
            # Setup API parameters
            create_params = {
                "input": text,
                "model": self._settings.model,
                "voice": VALID_VOICES[voice],
                "response_format": "pcm",
            }

            if self._settings.instructions:
                create_params["instructions"] = self._settings.instructions

            if self._settings.speed:
                create_params["speed"] = self._settings.speed

            async with self._client.audio.speech.with_streaming_response.create(
                **create_params
            ) as r:
                if r.status_code != 200:
                    error = await r.text()
                    logger.error(
                        f"{self} error getting audio (status: {r.status_code}, error: {error})"
                    )
                    yield ErrorFrame(
                        error=f"Error getting audio (status: {r.status_code}, error: {error})"
                    )
                    return

                await self.start_tts_usage_metrics(text)

                CHUNK_SIZE = self.chunk_size

                async for chunk in r.iter_bytes(CHUNK_SIZE):
                    if len(chunk) > 0:
                        await self.stop_ttfb_metrics()
                        # The audio is always 24 kHz, and the base class
                        # resamples it to the pipeline's rate.
                        frame = TTSAudioRawFrame(
                            chunk, OPENAI_SAMPLE_RATE, 1, context_id=context_id
                        )
                        yield frame
        except BadRequestError as e:
            yield ErrorFrame(error=f"Unknown error occurred: {e}")


@dataclass
class OpenAICompatibleTTSSettings(TTSSettings):
    """Settings for OpenAICompatibleTTSService.

    Fields the server does not know go in ``extra``. They are sent in the
    request body as they are, for example ``extra={"lang_code": "b"}``.

    Parameters:
        instructions: Instructions to guide voice synthesis, for servers that
            accept them. Not sent when ``None``.
        speed: Speech speed as a multiple of the voice's normal speed. Not sent
            when ``None``.
    """

    instructions: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    speed: float | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)


class OpenAICompatibleTTSService(TTSService):
    """Text-to-speech through a server that implements OpenAI's Speech API.

    Self-hosted and third-party TTS servers such as Kokoro-FastAPI, Speaches and
    LocalAI serve ``POST /v1/audio/speech`` in the same shape as OpenAI. This
    service sends each sentence to that endpoint and streams back the raw PCM
    audio it returns (``response_format="pcm"``).

    The server decides which models and voices exist, so any voice name is sent
    as given. ``OPENAI_API_KEY`` is never read: pass ``api_key`` when the server
    needs one.

    Example::

        tts = OpenAICompatibleTTSService(
            base_url="http://localhost:8880/v1",
            settings=OpenAICompatibleTTSService.Settings(
                model="kokoro",
                voice="af_heart",
            ),
        )
    """

    Settings = OpenAICompatibleTTSSettings
    _settings: Settings

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str | None = None,
        http_client: AsyncHTTPClient | None = None,
        audio_sample_rate: int = OPENAI_SAMPLE_RATE,
        sample_rate: int | None = None,
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize the OpenAI-compatible TTS service.

        Args:
            base_url: Base URL of the server's OpenAI-compatible API, including
                the version path, e.g. ``"http://localhost:8880/v1"``.
            api_key: API key for a server that requires one. If None, no key is
                sent, and ``OPENAI_API_KEY`` is not read.
            http_client: Custom async HTTP client for API requests, e.g. one with
                a longer request timeout. Prefer ``openai.DefaultAsyncHttpxClient``.
                Defaults to None, which lets the SDK build its own client.
            audio_sample_rate: Sample rate in Hz of the 16-bit mono PCM the
                server returns. Defaults to 24000, OpenAI's rate, which most
                compatible servers use. The audio is resampled to ``sample_rate``.
            sample_rate: Output audio sample rate in Hz. If None, uses the
                pipeline's output rate.
            settings: Runtime-updatable settings. ``model`` and ``voice`` are
                required.
            **kwargs: Additional keyword arguments passed to TTSService.

        Raises:
            ValueError: If ``base_url``, ``settings.model`` or ``settings.voice``
                is missing, or ``audio_sample_rate`` is not positive.
        """
        if not base_url:
            raise ValueError(f"{type(self).__name__} requires a base_url.")
        if audio_sample_rate <= 0:
            raise ValueError("audio_sample_rate must be a positive number of Hz.")

        default_settings = self.Settings(
            model=None,
            voice=None,
            language=None,
            instructions=None,
            speed=None,
        )
        if settings is not None:
            default_settings.apply_update(settings)

        if not default_settings.model:
            raise ValueError(f"{type(self).__name__} requires settings.model.")
        if not default_settings.voice:
            raise ValueError(f"{type(self).__name__} requires settings.voice.")

        super().__init__(
            sample_rate=sample_rate,
            push_start_frame=True,
            push_stop_frames=True,
            settings=default_settings,
            **kwargs,
        )

        self._audio_sample_rate = audio_sample_rate
        # The OpenAI client reads OPENAI_API_KEY when it gets no key, and would
        # send it to this server. A placeholder keeps it from doing that.
        self._client = AsyncOpenAI(
            api_key=api_key or "not-needed", base_url=base_url, http_client=http_client
        )

    def can_generate_metrics(self) -> bool:
        """Check if this service can generate processing metrics.

        Returns:
            True, as this service supports metrics generation.
        """
        return True

    def _build_speech_params(self, text: str) -> dict[str, Any]:
        """Build the keyword arguments for one Speech API request.

        Args:
            text: The text to synthesize.

        Returns:
            The arguments for ``audio.speech.with_streaming_response.create``.
        """
        params: dict[str, Any] = {
            "input": text,
            "model": self._settings.model,
            "voice": self._settings.voice,
            "response_format": "pcm",
        }
        if self._settings.instructions is not None:
            params["instructions"] = self._settings.instructions
        if self._settings.speed is not None:
            params["speed"] = self._settings.speed
        extra_body = {k: v for k, v in self._settings.extra.items() if v is not None}
        if extra_body:
            params["extra_body"] = extra_body
        return params

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        """Generate speech from text through the server's Speech API.

        Args:
            text: The text to synthesize into speech.
            context_id: The context ID for tracking audio frames.

        Yields:
            Frame: Audio frames containing the synthesized speech data.
        """
        try:
            async with self._client.audio.speech.with_streaming_response.create(
                **self._build_speech_params(text)
            ) as r:
                await self.start_tts_usage_metrics(text)

                ttfb_stopped = False
                # PCM is 16-bit, so a chunk boundary may split a sample. Carry
                # the odd byte over to the next chunk.
                remainder = b""
                async for chunk in r.iter_bytes(self.chunk_size):
                    audio = remainder + chunk
                    usable = len(audio) - len(audio) % 2
                    remainder = audio[usable:]
                    if not usable:
                        continue
                    if not ttfb_stopped:
                        await self.stop_ttfb_metrics()
                        ttfb_stopped = True
                    yield TTSAudioRawFrame(
                        audio[:usable], self._audio_sample_rate, 1, context_id=context_id
                    )
        except APIError as e:
            yield ErrorFrame(error=f"{self} error getting audio: {e}", exception=e)


OPENAI_REALTIME_TTS_INSTRUCTIONS = (
    "You are a text-to-speech engine. Read the user's message aloud exactly as written, "
    "word for word, in the language it is written in. Do not answer it, comment on it, "
    "translate it, or add or leave out any words."
)


def _is_reasoning_model(model: str) -> bool:
    """Whether a Realtime model takes a reasoning effort (``gpt-realtime-2`` and later).

    Matched by prefix, since the dated ``gpt-realtime-2025-08-28`` snapshot of
    the original ``gpt-realtime`` contains ``gpt-realtime-2`` too.
    """
    return model == "gpt-realtime-2" or model.startswith(("gpt-realtime-2.", "gpt-realtime-2-"))


@dataclass
class OpenAIRealtimeTTSSettings(TTSSettings):
    """Settings for OpenAIRealtimeTTSService.

    Parameters:
        instructions: How to deliver the speech (tone, pace, accent, emotion). Added
            to the service's own instructions, which keep the model reading the text
            word for word.
        speed: Speech speed as a multiple of the voice's normal speed (0.25 to 1.5).
        reasoning_effort: Reasoning effort for reasoning-capable models
            (``gpt-realtime-2`` and later), which reading text aloud needs little of.
            Not sent for other models. ``None`` leaves the server's default in place.
    """

    instructions: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    speed: float | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    reasoning_effort: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)


class OpenAIRealtimeTTSService(WebsocketTTSService):
    """OpenAI text-to-speech service using the Realtime API.

    Each sentence is sent as an out-of-band response (``conversation: "none"``)
    with instructions to read it aloud word for word, so the text never becomes
    part of a conversation and the model sees nothing but the text it is reading.
    Every sentence gets an audio context of its own, named in its response's
    metadata, so responses run in parallel and their 24 kHz PCM audio still
    plays in order.

    Example::

        tts = OpenAIRealtimeTTSService(
            api_key=os.getenv("OPENAI_API_KEY"),
            settings=OpenAIRealtimeTTSService.Settings(
                voice="marin",
                instructions="Speak in a warm, friendly tone.",
            ),
        )
    """

    Settings = OpenAIRealtimeTTSSettings
    _settings: Settings

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "wss://api.openai.com/v1/realtime",
        sample_rate: int | None = None,
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize the OpenAI Realtime TTS service.

        Args:
            api_key: OpenAI API key for authentication.
            base_url: WebSocket base URL for the Realtime API.
            sample_rate: Output audio sample rate in Hz. The Realtime API's 24 kHz
                audio is resampled to it. If None, uses the pipeline's output rate.
            settings: Runtime-updatable settings.
            **kwargs: Additional arguments passed to WebsocketTTSService.
        """
        default_settings = self.Settings(
            model="gpt-realtime-2.1-mini",
            voice="marin",
            language=None,
            instructions=None,
            speed=None,
            reasoning_effort="minimal",
        )

        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            sample_rate=sample_rate,
            push_start_frame=True,
            # Responses run in parallel, so each sentence needs its own audio
            # context to keep its audio from interleaving with the others.
            reuse_context_id_within_turn=False,
            settings=default_settings,
            **kwargs,
        )

        if self._is_streaming_tokens:
            logger.warning(
                f"{self} speaks each piece of text as its own response, so streaming tokens "
                "makes every token a separate utterance. Use TextAggregationMode.SENTENCE."
            )

        self._api_key = api_key
        self._base_url = base_url
        self._receive_task = None
        # The audio context each response in flight speaks into.
        self._response_contexts: dict[str, str] = {}

    def can_generate_metrics(self) -> bool:
        """Check if this service can generate processing metrics.

        Returns:
            True, as this service supports metrics generation.
        """
        return True

    async def _update_settings(self, delta: TTSSettings) -> dict[str, Any]:
        """Apply a settings delta.

        The model is part of the connection URL, so changing it reconnects. Speed
        is a session setting, sent with a ``session.update``. The rest apply to
        the next response.

        Args:
            delta: A :class:`TTSSettings` (or ``OpenAIRealtimeTTSService.Settings``) delta.

        Returns:
            Dict mapping changed field names to their previous values.
        """
        changed = await super()._update_settings(delta)
        if "model" in changed:
            await self._disconnect()
            await self._connect()
        elif "speed" in changed:
            await self._send_session_update()
        return changed

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the service and connect.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        await self._connect()

    # ------------------------------------------------------------------
    # WebSocket connection management
    # ------------------------------------------------------------------

    async def _connect(self):
        """Connect to the Realtime API and start receiving."""
        await super()._connect()
        await self._connect_websocket()
        if self._websocket and not self._receive_task:
            self._receive_task = self.create_task(self._receive_task_handler(self._report_error))

    async def _disconnect(self):
        """Disconnect and clean up background tasks."""
        await super()._disconnect()
        if self._receive_task:
            await self.cancel_task(self._receive_task, timeout=1.0)
            self._receive_task = None
        await self._disconnect_websocket()

    async def _connect_websocket(self):
        """Establish the WebSocket connection to the Realtime API and configure it."""
        try:
            if self._websocket and self._websocket.state is State.OPEN:
                return

            self._response_contexts.clear()
            self._websocket = await self._websocket_connect(
                uri=f"{self._base_url}?model={self._settings.model}",
                additional_headers={"Authorization": f"Bearer {self._api_key}"},
            )
            # The server handles events in order, so responses requested from
            # here on use this configuration.
            await self._send_session_update()
            await self._call_event_handler("on_connected")
        except Exception as e:
            await self.push_error(
                error_msg=f"Error connecting to OpenAI Realtime TTS: {e}",
                exception=e,
            )
            self._websocket = None
            await self._call_event_handler("on_connection_error", f"{e}")

    async def _disconnect_websocket(self):
        """Close the WebSocket connection."""
        try:
            await self.stop_all_metrics()
            self._response_contexts.clear()
            if self._websocket:
                await self._websocket.close()
        except Exception as e:
            await self.push_error(error_msg=f"Error disconnecting: {e}", exception=e)
        finally:
            self._websocket = None
            await self._call_event_handler("on_disconnected")

    async def _ws_send(self, message: dict):
        """Send a JSON message over the WebSocket.

        Args:
            message: The message dict to serialize and send.
        """
        try:
            if not self._disconnecting and self._websocket:
                await self._websocket.send(json.dumps(message))
        except Exception as e:
            if self._disconnecting or not self._websocket:
                return
            await self.push_error(error_msg=f"Error sending message: {e}", exception=e)

    # ------------------------------------------------------------------
    # Client events
    # ------------------------------------------------------------------

    async def _send_session_update(self):
        """Configure the session for audio-only output."""
        # session.update keeps any field it leaves out, so speed is always sent:
        # clearing it has to reset the server to its default.
        speed = self._settings.speed
        output: dict[str, Any] = {
            "format": {"type": "audio/pcm", "rate": OPENAI_SAMPLE_RATE},
            "speed": speed if speed is not None else 1.0,
        }
        await self._ws_send(
            {
                "type": "session.update",
                "session": {
                    "type": "realtime",
                    "output_modalities": ["audio"],
                    "instructions": OPENAI_REALTIME_TTS_INSTRUCTIONS,
                    "audio": {"input": {"turn_detection": None}, "output": output},
                },
            }
        )

    def _response_instructions(self) -> str:
        """Build the instructions for a response, with any delivery instructions."""
        if self._settings.instructions:
            return (
                f"{OPENAI_REALTIME_TTS_INSTRUCTIONS}\n\n"
                f"Delivery instructions: {self._settings.instructions}"
            )
        return OPENAI_REALTIME_TTS_INSTRUCTIONS

    async def _send_response_create(self, text: str, context_id: str):
        """Request speech for a sentence, to be spoken into its audio context.

        Args:
            text: The text to speak.
            context_id: The audio context its audio goes to.
        """
        response: dict[str, Any] = {
            "conversation": "none",
            "output_modalities": ["audio"],
            "instructions": self._response_instructions(),
            "audio": {"output": {"voice": self._settings.voice}},
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": text}],
                }
            ],
            "metadata": {"context_id": context_id},
        }
        if self._settings.reasoning_effort and _is_reasoning_model(str(self._settings.model)):
            response["reasoning"] = {"effort": self._settings.reasoning_effort}
        await self._ws_send({"type": "response.create", "response": response})

    async def _cancel_response(self, response_id: str):
        """Cancel a response and forget its context.

        Args:
            response_id: The response to cancel.
        """
        self._response_contexts.pop(response_id, None)
        await self._ws_send({"type": "response.cancel", "response_id": response_id})

    # ------------------------------------------------------------------
    # Server event handling
    # ------------------------------------------------------------------

    async def _receive_messages(self):
        """Receive and dispatch server events.

        Called by ``WebsocketService._receive_task_handler``, which reconnects
        on connection errors.
        """
        if not self._websocket:
            raise Exception("Websocket not connected")
        async for message in self._websocket:
            try:
                evt = json.loads(message)
            except json.JSONDecodeError:
                logger.warning(f"{self} failed to parse WebSocket message")
                continue

            evt_type = evt.get("type", "")

            if evt_type == "response.created":
                await self._handle_response_created(evt)
            elif evt_type == "response.output_audio.delta":
                await self._handle_audio_delta(evt)
            elif evt_type == "response.done":
                await self._handle_response_done(evt)
            elif evt_type == "error":
                await self._handle_error(evt)
            else:
                logger.trace(f"{self} unhandled event: {evt_type}")

    async def _handle_response_created(self, evt: dict):
        """Map a new response to the audio context named in its metadata.

        A response whose context was interrupted before the response existed
        is cancelled here.

        Args:
            evt: The ``response.created`` event.
        """
        response = evt.get("response", {})
        response_id = response.get("id")
        context_id = (response.get("metadata") or {}).get("context_id")
        if not response_id or not context_id:
            return
        self._response_contexts[response_id] = context_id
        if not self.audio_context_available(context_id):
            await self._cancel_response(response_id)

    async def _handle_audio_delta(self, evt: dict):
        """Append a chunk of a response's audio to its audio context.

        Args:
            evt: The ``response.output_audio.delta`` event.
        """
        context_id = self._response_contexts.get(evt.get("response_id", ""))
        delta = evt.get("delta")
        if not context_id or not delta or not self.audio_context_available(context_id):
            return
        await self.stop_ttfb_metrics()
        # The session's audio is always 24 kHz, and the base class resamples it
        # to the pipeline's rate.
        frame = TTSAudioRawFrame(
            audio=base64.b64decode(delta),
            sample_rate=OPENAI_SAMPLE_RATE,
            num_channels=1,
            context_id=context_id,
        )
        await self.append_to_audio_context(context_id, frame)

    async def _handle_response_done(self, evt: dict):
        """Close the audio context of a finished response.

        Args:
            evt: The ``response.done`` event.
        """
        response = evt.get("response", {})
        context_id = self._response_contexts.pop(response.get("id", ""), None)
        if not context_id:
            return

        status = response.get("status")
        if status in ("failed", "incomplete"):
            details = response.get("status_details") or {}
            await self.push_error(error_msg=f"OpenAI Realtime TTS response {status}: {details}")

        if self.audio_context_available(context_id):
            await self.append_to_audio_context(context_id, TTSStoppedFrame(context_id=context_id))
            await self.remove_audio_context(context_id)

    async def _handle_error(self, evt: dict):
        """Report an error event.

        Error events leave the session open, so the service keeps going. A
        rejected request produces no audio, and its audio context ends once it
        has been quiet for the stop frame timeout.

        Args:
            evt: The error event.
        """
        error = evt.get("error", {})
        error_msg = error.get("message", "Unknown error")
        error_code = error.get("code", "")
        if error_code == "response_cancel_not_active":
            # The response ended before its cancel arrived.
            logger.debug(f"{self} {error_msg}")
            return
        await self.push_error(error_msg=f"OpenAI Realtime TTS error [{error_code}]: {error_msg}")

    # ------------------------------------------------------------------
    # Interruption handling
    # ------------------------------------------------------------------

    async def on_audio_context_interrupted(self, context_id: str):
        """Cancel the response speaking into an interrupted audio context.

        Args:
            context_id: The ID of the audio context that was interrupted.
        """
        await self.stop_all_metrics()
        for response_id, response_context_id in list(self._response_contexts.items()):
            if response_context_id == context_id:
                await self._cancel_response(response_id)
        await super().on_audio_context_interrupted(context_id)

    # ------------------------------------------------------------------
    # TTS generation
    # ------------------------------------------------------------------

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        """Request speech for text.

        Audio arrives on the WebSocket receive task.

        Args:
            text: The text to synthesize into speech.
            context_id: The context ID for tracking audio frames.

        Yields:
            None, as audio is delivered by the receive task.
        """
        try:
            if not self._websocket or self._websocket.state is State.CLOSED:
                await self._connect()
            await self._send_response_create(text, context_id)
            await self.start_tts_usage_metrics(text)
            yield None
        except Exception as e:
            yield ErrorFrame(error=f"OpenAI Realtime TTS error: {e}")
