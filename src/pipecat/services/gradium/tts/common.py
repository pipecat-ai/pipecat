#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Websocket connection and message handling shared by the Gradium TTS services."""

import base64
import json
from collections.abc import AsyncGenerator
from dataclasses import asdict, dataclass
from typing import Any, ClassVar

from loguru import logger
from websockets import ConnectionClosedOK
from websockets.protocol import State

from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
)
from pipecat.processors.frame_processor import FrameProcessorSetup
from pipecat.services.gradium.utils import GradiumLogLevel, log_server_message
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import WebsocketTTSService
from pipecat.utils.tracing.service_decorators import traced_tts

SAMPLE_RATE = 48000


@dataclass
class GradiumTTSJsonConfig:
    """Advanced model settings sent as a Gradium request's ``json_config``.

    Fields left as None are not sent, so the server applies its own default.
    The server rejects a value out of its range when the request opens.

    Parameters:
        temp: Sampling temperature. Lower is more deterministic, 0.0 fully so.
            The server's default is 0.7.
        padding_bonus: Speech speed: negative is faster, positive slower. The
            server's default is 0.0.
        rewrite_rules: Text rewriting applied before synthesis: a language
            (``"en"``, ``"fr"``, ``"fr-be"``, ``"fr-ch"``, ``"de"``, ``"es"``,
            ``"pt"``) enables all of its rules, ``"none"`` disables rewriting.
            The server's default is the voice's language.
    """

    temp: float | None = None
    padding_bonus: float | None = None
    rewrite_rules: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return the fields that are set, as the ``json_config`` object to send."""
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass
class _GradiumRequest:
    """State for an open Gradium request.

    Parameters:
        setup: Setup message sent to the server.
        speaker: Speaker override for this request, if set.
    """

    setup: dict[str, Any]
    speaker: int | None = None


class GradiumTTSBase(WebsocketTTSService):
    """Base class for the Gradium TTS services.

    Every audio context is a request of its own, multiplexed on one websocket:
    it opens with a ``setup`` message carrying the context ID as
    ``client_req_id``, which the server echoes on everything it sends back for
    that request, and ends with ``end_of_stream``. Subclasses build the
    ``setup`` and ``text`` messages.
    """

    JsonConfig = GradiumTTSJsonConfig

    #: Settings carried by the ``setup`` message when a new request opens.
    SETUP_FIELDS: ClassVar[frozenset[str]] = frozenset()
    #: Settings read for every ``text`` message, so a change applies to the next one.
    LIVE_FIELDS: ClassVar[frozenset[str]] = frozenset()

    def __init__(
        self,
        *,
        api_key: str,
        url: str,
        json_config: str | dict[str, Any] | None,
        log_level: GradiumLogLevel | None,
        settings: TTSSettings,
        **kwargs,
    ):
        """Initialize the Gradium TTS service.

        Args:
            api_key: Gradium API key for authentication.
            url: Gradium websocket API endpoint.
            json_config: Additional model settings, sent with every request.
            log_level: Lowest level of the server's log messages to receive.
            settings: The service's complete settings.
            **kwargs: Additional arguments passed to the parent class.
        """
        super().__init__(
            push_stop_frames=True,
            push_start_frame=True,
            push_text_frames=False,
            pause_frame_processing=True,
            sample_rate=SAMPLE_RATE,
            settings=settings,
            **kwargs,
        )

        self._api_key = api_key
        self._url = url
        self._json_config = json_config
        self._log_level = log_level

        self._receive_task = None
        self._requests: dict[str, _GradiumRequest] = {}

    def can_generate_metrics(self) -> bool:
        """Check if this service can generate processing metrics.

        Returns:
            True, as Gradium service supports metrics generation.
        """
        return True

    async def _update_settings(self, delta: TTSSettings) -> dict[str, Any]:
        """Apply a settings delta and warn about unsupported fields.

        Args:
            delta: A settings delta.

        Returns:
            Dict mapping changed field names to their previous values.
        """
        changed = await super()._update_settings(delta)
        self._warn_unhandled_updated_settings(changed.keys() - self.SETUP_FIELDS - self.LIVE_FIELDS)
        return changed

    def _build_setup_msg(self, context_id: str) -> dict[str, Any]:
        """Build the ``setup`` message that opens a request.

        Args:
            context_id: Context ID to use as ``client_req_id``.
        """
        setup_msg: dict[str, Any] = {
            "type": "setup",
            "output_format": "pcm",
            "close_ws_on_eos": False,
            "client_req_id": context_id,
        }
        if self._settings.model:
            setup_msg["model_name"] = self._settings.model
        if self._json_config is not None:
            setup_msg["json_config"] = self._json_config
        if self._log_level is not None:
            setup_msg["log_level"] = self._log_level
        return setup_msg

    def _build_text_msg(self, text: str, context_id: str) -> dict[str, Any]:
        """Build the ``text`` message that sends text to a request.

        Args:
            text: The text to synthesize.
            context_id: Context ID to use as ``client_req_id``.
        """
        return {"type": "text", "text": text, "client_req_id": context_id}

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the service and connect.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        await self._connect()

    async def stop(self, frame: EndFrame):
        """Stop the service and close connection.

        Args:
            frame: The end frame.
        """
        await super().stop(frame)
        await self._disconnect()

    async def cancel(self, frame: CancelFrame):
        """Cancel current operation and clean up.

        Args:
            frame: The cancel frame.
        """
        await super().cancel(frame)
        await self._disconnect()

    async def _connect(self):
        """Establish websocket connection and start receive task."""
        await super()._connect()

        logger.debug(f"{self}: connecting")

        # If the server disconnected, cancel the receive-task so that it can be reset below.
        if self._websocket is None or self._websocket.state is not State.OPEN:
            if self._receive_task:
                await self.cancel_task(self._receive_task)
                self._receive_task = None

        await self._connect_websocket()

        if self._websocket and not self._receive_task:
            logger.debug(f"{self}: setting receive task")
            self._receive_task = self.create_task(self._receive_task_handler(self._report_error))

    async def _disconnect(self):
        """Close websocket connection and clean up tasks."""
        await super()._disconnect()

        logger.debug(f"{self}: disconnecting")
        if self._receive_task:
            await self.cancel_task(self._receive_task)
            self._receive_task = None

        await self._disconnect_websocket()

    async def _connect_websocket(self):
        """Connect to Gradium websocket API with configured settings."""
        try:
            if self._websocket and self._websocket.state is State.OPEN:
                return

            headers = {"x-api-key": self._api_key, "x-api-source": "pipecat"}
            self._websocket = await self._websocket_connect(self._url, additional_headers=headers)
            self._requests.clear()

            await self._call_event_handler("on_connected")
        except Exception as e:
            await self.push_error(error_msg=f"Unknown error occurred: {e}", exception=e)
            self._websocket = None
            await self._call_event_handler("on_connection_error", f"{e}")

    async def _disconnect_websocket(self):
        """Close websocket connection and reset state."""
        try:
            await self.stop_all_metrics()
            if self._websocket:
                await self._websocket.close()
        except Exception as e:
            await self.push_error(error_msg=f"Unknown error occurred: {e}", exception=e)
        finally:
            self._websocket = None
            self._requests.clear()
            await self._call_event_handler("on_disconnected")

    def _get_websocket(self):
        """Get active websocket connection or raise exception."""
        if self._websocket:
            return self._websocket
        raise Exception("Websocket not connected")

    async def flush_audio(self, context_id: str | None = None):
        """Flush any pending audio synthesis."""
        flush_id = context_id or self.get_active_audio_context_id()
        if not flush_id or not self._websocket:
            return
        try:
            msg = {"type": "end_of_stream", "client_req_id": flush_id}
            await self._websocket.send(json.dumps(msg))
        except ConnectionClosedOK:
            logger.debug(f"{self}: connection closed normally during flush")
        except Exception as e:
            logger.error(f"{self} exception: {e}")

    async def on_audio_context_interrupted(self, context_id: str):
        """Called when an audio context is cancelled due to an interruption.

        No WebSocket message is needed — audio from the interrupted
        ``client_req_id`` will be silently dropped by the base class once the
        audio context no longer exists.
        """
        await self.stop_all_metrics()
        await super().on_audio_context_interrupted(context_id)

    async def on_audio_context_completed(self, context_id: str):
        """Called after an audio context has finished playing all of its audio.

        No close message is needed: Gradium signals completion with an
        ``end_of_stream`` message (handled in ``_receive_messages``), after
        which the server-side context is already closed.
        """
        await super().on_audio_context_completed(context_id)

    async def _receive_messages(self):
        """Process incoming websocket messages, demultiplexing by client_req_id."""
        # TODO(laurent): This should not be necessary as it should happen when
        # receiving the messages but this does not seem to always be the case
        # and that may lead to a busy polling loop.
        if self._websocket and self._websocket.state is State.CLOSED:
            raise ConnectionClosedOK(None, None)
        async for message in self._get_websocket():
            msg = json.loads(message)
            ctx_id = msg.get("client_req_id")

            if msg["type"] == "audio":
                if not ctx_id or not self.audio_context_available(ctx_id):
                    continue
                frame = TTSAudioRawFrame(
                    audio=base64.b64decode(msg["audio"]),
                    sample_rate=self.sample_rate,
                    num_channels=1,
                    context_id=ctx_id,
                )
                await self.append_to_audio_context(ctx_id, frame)

            elif msg["type"] == "text":
                if ctx_id and self.audio_context_available(ctx_id):
                    await self.add_word_timestamps([(msg["text"], msg["start_s"])], ctx_id)

            elif msg["type"] == "ready":
                pass

            elif msg["type"] == "end_of_stream":
                if ctx_id and self.audio_context_available(ctx_id):
                    await self.append_to_audio_context(ctx_id, TTSStoppedFrame(context_id=ctx_id))
                    await self.remove_audio_context(ctx_id)
                if ctx_id:
                    self._requests.pop(ctx_id, None)
                await self.stop_all_metrics()

            elif msg["type"] == "log":
                log_server_message(msg)

            elif msg["type"] == "error":
                await self.push_frame(TTSStoppedFrame(context_id=ctx_id))
                await self.stop_all_metrics()
                await self.push_error(error_msg=f"Error: {msg.get('message', msg)}")

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        """Generate speech from text using Gradium's streaming API.

        Args:
            text: The text to convert to speech.
            context_id: Unique identifier for this TTS context.

        Yields:
            Frame: Audio frames containing the synthesized speech.
        """
        try:
            if not self._websocket or self._websocket.state is State.CLOSED:
                self._websocket = None
                await self._connect()

            try:
                ws = self._get_websocket()
                if context_id not in self._requests:
                    setup = self._build_setup_msg(context_id)
                    await ws.send(json.dumps(setup))
                    self._requests[context_id] = _GradiumRequest(setup)
                msg = self._build_text_msg(text=text, context_id=context_id)
                await ws.send(json.dumps(msg))
                await self.start_tts_usage_metrics(text)
            except Exception as e:
                yield ErrorFrame(error=f"Unknown error occurred: {e}")
                yield TTSStoppedFrame(context_id=context_id)
                await self._disconnect()
                await self._connect()
                return
            yield None
        except Exception as e:
            yield ErrorFrame(error=f"Unknown error occurred: {e}")
