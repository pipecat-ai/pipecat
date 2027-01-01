#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Soniox text-to-speech service implementation.

This module provides a WebSocket-based TTS service using the Soniox real-time
Text-to-Speech API. It streams text to the server incrementally and receives
audio back as base64-encoded chunks, multiplexed across multiple concurrent
streams by ``stream_id``.

Soniox API reference: https://soniox.com/docs/api-reference/tts/websocket-api
"""

import asyncio
import base64
import json
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any

from loguru import logger
from websockets.protocol import State

from pipecat.adapters.tts.base_expression_adapter import BaseExpressionAdapter
from pipecat.adapters.tts.services.soniox_adapter import SonioxExpressionAdapter
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
)
from pipecat.processors.frame_processor import FrameProcessorSetup
from pipecat.services.settings import TTSSettings
from pipecat.services.soniox.errors import classify_error_code
from pipecat.services.tts_service import TextAggregationMode, WebsocketTTSService
from pipecat.transcriptions.language import Language, resolve_language
from pipecat.utils.tracing.service_decorators import traced_tts
from pipecat.utils.types import NOT_GIVEN, NotGiven

# Soniox idle timeout is 20-30s; keepalive cadence must stay well inside it.
KEEPALIVE_INTERVAL_SECONDS = 20

# Soniox-supported sample rates for raw PCM formats
VALID_SAMPLE_RATES = {8000, 16000, 24000, 44100, 48000}


def language_to_soniox_tts_language(language: Language) -> str | None:
    """Convert a Pipecat Language to a Soniox TTS language code.

    For the full list of supported languages, see:
    https://soniox.com/docs/tts/concepts/languages
    """
    LANGUAGE_MAP = {
        Language.AF: "af",
        Language.AR: "ar",
        Language.AZ: "az",
        Language.BE: "be",
        Language.BG: "bg",
        Language.BN: "bn",
        Language.BS: "bs",
        Language.CA: "ca",
        Language.CS: "cs",
        Language.CY: "cy",
        Language.DA: "da",
        Language.DE: "de",
        Language.EL: "el",
        Language.EN: "en",
        Language.ES: "es",
        Language.ET: "et",
        Language.EU: "eu",
        Language.FA: "fa",
        Language.FI: "fi",
        Language.FR: "fr",
        Language.GL: "gl",
        Language.GU: "gu",
        Language.HE: "he",
        Language.HI: "hi",
        Language.HR: "hr",
        Language.HU: "hu",
        Language.ID: "id",
        Language.IS: "is",
        Language.IT: "it",
        Language.JA: "ja",
        Language.KK: "kk",
        Language.KN: "kn",
        Language.KO: "ko",
        Language.LT: "lt",
        Language.LV: "lv",
        Language.MK: "mk",
        Language.ML: "ml",
        Language.MR: "mr",
        Language.MS: "ms",
        Language.NB: "no",
        Language.NL: "nl",
        Language.NO: "no",
        Language.PA: "pa",
        Language.PL: "pl",
        Language.PT: "pt",
        Language.RO: "ro",
        Language.RU: "ru",
        Language.SK: "sk",
        Language.SL: "sl",
        Language.SQ: "sq",
        Language.SR: "sr",
        Language.SU: "su",
        Language.SV: "sv",
        Language.SW: "sw",
        Language.TA: "ta",
        Language.TE: "te",
        Language.TH: "th",
        Language.TL: "tl",
        Language.TR: "tr",
        Language.UK: "uk",
        Language.UR: "ur",
        Language.UZ: "uz",
        Language.VI: "vi",
        Language.ZH: "zh",
    }
    return resolve_language(language, LANGUAGE_MAP, use_base_code=True)


@dataclass
class SonioxTTSSettings(TTSSettings):
    """Settings for SonioxTTSService.

    ``voice``, ``model``, ``language``, ``speed``, ``reduce_silence`` and
    ``client_reference_id`` travel in the per-stream config message, so changing
    any of them does not require reconnecting the WebSocket. The current context
    is flushed so the next stream opens with the new values.

    Parameters:
        voice: Voice name (e.g. ``"Adrian"``) or the UUID of a cloned voice in
            the project owning the API key.
        speed: Speech rate multiplier in the range 0.7-1.3. ``None`` leaves it
            unset and uses the Soniox server default (1.0).
        reduce_silence: Shorten the pauses between words so the speech flows
            more tightly, without changing how fast the words themselves are
            spoken. Only models whose catalogue entry reports
            ``supports_silence_reduction`` accept it. ``None`` leaves it unset
            and uses the Soniox server default (false).
        client_reference_id: Client-defined identifier recorded with each
            request in the Soniox usage logs, for attributing usage to a
            customer or session. Ignored for temporary API keys.
    """

    speed: float | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    reduce_silence: bool | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    client_reference_id: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)


class SonioxTTSService(WebsocketTTSService):
    """Soniox WebSocket TTS service with streaming text-in, streaming audio-out.

    Streams text incrementally to Soniox's real-time TTS endpoint and routes the
    returned base64-encoded audio back as :class:`TTSAudioRawFrame` frames.
    Multiple concurrent streams are multiplexed over a single WebSocket
    connection via Pipecat's audio-context mechanism (mapped to Soniox's
    ``stream_id``). Supports up to 5 concurrent streams per connection.

    For complete API documentation, see:
    https://soniox.com/docs/api-reference/tts/websocket-api
    """

    Settings = SonioxTTSSettings
    _settings: Settings

    def __init__(
        self,
        *,
        api_key: str,
        url: str = "wss://tts-rt.soniox.com/tts-websocket",
        sample_rate: int | None = None,
        audio_format: str = "pcm_s16le",
        settings: Settings | None = None,
        text_aggregation_mode: TextAggregationMode | None = None,
        append_trailing_space: bool = True,
        **kwargs,
    ):
        """Initialize the Soniox TTS service.

        Args:
            api_key: Soniox API key for authentication. Create API keys at
                https://console.soniox.com.
            url: WebSocket URL for the Soniox TTS endpoint.
            sample_rate: Output sample rate in Hz. Must be one of
                ``{8000, 16000, 24000, 44100, 48000}`` when using a raw PCM
                audio format. If ``None``, inherits from the pipeline.
            audio_format: Output audio format. Defaults to ``"pcm_s16le"``,
                which matches Pipecat's downstream audio pipeline.
            settings: Runtime-updatable settings. When provided alongside
                deprecated parameters, ``settings`` values take precedence.
            text_aggregation_mode: How to aggregate incoming text before
                synthesis. Defaults to ``TextAggregationMode.SENTENCE``.
            append_trailing_space: Whether to end each sentence with a space, as Soniox joins
                the texts of a turn without a separator. Applies in sentence aggregation
                mode only.
            **kwargs: Additional arguments passed to the parent service.
        """
        # Initialize default_settings
        default_settings = self.Settings(
            model="tts-rt-v2",
            voice="Bryce",
            language=Language.EN,
            speed=None,
            reduce_silence=None,
            client_reference_id=None,
        )

        # Settings delta (canonical API, always wins)
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            text_aggregation_mode=text_aggregation_mode,
            # We emit word-aligned TTSTextFrames from Soniox timestamps as audio
            # plays, so the base class must not push each sentence's text up front.
            push_text_frames=False,
            # We push TTSStoppedFrame ourselves when Soniox sends `terminated`.
            push_stop_frames=False,
            # Let the base class create audio contexts and emit TTSStartedFrame.
            push_start_frame=True,
            pause_frame_processing=False,
            append_trailing_space=append_trailing_space,
            sample_rate=sample_rate,
            settings=default_settings,
            **kwargs,
        )

        self._api_key = api_key
        self._url = url

        # Init-only audio format (not runtime-updatable).
        self._audio_format = audio_format

        # Tracks which context_ids have had their per-stream config sent.
        # Soniox rejects duplicate config for the same stream_id.
        self._configured_contexts: set[str] = set()

        # Streams cancelled on this connection. A stream can end on its own as its
        # cancel goes out, and Soniox answers that cancel with `invalid_stream_state`.
        self._cancelled_contexts: set[str] = set()

        # Per-stream word still being assembled across timestamp messages (a word's
        # characters can arrive split across messages). stream_id -> (word, start_s).
        self._partials: dict[str, tuple[str, float]] = {}

        self._receive_task: asyncio.Task | None = None

        self._v2_expression_adapter = SonioxExpressionAdapter()

    def get_expression_adapter(self) -> BaseExpressionAdapter:
        """The adapter for the model: audio tags on tts-rt-v2, otherwise none.

        Returns:
            The expression adapter for the current model.
        """
        model = self._settings.model
        if isinstance(model, str) and model.startswith("tts-rt-v2"):
            return self._v2_expression_adapter
        return super().get_expression_adapter()

    def can_generate_metrics(self) -> bool:
        """Check if this service can generate processing metrics.

        Returns:
            True, as Soniox TTS supports metrics generation.
        """
        return True

    def language_to_service_language(self, language: Language) -> str | None:
        """Convert a Language enum to a Soniox TTS language code.

        Args:
            language: The language to convert.

        Returns:
            The Soniox-specific language code, or None if not supported.
        """
        return language_to_soniox_tts_language(language)

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the service and connect.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        if self._audio_format.startswith("pcm_") and self.sample_rate not in VALID_SAMPLE_RATES:
            logger.warning(
                f"{self}: sample_rate={self.sample_rate} is not in Soniox supported rates "
                f"{sorted(VALID_SAMPLE_RATES)}; the server may reject the stream."
            )
        await self._connect()

    async def stop(self, frame: EndFrame):
        """Stop the Soniox TTS service.

        Args:
            frame: The end frame.
        """
        await super().stop(frame)
        await self._disconnect()

    async def cancel(self, frame: CancelFrame):
        """Cancel the Soniox TTS service.

        Args:
            frame: The cancel frame.
        """
        await super().cancel(frame)
        await self._disconnect()

    async def flush_audio(self, context_id: str | None = None):
        """Flush any pending audio and finalize the current stream.

        Args:
            context_id: The specific context to flush. If ``None``, falls back
                to the currently active context.
        """
        flush_id = context_id or self.get_active_audio_context_id()
        if not flush_id or not self._websocket:
            return
        logger.trace(f"{self}: flushing audio for stream {flush_id}")
        msg = {"text": "", "text_end": True, "stream_id": flush_id}
        await self._websocket.send(json.dumps(msg))

    async def _close_stream(self, context_id: str):
        """Cancel a Soniox stream and forget local state.

        Mirrors Inworld's ``_close_context``. ``cancel:true`` works on a stream
        in any state (Soniox replies with ``terminated``). Gated on
        ``_configured_contexts`` because ``cancel`` on a stream_id Soniox
        never saw would error. A stream that ends on its own as the cancel goes
        out has Soniox answer ``invalid_stream_state`` instead, which
        ``_receive_messages`` expects for a cancelled stream.
        """
        if context_id in self._configured_contexts:
            if self._websocket and self._websocket.state is State.OPEN:
                try:
                    msg = {"stream_id": context_id, "cancel": True}
                    await self._websocket.send(json.dumps(msg))
                    self._cancelled_contexts.add(context_id)
                except Exception as e:
                    logger.warning(f"{self}: failed to cancel stream {context_id}: {e}")
        self._configured_contexts.discard(context_id)

    async def on_turn_context_created(self, context_id: str):
        """Eagerly open the Soniox stream when a new turn context is created.

        Overlaps Soniox-side stream creation with sentence aggregation so the
        stream is ready by the time text reaches ``run_tts``.
        """
        try:
            await self._send_config(context_id)
        except Exception as e:
            logger.warning(f"{self}: failed to pre-open Soniox stream {context_id}: {e}")

    async def on_turn_context_completed(self):
        """Cancel any eagerly-opened Soniox stream that never received text.

        The base class sends ``text_end:true`` (via ``flush_audio``) for
        streams that received text — that already terminates the stream. For
        an empty turn (e.g., the LLM produced only tool calls), no text
        reaches ``run_tts`` and the eager-opened stream would otherwise sit
        until Soniox's per-stream idle timer fires. Cancel it here.
        """
        ctx_id = self._turn_context_id
        was_active = ctx_id is not None and self.audio_context_available(ctx_id)
        await super().on_turn_context_completed()
        if ctx_id is not None and not was_active:
            await self._close_stream(ctx_id)

    async def on_audio_context_interrupted(self, context_id: str):
        """Cancel the active Soniox stream when the bot is interrupted."""
        await self.stop_all_metrics()
        await self._close_stream(context_id)
        self._partials.pop(context_id, None)
        await super().on_audio_context_interrupted(context_id)

    async def _update_settings(self, delta: TTSSettings) -> dict[str, Any]:
        """Apply a settings delta, flushing the active stream if needed.

        All Soniox config fields live in the per-stream config message, so
        changes take effect on the next stream. The current stream is flushed
        so subsequent sentences in this turn open a fresh stream with the
        updated values.

        Args:
            delta: A TTS settings delta.

        Returns:
            Dict mapping changed field names to their previous values.
        """
        changed = await super()._update_settings(delta)
        if not changed:
            return changed

        if changed.keys() & {
            "voice",
            "model",
            "language",
            "speed",
            "reduce_silence",
            "client_reference_id",
        }:
            if self._turn_context_id:
                # Finalize the old context's still-pending sentence so its
                # already-heard prefix still emits progress frames (mirrors the
                # LLMFullResponseEnd / TTSSpeak close paths). A mid-sentence
                # settings change would otherwise abandon it before promotion,
                # dropping that prefix from the transcript.
                await self._push_sequencer_frames(
                    await self._aggregated_frame_sequencer.finalize(self._turn_context_id),
                    self._turn_context_id,
                )
            if self._turn_context_id and self.audio_context_available(self._turn_context_id):
                await self.flush_audio(context_id=self._turn_context_id)
            # Assign a new turn context ID so subsequent sentences in this turn
            # open a new Soniox stream with the updated settings.
            if self._turn_context_id:
                self._turn_context_id = None
                self._turn_context_id = self.create_context_id()

        return changed

    async def _connect(self):
        await super()._connect()

        await self._connect_websocket()

        if self._websocket:
            self._start_receive_task()

        if self._websocket:
            self._create_keepalive_task(interval=KEEPALIVE_INTERVAL_SECONDS)

    async def _disconnect(self):
        await super()._disconnect()

        if self._receive_task:
            await self.cancel_task(self._receive_task)
            self._receive_task = None

        await self._cancel_keepalive_task()

        await self._disconnect_websocket()

    async def _connect_websocket(self):
        try:
            if self._websocket and self._websocket.state is State.OPEN:
                return
            logger.debug("Connecting to Soniox TTS")
            self._websocket = await self._websocket_connect(
                self._url,
                additional_headers={"Authorization": f"Bearer {self._api_key}"},
            )
            await self._call_event_handler("on_connected")
        except Exception as e:
            self._websocket = None
            await self.push_error(error_msg=f"Unable to connect to Soniox TTS: {e}", exception=e)
            await self._call_event_handler("on_connection_error", f"{e}")

    async def _disconnect_websocket(self):
        try:
            await self.stop_all_metrics()
            if self._websocket:
                logger.debug("Disconnecting from Soniox TTS")
                await self._websocket.close()
        except Exception as e:
            await self.push_error(error_msg=f"Error closing Soniox websocket: {e}", exception=e)
        finally:
            self._configured_contexts.clear()
            self._cancelled_contexts.clear()
            self._partials.clear()
            self._websocket = None
            await self._call_event_handler("on_disconnected")

    def _get_websocket(self):
        if self._websocket:
            return self._websocket
        raise Exception("Websocket not connected")

    def _build_config_msg(self, context_id: str) -> dict[str, Any]:
        """Build the per-stream configuration message for a new stream_id."""
        s = self._settings
        config: dict[str, Any] = {
            "stream_id": context_id,
            "model": s.model,
            "voice": s.voice,
            "audio_format": self._audio_format,
        }
        if s.language is not None:
            config["language"] = s.language
        if s.speed is not None:
            config["speed"] = s.speed
        if s.reduce_silence is not None:
            config["reduce_silence"] = s.reduce_silence
        if s.client_reference_id is not None:
            config["client_reference_id"] = s.client_reference_id
        # Character-level timestamps drive the word-aligned TTSTextFrames.
        config["return_timestamps"] = True
        if self._audio_format.startswith("pcm_"):
            config["sample_rate"] = self.sample_rate
        return config

    async def _send_config(self, context_id: str):
        """Send the per-stream config for ``context_id``, idempotently.

        Soniox rejects duplicate config for the same stream_id, so the set of
        already-configured contexts gates the send. Mirrors Inworld's
        ``_send_context``.
        """
        if context_id in self._configured_contexts:
            return
        config = self._build_config_msg(context_id)
        await self._get_websocket().send(json.dumps(config))
        self._configured_contexts.add(context_id)
        logger.trace(f"{self}: opened Soniox stream {context_id}")

    async def _send_keepalive(self):
        """Reset Soniox's idle timeout without triggering synthesis."""
        await self._get_websocket().send(json.dumps({"keep_alive": True}))
        logger.trace(f"{self}: sent Soniox keepalive")

    def _is_chinese_or_japanese_language(self) -> bool:
        """Whether the current language is written without spaces between words.

        Chinese and Japanese never use spaces, so their timestamps are emitted per
        character.
        """
        language = self._settings.language
        if language is None:
            return False
        code = language.value if isinstance(language, Language) else str(language)
        return code.split("-")[0].lower() in ("zh", "ja")

    def _to_word_times(self, stream_id: str, timestamps: dict[str, Any]) -> list[tuple[str, float]]:
        """Turn one Soniox timestamp message into ``(word, start_seconds)`` tuples.

        Soniox emits two parallel arrays::

            characters:                    ["H", "i", " ", "y", "o", "u"]
            character_start_times_seconds: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]

        which this turns into::

            [("Hi", 0.1), ("you", 0.4)]

        An audio tag is one word, spaces and all, such as ``[long pause]``, and
        the asterisks that stress a word, as in ``*really*``, are left out of it.
        """
        chars = timestamps.get("characters", [])
        starts = timestamps.get("character_start_times_seconds", [])
        if len(chars) != len(starts):
            logger.error(f"{self}: Soniox timestamp mismatch: {len(chars)} vs {len(starts)}")
            return []

        if self._is_chinese_or_japanese_language():
            return [(c, t) for c, t in zip(chars, starts) if c.isalnum()]

        current_word, word_start_time = self._partials.get(stream_id, ("", 0.0))
        words_with_start_times: list[tuple[str, float]] = []
        for char, start in zip(chars, starts):
            if char == "*":
                continue
            in_tag = current_word.rfind("[") > current_word.rfind("]")
            if char == " " and not in_tag:
                if current_word:
                    words_with_start_times.append((current_word, word_start_time))
                    current_word = ""
            else:
                if not current_word:  # first character of a new word
                    word_start_time = start
                current_word += char
        self._partials[stream_id] = (current_word, word_start_time)
        return words_with_start_times

    async def _receive_messages(self):
        """Handle incoming WebSocket messages from Soniox.

        Routes audio, error, and terminal events to the appropriate audio
        contexts. A failed stream does not close the WebSocket; other active
        streams continue uninterrupted.
        """
        async for message in self._get_websocket():
            try:
                msg = json.loads(message)
            except json.JSONDecodeError:
                logger.warning(f"{self}: received non-JSON Soniox message: {message!r}")
                continue

            stream_id = msg.get("stream_id")

            error_code = msg.get("error_code")
            if error_code is not None:
                error_message = msg.get("error_message", "")
                error_type = msg.get("error_type", "")
                if error_type == "invalid_stream_state" and stream_id in self._cancelled_contexts:
                    # The stream ended before its cancel arrived: it is gone, as asked.
                    logger.debug(f"{self}: stream {stream_id} had already ended when cancelled")
                else:
                    await self.push_error(
                        error_msg=(
                            f"Soniox TTS error {error_code} {error_type} "
                            f"(stream {stream_id}): {error_message}"
                        ),
                        category=classify_error_code(error_code),
                    )
                if stream_id and self.audio_context_available(stream_id):
                    await self.append_to_audio_context(
                        stream_id, TTSStoppedFrame(context_id=stream_id)
                    )
                    await self.remove_audio_context(stream_id)
                self._partials.pop(stream_id, None)
                self._configured_contexts.discard(stream_id)
                self._cancelled_contexts.discard(stream_id)
                continue

            if msg.get("terminated"):
                if stream_id and self.audio_context_available(stream_id):
                    # Emit the buffered final word (no trailing space closed it).
                    final_word, start = self._partials.get(stream_id, ("", 0.0))
                    if final_word:
                        await self.add_word_timestamps([(final_word, start)], stream_id)
                    await self.append_to_audio_context(
                        stream_id, TTSStoppedFrame(context_id=stream_id)
                    )
                    await self.remove_audio_context(stream_id)
                self._partials.pop(stream_id, None)
                self._configured_contexts.discard(stream_id)
                continue

            audio_b64 = msg.get("audio")
            if audio_b64 and stream_id and self.audio_context_available(stream_id):
                await self.stop_ttfb_metrics()
                audio = base64.b64decode(audio_b64)
                frame = TTSAudioRawFrame(audio, self.sample_rate, 1, context_id=stream_id)
                await self.append_to_audio_context(stream_id, frame)

            timestamps = msg.get("timestamps")
            if timestamps and stream_id and self.audio_context_available(stream_id):
                words_with_start_times = self._to_word_times(stream_id, timestamps)
                if words_with_start_times:
                    await self.add_word_timestamps(
                        words_with_start_times,
                        stream_id,
                        includes_inter_frame_spaces=(
                            True if self._is_chinese_or_japanese_language() else None
                        ),
                    )

            # audio_end is informational; the real end-of-stream signal is
            # `terminated`, handled above.

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        """Stream text to Soniox and deliver synthesized audio asynchronously.

        The first ``run_tts`` call for a given ``context_id`` sends the
        per-stream config message; subsequent calls within the same stream
        send only text chunks. Audio arrives via the receive loop and is
        appended to the matching audio context.

        Args:
            text: The text to synthesize.
            context_id: The audio context (maps to Soniox ``stream_id``).

        Yields:
            ``None`` — audio frames are delivered out of band via the receive
            task and the audio-context queue.
        """
        try:
            try:
                await self._send_config(context_id)
                text_msg = {"text": text, "text_end": False, "stream_id": context_id}
                await self._get_websocket().send(json.dumps(text_msg))
                await self.start_tts_usage_metrics(text)
            except Exception as e:
                yield ErrorFrame(error=f"Unknown error occurred: {e}", exception=e)
                yield TTSStoppedFrame(context_id=context_id)
                await self._disconnect()
                await self._connect()
                return
            yield None
        except Exception as e:
            yield ErrorFrame(error=f"Unknown error occurred: {e}", exception=e)
