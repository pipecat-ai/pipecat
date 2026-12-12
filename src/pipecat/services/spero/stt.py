#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Spero speech-to-text service implementations.

Provides two STT services against Spero's Odesa-1 models:

- :class:`SperoSTTService`: Live streaming transcription over WebSocket
  (``wss://api.spero.audio/v1/audio/stream``).
- :class:`SperoHttpSTTService`: Segmented batch transcription over REST
  (``POST /v1/audio/transcriptions``), with optional SSE streaming.

See https://spero.audio/docs and https://spero.audio/speech-to-text.
"""

import asyncio
import io
import json
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import urlencode, urlparse

import aiohttp
from loguru import logger
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.protocol import State

from pipecat.frames.frames import (
    EndFrame,
    ErrorFrame,
    Frame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.settings import STTSettings
from pipecat.services.stt_latency import DEFAULT_TTFS_P99
from pipecat.services.stt_service import SegmentedSTTService, WebsocketSTTService
from pipecat.transcriptions.language import Language, resolve_language
from pipecat.utils.errors import ErrorCategory, classify_http_status_code
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.tracing.service_decorators import traced_stt
from pipecat.utils.types import NOT_GIVEN, NotGiven, assert_given, is_given

# Spero STT accepts 16 kHz mono signed 16-bit little-endian PCM.
SPERO_STT_SAMPLE_RATE = 16000
# How long stop() waits for Spero to return final transcripts and session_summary.
SESSION_CLOSE_TIMEOUT_SECS = 2.0

_PLAINTEXT_SCHEMES = ("http", "ws")
_LOOPBACK_HOSTS = ("localhost", "127.0.0.1", "::1")

_CLOSE_CODE_CATEGORIES: dict[int, ErrorCategory] = {
    4400: ErrorCategory.INVALID_REQUEST,
    4401: ErrorCategory.AUTHENTICATION,
    4402: ErrorCategory.QUOTA,
    4429: ErrorCategory.RATE_LIMIT,
    4503: ErrorCategory.SERVER,
}

_PERMANENT_CLOSE_CODES = frozenset({4400, 4401, 4402})

_LANGUAGE_MAP = {
    Language.AR: "ar",
    Language.BG: "bg",
    Language.BN: "bn",
    Language.CA: "ca",
    Language.CS: "cs",
    Language.DA: "da",
    Language.DE: "de",
    Language.EL: "el",
    Language.EN: "en",
    Language.ES: "es",
    Language.ET: "et",
    Language.FA: "fa",
    Language.FI: "fi",
    Language.FR: "fr",
    Language.HE: "he",
    Language.HI: "hi",
    Language.HR: "hr",
    Language.HU: "hu",
    Language.ID: "id",
    Language.IT: "it",
    Language.JA: "ja",
    Language.KO: "ko",
    Language.LT: "lt",
    Language.LV: "lv",
    Language.MS: "ms",
    Language.NB: "no",
    Language.NL: "nl",
    Language.NO: "no",
    Language.PL: "pl",
    Language.PT: "pt",
    Language.RO: "ro",
    Language.RU: "ru",
    Language.SK: "sk",
    Language.SL: "sl",
    Language.SV: "sv",
    Language.TH: "th",
    Language.TR: "tr",
    Language.UK: "uk",
    Language.VI: "vi",
    Language.ZH: "zh",
}


def language_to_spero_language(language: Language) -> str:
    """Convert a Pipecat Language enum to a Spero ISO language code.

    Regional variants normalize to their base ISO code (e.g., ``Language.EN_US``
    resolves to ``"en"``). Pass ``"auto"`` as a raw string to enable automatic
    language detection.

    Args:
        language: The Language enum value to convert.

    Returns:
        The Spero ISO language code.
    """
    return resolve_language(language, _LANGUAGE_MAP, use_base_code=True)


def _check_url(url: str, *, service: str, data: str) -> str:
    """Warn if an endpoint URL sends credentials and data over plaintext."""
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    if scheme in _PLAINTEXT_SCHEMES and parsed.hostname not in _LOOPBACK_HOSTS:
        logger.warning(
            f"{service} url is not encrypted ({scheme}://); "
            f"the API key and {data} are sent in plaintext"
        )
    return url


def _build_headers(api_key: str, *, zero_data_retention: bool = False) -> dict[str, str]:
    """Build Spero authentication and optional zero-data-retention headers."""
    headers = {"Authorization": f"Bearer {api_key}"}
    if zero_data_retention:
        headers["X-Data-Retention"] = "zero"
    return headers


def _describe_http_error(body: str) -> str:
    """Extract a readable message from a Spero HTTP or WebSocket error payload."""
    try:
        data = json.loads(body)
        error = data.get("error") if isinstance(data, dict) else None
        if isinstance(error, dict):
            msg = error.get("message") or error.get("detail") or body
            code = error.get("code")
            return f"{code}: {msg}" if code else str(msg)
        if isinstance(data, dict) and data.get("detail"):
            return str(data["detail"])
        if isinstance(data, dict) and data.get("message"):
            return str(data["message"])
    except (TypeError, ValueError):
        pass
    return body[:500].strip()


def _parse_frame_language(value: object) -> Language | None:
    """Convert a language code string into a Pipecat Language enum if valid."""
    if isinstance(value, Language):
        return value
    if not isinstance(value, str) or not value or value == "auto":
        return None
    try:
        return Language(value)
    except ValueError:
        return None


@dataclass
class SperoSTTSettings(STTSettings):
    """Settings for :class:`SperoSTTService`.

    Parameters:
        smart_format: Whether to apply punctuation, capitalization, and numeral
            formatting. ``None`` uses Spero's server default.
        transcription_mode: Transcription formatting style: ``"verbatim"``
            (default), ``"clean"``, or ``"verbatim_latin"``.
        vad_silence_ms: Silence duration in milliseconds (200-3000, default 600)
            after which Spero's VAD ends a turn.
        partial_ms: Interval in milliseconds (150-2000, default 320) between
            partial transcript events.
        vad_rms: RMS energy threshold (0.001-0.2, default 0.012) for Spero's
            voice activity detection.
        max_turn_s: Maximum turn duration in seconds (3.0-30.0, default 16.0)
            before Spero forces a final transcript.
    """

    smart_format: bool | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    transcription_mode: Literal["verbatim", "clean", "verbatim_latin"] | None | NotGiven = field(
        default_factory=lambda: NOT_GIVEN
    )
    vad_silence_ms: int | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    partial_ms: int | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    vad_rms: float | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    max_turn_s: float | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)


class SperoSTTService(WebsocketSTTService):
    """Spero live WebSocket speech-to-text service.

    Streams 16 kHz mono signed 16-bit little-endian PCM audio to Spero's
    ``/v1/audio/stream`` endpoint over WebSocket. Emits
    :class:`InterimTranscriptionFrame` on ``partial`` events and
    :class:`TranscriptionFrame` on ``final`` events. Sends ``{"type": "flush"}``
    when a local :class:`VADUserStoppedSpeakingFrame` arrives and
    ``{"type": "stop"}`` on graceful shutdown.

    Example::

        stt = SperoSTTService(
            api_key=os.environ["SPERO_API_KEY"],
            settings=SperoSTTService.Settings(
                model="odesa-1-pro",
                language=Language.EN,
            ),
        )
    """

    Settings = SperoSTTSettings
    _settings: Settings

    def __init__(
        self,
        *,
        api_key: str,
        url: str = "wss://api.spero.audio/v1/audio/stream",
        sample_rate: int | None = None,
        zero_data_retention: bool = False,
        settings: Settings | None = None,
        ttfs_p99_latency: float | None = DEFAULT_TTFS_P99,
        **kwargs,
    ):
        """Initialize the Spero WebSocket STT service.

        Args:
            api_key: Spero API key sent in the ``Authorization: Bearer`` header.
            url: Spero WebSocket streaming URL. Defaults to
                ``wss://api.spero.audio/v1/audio/stream``.
            sample_rate: Input audio sample rate in Hz. Audio is resampled to
                16 kHz before sending.
            zero_data_retention: Whether to send ``X-Data-Retention: zero`` on
                the WebSocket upgrade request.
            settings: Runtime-updatable STT settings.
            ttfs_p99_latency: P99 latency from speech end to final transcript in
                seconds.
            **kwargs: Additional arguments passed to ``WebsocketSTTService``.
        """
        default_settings = self.Settings(
            model="odesa-1-pro",
            language=Language.EN,
            smart_format=None,
            transcription_mode="verbatim",
            vad_silence_ms=600,
            partial_ms=320,
            vad_rms=0.012,
            max_turn_s=16.0,
        )
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            sample_rate=sample_rate,
            keepalive_timeout=10,
            keepalive_interval=5,
            settings=default_settings,
            ttfs_p99_latency=ttfs_p99_latency,
            **kwargs,
        )
        self._api_key = api_key
        self._url = _check_url(url, service="Spero STT", data="audio")
        self._zero_data_retention = zero_data_retention
        self._receive_task: asyncio.Task | None = None
        self._session_closed = asyncio.Event()

    def can_generate_metrics(self) -> bool:
        """Check if this service can generate processing metrics.

        Returns:
            True, as Spero STT supports TTFB and usage metrics.
        """
        return True

    def language_to_service_language(self, language: Language) -> str | None:
        """Convert a Pipecat Language enum to a Spero ISO language code.

        Args:
            language: The language to convert.

        Returns:
            The Spero ISO language code.
        """
        return language_to_spero_language(language)

    @property
    def send_sample_rate(self) -> int:
        """Get the sample rate Spero expects (16 kHz).

        Returns:
            16000 Hz.
        """
        return SPERO_STT_SAMPLE_RATE

    def _build_websocket_url(self) -> str:
        """Build the WebSocket URL with query parameters (never including the API key)."""
        params: dict[str, str] = {}
        model = assert_given(self._settings.model)
        if model:
            params["model"] = model
        language = assert_given(self._settings.language)
        if language:
            params["language"] = str(language)
        if is_given(self._settings.smart_format) and self._settings.smart_format is not None:
            params["smart_format"] = str(self._settings.smart_format).lower()
        if (
            is_given(self._settings.transcription_mode)
            and self._settings.transcription_mode is not None
        ):
            params["transcription_mode"] = self._settings.transcription_mode
        if is_given(self._settings.vad_silence_ms) and self._settings.vad_silence_ms is not None:
            params["vad_silence_ms"] = str(self._settings.vad_silence_ms)
        if is_given(self._settings.partial_ms) and self._settings.partial_ms is not None:
            params["partial_ms"] = str(self._settings.partial_ms)
        if is_given(self._settings.vad_rms) and self._settings.vad_rms is not None:
            params["vad_rms"] = str(self._settings.vad_rms)
        if is_given(self._settings.max_turn_s) and self._settings.max_turn_s is not None:
            params["max_turn_s"] = str(self._settings.max_turn_s)
        for key, value in self._settings.extra.items():
            if value is not None:
                params[key] = str(value).lower() if isinstance(value, bool) else str(value)

        if not params:
            return self._url
        separator = "&" if "?" in self._url else "?"
        return f"{self._url}{separator}{urlencode(params)}"

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the service and connect to Spero.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        await self._connect()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process incoming frames and flush Spero when local VAD stops speaking.

        Args:
            frame: The frame to process.
            direction: The direction of frame flow.
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, VADUserStoppedSpeakingFrame):
            if self._websocket and self._websocket.state is State.OPEN:
                await self._send_json({"type": "flush"})

    async def _update_settings(self, delta: STTSettings) -> dict[str, Any]:
        """Apply a settings delta and reconnect so updated query params take effect."""
        changed = await super()._update_settings(delta)
        if changed:
            await self._request_reconnect()
        return changed

    async def stop(self, frame: EndFrame):
        """Send a stop control frame, wait briefly for final transcripts, and disconnect.

        Args:
            frame: The end frame.
        """
        self._disconnecting = True
        if self._websocket and self._websocket.state is State.OPEN:
            await self._send_json({"type": "stop"})
            try:
                await asyncio.wait_for(self._session_closed.wait(), SESSION_CLOSE_TIMEOUT_SECS)
            except TimeoutError:
                logger.debug(f"{self} timed out waiting for Spero session_summary; closing")
        await super().stop(frame)

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        """Send 16 kHz PCM16 mono audio bytes to Spero over WebSocket.

        Args:
            audio: Raw signed 16-bit little-endian PCM bytes at 16 kHz.

        Yields:
            None; transcripts are pushed asynchronously from the receive task.
        """
        if audio and self._websocket and self._websocket.state is State.OPEN:
            try:
                await self._websocket.send(audio)
            except Exception as e:
                logger.warning(f"{self} failed to send audio: {e}")
        yield None

    async def _send_json(self, message: dict[str, Any]):
        if self._websocket and self._websocket.state is State.OPEN:
            try:
                await self._websocket.send(json.dumps(message))
            except Exception as e:
                logger.warning(f"{self} failed to send {message.get('type')}: {e}")

    async def _connect(self):
        await super()._connect()
        await self._connect_websocket()
        if not self._receive_task:
            self._receive_task = self.create_task(
                self._receive_task_handler(self._report_error), name="receive"
            )

    async def _disconnect(self):
        await super()._disconnect()
        if self._receive_task:
            await self.cancel_task(self._receive_task)
            self._receive_task = None
        await self._disconnect_websocket()

    async def _connect_websocket(self):
        try:
            if self._websocket and self._websocket.state is State.OPEN:
                return
            ws_url = self._build_websocket_url()
            logger.debug("Connecting to Spero STT")
            self._websocket = await self._websocket_connect(
                ws_url,
                additional_headers=_build_headers(
                    self._api_key, zero_data_retention=self._zero_data_retention
                ),
            )
            self._session_closed.clear()
            logger.info(f"{self} connected to Spero STT")
            await self._call_event_handler("on_connected")
        except Exception as e:
            self._websocket = None
            category = None
            detail = f"{e}"
            if isinstance(e, InvalidStatus):
                category = classify_http_status_code(e.response.status_code)
                body = e.response.body.decode(errors="replace") if e.response.body else ""
                if body:
                    detail = f"HTTP {e.response.status_code}: {_describe_http_error(body)}"
            error_msg = f"Unable to connect to Spero STT: {detail}"
            await self.push_error(error_msg=error_msg, exception=e, category=category)
            await self._call_event_handler("on_connection_error", error_msg)

    async def _disconnect_websocket(self):
        if not self._websocket:
            return
        try:
            logger.debug("Disconnecting from Spero STT")
            await self._websocket.close()
        except Exception as e:
            logger.warning(f"{self} error closing websocket: {e}")
        finally:
            self._websocket = None
            self._can_reconnect = True
            await self._call_event_handler("on_disconnected")

    @traced_stt
    async def _handle_transcription(
        self, transcript: str, is_final: bool, language: Language | None = None
    ):
        """Handle a transcription result with tracing."""
        pass

    async def _receive_messages(self):
        if not self._websocket:
            return
        try:
            async for message in self._websocket:
                if not isinstance(message, str):
                    continue
                try:
                    event = json.loads(message)
                except json.JSONDecodeError:
                    logger.warning(f"{self} ignoring non-JSON WebSocket message")
                    continue
                if isinstance(event, dict):
                    await self._handle_event(event)
        except ConnectionClosed as e:
            if self._disconnecting:
                self._session_closed.set()
                return
            code = e.rcvd.code if e.rcvd else None
            reason = e.rcvd.reason if e.rcvd else ""
            if code in _PERMANENT_CLOSE_CODES:
                category = _CLOSE_CODE_CATEGORIES[code]
                detail = f" ({reason})" if reason else ""
                await self._report_error(
                    ErrorFrame(
                        error=f"Spero STT WebSocket closed with code {code}{detail}",
                        exception=e,
                        category=category,
                    ),
                    force_treat_as_permanent=True,
                )
                self._disconnecting = True
                return
            if code in _CLOSE_CODE_CATEGORIES:
                logger.warning(
                    f"{self} Spero STT WebSocket closed with transient code {code}: {reason}"
                )
            raise

    async def _handle_event(self, event: dict[str, Any]):
        kind = event.get("type")
        language = _parse_frame_language(event.get("language") or self._settings.language)

        if kind == "ready":
            logger.debug(f"{self} Spero STT session ready: {event}")
        elif kind == "partial":
            text = (event.get("text") or "").strip()
            if text:
                await self._handle_transcription(text, False, language)
                await self.push_frame(
                    InterimTranscriptionFrame(
                        text=text,
                        user_id=self._user_id,
                        timestamp=time_now_iso8601(),
                        language=language,
                        result=event,
                    )
                )
        elif kind == "final":
            text = (event.get("text") or "").strip()
            if text:
                await self.emit_stt_usage_metrics()
                await self._handle_transcription(text, True, language)
                await self.push_frame(
                    TranscriptionFrame(
                        text=text,
                        user_id=self._user_id,
                        timestamp=time_now_iso8601(),
                        language=language,
                        result=event,
                    )
                )
        elif kind == "usage":
            logger.trace(f"{self} Spero STT usage: {event}")
        elif kind == "session_summary":
            logger.debug(f"{self} Spero STT session summary: {event}")
            self._session_closed.set()
        elif kind == "error":
            code = event.get("code")
            message = event.get("message") or event.get("detail") or str(event)
            category = _CLOSE_CODE_CATEGORIES.get(code) if isinstance(code, int) else None
            await self.push_error(
                error_msg=f"Spero STT error ({code}): {message}"
                if code
                else f"Spero STT error: {message}",
                category=category,
            )


@dataclass
class SperoHttpSTTSettings(STTSettings):
    """Settings for :class:`SperoHttpSTTService`.

    Parameters:
        response_format: Response format sent to ``/v1/audio/transcriptions``
            (e.g., ``"json"``, ``"verbose_json"``, or ``"text"``).
        smart_format: Whether to apply punctuation, capitalization, and numeral
            formatting. ``None`` uses Spero's server default.
        transcription_mode: Transcription formatting style: ``"verbatim"``
            (default), ``"clean"``, or ``"verbatim_latin"``.
        prompt: Optional prompt to guide transcription terminology or style.
        temperature: Optional sampling temperature.
        stream: Whether to request Server-Sent Events (``stream=true``) from
            ``/v1/audio/transcriptions``.
    """

    response_format: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    smart_format: bool | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    transcription_mode: Literal["verbatim", "clean", "verbatim_latin"] | None | NotGiven = field(
        default_factory=lambda: NOT_GIVEN
    )
    prompt: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    temperature: float | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    stream: bool | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)


class SperoHttpSTTService(SegmentedSTTService):
    """Spero REST batch speech-to-text service.

    Buffers speech segments using pipeline VAD events and uploads each segment
    as a 16 kHz WAV file to Spero's ``POST /v1/audio/transcriptions`` endpoint,
    optionally streaming Server-Sent Events when ``stream=True``.

    Example::

        async with aiohttp.ClientSession() as session:
            stt = SperoHttpSTTService(
                api_key=os.environ["SPERO_API_KEY"],
                aiohttp_session=session,
                settings=SperoHttpSTTService.Settings(model="odesa-1-pro"),
            )
    """

    Settings = SperoHttpSTTSettings
    _settings: Settings

    def __init__(
        self,
        *,
        api_key: str,
        aiohttp_session: aiohttp.ClientSession,
        base_url: str = "https://api.spero.audio/v1",
        sample_rate: int | None = None,
        zero_data_retention: bool = False,
        settings: Settings | None = None,
        ttfs_p99_latency: float | None = DEFAULT_TTFS_P99,
        **kwargs,
    ):
        """Initialize the Spero REST STT service.

        Args:
            api_key: Spero API key sent in the ``Authorization: Bearer`` header.
            aiohttp_session: Shared aiohttp ClientSession for HTTP requests.
            base_url: Spero REST API base URL. Defaults to
                ``https://api.spero.audio/v1``.
            sample_rate: Input audio sample rate in Hz. Segments are resampled
                to 16 kHz before upload.
            zero_data_retention: Whether to send ``X-Data-Retention: zero`` on
                HTTP requests.
            settings: Runtime-updatable settings.
            ttfs_p99_latency: P99 latency from speech end to final transcript in
                seconds.
            **kwargs: Additional arguments passed to ``SegmentedSTTService``.
        """
        default_settings = self.Settings(
            model="odesa-1-pro",
            language=Language.EN,
            response_format="json",
            smart_format=None,
            transcription_mode="verbatim",
            prompt=None,
            temperature=None,
            stream=False,
        )
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            sample_rate=sample_rate,
            ttfs_p99_latency=ttfs_p99_latency,
            settings=default_settings,
            **kwargs,
        )
        self._api_key = api_key
        self._session = aiohttp_session
        self._base_url = _check_url(base_url.rstrip("/"), service="Spero HTTP STT", data="audio")
        self._zero_data_retention = zero_data_retention

    @property
    def segment_sample_rate(self) -> int:
        """Return Spero's required 16 kHz sample rate for uploaded segments."""
        return SPERO_STT_SAMPLE_RATE

    def can_generate_metrics(self) -> bool:
        """Check if this service can generate processing metrics.

        Returns:
            True, as Spero HTTP STT supports processing and TTFB metrics.
        """
        return True

    def language_to_service_language(self, language: Language) -> str | None:
        """Convert a Pipecat Language enum to a Spero ISO language code.

        Args:
            language: The language to convert.

        Returns:
            The Spero ISO language code.
        """
        return language_to_spero_language(language)

    @traced_stt
    async def _handle_transcription(
        self, transcript: str, is_final: bool, language: Language | None = None
    ):
        """Handle a transcription result with tracing."""
        pass

    def _build_form_data(self, audio: bytes) -> aiohttp.FormData:
        data = aiohttp.FormData()
        data.add_field("file", io.BytesIO(audio), filename="audio.wav", content_type="audio/wav")

        model = assert_given(self._settings.model)
        if model:
            data.add_field("model", model)
        language = assert_given(self._settings.language)
        if language:
            data.add_field("language", str(language))
        if is_given(self._settings.response_format) and self._settings.response_format:
            data.add_field("response_format", self._settings.response_format)
        if is_given(self._settings.smart_format) and self._settings.smart_format is not None:
            data.add_field("smart_format", str(self._settings.smart_format).lower())
        if is_given(self._settings.transcription_mode) and self._settings.transcription_mode:
            data.add_field("transcription_mode", self._settings.transcription_mode)
        if is_given(self._settings.prompt) and self._settings.prompt is not None:
            data.add_field("prompt", self._settings.prompt)
        if is_given(self._settings.temperature) and self._settings.temperature is not None:
            data.add_field("temperature", str(self._settings.temperature))
        if is_given(self._settings.stream) and self._settings.stream:
            data.add_field("stream", "true")
        for key, value in self._settings.extra.items():
            if value is not None:
                data.add_field(key, str(value).lower() if isinstance(value, bool) else str(value))
        return data

    async def _iter_sse_payloads(
        self, response: aiohttp.ClientResponse
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Yield decoded JSON objects from Server-Sent Events lines."""
        async for raw_line in response.content:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            payload = line.removeprefix("data:").strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                parsed = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                yield parsed

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        """Transcribe a segmented WAV audio clip via Spero's REST endpoint.

        Args:
            audio: WAV-formatted 16 kHz mono PCM16 audio segment.

        Yields:
            ``TranscriptionFrame`` (and ``InterimTranscriptionFrame`` when
            ``stream=True``) or ``ErrorFrame`` on failure.
        """
        url = f"{self._base_url}/audio/transcriptions"
        headers = _build_headers(self._api_key, zero_data_retention=self._zero_data_retention)
        data = self._build_form_data(audio)
        configured_lang = _parse_frame_language(self._settings.language)

        try:
            await self.start_processing_metrics()
            async with self._session.post(url, data=data, headers=headers) as response:
                if response.status != 200:
                    detail = _describe_http_error(await response.text(errors="replace"))
                    yield ErrorFrame(
                        error=f"Spero STT error (HTTP {response.status}): {detail}",
                        category=classify_http_status_code(response.status),
                    )
                    return

                if self._settings.stream:
                    async for event in self._iter_sse_payloads(response):
                        kind = event.get("type", "")
                        lang = _parse_frame_language(event.get("language")) or configured_lang
                        if kind == "transcript.text.delta" or (
                            "delta" in event and kind != "transcript.text.done"
                        ):
                            delta_text = (event.get("delta") or "").strip()
                            if delta_text:
                                await self._handle_transcription(delta_text, False, lang)
                                yield InterimTranscriptionFrame(
                                    text=delta_text,
                                    user_id=self._user_id,
                                    timestamp=time_now_iso8601(),
                                    language=lang,
                                    result=event,
                                )
                        elif kind == "transcript.text.done" or "text" in event:
                            text = (event.get("text") or "").strip()
                            if text:
                                await self._handle_transcription(text, True, lang)
                                yield TranscriptionFrame(
                                    text=text,
                                    user_id=self._user_id,
                                    timestamp=time_now_iso8601(),
                                    language=lang,
                                    result=event,
                                )
                    return

                if self._settings.response_format == "text":
                    text = (await response.text()).strip()
                    result: Any = text
                    lang = configured_lang
                else:
                    result = await response.json()
                    text = (result.get("text") or "").strip() if isinstance(result, dict) else ""
                    lang = (
                        _parse_frame_language(result.get("language"))
                        if isinstance(result, dict)
                        else None
                    ) or configured_lang

                if text:
                    await self._handle_transcription(text, True, lang)
                    yield TranscriptionFrame(
                        text=text,
                        user_id=self._user_id,
                        timestamp=time_now_iso8601(),
                        language=lang,
                        result=result,
                    )
        except Exception as e:
            yield ErrorFrame(error=f"Spero STT error: {e}", exception=e)
        finally:
            await self.stop_processing_metrics()
