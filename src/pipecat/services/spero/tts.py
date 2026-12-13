#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Spero text-to-speech service implementation.

:class:`SperoTTSService` synthesizes speech via Spero's OpenAI-compatible
``POST /v1/audio/speech`` endpoint using the ``spero-v1`` model and public
voices ``spero-f1`` (default) and ``spero-m1``.

In streaming mode (default, ``stream=True``), Spero returns chunked 24 kHz
signed 16-bit little-endian mono PCM at ~330 ms TTFB.

See https://spero.audio/docs and https://spero.audio/text-to-speech.
"""

import json
import re
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

import aiohttp
from loguru import logger

from pipecat.frames.frames import ErrorFrame, Frame
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.transcriptions.language import Language
from pipecat.utils.errors import ErrorCategory, classify_http_status_code
from pipecat.utils.tracing.service_decorators import traced_tts
from pipecat.utils.types import NOT_GIVEN, NotGiven, assert_given, is_given

# Spero streaming TTS returns 24 kHz signed 16-bit little-endian mono PCM.
SPERO_TTS_SAMPLE_RATE = 24000
# Supported sample rates for non-streaming file synthesis.
SPERO_FILE_SAMPLE_RATES = (8000, 16000, 24000)
# Streaming requests are limited to 600 characters and 1 paragraph.
MAX_STREAM_CHARS = 600

SPERO_VOICES = ("spero-f1", "spero-m1")
DEFAULT_VOICE = "spero-f1"
DEFAULT_MODEL = "spero-v1"

# Pipecat's SperoTTSService frames raw 16-bit linear PCM / WAV audio and does not
# decode compressed (mp3, flac, opus) or µ-law (ulaw) formats.
_VALID_FORMATS = ("wav", "pcm")

_PLAINTEXT_SCHEMES = ("http", "ws")
_LOOPBACK_HOSTS = ("localhost", "127.0.0.1", "::1")

_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?])\s+")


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


def _split_text(text: str, limit: int = MAX_STREAM_CHARS) -> list[str]:
    """Split ``text`` into single-paragraph pieces of at most ``limit`` characters."""
    pieces: list[str] = []
    for raw_para in text.splitlines():
        para = raw_para.strip()
        if not para:
            continue
        while len(para) > limit:
            window = para[: limit + 1]
            cut = -1
            for match in _SENTENCE_BREAK_RE.finditer(window):
                if match.start() > 0:
                    cut = match.start()
            if cut <= 0:
                cut = para.rfind(" ", 0, limit + 1)
            if cut <= 0:
                cut = limit
            pieces.append(para[:cut].strip())
            para = para[cut:].lstrip()
        if para:
            pieces.append(para)
    return pieces


def _describe_http_error(body: str) -> str:
    """Extract a readable message from a Spero HTTP error response."""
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


@dataclass
class SperoTTSSettings(TTSSettings):
    """Settings for :class:`SperoTTSService`.

    Parameters:
        speed: Speaking rate multiplier (``0.9`` to ``1.1``). Applied only when
            ``stream=False``; omitted in streaming mode as required by the
            Spero API.
    """

    speed: float | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)


class SperoTTSService(TTSService):
    """Spero text-to-speech service.

    Sends speech synthesis requests to Spero's ``POST /v1/audio/speech``
    endpoint. By default, uses streaming mode (``stream=True``,
    ``response_format="pcm"``) which returns 24 kHz signed 16-bit LE mono PCM
    at ~330 ms TTFB. Text exceeding 600 characters or spanning multiple
    paragraphs is automatically split into compliant chunks.

    Example::

        async with aiohttp.ClientSession() as session:
            tts = SperoTTSService(
                api_key=os.environ["SPERO_API_KEY"],
                aiohttp_session=session,
                settings=SperoTTSService.Settings(voice="spero-f1"),
            )
    """

    Settings = SperoTTSSettings
    _settings: Settings

    def __init__(
        self,
        *,
        api_key: str,
        aiohttp_session: aiohttp.ClientSession,
        base_url: str = "https://api.spero.audio/v1",
        sample_rate: int | None = None,
        stream: bool = True,
        response_format: str = "pcm",
        zero_data_retention: bool = False,
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize the Spero TTS service.

        Args:
            api_key: Spero API key sent in the ``Authorization: Bearer`` header.
            aiohttp_session: Shared aiohttp ClientSession for HTTP requests.
            base_url: Spero REST API base URL. Defaults to
                ``https://api.spero.audio/v1``.
            sample_rate: Output audio sample rate in Hz. In streaming mode,
                Spero synthesizes at 24 kHz and Pipecat resamples to this rate
                if different. In non-streaming file mode, ``8000``, ``16000``,
                and ``24000`` are requested directly.
            stream: Whether to stream PCM/WAV chunks (``True``, ~330 ms TTFB)
                or request complete audio files (``False``).
            response_format: Audio format. Both streaming and non-streaming
                modes support ``"pcm"`` (default) and ``"wav"``, as
                ``SperoTTSService`` frames raw 16-bit linear PCM / WAV audio
                and does not decode compressed or µ-law formats.
            zero_data_retention: Whether to send ``X-Data-Retention: zero`` on
                HTTP requests.
            settings: Runtime-updatable settings.
            **kwargs: Additional keyword arguments passed to ``TTSService``.
        """
        if response_format not in _VALID_FORMATS:
            raise ValueError(
                f"Pipecat's SperoTTSService frames raw PCM16 / WAV audio and does not decode "
                f"compressed or µ-law formats; response_format must be in {_VALID_FORMATS}, "
                f"got {response_format!r}"
            )

        default_settings = self.Settings(
            model=DEFAULT_MODEL,
            voice=DEFAULT_VOICE,
            language=Language.EN,
            speed=None,
        )
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            sample_rate=sample_rate,
            push_start_frame=True,
            push_stop_frames=True,
            settings=default_settings,
            **kwargs,
        )
        self._api_key = api_key
        self._session = aiohttp_session
        self._base_url = _check_url(base_url.rstrip("/"), service="Spero TTS", data="text")
        self._stream = stream
        self._response_format = response_format
        self._zero_data_retention = zero_data_retention
        self._warned_streaming_speed = False

    def can_generate_metrics(self) -> bool:
        """Check if this service can generate processing metrics.

        Returns:
            True, as Spero TTS supports TTFB and usage metrics.
        """
        return True

    def _build_payload(self, text: str) -> tuple[dict[str, Any], int]:
        """Build the request JSON payload and return ``(payload, in_sample_rate)``."""
        payload: dict[str, Any] = {
            "model": assert_given(self._settings.model),
            "input": text,
            "voice": assert_given(self._settings.voice),
            "response_format": self._response_format,
            "stream": self._stream,
        }
        for key, value in self._settings.extra.items():
            if value is not None:
                payload[key] = value

        if self._stream:
            # Spero streaming always outputs 24 kHz mono PCM16 and rejects speed/sample_rate.
            if (
                is_given(self._settings.speed)
                and self._settings.speed is not None
                and not self._warned_streaming_speed
            ):
                self._warned_streaming_speed = True
                logger.warning(
                    f"{self}: speed is only supported when stream=False; omitting in stream mode"
                )
            return payload, SPERO_TTS_SAMPLE_RATE

        if is_given(self._settings.speed) and self._settings.speed is not None:
            payload["speed"] = self._settings.speed

        in_sample_rate = SPERO_TTS_SAMPLE_RATE
        if self.sample_rate in SPERO_FILE_SAMPLE_RATES:
            payload["sample_rate"] = self.sample_rate
            in_sample_rate = self.sample_rate
        return payload, in_sample_rate

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        """Synthesize ``text`` via Spero's ``POST /v1/audio/speech`` endpoint.

        Args:
            text: Text to synthesize into speech.
            context_id: Unique identifier for this TTS context.

        Yields:
            Frame: ``TTSAudioRawFrame`` chunks or ``ErrorFrame`` on failure.
        """
        if not text.strip():
            return

        pieces = _split_text(text) if self._stream else [text]

        try:
            for piece in pieces:
                async for frame in self._synthesize_piece(piece, context_id):
                    yield frame
        finally:
            await self.stop_all_metrics()

    async def _synthesize_piece(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        url = f"{self._base_url}/audio/speech"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        if self._zero_data_retention:
            headers["X-Data-Retention"] = "zero"

        payload, in_sample_rate = self._build_payload(text)

        try:
            async with self._session.post(url, json=payload, headers=headers) as response:
                if response.status != 200:
                    detail = _describe_http_error(await response.text(errors="replace"))
                    yield ErrorFrame(
                        error=f"Spero TTS error (HTTP {response.status}): {detail}",
                        category=classify_http_status_code(response.status),
                    )
                    return

                await self.start_tts_usage_metrics(text)

                async for frame in self._stream_audio_frames_from_iterator(
                    response.content.iter_chunked(self.chunk_size),
                    strip_wav_header=self._response_format == "wav",
                    in_sample_rate=in_sample_rate,
                    context_id=context_id,
                ):
                    await self.stop_ttfb_metrics()
                    yield frame
        except aiohttp.ClientPayloadError as e:
            yield ErrorFrame(
                error=f"Spero TTS stream ended early: {e}",
                exception=e,
                category=ErrorCategory.SERVER,
            )
        except Exception as e:
            yield ErrorFrame(error=f"Spero TTS error: {e}", exception=e)
