#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Plivo speech-to-text services, for Mayna, Plivo's STT model."""

import asyncio
import copy
import json
import re
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any, cast
from urllib.parse import urlencode

import aiohttp
from loguru import logger
from websockets.exceptions import ConnectionClosed, ConnectionClosedError, InvalidStatus
from websockets.protocol import State

from pipecat import version as pipecat_version
from pipecat.frames.frames import (
    CancelFrame,
    ErrorFrame,
    Frame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    UserAudioRawFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.settings import STTSettings
from pipecat.services.stt_latency import PLIVO_TTFS_P99
from pipecat.services.stt_service import SegmentedSTTService, WebsocketSTTService
from pipecat.services.websocket_service import ReportErrorCallback
from pipecat.transcriptions.language import Language, resolve_language
from pipecat.utils.errors import classify_http_status_code
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.tracing.service_decorators import traced_stt
from pipecat.utils.types import NOT_GIVEN, NotGiven, assert_given

USER_AGENT = f"pipecat/{pipecat_version()}"


def language_to_plivo_language(language: Language) -> str:
    """Convert a Language enum to Plivo's STT language code.

    Args:
        language: The language to convert.

    Returns:
        The Plivo code. A regional code falls back to its base code.
    """
    LANGUAGE_MAP = {
        Language.AS: "as",
        Language.BN: "bn",
        Language.EN: "en",
        Language.ES: "es",
        Language.GU: "gu",
        Language.HI: "hi",
        Language.KN: "kn",
        Language.ML: "ml",
        Language.MR: "mr",
        Language.NE: "ne",
        Language.OR: "or",
        Language.PA: "pa",
        Language.TA: "ta",
        Language.TE: "te",
    }

    return resolve_language(language, LANGUAGE_MAP, use_base_code=True)


@dataclass
class PlivoSTTSettings(STTSettings):
    """Settings for PlivoSTTService and PlivoHttpSTTService.

    Parameters:
        model: STT model to use. Defaults to ``"mayna-v1"``.
        language: Language of the speech. Defaults to ``Language.EN``.
        languages: Up to 4 languages, used instead of ``language`` to match each phrase to one
            of them. Defaults to None.
        punct_hold: Words a closing punctuation mark is held for. Defaults to ``0``: each mark
            comes with its transcript. Realtime API only.
        endpointing: Milliseconds of silence that end a phrase. Defaults to the API's own.
            Realtime API only.
        keyterms: Words to expect, such as names, up to 100 in all. Defaults to None.
    """

    languages: list[Language] | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    punct_hold: int | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    endpointing: int | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    keyterms: list[str] | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)


def _default_settings(settings: PlivoSTTSettings | None) -> PlivoSTTSettings:
    """Return the default settings, updated with those given."""
    defaults = PlivoSTTSettings(
        model="mayna-v1",
        language=Language.EN,
        languages=None,
        punct_hold=0,
        endpointing=None,
        keyterms=None,
    )
    if settings is not None:
        defaults.apply_update(settings)
    _language_params(defaults)  # a bad language list fails here, not on every connect
    return defaults


# Punctuation the API can leave at the start of a phrase, after a pause.
_LEADING_PUNCTUATION = re.compile(r"^(?:[,.;:!?\u0964]+(?:\s+|$))+")


def _transcript(channel: dict[str, Any] | None) -> str:
    """Return the text of a channel or alternative, "" without words."""
    text = ((channel or {}).get("transcript") or "").strip()
    text = _LEADING_PUNCTUATION.sub("", text)
    return text if any(char.isalnum() for char in text) else ""


def _frame_language(code: Language | str | None) -> Language | None:
    """Return the Language of a code, or None."""
    try:
        return Language(code)
    except ValueError:
        return None


def _language_params(settings: PlivoSTTSettings) -> dict[str, str | None]:
    languages = assert_given(settings.languages)
    if not languages:
        return {"language": assert_given(settings.language)}
    # EN and EN_US are both "en"
    codes = list(dict.fromkeys(language_to_plivo_language(Language(code)) for code in languages))
    if len(codes) > 4:
        raise ValueError(f"Plivo takes up to 4 languages, not {len(codes)}: {codes}")
    return {"language": "multi", "languages": ",".join(codes)}


def _bad_update(settings: PlivoSTTSettings, delta: STTSettings) -> ValueError | None:
    """Return the error of a delta with a language list the API refuses."""
    trial = copy.deepcopy(settings)
    trial.apply_update(cast(PlivoSTTSettings, delta))
    try:
        _language_params(trial)
    except ValueError as e:
        return e
    return None


def _query(settings: PlivoSTTSettings) -> dict[str, Any]:
    """Return the query params of both APIs."""
    keyterms = assert_given(settings.keyterms)
    keyterms = [keyterms] if isinstance(keyterms, str) else keyterms  # not one per letter
    return {
        "model": settings.model,
        **_language_params(settings),
        "keyterm": ",".join(keyterms) if keyterms else None,
    }


def _transcript_language(settings: PlivoSTTSettings, matched: str | None) -> Language | None:
    """Return the set language, or the one the API matched from several."""
    return _frame_language(matched if settings.languages else assert_given(settings.language))


class PlivoSTTService(WebsocketSTTService):
    """Plivo STT service for the Realtime API, with interim transcripts.

    When the VAD stops, the service asks the API to finalize the turn's transcript.
    """

    Settings = PlivoSTTSettings
    _settings: Settings

    def __init__(
        self,
        *,
        auth_id: str,
        auth_token: str,
        base_url: str = "wss://api.plivo.com",
        sample_rate: int | None = None,
        settings: Settings | None = None,
        ttfs_p99_latency: float | None = PLIVO_TTFS_P99,
        **kwargs,
    ):
        """Initialize the service.

        Args:
            auth_id: Plivo auth ID.
            auth_token: Plivo auth token.
            base_url: Base URL of the Realtime API.
            sample_rate: Sample rate of the audio in Hz. Defaults to the pipeline's.
            settings: Runtime-updatable settings. An update reconnects.
            ttfs_p99_latency: P99 latency from speech end to final transcript in seconds.
            **kwargs: Additional arguments for the parent service.
        """
        # The API closes a connection idle for about 10 seconds.
        kwargs.setdefault("keepalive_timeout", 4)
        kwargs.setdefault("keepalive_interval", 1)
        super().__init__(
            sample_rate=sample_rate,
            ttfs_p99_latency=ttfs_p99_latency,
            settings=_default_settings(settings),
            **kwargs,
        )

        self._url = f"{base_url}/v1/Account/{auth_id}/STT/Realtime/"
        self._headers = {
            "Authorization": aiohttp.encode_basic_auth(auth_id, auth_token),
            "User-Agent": USER_AGENT,
        }
        self._receive_task = None
        self._connected_settings = self._settings
        # Buffered audio length at the last VAD stop while reconnecting.
        self._finalize_at: int | None = None

    def can_generate_metrics(self) -> bool:
        """Check if this service can generate metrics."""
        return True

    def language_to_service_language(self, language: Language) -> str | None:
        """Convert a Language enum to Plivo's language code."""
        return language_to_plivo_language(language)

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the service and connect."""
        await super().setup(setup)
        await self._connect()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process a frame, finalizing when the VAD stops."""
        await super().process_frame(frame, direction)

        if isinstance(frame, VADUserStoppedSpeakingFrame):
            if self._reconnecting:
                self._finalize_at = len(self._reconnect_audio_buffer)
            elif self._is_open():
                self.request_finalize()
                await self._send(json.dumps({"type": "Finalize"}))

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        """Send audio to the API; transcripts arrive on the receive task.

        Args:
            audio: Raw 16-bit PCM audio.

        Yields:
            None.
        """
        await self._send(audio)
        yield None

    async def cancel(self, frame: CancelFrame):
        """Cancel the service, dropping the transcripts still to come."""
        # A done receive task ends the wait in _disconnect_websocket.
        if self._receive_task:
            await self.cancel_task(self._receive_task)
        await super().cancel(frame)

    async def _update_settings(self, delta: STTSettings) -> dict[str, Any]:
        """Apply a settings delta. Every setting is in the connection, so it reconnects."""
        if error := _bad_update(self._settings, delta):
            await self.push_error(error_msg=f"Plivo settings not applied: {error}", exception=error)
            return {}
        changed = await super()._update_settings(delta)
        if changed:
            await self._request_reconnect()
        return changed

    def _is_open(self) -> bool:
        return self._websocket is not None and self._websocket.state is State.OPEN

    async def _send(self, message: str | bytes):
        """Send on the connection. The receive loop handles a lost one."""
        try:
            if self._websocket:
                await self._websocket.send(message)
        except ConnectionClosed:
            pass

    async def _try_reconnect(
        self, max_retries: int = 3, report_error: ReportErrorCallback | None = None
    ) -> bool:
        """Reconnect, then send the audio and Finalizes that came while it was down, in order."""
        # The base buffers audio meanwhile, in a new list: a settings reconnect may
        # still be replaying the old one.
        self._reconnect_audio_buffer = []
        self._reconnecting = True
        self._finalize_at = None
        try:
            reconnected = await super()._try_reconnect(max_retries, report_error)
            # Sent here, not through process_audio_frame, so what comes meanwhile is
            # buffered behind it.
            sent = 0
            buffer = self._reconnect_audio_buffer
            while reconnected and (sent < len(buffer) or self._finalize_at is not None):
                if sent >= len(buffer) or self._finalize_at == sent:
                    self._finalize_at = None
                    self.request_finalize()
                    await self._send(json.dumps({"type": "Finalize"}))
                    continue
                frame, _ = buffer[sent]
                sent += 1
                self._user_id = frame.user_id if isinstance(frame, UserAudioRawFrame) else ""
                if frame.audio and not self.is_muted:
                    audio = await self._resample_audio_frame(frame)
                    self._record_stt_audio_usage(audio)
                    await self._send(audio)
        finally:
            # A disconnect cancels this task; a settings reconnect then holds the flag.
            if not self._disconnecting:
                self._reconnecting = False
                self._reconnect_audio_buffer.clear()
        return reconnected

    async def _send_keepalive(self, silence: bytes):
        await self._send(json.dumps({"type": "KeepAlive"}))

    async def _connect(self):
        await super()._connect()

        await self._connect_websocket()

        # Started even if the connection failed: the loop retries.
        if not self._receive_task or self._receive_task.done():
            self._receive_task = self.create_task(self._receive_task_handler(self._report_error))

    async def _disconnect(self):
        await super()._disconnect()

        # Closed first: the receive task reads the last transcripts.
        await self._disconnect_websocket()

        if self._receive_task:
            await self.cancel_task(self._receive_task)
            self._receive_task = None

    async def _connect_websocket(self):
        try:
            if self._is_open():
                return
            logger.debug("Connecting to Plivo STT")
            self._connected_settings = copy.copy(self._settings)
            params = {
                **_query(self._connected_settings),
                "encoding": "linear16",
                "sample_rate": self.sample_rate,
                "interim_results": "true",
                "endpointing": self._connected_settings.endpointing,
                "punct_hold": self._connected_settings.punct_hold,
            }
            query = urlencode({k: v for k, v in params.items() if v is not None})
            self._websocket = await self._websocket_connect(
                f"{self._url}?{query}", additional_headers=self._headers
            )
            await self._call_event_handler("on_connected")
        except Exception as e:
            self._websocket = None
            error = f"{e}"
            refused = False
            if isinstance(e, InvalidStatus):
                status = e.response.status_code
                if e.response.body:
                    error += f": {e.response.body.decode(errors='replace')}"
                # A refused request is refused again, but not a timeout or rate limit.
                refused = 400 <= status < 500 and status not in (408, 429)
            await self.push_error(
                error_msg=f"Error connecting to Plivo: {error}",
                exception=e,
                force_treat_as_permanent=refused,
            )
            await self._call_event_handler("on_connection_error", error)

    async def _disconnect_websocket(self):
        try:
            if self._is_open():
                logger.debug(f"{self}: Disconnecting from Plivo")
                await self._send(json.dumps({"type": "CloseStream"}))
                # The server sends its last transcripts, then closes. A reconnect does not wait.
                if self._disconnecting and not self._reconnecting and self._receive_task:
                    await asyncio.wait({self._receive_task}, timeout=1.0)
            if self._websocket:
                await self._websocket.close()
        finally:
            self._websocket = None
            await self._call_event_handler("on_disconnected")

    async def _receive_messages(self):
        if not self._websocket:
            raise ConnectionError("Plivo is not connected")
        try:
            async for message in self._websocket:
                try:
                    data = json.loads(message)
                except ValueError:
                    logger.warning(f"{self}: Plivo sent a message that is not JSON")
                    continue
                if isinstance(data, dict):
                    await self._handle_message(data)
        except ConnectionClosedError as e:
            # 1008 refuses the request: a new connection is refused too.
            if e.rcvd and e.rcvd.code == 1008:
                await self.push_error(
                    error_msg=f"Plivo closed the connection: {e}",
                    exception=e,
                    force_treat_as_permanent=True,
                )
            raise

    async def _handle_message(self, data: dict[str, Any]):
        kind = data.get("type")
        if kind == "Results":
            await self._handle_results(data)
        elif kind in ("error", "Error"):
            reason = data.get("message") or data.get("description")
            await self.push_error(error_msg=f"Plivo error {data.get('code')}: {reason}")

    async def _handle_results(self, data: dict[str, Any]):
        alternatives = (data.get("channel") or {}).get("alternatives") or [{}]
        transcript = _transcript(alternatives[0])
        matched = ((alternatives[0] or {}).get("languages") or [None])[0]
        language = _transcript_language(self._connected_settings, matched)

        if not data.get("is_final"):
            if transcript:
                await self.push_frame(
                    InterimTranscriptionFrame(
                        transcript, self._user_id, time_now_iso8601(), language, result=data
                    )
                )
            return

        from_finalize = data.get("from_finalize")
        if from_finalize:
            self.confirm_finalize()
        if transcript:
            # Before the transcript, so tracing attaches usage to the STT span.
            await self.emit_stt_usage_metrics()
            await self.push_frame(
                TranscriptionFrame(
                    transcript, self._user_id, time_now_iso8601(), language, result=data
                )
            )
            await self._handle_transcription(transcript, True, language)
        elif from_finalize:
            await self._push_transcription_finalized()

    @traced_stt
    async def _handle_transcription(
        self, transcript: str, is_final: bool, language: Language | None = None
    ):
        """Handle a transcription result with tracing."""
        pass


class PlivoHttpSTTService(SegmentedSTTService):
    """Plivo STT service for the Batch API, with a request for each speech segment."""

    Settings = PlivoSTTSettings
    _settings: Settings

    def __init__(
        self,
        *,
        auth_id: str,
        auth_token: str,
        aiohttp_session: aiohttp.ClientSession,
        base_url: str = "https://api.plivo.com",
        sample_rate: int | None = None,
        settings: Settings | None = None,
        ttfs_p99_latency: float | None = PLIVO_TTFS_P99,
        **kwargs,
    ):
        """Initialize the service.

        Args:
            auth_id: Plivo auth ID.
            auth_token: Plivo auth token.
            aiohttp_session: aiohttp session for the requests, with their timeout.
            base_url: Base URL of the Batch API.
            sample_rate: Sample rate of the audio in Hz. Defaults to the pipeline's.
            settings: Runtime-updatable settings. An update applies from the next request.
            ttfs_p99_latency: P99 latency from speech end to final transcript in seconds.
            **kwargs: Additional arguments for the parent service.
        """
        super().__init__(
            sample_rate=sample_rate,
            ttfs_p99_latency=ttfs_p99_latency,
            settings=_default_settings(settings),
            **kwargs,
        )

        self._url = f"{base_url}/v1/Account/{auth_id}/STT/"
        self._headers = {
            "Authorization": aiohttp.encode_basic_auth(auth_id, auth_token),
            "User-Agent": USER_AGENT,
            "Content-Type": "audio/wav",
        }
        self._session = aiohttp_session

    def can_generate_metrics(self) -> bool:
        """Check if this service can generate metrics."""
        return True

    async def _update_settings(self, delta: STTSettings) -> dict[str, Any]:
        """Apply a settings delta, unless the API refuses its language list."""
        if error := _bad_update(self._settings, delta):
            await self.push_error(error_msg=f"Plivo settings not applied: {error}", exception=error)
            return {}
        return await super()._update_settings(delta)

    def language_to_service_language(self, language: Language) -> str | None:
        """Convert a Language enum to Plivo's language code."""
        return language_to_plivo_language(language)

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        """Transcribe a speech segment.

        Args:
            audio: A WAV file of the segment.

        Yields:
            Frame: A TranscriptionFrame, or an ErrorFrame if the request fails.
        """
        settings = copy.copy(self._settings)  # an update may come during the request
        params = _query(settings)
        try:
            await self.start_processing_metrics()
            async with self._session.post(
                self._url,
                params={k: v for k, v in params.items() if v is not None},
                data=audio,
                headers=self._headers,
            ) as response:
                if response.status != 200:
                    refusal = await response.text(errors="replace")
                    yield ErrorFrame(
                        error=f"Plivo error (status {response.status}): {refusal}",
                        category=classify_http_status_code(response.status),
                    )
                    return
                result = await response.json(content_type=None)
        except (aiohttp.ClientError, TimeoutError, ValueError) as e:
            yield ErrorFrame(error=f"Plivo request failed: {e!r}", exception=e)
            return
        finally:
            await self.stop_processing_metrics()

        if not isinstance(result, dict):
            yield ErrorFrame(error="Plivo sent a reply that is not a JSON object")
            return
        transcript = _transcript((result.get("channels") or [None])[0])
        if transcript:
            language = _transcript_language(settings, result.get("language"))
            await self._handle_transcription(transcript, True, language)
            yield TranscriptionFrame(
                transcript, self._user_id, time_now_iso8601(), language, result=result
            )

    @traced_stt
    async def _handle_transcription(
        self, transcript: str, is_final: bool, language: Language | None = None
    ):
        """Handle a transcription result with tracing."""
        pass
