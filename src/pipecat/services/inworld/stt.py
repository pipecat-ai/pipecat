#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Inworld streaming speech-to-text service implementation."""

import asyncio
import json
import uuid
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any, ClassVar

from loguru import logger
from websockets.exceptions import ConnectionClosed
from websockets.protocol import State

from pipecat import version as pipecat_version
from pipecat.frames.frames import (
    Frame,
    InterimTranscriptionFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.settings import STTSettings
from pipecat.services.stt_latency import INWORLD_TTFS_P99
from pipecat.services.stt_service import WebsocketSTTService
from pipecat.transcriptions.language import Language, resolve_language
from pipecat.utils.errors import ErrorCategory
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.tracing.service_decorators import traced_stt
from pipecat.utils.types import NOT_GIVEN, NotGiven

USER_AGENT = f"pipecat/{pipecat_version()}"

# Inworld reports errors with gRPC status codes.
_ERROR_CATEGORIES = {
    3: ErrorCategory.INVALID_REQUEST,  # INVALID_ARGUMENT
    5: ErrorCategory.INVALID_REQUEST,  # NOT_FOUND
    7: ErrorCategory.AUTHORIZATION,  # PERMISSION_DENIED
    13: ErrorCategory.SERVER,  # INTERNAL
    14: ErrorCategory.CONNECTIVITY,  # UNAVAILABLE
    16: ErrorCategory.AUTHENTICATION,  # UNAUTHENTICATED
}


class _SessionRejectedError(Exception):
    """Inworld refused the session with an error message."""

    def __init__(self, error: dict[str, Any]):
        super().__init__(error.get("message", error))
        self.error = error


def language_to_inworld_stt_language(language: Language) -> str:
    """Convert a Language enum to the Inworld STT language code.

    Inworld STT takes ISO 639-1 codes (``yue`` for Cantonese) as a hint; the
    model still detects the spoken language.

    Args:
        language: The Language enum value to convert.

    Returns:
        The corresponding service language code. If ``language`` is not in
        the verified mapping, falls back to the base language code (e.g.,
        ``en`` from ``en-US``) and logs a warning (via
        ``resolve_language(..., use_base_code=True)``).
    """
    LANGUAGE_MAP = {
        Language.AR: "ar",
        Language.YUE: "yue",
        Language.ZH: "zh",
        Language.CS: "cs",
        Language.DA: "da",
        Language.NL: "nl",
        Language.EN: "en",
        Language.FIL: "fil",
        Language.FI: "fi",
        Language.FR: "fr",
        Language.DE: "de",
        Language.EL: "el",
        Language.HI: "hi",
        Language.HU: "hu",
        Language.ID: "id",
        Language.IT: "it",
        Language.JA: "ja",
        Language.KO: "ko",
        Language.MK: "mk",
        Language.MS: "ms",
        Language.FA: "fa",
        Language.PL: "pl",
        Language.PT: "pt",
        Language.RO: "ro",
        Language.RU: "ru",
        Language.ES: "es",
        Language.SV: "sv",
        Language.TH: "th",
        Language.TR: "tr",
        Language.VI: "vi",
    }

    return resolve_language(language, LANGUAGE_MAP, use_base_code=True)


@dataclass
class InworldSTTSettings(STTSettings):
    """Settings for InworldSTTService.

    Every field left as ``None`` uses Inworld's default. Keys in ``extra``
    (such as ``voiceProfileConfig`` or ``user``) are added to the session's
    ``transcribeConfig`` as given.

    Parameters:
        language: Language hint. Inworld still detects the spoken language
            and follows it if the speaker switches; ``None`` leaves detection
            unconstrained.
        prompts: Words and phrases to bias recognition towards, up to 100.
            Letters, digits, spaces and ``. , ' ( ) : ! ? ; -`` only; any other
            character makes Inworld reject the session.
        end_of_turn_confidence_threshold: Confidence, 0.0-1.0, the server needs
            to end a turn. Higher values split turns less often but end them
            later. Server default is 0.4.
        vad_threshold: Speech probability, 0.0-1.0, the server's voice
            activity detection needs. Server default is 0.05.
        min_end_of_turn_silence_when_confident: Milliseconds of silence,
            20-5000, that end a turn once the server is confident it is over.
        max_turn_silence: Milliseconds of silence, 20-5000, that end a turn
            even when the server is not confident. Server default is 768.
        diarize: When True, Inworld labels each word with a speaker (an
            experimental feature). Each contiguous speaker run of a final
            transcript is emitted as its own frame with that speaker as
            ``speaker.label``. Interim transcripts are not labelled.
        speaker_format: Optional format string for diarized speaker runs. Use ``{speaker}`` for the
            speaker label, ``{text}`` for the transcript text, and ``{speaker_number}`` for the
            speaker's order of first appearance in the session (``1``, ``2``, ...), e.g.
            ``"{speaker}: {text}"``. If ``None``, transcript text is not modified. Applied locally,
            so changing it does not reconnect.
    """

    prompts: list[str] | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    end_of_turn_confidence_threshold: float | None | NotGiven = field(
        default_factory=lambda: NOT_GIVEN
    )
    vad_threshold: float | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    min_end_of_turn_silence_when_confident: int | None | NotGiven = field(
        default_factory=lambda: NOT_GIVEN
    )
    max_turn_silence: int | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    diarize: bool | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    speaker_format: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)

    #: Fields applied locally to transcripts — changing them needs no reconnect.
    LOCAL_FIELDS: ClassVar[frozenset[str]] = frozenset({"speaker_format"})


class InworldSTTService(WebsocketSTTService):
    """Inworld real-time speech-to-text service.

    Streams audio to Inworld's bidirectional WebSocket STT endpoint and emits
    interim and final transcription frames. Inworld detects turn ends itself
    and sends a final transcript for each turn. When the VAD reports that the
    user stopped speaking while a turn is still open, the service asks Inworld
    to end the turn at once, and the final that answers is pushed finalized.

    The session is configured by its first message, so changing any setting
    other than ``speaker_format`` reconnects once the user stops speaking.
    """

    Settings = InworldSTTSettings
    _settings: Settings

    def __init__(
        self,
        *,
        api_key: str,
        url: str = "wss://api.inworld.ai/stt/v1/transcribe:streamBidirectional",
        sample_rate: int | None = None,
        settings: Settings | None = None,
        ttfs_p99_latency: float | None = INWORLD_TTFS_P99,
        **kwargs,
    ):
        """Initialize the Inworld STT service.

        Args:
            api_key: Inworld API key, the Base64 credential from the Inworld
                Portal.
            url: URL of the Inworld STT WebSocket API.
            sample_rate: Audio sample rate in Hz. If None, uses the input
                sample rate from the start frame.
            settings: Runtime-updatable settings overriding defaults.
            ttfs_p99_latency: P99 latency from speech end to final transcript
                in seconds. Override for your deployment. See
                https://github.com/pipecat-ai/stt-benchmark.
            **kwargs: Additional arguments passed to WebsocketSTTService.
        """
        default_settings = self.Settings(
            model="inworld/inworld-stt-1.5",
            language=Language.EN,
            prompts=None,
            end_of_turn_confidence_threshold=None,
            vad_threshold=None,
            min_end_of_turn_silence_when_confident=None,
            max_turn_silence=None,
            diarize=None,
            speaker_format=None,
        )
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            sample_rate=sample_rate,
            settings=default_settings,
            ttfs_p99_latency=ttfs_p99_latency,
            **kwargs,
        )

        self._api_key = api_key
        self._url = url
        self._receive_task: asyncio.Task | None = None
        # Whether the server has sent text for a turn it hasn't finalized.
        # Inworld doesn't answer an end-of-turn request for a turn with no
        # text, so one is only sent, and awaited, while this is set.
        self._turn_open = False

    def can_generate_metrics(self) -> bool:
        """Check if the service can generate metrics.

        Returns:
            True, as Inworld STT supports metrics generation.
        """
        return True

    def language_to_service_language(self, language: Language) -> str | None:
        """Convert a Language enum to the Inworld STT language code."""
        return language_to_inworld_stt_language(language)

    async def _update_settings(self, delta: Settings) -> dict[str, Any]:
        """Apply a settings delta, reconnecting if a session setting changed."""
        changed = await super()._update_settings(delta)
        if changed.keys() - self.Settings.LOCAL_FIELDS:
            await self._request_reconnect()
        return changed

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the service and connect.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        await self._connect()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process frames, ending the open turn when the user stops speaking.

        Args:
            frame: The frame to process.
            direction: The direction of frame processing.
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, VADUserStoppedSpeakingFrame) and self._turn_open:
            websocket = self._websocket
            if websocket and websocket.state is State.OPEN:
                self.request_finalize()
                try:
                    await websocket.send(json.dumps({"endTurn": {}}))
                except Exception as e:
                    logger.warning(f"{self} failed to send endTurn: {e}")

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        """Send audio to Inworld.

        Transcription frames are pushed from the receive task, not yielded
        from this coroutine.

        Args:
            audio: Raw 16-bit mono PCM audio bytes.

        Yields:
            None, as transcripts arrive from the websocket.
        """
        # The receive loop reconnects a dropped socket; audio arriving
        # meanwhile is dropped.
        websocket = self._websocket
        if websocket and websocket.state is State.OPEN:
            try:
                await websocket.send(audio)
            except Exception as e:
                logger.warning(f"{self} failed to send audio: {e}")
        yield None

    def _transcribe_config(self) -> dict[str, Any]:
        s = self._settings
        config: dict[str, Any] = {
            "modelId": s.model,
            "audioEncoding": "LINEAR16",
            "sampleRateHertz": self.send_sample_rate,
            "numberOfChannels": 1,
        }
        if s.language:
            config["language"] = s.language
        if s.prompts:
            config["prompts"] = s.prompts
        if s.end_of_turn_confidence_threshold is not None:
            config["endOfTurnConfidenceThreshold"] = s.end_of_turn_confidence_threshold
        if s.diarize:
            config["includeWordTimestamps"] = True
            config["enableSpeakerDiarization"] = True
        turn_config = {
            "vadThreshold": s.vad_threshold,
            "minEndOfTurnSilenceWhenConfident": s.min_end_of_turn_silence_when_confident,
            "maxTurnSilence": s.max_turn_silence,
        }
        turn_config = {key: value for key, value in turn_config.items() if value is not None}
        if turn_config:
            config["inworldSttV1Config"] = turn_config
        config.update(s.extra)
        return config

    async def _connect(self):
        """Connect and start the receive loop.

        The receive loop starts even when the connection fails: with no socket
        it goes straight to its reconnect path, which retries the connect.
        """
        await super()._connect()
        await self._connect_websocket()
        if not self._receive_task:
            self._receive_task = self.create_task(self._receive_task_handler(self._report_error))

    async def _disconnect(self):
        """Stop the receive loop, then close the connection."""
        await super()._disconnect()
        if self._receive_task:
            await self.cancel_task(self._receive_task)
            self._receive_task = None
        await self._disconnect_websocket()

    async def _connect_websocket(self):
        try:
            if self._websocket and self._websocket.state is State.OPEN:
                return
            request_id = str(uuid.uuid4())
            logger.debug(f"{self}: Connecting to Inworld STT (request_id={request_id})")
            websocket = await self._websocket_connect(
                self._url,
                additional_headers=[
                    ("Authorization", f"Basic {self._api_key}"),
                    ("X-User-Agent", USER_AGENT),
                    ("X-Request-Id", request_id),
                ],
            )
            # The session is published only once configured, so no audio is
            # sent ahead of its configuration.
            try:
                await websocket.send(
                    json.dumps(
                        {"transcribeConfig": self._transcribe_config(), "audioProtocol": "BINARY"}
                    )
                )
            except Exception:
                await self._raise_rejection(websocket)
                raise
            self._turn_open = False
            self._websocket = websocket
            await self._call_event_handler("on_connected")
        except _SessionRejectedError as e:
            self._websocket = None
            await self._handle_error(e.error)
            await self._call_event_handler("on_connection_error", f"{e}")
        except Exception as e:
            self._websocket = None
            await self.push_error(error_msg=f"Unable to connect to Inworld STT: {e}", exception=e)
            await self._call_event_handler("on_connection_error", f"{e}")

    async def _raise_rejection(self, websocket):
        """Raise the error a session was rejected with, if the server sent one.

        Inworld rejects a session it won't serve (bad credentials, say) with an
        error message and closes it a moment later. The configuration send
        can't complete until then and fails with the close, but the error
        message stays readable.
        """
        try:
            async for message in websocket:
                data = json.loads(message)
                if "error" in data:
                    raise _SessionRejectedError(data["error"])
        except (json.JSONDecodeError, ConnectionClosed):
            pass
        finally:
            await websocket.close()

    async def _disconnect_websocket(self):
        websocket = self._websocket
        try:
            if websocket and websocket.state is State.OPEN:
                logger.debug(f"{self}: Disconnecting from Inworld STT")
                # Inworld answers closeStream without closing the socket, so
                # the client closes it.
                await websocket.send(json.dumps({"closeStream": {}}))
                await websocket.close()
        except Exception as e:
            logger.warning(f"{self} error closing websocket: {e}")
        finally:
            # Only clear if no concurrent _connect has already replaced it.
            if self._websocket is websocket:
                self._websocket = None
            await self._call_event_handler("on_disconnected")

    async def _receive_messages(self):
        websocket = self._websocket
        if not websocket:
            raise Exception("Websocket not connected")
        async for message in websocket:
            try:
                data = json.loads(message)
            except json.JSONDecodeError:
                logger.warning(f"{self} received non-JSON message: {message}")
                continue
            if "error" in data:
                await self._handle_error(data["error"])
                continue
            result = data.get("result") or {}
            if "transcription" in result:
                await self._handle_transcription_result(result["transcription"], data)
            elif "usage" in result:
                logger.debug(f"{self} usage: {result['usage']}")

    async def _handle_error(self, error: dict[str, Any]):
        # Errors about the session (credentials, configuration) arrive after a
        # successful handshake, and the server closes the socket after them.
        code = error.get("code")
        await self.push_error(
            error_msg=f"Inworld STT error {code}: {error.get('message', error)}",
            category=_ERROR_CATEGORIES.get(code) if isinstance(code, int) else None,
        )

    async def _handle_transcription_result(self, transcription: dict[str, Any], data: dict):
        text = transcription.get("transcript", "")
        language = self._frame_language()

        if not transcription.get("isFinal"):
            if text:
                self._turn_open = True
                await self.push_frame(
                    InterimTranscriptionFrame(
                        text, self._user_id, time_now_iso8601(), language, result=data
                    )
                )
            return

        self._turn_open = False
        self.confirm_finalize()
        if not text:
            await self._push_transcription_finalized()
            return

        words = None
        if self._settings.diarize:
            words = [
                (word.get("word", ""), word.get("speaker"))
                for word in transcription.get("wordTimestamps") or []
            ]
        runs = self._diarized_runs(text, words)
        # Report usage before the transcription frame so tracing can attach
        # it to the STT span the frame closes.
        await self.emit_stt_usage_metrics()
        await self._push_transcription_runs(runs, language=language, result=data)
        await self._handle_transcription(text, True, language)

    def _frame_language(self) -> Language | None:
        language = self._settings.language
        if not language:
            return None
        try:
            return Language(language)
        except ValueError:
            return None

    @traced_stt
    async def _handle_transcription(
        self, transcript: str, is_final: bool, language: Language | None = None
    ):
        """Record a transcription event for tracing."""
        pass
