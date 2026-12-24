#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""ElevenLabs speech-to-text service implementation.

This module provides integration with ElevenLabs' Speech-to-Text API for transcription
using segmented audio processing. The service uploads audio files and receives
transcription results directly.
"""

import base64
import io
import json
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, cast
from urllib.parse import urlencode

import aiohttp
from loguru import logger
from pydantic import BaseModel
from websockets.protocol import State

from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.settings import STTSettings
from pipecat.services.stt_latency import ELEVENLABS_REALTIME_TTFS_P99, ELEVENLABS_TTFS_P99
from pipecat.services.stt_service import SegmentedSTTService, WebsocketSTTService
from pipecat.transcriptions.language import Language, resolve_language
from pipecat.utils.deprecation import deprecated
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.tracing.service_decorators import traced_stt
from pipecat.utils.types import NOT_GIVEN, NotGiven, is_given

# Source: https://elevenlabs.io/docs/capabilities/speech-to-text
_LANGUAGE_MAP = {
    Language.AF: "afr",  # Afrikaans
    Language.AM: "amh",  # Amharic
    Language.AR: "ara",  # Arabic
    Language.HY: "hye",  # Armenian
    Language.AS: "asm",  # Assamese
    Language.AST: "ast",  # Asturian
    Language.AZ: "aze",  # Azerbaijani
    Language.BE: "bel",  # Belarusian
    Language.BN: "ben",  # Bengali
    Language.BS: "bos",  # Bosnian
    Language.BG: "bul",  # Bulgarian
    Language.MY: "mya",  # Burmese
    Language.YUE: "yue",  # Cantonese
    Language.CA: "cat",  # Catalan
    Language.CEB: "ceb",  # Cebuano
    Language.NY: "nya",  # Chichewa
    Language.HR: "hrv",  # Croatian
    Language.CS: "ces",  # Czech
    Language.DA: "dan",  # Danish
    Language.NL: "nld",  # Dutch
    Language.EN: "eng",  # English
    Language.ET: "est",  # Estonian
    Language.FIL: "fil",  # Filipino
    Language.FI: "fin",  # Finnish
    Language.FR: "fra",  # French
    Language.FF: "ful",  # Fulah
    Language.GL: "glg",  # Galician
    Language.LG: "lug",  # Ganda
    Language.KA: "kat",  # Georgian
    Language.DE: "deu",  # German
    Language.EL: "ell",  # Greek
    Language.GU: "guj",  # Gujarati
    Language.HA: "hau",  # Hausa
    Language.HE: "heb",  # Hebrew
    Language.HI: "hin",  # Hindi
    Language.HU: "hun",  # Hungarian
    Language.IS: "isl",  # Icelandic
    Language.IG: "ibo",  # Igbo
    Language.ID: "ind",  # Indonesian
    Language.GA: "gle",  # Irish
    Language.IT: "ita",  # Italian
    Language.JA: "jpn",  # Japanese
    Language.JV: "jav",  # Javanese
    Language.KEA: "kea",  # Kabuverdianu
    Language.KN: "kan",  # Kannada
    Language.KK: "kaz",  # Kazakh
    Language.KM: "khm",  # Khmer
    Language.KO: "kor",  # Korean
    Language.KU: "kur",  # Kurdish
    Language.KY: "kir",  # Kyrgyz
    Language.LO: "lao",  # Lao
    Language.LV: "lav",  # Latvian
    Language.LN: "lin",  # Lingala
    Language.LT: "lit",  # Lithuanian
    Language.LUO: "luo",  # Luo
    Language.LB: "ltz",  # Luxembourgish
    Language.MK: "mkd",  # Macedonian
    Language.MS: "msa",  # Malay
    Language.ML: "mal",  # Malayalam
    Language.MT: "mlt",  # Maltese
    Language.ZH: "zho",  # Mandarin Chinese
    Language.MI: "mri",  # Māori
    Language.MR: "mar",  # Marathi
    Language.MN: "mon",  # Mongolian
    Language.NE: "nep",  # Nepali
    Language.NSO: "nso",  # Northern Sotho
    Language.NO: "nor",  # Norwegian
    Language.OC: "oci",  # Occitan
    Language.OR: "ori",  # Odia
    Language.PS: "pus",  # Pashto
    Language.FA: "fas",  # Persian
    Language.PL: "pol",  # Polish
    Language.PT: "por",  # Portuguese
    Language.PA: "pan",  # Punjabi
    Language.RO: "ron",  # Romanian
    Language.RU: "rus",  # Russian
    Language.SR: "srp",  # Serbian
    Language.SN: "sna",  # Shona
    Language.SD: "snd",  # Sindhi
    Language.SK: "slk",  # Slovak
    Language.SL: "slv",  # Slovenian
    Language.SO: "som",  # Somali
    Language.ES: "spa",  # Spanish
    Language.SW: "swa",  # Swahili
    Language.SV: "swe",  # Swedish
    Language.TA: "tam",  # Tamil
    Language.TG: "tgk",  # Tajik
    Language.TE: "tel",  # Telugu
    Language.TH: "tha",  # Thai
    Language.TR: "tur",  # Turkish
    Language.UK: "ukr",  # Ukrainian
    Language.UMB: "umb",  # Umbundu
    Language.UR: "urd",  # Urdu
    Language.UZ: "uzb",  # Uzbek
    Language.VI: "vie",  # Vietnamese
    Language.CY: "cym",  # Welsh
    Language.WO: "wol",  # Wolof
    Language.XH: "xho",  # Xhosa
    Language.ZU: "zul",  # Zulu
}

_LANGUAGES_BY_CODE = {code: language for language, code in _LANGUAGE_MAP.items()}


def _code_to_language(code: str | None) -> Language | None:
    """Read a language code ElevenLabs reports ("eng") as a Language.

    Args:
        code: The ISO 639-3 or ISO 639-1 code ElevenLabs returned, or ``None``.

    Returns:
        The language the code names, or the code as given when it names none:
        Language is a StrEnum, so downstream reads either.
    """
    if code is None:
        return None
    if code in _LANGUAGES_BY_CODE:
        return _LANGUAGES_BY_CODE[code]
    try:
        return Language(code)
    except ValueError:
        return cast(Language, code)


def language_to_elevenlabs_language(language: Language) -> str:
    """Convert a Language enum to ElevenLabs language code.

    Source:
        https://elevenlabs.io/docs/capabilities/speech-to-text

    Args:
        language: The Language enum value to convert.

    Returns:
        The corresponding service language code. If ``language`` is not in
        the verified mapping, falls back to its base language's code (``en-US``
        becomes ``eng``) and logs a warning (via
        ``resolve_language(..., use_base_code=True)``).
    """
    return resolve_language(language, _LANGUAGE_MAP, use_base_code=True)


class CommitStrategy(StrEnum):
    """Commit strategies for transcript segmentation."""

    MANUAL = "manual"
    VAD = "vad"
    TURN_PREDICTION = "turn_prediction"


@dataclass
class ElevenLabsSTTSettings(STTSettings):
    """Settings for ElevenLabsSTTService.

    Parameters:
        tag_audio_events: Whether to include audio events like (laughter),
            (coughing) in the transcription.
        keyterms: List of key terms or phrases to bias transcription towards.
        no_verbatim: Whether to drop filler words, false starts and non-speech
            sounds from the transcript. Supported by ``scribe_v2``,
            ``scribe_v2_medical`` and ``scribe_v3``.
        diarize: Whether to annotate which speaker is talking. Each contiguous
            speaker run of a segment is emitted as its own frame with ElevenLabs'
            speaker id (e.g. ``"speaker_0"``) as ``speaker.label``.
        speaker_format: Optional format string for diarized speaker runs. Use ``{speaker}`` for the
            speaker label, ``{text}`` for the transcript text, and ``{speaker_number}`` for the
            speaker's order of first appearance in the session (``1``, ``2``, ...), e.g.
            ``"{speaker}: {text}"``. If ``None``, transcript text is not modified.
    """

    tag_audio_events: bool | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    keyterms: list[str] | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    no_verbatim: bool | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    diarize: bool | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    speaker_format: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)


@dataclass
class ElevenLabsRealtimeSTTSettings(STTSettings):
    """Settings for ElevenLabsRealtimeSTTService.

    See ``ElevenLabsRealtimeSTTService.InputParams`` for detailed descriptions.

    Parameters:
        keyterms: List of key terms or phrases to bias transcription towards.
            Changed alone on an open session, the new list replaces the old one
            from the next commit, without reconnecting.
        no_verbatim: Whether to drop filler words, false starts and non-speech
            sounds from the transcript.
        vad_silence_threshold_secs: Seconds of silence before VAD commits (0.192-3.0).
        end_of_turn_threshold: End-of-turn confidence required to commit (0.7-0.95).
            Only used with ``CommitStrategy.TURN_PREDICTION``. None uses the
            ElevenLabs default of 0.9. The silence threshold remains a separate fallback.
        vad_threshold: VAD sensitivity (0.1-0.9, lower is more sensitive).
        min_speech_duration_ms: Minimum speech duration for VAD (50-2000ms).
        min_silence_duration_ms: Minimum silence duration for VAD (50-2000ms).
        secondary_languages: ISO-639-1 or ISO-639-3 language codes to consider.
        filter_background_audio: Whether ElevenLabs filters out background audio before transcription.
    """

    keyterms: list[str] | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    no_verbatim: bool | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    vad_silence_threshold_secs: float | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    end_of_turn_threshold: float | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    vad_threshold: float | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    min_speech_duration_ms: int | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    min_silence_duration_ms: int | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    secondary_languages: list[str] | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    filter_background_audio: bool | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)


class ElevenLabsSTTService(SegmentedSTTService):
    """Speech-to-text service using ElevenLabs' file-based API.

    This service uses ElevenLabs' Speech-to-Text API to perform transcription on audio
    segments. It inherits from SegmentedSTTService to handle audio buffering and speech detection.
    The service uploads audio files to ElevenLabs and receives transcription results directly.
    """

    Settings = ElevenLabsSTTSettings
    _settings: Settings

    @deprecated(
        "`ElevenLabsSTTService.InputParams` is deprecated since 0.0.105 and will be removed in "
        "2.0.0. Use `ElevenLabsSTTService.Settings` instead."
    )
    class InputParams(BaseModel):
        """Configuration parameters for ElevenLabs STT API.

        .. deprecated:: 0.0.105
            Use ``settings=ElevenLabsSTTService.Settings(...)`` instead.
            Will be removed in 2.0.0.

        Parameters:
            language: Target language for transcription.
            tag_audio_events: Whether to include audio events like (laughter), (coughing), in the transcription.
        """

        language: Language | None = None
        tag_audio_events: bool = True

    def __init__(
        self,
        *,
        api_key: str,
        aiohttp_session: aiohttp.ClientSession,
        base_url: str = "https://api.elevenlabs.io",
        model: str | None = None,
        sample_rate: int | None = None,
        params: InputParams | None = None,
        settings: Settings | None = None,
        ttfs_p99_latency: float | None = ELEVENLABS_TTFS_P99,
        **kwargs,
    ):
        """Initialize the ElevenLabs STT service.

        Args:
            api_key: ElevenLabs API key for authentication.
            aiohttp_session: aiohttp ClientSession for HTTP requests.
            base_url: Base URL for ElevenLabs API.
            model: Model ID for transcription.

                .. deprecated:: 0.0.105
                    Use ``settings=ElevenLabsSTTService.Settings(model=...)`` instead.
                    Will be removed in 2.0.0.

            sample_rate: Audio sample rate in Hz. If not provided, uses the pipeline's rate.
            params: Configuration parameters for the STT service.

                .. deprecated:: 0.0.105
                    Use ``settings=ElevenLabsSTTService.Settings(...)`` instead.
                    Will be removed in 2.0.0.

            settings: Runtime-updatable settings. When provided alongside deprecated
                parameters, ``settings`` values take precedence.
            ttfs_p99_latency: P99 latency from speech end to final transcript in seconds.
                Override for your deployment. See https://github.com/pipecat-ai/stt-benchmark
            **kwargs: Additional arguments passed to SegmentedSTTService.
        """
        # 1. Initialize default_settings with hardcoded defaults
        default_settings = self.Settings(
            model="scribe_v2",
            language=Language.EN,
            tag_audio_events=None,
            keyterms=None,
            no_verbatim=None,
            diarize=None,
            speaker_format=None,
        )

        # 2. Apply direct init arg overrides (deprecated)
        if model is not None:
            self._warn_init_param_moved_to_settings("model", "model")
            default_settings.model = model

        # 3. Apply params overrides — only if settings not provided
        if params is not None:
            self._warn_init_param_moved_to_settings("params")
            if not settings:
                if params.language is not None:
                    default_settings.language = params.language
                default_settings.tag_audio_events = params.tag_audio_events

        # 4. Apply settings delta (canonical API, always wins)
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            sample_rate=sample_rate,
            ttfs_p99_latency=ttfs_p99_latency,
            settings=default_settings,
            **kwargs,
        )

        self._api_key = api_key
        self._base_url = base_url
        self._session = aiohttp_session

    def can_generate_metrics(self) -> bool:
        """Check if the service can generate processing metrics.

        Returns:
            True, as ElevenLabs STT service supports metrics generation.
        """
        return True

    def language_to_service_language(self, language: Language) -> str | None:
        """Convert a Language enum to ElevenLabs service-specific language code.

        Args:
            language: The language to convert.

        Returns:
            The ElevenLabs-specific language code, or None if not supported.
        """
        return language_to_elevenlabs_language(language)

    async def _transcribe_audio(self, audio_data: bytes) -> dict:
        """Upload audio data to ElevenLabs and get transcription result.

        Args:
            audio_data: Raw audio bytes in WAV format.

        Returns:
            The transcription result data.

        Raises:
            Exception: If transcription fails or returns an error.
        """
        url = f"{self._base_url}/v1/speech-to-text"
        headers = {"xi-api-key": self._api_key}

        # Create form data with the audio file
        data = aiohttp.FormData()
        data.add_field(
            "file",
            io.BytesIO(audio_data),
            filename="audio.wav",
            content_type="audio/x-wav",
        )

        # Add required model_id and language_code
        data.add_field("model_id", self._settings.model)
        if self._settings.language:
            data.add_field("language_code", self._settings.language)
        if self._settings.tag_audio_events is not None:
            data.add_field("tag_audio_events", str(self._settings.tag_audio_events).lower())
        keyterms = self._settings.keyterms
        if is_given(keyterms) and keyterms is not None:
            for keyterm in keyterms:
                data.add_field("keyterms", keyterm)
        no_verbatim = self._settings.no_verbatim
        if is_given(no_verbatim) and no_verbatim is not None:
            data.add_field("no_verbatim", str(no_verbatim).lower())
        diarize = self._settings.diarize
        if is_given(diarize) and diarize is not None:
            data.add_field("diarize", str(diarize).lower())

        async with self._session.post(url, data=data, headers=headers) as response:
            if response.status != 200:
                error_text = await response.text()
                logger.error(f"ElevenLabs transcription error: {error_text}")
                raise Exception(f"Transcription failed with status {response.status}: {error_text}")

            result = await response.json()
            return result

    @traced_stt
    async def _handle_transcription(
        self, transcript: str, is_final: bool, language: str | None = None
    ):
        """Handle a transcription result with tracing."""
        await self.stop_processing_metrics()

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        """Transcribe an audio segment using ElevenLabs' STT API.

        Args:
            audio: Raw audio bytes in WAV format (already converted by base class).

        Yields:
            Frame: TranscriptionFrame containing the transcribed text, or ErrorFrame on failure.

        Note:
            The audio is already in WAV format from the SegmentedSTTService.
            Only non-empty transcriptions are yielded.
        """
        try:
            await self.start_processing_metrics()

            # Upload audio and get transcription result directly
            result = await self._transcribe_audio(audio)

            # Extract transcription text
            text = result.get("text", "").strip()
            if text:
                # Use the language_code returned by the API
                detected_language = _code_to_language(result.get("language_code", "eng"))

                await self._handle_transcription(text, True, detected_language)
                logger.debug(f"Transcription: [{text}]")

                words = None
                if self._settings.diarize:
                    # Spacing and audio events carry no speaker of their own.
                    words = [
                        (word.get("text", ""), word.get("speaker_id"))
                        for word in result.get("words") or []
                        if word.get("type") == "word"
                    ]
                timestamp = time_now_iso8601()
                for speaker, run_text in self._diarized_runs(text, words):
                    yield TranscriptionFrame(
                        run_text,
                        self._user_id,
                        timestamp,
                        detected_language,
                        result=result,
                        speaker=speaker,
                    )

        except Exception as e:
            yield ErrorFrame(error=f"Unknown error occurred: {e}")


# PCM sample rates the Realtime API takes.
_PCM_SAMPLE_RATES = (8000, 16000, 22050, 24000, 44100, 48000)


def audio_format_from_sample_rate(sample_rate: int) -> str:
    """Get the appropriate audio format string for a given sample rate.

    Args:
        sample_rate: The audio sample rate in Hz.

    Returns:
        The ElevenLabs audio format string.
    """
    if sample_rate in _PCM_SAMPLE_RATES:
        return f"pcm_{sample_rate}"
    logger.warning(
        f"ElevenLabsRealtimeSTTService: No audio format available for {sample_rate} sample rate, using pcm_16000"
    )
    return "pcm_16000"


class ElevenLabsRealtimeSTTService(WebsocketSTTService):
    """Speech-to-text service using ElevenLabs' Realtime WebSocket API.

    This service uses ElevenLabs' Realtime Speech-to-Text API to perform transcription
    with ultra-low latency. It supports both partial (interim) and committed (final)
    transcripts, and can use either manual commit control or automatic Voice Activity
    Detection (VAD) for segment boundaries.

    By default, uses manual commit strategy where Pipecat's VAD controls when to
    commit transcript segments, providing consistency with other STT services.
    """

    Settings = ElevenLabsRealtimeSTTSettings
    _settings: Settings

    @deprecated(
        "`ElevenLabsRealtimeSTTService.InputParams` is deprecated since 0.0.105 and will be "
        "removed in 2.0.0. Use `ElevenLabsRealtimeSTTService.Settings` instead."
    )
    class InputParams(BaseModel):
        """Configuration parameters for ElevenLabs Realtime STT API.

        .. deprecated:: 0.0.105
            Use ``settings=ElevenLabsRealtimeSTTService.Settings(...)`` instead.
            Will be removed in 2.0.0.

        Parameters:
            language_code: ISO-639-1 or ISO-639-3 language code. Leave None for auto-detection.
            commit_strategy: Transcript segmentation strategy. See the service constructor.
            vad_silence_threshold_secs: Seconds of silence before VAD commits (0.192-3.0).
                Used in server commit modes. None uses the ElevenLabs default.
            vad_threshold: VAD sensitivity (0.1-0.9, lower is more sensitive).
                Used in server commit modes. None uses the ElevenLabs default.
            min_speech_duration_ms: Minimum speech duration for VAD (50-2000ms).
                Used in server commit modes. None uses the ElevenLabs default.
            min_silence_duration_ms: Minimum silence duration for VAD (50-2000ms).
                Used in server commit modes. None uses the ElevenLabs default.
            include_timestamps: Whether to include word-level timestamps in transcripts.
            enable_logging: Whether to enable logging on ElevenLabs' side.
            include_language_detection: Whether to include language detection in transcripts.
        """

        language_code: str | None = None
        commit_strategy: CommitStrategy = CommitStrategy.MANUAL
        vad_silence_threshold_secs: float | None = None
        vad_threshold: float | None = None
        min_speech_duration_ms: int | None = None
        min_silence_duration_ms: int | None = None
        include_timestamps: bool = False
        enable_logging: bool = False
        include_language_detection: bool = False

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "api.elevenlabs.io",
        commit_strategy: CommitStrategy = CommitStrategy.MANUAL,
        model: str | None = None,
        sample_rate: int | None = None,
        include_timestamps: bool = False,
        enable_logging: bool = False,
        include_language_detection: bool = False,
        params: InputParams | None = None,
        settings: Settings | None = None,
        ttfs_p99_latency: float | None = ELEVENLABS_REALTIME_TTFS_P99,
        **kwargs,
    ):
        """Initialize the ElevenLabs Realtime STT service.

        Args:
            api_key: ElevenLabs API key for authentication.
            base_url: Base URL for ElevenLabs WebSocket API.
            commit_strategy: Transcript segmentation strategy. ``CommitStrategy.MANUAL``
                commits on Pipecat VAD stop and is the default.
                ``CommitStrategy.VAD`` uses ElevenLabs silence detection.
                ``CommitStrategy.TURN_PREDICTION`` adds model-predicted commits to
                server silence detection. Use it with ``model="scribe_v3_live"``
                in ``settings``. Pipecat's user turn and interruption strategies
                continue to run independently.
            model: Model ID for transcription.

                .. deprecated:: 0.0.105
                    Use ``settings=ElevenLabsRealtimeSTTService.Settings(model=...)`` instead.
                    Will be removed in 2.0.0.

            sample_rate: Audio sample rate in Hz. If not provided, uses the pipeline's rate.
            include_timestamps: Whether to include word-level timestamps in transcripts.
            enable_logging: Whether to enable logging on ElevenLabs' side.
            include_language_detection: Whether to include language detection in transcripts.
            params: Configuration parameters for the STT service.

                .. deprecated:: 0.0.105
                    Use ``settings=ElevenLabsRealtimeSTTService.Settings(...)`` instead.
                    Will be removed in 2.0.0.

            settings: Runtime-updatable settings. When provided alongside deprecated
                parameters, ``settings`` values take precedence.
            ttfs_p99_latency: P99 latency from speech end to final transcript in seconds.
                Override for your deployment. See https://github.com/pipecat-ai/stt-benchmark
            **kwargs: Additional arguments passed to WebsocketSTTService.
        """
        # 1. Initialize default_settings with hardcoded defaults
        default_settings = self.Settings(
            model="scribe_v3_live",
            language=None,
            vad_silence_threshold_secs=None,
            end_of_turn_threshold=None,
            vad_threshold=None,
            min_speech_duration_ms=None,
            min_silence_duration_ms=None,
            keyterms=None,
            no_verbatim=None,
            secondary_languages=None,
            filter_background_audio=None,
        )

        # 2. Apply direct init arg overrides (deprecated)
        if model is not None:
            self._warn_init_param_moved_to_settings("model", "model")
            default_settings.model = model

        # 3. Apply params overrides — only if settings not provided
        if params is not None:
            self._warn_init_param_moved_to_settings("params")
            if not settings:
                default_settings.language = params.language_code
                if params.commit_strategy != CommitStrategy.MANUAL:
                    commit_strategy = params.commit_strategy
                default_settings.vad_silence_threshold_secs = params.vad_silence_threshold_secs
                default_settings.vad_threshold = params.vad_threshold
                default_settings.min_speech_duration_ms = params.min_speech_duration_ms
                default_settings.min_silence_duration_ms = params.min_silence_duration_ms
                include_timestamps = params.include_timestamps
                enable_logging = params.enable_logging
                include_language_detection = params.include_language_detection

        # 4. Apply settings delta (canonical API, always wins)
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            sample_rate=sample_rate,
            ttfs_p99_latency=ttfs_p99_latency,
            keepalive_timeout=10,
            keepalive_interval=5,
            settings=default_settings,
            **kwargs,
        )

        self._api_key = api_key
        self._base_url = base_url
        self._audio_format = ""  # initialized in start()
        self._receive_task = None

        # Init-only config (not runtime-updatable).
        self._commit_strategy = commit_strategy
        self._include_timestamps = include_timestamps
        self._enable_logging = enable_logging
        self._include_language_detection = include_language_detection

        self._accepted_keyterms: list[str] | None | NotGiven = NOT_GIVEN
        self._sent_keyterms: list[str] | None | NotGiven = NOT_GIVEN
        self._is_keyterms_update_in_flight = False
        self._has_pending_keyterms_update = False

    def can_generate_metrics(self) -> bool:
        """Check if the service can generate processing metrics.

        Returns:
            True, as ElevenLabs Realtime STT service supports metrics generation.
        """
        return True

    def language_to_service_language(self, language: Language) -> str | None:
        """Convert a Language enum to ElevenLabs service-specific language code.

        Args:
            language: The language to convert.

        Returns:
            The ElevenLabs-specific language code, or None if not supported.
        """
        return language_to_elevenlabs_language(language)

    @property
    def send_sample_rate(self) -> int:
        """Get the rate audio is sent at: the input rate, or 16 kHz if ElevenLabs doesn't take it.

        Returns:
            The sample rate in Hz.
        """
        if self.sample_rate in _PCM_SAMPLE_RATES:
            return self.sample_rate
        return 16000

    async def _update_settings(self, delta: STTSettings) -> dict[str, Any]:
        """Apply a settings delta.

        A keyterms-only change is sent to the open session; any other change reconnects.

        Args:
            delta: A :class:`STTSettings` (or ``ElevenLabsRealtimeSTTService.Settings``) delta.

        Returns:
            Dict mapping changed field names to their previous values.
        """
        changed = await super()._update_settings(delta)

        if not changed:
            return changed

        if changed.keys() == {"keyterms"} and self._is_websocket_open():
            await self._send_keyterms_update()
        elif self._websocket:
            await self._disconnect()
            await self._connect()

        return changed

    def _is_websocket_open(self) -> bool:
        return self._websocket is not None and self._websocket.state is State.OPEN

    async def _send_keyterms_update(self):
        if self._is_keyterms_update_in_flight:
            self._has_pending_keyterms_update = True
            return
        assert self._websocket is not None
        self._has_pending_keyterms_update = False
        keyterms = self._settings.keyterms
        self._sent_keyterms = keyterms
        self._is_keyterms_update_in_flight = True
        message = {
            "message_type": "update_keyterms",
            "keyterms": keyterms if is_given(keyterms) and keyterms is not None else [],
        }
        try:
            await self._websocket.send(json.dumps(message))
        except Exception as e:
            logger.warning(f"{self}: keyterms update send failed: {e}")

    async def _on_keyterms_updated(self):
        self._accepted_keyterms = self._sent_keyterms
        await self._finish_keyterms_update()

    async def _on_keyterms_update_rejected(self, data: dict):
        reason = data.get("reason", "unknown")
        await self.push_error(error_msg=f"{self} keyterms update rejected: {reason}")
        if self._settings.keyterms == self._sent_keyterms:
            self._settings.keyterms = self._accepted_keyterms
        await self._finish_keyterms_update()

    async def _finish_keyterms_update(self):
        self._is_keyterms_update_in_flight = False
        if self._has_pending_keyterms_update and self._is_websocket_open():
            await self._send_keyterms_update()

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the service and connect.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        self._audio_format = audio_format_from_sample_rate(self.send_sample_rate)
        await self._connect()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process incoming frames and handle speech events.

        Args:
            frame: The frame to process.
            direction: Direction of frame flow in the pipeline.
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, VADUserStoppedSpeakingFrame):
            # Send commit when user stops speaking (manual commit mode)
            if self._commit_strategy == CommitStrategy.MANUAL:
                if self._websocket and self._websocket.state is State.OPEN:
                    try:
                        commit_message = {
                            "message_type": "input_audio_chunk",
                            "audio_base_64": "",
                            "commit": True,
                            "sample_rate": self.send_sample_rate,
                        }
                        await self._websocket.send(json.dumps(commit_message))
                        logger.trace("Sent manual commit to ElevenLabs")
                    except Exception as e:
                        logger.warning(f"Failed to send commit: {e}")

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        """Process audio data for speech-to-text transcription.

        Args:
            audio: Raw audio bytes to transcribe.

        Yields:
            None - transcription results are handled via WebSocket responses.
        """
        # The receive loop reconnects a dropped socket; audio arriving
        # meanwhile is dropped.
        if self._websocket and self._websocket.state is State.OPEN:
            try:
                # Encode audio as base64
                audio_base64 = base64.b64encode(audio).decode("utf-8")

                # Send audio chunk
                message = {
                    "message_type": "input_audio_chunk",
                    "audio_base_64": audio_base64,
                    "commit": False,
                    "sample_rate": self.send_sample_rate,
                }
                await self._websocket.send(json.dumps(message))
            except Exception as e:
                yield ErrorFrame(f"ElevenLabs Realtime STT error: {str(e)}")

        yield None

    async def _connect(self):
        """Establish WebSocket connection to ElevenLabs Realtime STT."""
        await self._connect_websocket()

        await super()._connect()

        # Started even when the connection failed: with no socket the receive
        # loop goes straight to its reconnect path, which retries the connect.
        if not self._receive_task:
            self._receive_task = self.create_task(self._receive_task_handler(self._report_error))

    async def _disconnect(self):
        """Close WebSocket connection and cleanup tasks."""
        await super()._disconnect()

        if self._receive_task:
            await self.cancel_task(self._receive_task)
            self._receive_task = None

        await self._disconnect_websocket()

    async def _send_keepalive(self, silence: bytes):
        """Send silent audio wrapped in ElevenLabs' JSON protocol.

        Args:
            silence: Silent 16-bit mono PCM audio bytes.
        """
        if (
            self._websocket is None
        ):  # should never happen — caller should gate on _is_keepalive_ready()
            return
        audio_base64 = base64.b64encode(silence).decode("utf-8")
        message = {
            "message_type": "input_audio_chunk",
            "audio_base_64": audio_base64,
            "commit": False,
            "sample_rate": self.send_sample_rate,
        }
        await self._websocket.send(json.dumps(message))

    async def _connect_websocket(self):
        """Connect to ElevenLabs Realtime STT WebSocket endpoint."""
        try:
            if self._websocket and self._websocket.state is State.OPEN:
                return

            logger.debug("Connecting to ElevenLabs Realtime STT")

            # Build query parameters
            params = [f"model_id={self._settings.model}"]

            if self._settings.language:
                params.append(f"language_code={self._settings.language}")

            secondary_languages = self._settings.secondary_languages
            if is_given(secondary_languages) and secondary_languages is not None:
                for language in secondary_languages:
                    params.append(urlencode({"secondary_languages": language}))

            params.append(f"audio_format={self._audio_format}")
            params.append(f"commit_strategy={self._commit_strategy.value}")

            keyterms = self._settings.keyterms
            if is_given(keyterms) and keyterms is not None:
                for keyterm in keyterms:
                    params.append(urlencode({"keyterms": keyterm}))

            no_verbatim = self._settings.no_verbatim
            if is_given(no_verbatim) and no_verbatim is not None:
                params.append(f"no_verbatim={str(no_verbatim).lower()}")

            # Add optional parameters
            if self._include_timestamps:
                params.append(f"include_timestamps={str(self._include_timestamps).lower()}")

            if self._enable_logging:
                params.append(f"enable_logging={str(self._enable_logging).lower()}")

            if self._include_language_detection:
                params.append(
                    f"include_language_detection={str(self._include_language_detection).lower()}"
                )

            if self._commit_strategy == CommitStrategy.TURN_PREDICTION:
                threshold = self._settings.end_of_turn_threshold
                if is_given(threshold) and threshold is not None:
                    params.append(f"end_of_turn_threshold={threshold}")

            if self._commit_strategy in (CommitStrategy.VAD, CommitStrategy.TURN_PREDICTION):
                if self._settings.vad_silence_threshold_secs is not None:
                    params.append(
                        f"vad_silence_threshold_secs={self._settings.vad_silence_threshold_secs}"
                    )
                if self._settings.vad_threshold is not None:
                    params.append(f"vad_threshold={self._settings.vad_threshold}")
                if self._settings.min_speech_duration_ms is not None:
                    params.append(f"min_speech_duration_ms={self._settings.min_speech_duration_ms}")
                if self._settings.min_silence_duration_ms is not None:
                    params.append(
                        f"min_silence_duration_ms={self._settings.min_silence_duration_ms}"
                    )

            filter_background_audio = self._settings.filter_background_audio
            if is_given(filter_background_audio) and filter_background_audio is not None:
                params.append(f"filter_background_audio={str(filter_background_audio).lower()}")

            ws_url = f"wss://{self._base_url}/v1/speech-to-text/realtime?{'&'.join(params)}"

            headers = {"xi-api-key": self._api_key}

            self._websocket = await self._websocket_connect(ws_url, additional_headers=headers)
            self._accepted_keyterms = keyterms
            self._is_keyterms_update_in_flight = False
            self._has_pending_keyterms_update = False
            await self._call_event_handler("on_connected")
            logger.debug("Connected to ElevenLabs Realtime STT")
        except Exception as e:
            self._websocket = None
            await self.push_error(
                error_msg=f"Unable to connect to ElevenLabs Realtime STT: {e}", exception=e
            )

    async def _disconnect_websocket(self):
        """Disconnect from ElevenLabs Realtime STT WebSocket."""
        try:
            if self._websocket and self._websocket.state is State.OPEN:
                logger.debug("Disconnecting from ElevenLabs Realtime STT")
                await self._websocket.close()
        except Exception as e:
            await self.push_error(error_msg=f"Error closing websocket: {e}", exception=e)
        finally:
            self._websocket = None
            await self._call_event_handler("on_disconnected")

    def _get_websocket(self):
        """Get the current WebSocket connection.

        Returns:
            The WebSocket connection.

        Raises:
            Exception: If WebSocket is not connected.
        """
        if self._websocket:
            return self._websocket
        raise Exception("Websocket not connected")

    async def _receive_messages(self):
        """Continuously receive and process WebSocket messages."""
        async for message in self._get_websocket():
            try:
                data = json.loads(message)
                await self._process_response(data)
            except json.JSONDecodeError:
                logger.warning(f"Received non-JSON message: {message}")
            except Exception as e:
                logger.error(f"Error processing message: {e}")
            # Connection closed, will reconnect on next audio chunk

    async def _process_response(self, data: dict):
        """Process a response message from ElevenLabs.

        Args:
            data: Parsed JSON response data.
        """
        message_type = data.get("message_type")

        if message_type == "session_started":
            logger.debug(f"ElevenLabs session started: {data}")

        elif message_type == "partial_transcript":
            await self._on_partial_transcript(data)

        elif message_type == "committed_transcript":
            await self._on_committed_transcript(data)

        elif message_type == "committed_transcript_with_timestamps":
            await self._on_committed_transcript_with_timestamps(data)

        elif message_type == "keyterms_updated":
            await self._on_keyterms_updated()

        elif message_type == "keyterms_update_rejected":
            await self._on_keyterms_update_rejected(data)

        elif message_type in (
            "error",
            "auth_error",
            "quota_exceeded",
            "transcriber_error",
            "input_error",
            "invalid_request",
            "commit_throttled",
            "unaccepted_terms",
            "rate_limited",
            "queue_overflow",
            "resource_exhausted",
            "session_time_limit_exceeded",
            "chunk_size_exceeded",
            "insufficient_audio_activity",
        ):
            error_msg = data.get("error", f"Unknown error - {message_type}")
            await self.push_error(error_msg=f"Error: {error_msg}")
        else:
            logger.debug(f"Unknown message type: {message_type}")

    async def _on_partial_transcript(self, data: dict):
        """Handle partial transcript (interim results).

        Args:
            data: Partial transcript data.
        """
        text = data.get("text", "").strip()
        if not text:
            return

        # Get language if provided
        language = _code_to_language(data.get("language_code"))

        logger.trace(f"Partial transcript: [{text}]")

        await self.push_frame(
            InterimTranscriptionFrame(
                text,
                self._user_id,
                time_now_iso8601(),
                language,
                result=data,
            )
        )

    @traced_stt
    async def _handle_transcription(
        self, transcript: str, is_final: bool, language: str | None = None
    ):
        """Handle a transcription result with tracing."""
        pass

    async def _on_committed_transcript(self, data: dict):
        """Handle committed transcript (final results).

        Args:
            data: Committed transcript data.
        """
        # The server pairs every commit with a committed_transcript_with_timestamps
        # message whenever timestamps or language detection is enabled, and only that
        # message carries language_code. Skip this one so each commit is emitted once.
        if self._include_timestamps or self._include_language_detection:
            return

        text = data.get("text", "").strip()
        if not text:
            return

        # Get language if provided
        language = _code_to_language(data.get("language_code"))

        logger.debug(f"Committed transcript: [{text}]")

        await self._handle_transcription(text, True, language)

        finalized = self._commit_strategy == CommitStrategy.MANUAL

        # Report usage before the transcription frame so tracing can attach
        # it to the STT span the frame closes.
        await self.emit_stt_usage_metrics()
        await self.push_frame(
            TranscriptionFrame(
                text,
                self._user_id,
                time_now_iso8601(),
                language,
                result=data,
                finalized=finalized,
            )
        )

    async def _on_committed_transcript_with_timestamps(self, data: dict):
        """Handle committed transcript with word-level timestamps.

        This message is sent when include_timestamps=true or
        include_language_detection=true. The result data includes:
        - text: The transcribed text
        - language_code: Detected language (if available)
        - words: Array of word objects with timing information, null when only
          language detection was requested:
            - text: The word text
            - start: Start time in seconds
            - end: End time in seconds
            - type: "word" or "spacing"
            - speaker_id: Speaker identifier (if available)
            - logprob: Log probability score (if available)
            - characters: Array of character strings (if available)

        Args:
            data: Committed transcript data with timestamps.
        """
        text = data.get("text", "").strip()
        if not text:
            return

        # Get language if provided
        language = _code_to_language(data.get("language_code"))

        logger.debug(f"Committed transcript with timestamps: [{text}]")

        await self._handle_transcription(text, True, language)

        finalized = self._commit_strategy == CommitStrategy.MANUAL

        await self.emit_stt_usage_metrics()
        await self.push_frame(
            TranscriptionFrame(
                text,
                self._user_id,
                time_now_iso8601(),
                language,
                result=data,
                finalized=finalized,
            )
        )
