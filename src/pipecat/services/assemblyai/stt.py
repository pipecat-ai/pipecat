#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""AssemblyAI speech-to-text service implementation.

This module provides integration with AssemblyAI's real-time speech-to-text
WebSocket API for streaming audio transcription, the protocol base that its
other streaming transports share, and the Sync API for transcribing segments.
"""

import asyncio
import io
import json
from abc import abstractmethod
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, cast
from urllib.parse import urlencode

import aiohttp
from loguru import logger
from websockets.protocol import State

from pipecat import version as pipecat_version
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    InterimTranscriptionFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    StartFrame,
    STTMetadataFrame,
    TranscriptionFrame,
    TranscriptionSpeaker,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.settings import STTSettings
from pipecat.services.stt_latency import ASSEMBLYAI_SYNC_TTFS_P99, ASSEMBLYAI_TTFS_P99
from pipecat.services.stt_service import SegmentedSTTService, STTService, WebsocketSTTService
from pipecat.transcriptions.language import Language, resolve_language
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.tracing.service_decorators import traced_stt
from pipecat.utils.types import NOT_GIVEN, NotGiven, assert_given, is_given

from .models import (
    AssemblyAIConnectionParams,
    BaseMessage,
    BeginMessage,
    ErrorMessage,
    SpeakerRevisionMessage,
    SpeechStartedMessage,
    TerminationMessage,
    TurnMessage,
    WarningMessage,
)

# Maximum length of an ``agent_context`` value (context carryover). AssemblyAI
# keeps a rolling ~1500-character budget of carryover context, so longer values
# are clipped before sending — a single value can never exceed the whole budget.
MAX_AGENT_CONTEXT_CHARS = 1500

# Model-name prefixes shared by every Universal-3 Pro streaming variant, all of
# which expose the full U3 Pro feature set: built-in turn detection, prompting,
# continuous partials, interruption_delay, context carryover, and voice focus.
# universal-3-5-pro, universal-3-6-pro and assemblyai-stt-3-7-realtime-agent share
# that feature set; 3.6 and 3.7 cover 32 declared languages against 3.5's 19.
U3_PRO_MODEL_PREFIXES = (
    "u3-rt-pro",
    "universal-3-5-pro",
    "universal-3-6-pro",
    "assemblyai-stt-3-7-realtime-agent",
)

# Model-name prefixes of the speech models that accept ``mode="manual"``, where
# the client ends every turn with ForceEndpoint. The server rejects manual mode
# for any other model with error 3006.
MANUAL_MODE_MODEL_PREFIXES = ("assemblyai-stt-3-7-realtime-agent",)

# Shortest audio chunk AssemblyAI accepts. A shorter one closes the session with
# error 3007.
MIN_AUDIO_CHUNK_MS = 20

# Settings AssemblyAI accepts in an ``UpdateConfiguration`` message, so changing
# them applies to the live session. Every other setting is a connect-time query
# parameter and only takes effect on a new connection.
HOT_UPDATABLE_SETTINGS = frozenset({"agent_context", "language_codes"})

# Settings applied locally to the transcripts AssemblyAI returns; never sent.
LOCAL_SETTINGS = frozenset({"speaker_format"})

# Labels AssemblyAI gives a turn whose speaker is not assigned yet.
UNASSIGNED_SPEAKER_LABELS = frozenset({"PENDING", "UNKNOWN"})

# Longest declared-language list the streaming API accepts, on every U3 Pro model
# including Universal-3.6 Pro. AssemblyAI's docs don't state it, but the server
# rejects a longer list with error 3006 and closes the session. The Sync API sets
# no such limit, so it prepares its codes without a cap.
MAX_LANGUAGE_CODES = 10


def is_u3_pro_model(model: str | None | NotGiven) -> bool:
    """Return whether a model name is a Universal-3 Pro streaming variant.

    Matches the ``u3-rt-pro`` family (``u3-rt-pro``, ``u3-rt-pro-beta-1``, and
    any ``u3-rt-pro-*`` variant), the ``universal-3-5-pro`` /
    ``universal-3-6-pro`` releases (and any ``universal-3-5-pro-*`` /
    ``universal-3-6-pro-*`` variant), and ``assemblyai-stt-3-7-realtime-agent``,
    so U3 Pro-only features are gated on the whole family rather than a single
    exact string.

    Args:
        model: The model identifier. Accepts the ``Settings.model`` union
            (``str | None | NotGiven``); anything that is not a matching
            string returns False.

    Returns:
        True if ``model`` is a U3 Pro family model.
    """
    return isinstance(model, str) and model.startswith(U3_PRO_MODEL_PREFIXES)


def is_manual_mode_model(model: str | None | NotGiven) -> bool:
    """Return whether a model name accepts ``mode="manual"``.

    Args:
        model: The model identifier. Anything that is not a matching string
            returns False.

    Returns:
        True if ``model`` supports manual turn detection.
    """
    return isinstance(model, str) and model.startswith(MANUAL_MODE_MODEL_PREFIXES)


def _uses_manual_mode(settings: "AssemblyAISTTSettings", vad_force_turn_endpoint: bool) -> bool:
    """Return whether a session with these settings runs in manual mode.

    An explicit ``mode="manual"`` always does. With ``mode`` unset, Pipecat mode
    uses manual mode on a model that supports it, except with speaker labels,
    where the server keeps its own turn detection.

    Args:
        settings: The service settings.
        vad_force_turn_endpoint: Whether Pipecat's VAD ends turns.

    Returns:
        True if the session should be opened with ``mode="manual"``.
    """
    if settings.mode == "manual":
        return True
    return bool(
        vad_force_turn_endpoint
        and settings.mode is None
        and is_manual_mode_model(settings.model)
        and not settings.speaker_labels
    )


def map_language_from_assemblyai(language_code: str) -> Language:
    """Map AssemblyAI language codes to Pipecat Language enum.

    AssemblyAI returns simple language codes like "es", "fr", etc.
    This function maps them to the corresponding Language enum values.

    Args:
        language_code: AssemblyAI language code (e.g., "es", "fr", "de")

    Returns:
        Corresponding Language enum value, defaulting to Language.EN if not found.
    """
    try:
        # Try to match the language code directly
        return Language(language_code.lower())
    except ValueError:
        logger.warning(
            f"Unknown language code from AssemblyAI: {language_code}, defaulting to English"
        )
        return Language.EN


def language_to_assemblyai_language(language: Language) -> str:
    """Convert a Pipecat Language to an AssemblyAI language code.

    AssemblyAI declares languages as base ISO codes, so regional variants
    (``Language.ES_MX``) resolve to their base code (``"es"``).

    Args:
        language: The Language enum value to convert.

    Returns:
        The AssemblyAI language code.
    """
    LANGUAGE_MAP = {
        Language.AF: "af",
        Language.AR: "ar",
        Language.CA: "ca",
        Language.DA: "da",
        Language.DE: "de",
        Language.EN: "en",
        Language.ES: "es",
        Language.ET: "et",
        Language.FA: "fa",
        Language.FI: "fi",
        Language.FR: "fr",
        Language.GL: "gl",
        Language.HE: "he",
        Language.HI: "hi",
        Language.IT: "it",
        Language.JA: "ja",
        Language.KO: "ko",
        Language.MR: "mr",
        Language.NL: "nl",
        Language.NN: "nn",
        Language.NO: "no",
        Language.PT: "pt",
        Language.RO: "ro",
        Language.RU: "ru",
        Language.SV: "sv",
        Language.TR: "tr",
        Language.UR: "ur",
        Language.VI: "vi",
        Language.XH: "xh",
        Language.YUE: "yue",
        Language.ZH: "zh",
        Language.ZU: "zu",
    }
    return resolve_language(language, LANGUAGE_MAP, use_base_code=True)


def _prepare_language_codes(
    language_codes: list[Language], *, max_codes: int | None = MAX_LANGUAGE_CODES
) -> list[str]:
    """Resolve declared languages to the AssemblyAI codes sent on the wire.

    Duplicates are collapsed — regional variants of one language share a base
    code — while preserving order, which the steering prompt follows.

    Args:
        language_codes: Declared languages.
        max_codes: Most distinct codes the endpoint accepts, or None for an
            endpoint that sets no limit.

    Returns:
        AssemblyAI language codes, deduplicated in declaration order.

    Raises:
        ValueError: If more than ``max_codes`` distinct languages remain after
            resolution.
    """
    prepared = [language_to_assemblyai_language(lang) for lang in language_codes]
    deduped = list(dict.fromkeys(prepared))
    if max_codes is not None and len(deduped) > max_codes:
        raise ValueError(
            f"language_codes accepts at most {max_codes} languages, got {len(deduped)}."
        )
    return deduped


@dataclass
class AssemblyAISTTSettings(STTSettings):
    """Settings for AssemblyAISTTService.

    Parameters:
        formatted_finals: Whether to enable transcript formatting.
        word_finalization_max_wait_time: Maximum time to wait for word
            finalization in milliseconds.
        end_of_turn_confidence_threshold: Confidence threshold for
            end-of-turn detection.
        min_turn_silence: Minimum silence duration when confident about
            end-of-turn.
        max_turn_silence: Maximum silence duration before forcing
            end-of-turn.
        keyterms_prompt: List of key terms to guide transcription.
        prompt: Optional text prompt to guide the transcription. Only
            applicable to U3 Pro models; may be combined with
            ``keyterms_prompt`` on those models.
        language_detection: Enable automatic language detection.
        language_code: Customer-declared audio language as an ISO code (e.g.
            "en", "es", "fr"). On U3 Pro models, a tier-1 code
            ("en"/"es"/"fr"/"de"/"it"/"pt") steers transcription toward that
            language; other supported codes are "tr", "nl", "sv", "no", "da",
            "fi", "hi", "vi", "ar", "he", "ja", "ur", "zh", "ru", "ko", "ca",
            "gl", "ro", "et", "fa", "yue", "af", "mr", "zu", "xh", "nn". This
            is one of the names AssemblyAI accepts for its declared-language
            parameter, alongside ``language_codes``, which covers the same
            languages as ``Language`` enums and is bound in preference to this
            one when both are set. Prefer ``language_codes``. Defaults to None
            (not sent; no steering).
        language_codes: Customer-declared audio languages. A single language (e.g.
            ``[Language.ES]``) pins transcription to that language; several (e.g.
            ``[Language.EN, Language.ES]``) steer toward that subset while keeping
            code-switching among them. Order is significant — the steering prompt
            follows the declared order. Regional variants resolve to their base code,
            so at most 10 distinct languages. Steering is prompt-based, so it applies
            to U3 Pro models only and is not sent for other models — including
            ``universal-streaming-multilingual``, which transcribes multilingual audio
            without steering. Unlike most settings, a change applies to a live session
            without reconnecting; pass an empty list to clear steering back to the
            model default. Defaults to None (not sent; no steering).
        format_turns: Whether to format transcript turns.
        speaker_labels: Enable speaker diarization. Final transcripts carry
            AssemblyAI's speaker label (e.g. ``"A"``, ``"B"``) as ``speaker.label``;
            interim transcripts, and turns whose speaker is not assigned yet, have
            none. Labels AssemblyAI later revises are not applied to frames
            already sent.
        max_speakers: Hard cap on the number of speaker labels, an integer in
            [1, 10]. Once the cap is reached, further speakers are merged into
            the closest existing label rather than given a new one, so leave a
            little headroom above the number of speakers expected; a cap set too
            high can over-split a single speaker. Only used when
            ``speaker_labels`` is enabled. Defaults to None (not sent).
        speaker_format: Optional format string for diarized transcripts. Use ``{speaker}`` for the
            speaker label, ``{text}`` for the transcript text, and ``{speaker_number}`` for the
            speaker's order of first appearance in the session (``1``, ``2``, ...), e.g.
            ``"{speaker}: {text}"``. If None, transcript text is not modified. Applied locally, so
            changing it does not reconnect.
        filter_profanity: Replace profanity in transcribed text with asterisks.
            Defaults to None (not sent; the server leaves text unfiltered).
        vad_threshold: VAD confidence threshold (0.0–1.0) for classifying
            audio frames as silence. Only applicable to U3 Pro models.
        domain: Optional domain for specialized recognition modes. For example,
            set to "medical-v1" to enable Medical Mode for healthcare transcription.
        continuous_partials: Emit partial transcripts at a steady cadence during
            long turns, rather than only one early partial near the turn start.
            Only applicable to U3 Pro models; not sent for other models. Defaults to
            True in this plugin so voice agents receive continuous interim updates.
        interruption_delay: Override, in milliseconds (0–1000), for how soon the
            first partial is emitted. The server adds 256ms (MIN_TURN_DURATION_MS)
            on top, so 0 → 256ms effective. Only applicable to U3 Pro models. Defaults
            to None (use the server default).
        agent_context: Context carryover seed — the agent's most recent spoken
            reply, used to improve transcription of the user's next turn (short
            answers, spelled-out entities, disambiguation). Only applicable to
            U3 Pro models; clipped to ~1500 characters and reset on reconnect. Set this
            for a known opening line; the service sends each of the agent's replies
            as context on its own. To replace it mid-session, push an
            ``STTUpdateSettingsFrame`` with ``agent_context``. Defaults to None
            (not sent).
        previous_context_n_turns: Maximum number of prior conversation entries
            (user transcripts and any ``agent_context`` values) carried forward as
            context for each transcription. Integer in [0, 100]; set to 0 to disable
            automatic context carryover entirely. Only applicable to U3 Pro models. Most
            integrations should leave this at the default. Defaults to None (use the
            server default, which is 3).
        voice_focus: Isolate the primary voice and suppress background noise.
            Set to "near-field" for close-talking mics (headsets, handsets) or
            "far-field" for distant capture (conference rooms, laptop mics).
            Only applicable to U3 Pro models. Defaults to None (not sent).
        voice_focus_threshold: How aggressively background audio is suppressed.
            Float in [0.0, 1.0]; higher values suppress more. Only takes effect
            when ``voice_focus`` is set. Only applicable to U3 Pro models.
            Defaults to None (use the server default).
        mode: Latency/accuracy preset, trading transcription accuracy against
            turn-finalization latency. One of "min_latency", "balanced", or
            "max_accuracy". Only applicable to U3 Pro models; the server defaults
            to "balanced" and rejects this parameter for other models. Defaults
            to None (not sent, unless Pipecat mode picks "manual" as below).

            "manual" turns AssemblyAI's turn detection off so Pipecat decides
            where each turn ends: at every VAD stop the service sends its buffered
            audio and a ``ForceEndpoint``, and AssemblyAI answers with exactly one
            final for the turn, empty when nothing was said since the last one.
            Pauses shorter than the VAD's ``stop_secs`` don't end the turn,
            so entities such as phone numbers stay in one final. Without a
            ``ForceEndpoint``, the server ends a turn only after
            ``max_turn_silence`` of silence (10000 ms by default in this mode) or
            60 seconds of speech; ``min_turn_silence`` ends no turns, so leave it
            unset. See
            https://www.assemblyai.com/docs/streaming/turn-detection#manual-mode.

            With ``vad_force_turn_endpoint=True`` and ``mode`` unset, the service
            uses "manual" on its own with the assemblyai-stt-3-7-realtime-agent
            model, unless ``speaker_labels`` is on. Set a preset to keep
            AssemblyAI's turn detection running under the VAD's ``ForceEndpoint``.
            Setting "manual" explicitly requires ``vad_force_turn_endpoint=True``
            and that model, and doesn't support ``speaker_labels`` yet. Manual
            mode is decided at construction: an update can leave it (a preset, a
            model without it, or ``speaker_labels``), but not enter it.
    """

    formatted_finals: bool | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    word_finalization_max_wait_time: int | None | NotGiven = field(
        default_factory=lambda: NOT_GIVEN
    )
    end_of_turn_confidence_threshold: float | None | NotGiven = field(
        default_factory=lambda: NOT_GIVEN
    )
    min_turn_silence: int | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    max_turn_silence: int | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    keyterms_prompt: list[str] | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    prompt: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    language_detection: bool | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    language_code: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    language_codes: list[Language] | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    format_turns: bool | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    speaker_labels: bool | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    max_speakers: int | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    speaker_format: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    filter_profanity: bool | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    vad_threshold: float | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    domain: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    continuous_partials: bool | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    interruption_delay: int | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    agent_context: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    previous_context_n_turns: int | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    voice_focus: Literal["near-field", "far-field"] | None | NotGiven = field(
        default_factory=lambda: NOT_GIVEN
    )
    voice_focus_threshold: float | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    mode: Literal["min_latency", "balanced", "max_accuracy", "manual"] | None | NotGiven = field(
        default_factory=lambda: NOT_GIVEN
    )


class AssemblyAIStreamingSTTBase(STTService):
    """Base class for AssemblyAI streaming STT services, whatever the transport.

    Holds the v3 streaming protocol: settings and their validation, the two turn
    detection modes, audio chunking, ``ForceEndpoint`` and ``UpdateConfiguration``
    messages, and the handling of AssemblyAI's messages. A subclass carries the
    messages over its transport by implementing ``_transport_is_open``,
    ``_transport_send_audio``, ``_transport_send_text``, ``_connect`` and
    ``_disconnect``, and passes every message it receives to ``_handle_message``.

    Event handlers available:

    - on_end_of_turn(service, transcript): Called when AssemblyAI ends a turn.
    """

    Settings = AssemblyAISTTSettings
    _settings: Settings

    # Most audio kept while the transport is closed, in milliseconds, or None to
    # keep it all. The oldest audio is dropped first.
    _max_buffered_audio_ms: int | None = None

    if TYPE_CHECKING:
        # Implemented by each transport. Declared for type checking only, so a
        # subclass's super() call still reaches the transport base's version.
        async def _connect(self) -> None: ...

        async def _disconnect(self) -> None: ...

    def __init__(
        self,
        *,
        settings: AssemblyAISTTSettings,
        vad_force_turn_endpoint: bool,
        should_interrupt: bool,
        encoding: str,
        sample_rate: int | None,
        ttfs_p99_latency: float | None,
        **kwargs,
    ):
        """Validate the settings and initialize the protocol state.

        Args:
            settings: The complete settings, defaults included. Pipecat mode
                adjusts the turn silences in place.
            vad_force_turn_endpoint: Whether Pipecat's VAD ends each turn with a
                ``ForceEndpoint``.
            should_interrupt: Whether to interrupt the bot when AssemblyAI detects
                speech in AssemblyAI turn detection mode.
            encoding: Audio encoding sent to AssemblyAI.
            sample_rate: Audio sample rate in Hz, or None for the pipeline's.
            ttfs_p99_latency: P99 latency from speech end to final transcript in
                seconds.
            **kwargs: Additional arguments passed to the parent service.

        Raises:
            ValueError: If the settings can't be served.
        """
        is_u3_pro = is_u3_pro_model(settings.model)
        if not vad_force_turn_endpoint and not is_u3_pro:
            raise ValueError(
                f"AssemblyAI turn detection mode (vad_force_turn_endpoint=False) requires "
                f"a U3 Pro model for SpeechStarted support. Either set "
                f"vad_force_turn_endpoint=True for {settings.model}, "
                f"or use model='assemblyai-stt-3-7-realtime-agent'."
            )

        if not is_u3_pro and settings.prompt is not None:
            raise ValueError(
                f"prompt is only supported by U3 Pro models and will be rejected by the server "
                f"for model {settings.model}. Use keyterms_prompt instead, or switch to "
                "a U3 Pro model to use prompt (optionally combined with keyterms_prompt). "
                "For more info go to: https://www.assemblyai.com/docs/streaming/universal-3-pro"
            )

        # continuous_partials and interruption_delay are U3 Pro-only.
        # isinstance(int) narrows away None/NOT_GIVEN so the range check is type-safe.
        interruption_delay = settings.interruption_delay
        if isinstance(interruption_delay, int) and not (0 <= interruption_delay <= 1000):
            raise ValueError("interruption_delay must be between 0 and 1000 ms")

        if not is_u3_pro and isinstance(interruption_delay, int):
            logger.warning(
                "interruption_delay is only supported by U3 Pro models and will be ignored "
                f"for model '{settings.model}'."
            )

        # previous_context_n_turns is U3 Pro-only (context carryover). Valid
        # range is [0, 100] (0 disables carryover entirely), matching the server.
        previous_context_n_turns = settings.previous_context_n_turns
        if isinstance(previous_context_n_turns, int) and not (0 <= previous_context_n_turns <= 100):
            raise ValueError("previous_context_n_turns must be between 0 and 100")

        if not is_u3_pro and isinstance(previous_context_n_turns, int):
            logger.warning(
                "previous_context_n_turns is only supported by U3 Pro models and will be ignored "
                f"for model '{settings.model}'."
            )

        # voice_focus / voice_focus_threshold are U3 Pro-only. The threshold is
        # a float in [0, 1]; isinstance narrows away None/NOT_GIVEN. bool is a
        # subclass of int and is intentionally excluded.
        voice_focus = settings.voice_focus
        voice_focus_threshold = settings.voice_focus_threshold
        if isinstance(voice_focus_threshold, (int, float)) and not isinstance(
            voice_focus_threshold, bool
        ):
            if not (0.0 <= voice_focus_threshold <= 1.0):
                raise ValueError("voice_focus_threshold must be between 0.0 and 1.0")

        if not is_u3_pro and (voice_focus is not None or voice_focus_threshold is not None):
            logger.warning(
                "voice_focus and voice_focus_threshold are only supported by U3 Pro models "
                f"and will be ignored for model '{settings.model}'."
            )

        if voice_focus_threshold is not None and voice_focus is None:
            logger.warning(
                "voice_focus_threshold has no effect unless voice_focus is set "
                "(to 'near-field' or 'far-field')."
            )

        if settings.mode == "manual":
            if not is_manual_mode_model(settings.model):
                raise ValueError(
                    f"mode='manual' is only supported with the "
                    f"{', '.join(MANUAL_MODE_MODEL_PREFIXES)} model, not "
                    f"'{settings.model}'."
                )
            if not vad_force_turn_endpoint:
                # Nothing would send ForceEndpoint, so turns would only end after
                # max_turn_silence.
                raise ValueError(
                    "mode='manual' requires vad_force_turn_endpoint=True: Pipecat's VAD "
                    "ends each turn with a ForceEndpoint."
                )
            if settings.speaker_labels:
                # The server applies its speaker-label turn defaults instead of
                # manual mode.
                raise ValueError("mode='manual' can't be combined with speaker_labels yet.")

        # mode (latency/accuracy preset) is U3 Pro-only; the server rejects it
        # for other models.
        if not is_u3_pro and settings.mode is not None:
            logger.warning(
                "mode is only supported by U3 Pro models and will be ignored "
                f"for model '{settings.model}'."
            )

        # AssemblyAI rejects an over-long declared-language list at connect time,
        # so fail where it was set. Counted after resolution, since that is the
        # list the server sees.
        if isinstance(settings.language_codes, list):
            _prepare_language_codes(settings.language_codes)

        # Language steering is prompt-based and therefore U3 Pro-only. Other
        # models — including universal-streaming-multilingual, which transcribes
        # multilingual audio without steering — don't accept it, so it isn't sent.
        if not is_u3_pro and isinstance(settings.language_codes, list):
            logger.warning(
                "language_codes is only supported by U3 Pro models and will be ignored "
                f"for model '{settings.model}'."
            )

        declared_language_fields = [
            name
            for name in ("language_code", "language_codes")
            if getattr(settings, name) is not None
        ]
        # Declaring a language and detecting one are independent server-side, and
        # setting both is usually a mistake about which one is in effect.
        if declared_language_fields and settings.language_detection:
            logger.warning(
                f"{' and '.join(declared_language_fields)} and language_detection are set "
                "together. These are independent: the declared codes steer transcription, "
                "while language_detection reports a detected language on each turn. Both "
                "will be sent to AssemblyAI as-is."
            )

        if len(declared_language_fields) == 2:
            logger.warning(
                "language_code and language_codes are both set. AssemblyAI treats them as "
                "aliases for a single parameter and binds language_codes, ignoring "
                "language_code entirely. Set only language_codes (a single-element list "
                "such as [Language.ES] declares one language)."
            )

        # Manual mode leaves the turn silences to the server: max_turn_silence is
        # its only turn end, a fallback for when no ForceEndpoint arrives.
        manual_mode = _uses_manual_mode(settings, vad_force_turn_endpoint)
        if vad_force_turn_endpoint and not manual_mode:
            self._configure_pipecat_turn_mode(settings, is_u3_pro)

        super().__init__(
            sample_rate=sample_rate,
            ttfs_p99_latency=ttfs_p99_latency,
            settings=settings,
            **kwargs,
        )

        self._vad_force_turn_endpoint = vad_force_turn_endpoint
        self._manual_mode = manual_mode
        self._should_interrupt = should_interrupt

        # Init-only audio config (not runtime-updatable)
        self._encoding = encoding

        self._termination_event = asyncio.Event()

        self._audio_buffer = bytearray()
        self._chunk_size_ms = 50
        self._chunk_size_bytes = 0

        self._user_speaking = False

        # Warn only once if update_agent_context is called on a non-U3 Pro
        # model (the observer would otherwise warn on every bot turn).
        self._agent_context_warned = False

        # Same, for a language re-steer on a model that can't be steered — a
        # language-switching bot would otherwise warn on every attempt.
        self._language_codes_warned = False

        self._register_event_handler("on_end_of_turn")

    @classmethod
    def _default_settings(cls) -> AssemblyAISTTSettings:
        """Return the settings a service starts from before the caller's."""
        return cls.Settings(
            model="assemblyai-stt-3-7-realtime-agent",
            language=Language.EN,
            formatted_finals=True,
            word_finalization_max_wait_time=None,
            end_of_turn_confidence_threshold=None,
            min_turn_silence=None,
            max_turn_silence=None,
            keyterms_prompt=None,
            prompt=None,
            language_detection=None,
            language_code=None,
            language_codes=None,
            format_turns=True,
            speaker_labels=None,
            max_speakers=None,
            speaker_format=None,
            filter_profanity=None,
            vad_threshold=None,
            domain=None,
            continuous_partials=True,
            interruption_delay=None,
            agent_context=None,
            previous_context_n_turns=None,
            voice_focus=None,
            voice_focus_threshold=None,
            mode=None,
        )

    def _configure_pipecat_turn_mode(self, settings: Settings, is_u3_pro: bool):
        """Configure settings for Pipecat turn detection mode.

        When vad_force_turn_endpoint is enabled, force AssemblyAI to return
        finals as fast as possible so Pipecat's smart turn analyzer can decide
        when the user is done speaking. VAD stop is the absolute ceiling.

        U3 Pro models:
        - min_turn_silence defaults to 100ms (user can override)
        - max_turn_silence is ALWAYS set equal to min_turn_silence
          to avoid double turn detection (AssemblyAI + Pipecat both analyzing)
        - If user sets max_turn_silence, it's ignored with a warning
        - end_of_turn_confidence_threshold: not set (API default)

        universal-streaming-*:
        - end_of_turn_confidence_threshold=1.0 (a turn ends on silence alone)
        - min_turn_silence=160
        - max_turn_silence: not set (API default)

        Not called in manual mode, which leaves the settings as given.

        Args:
            settings: The settings to configure in place.
            is_u3_pro: Whether using a U3 Pro model.
        """
        if is_u3_pro:
            # U3 Pro: Synchronize max_turn_silence with min_turn_silence
            min_silence = settings.min_turn_silence
            if min_silence is None:
                min_silence = 100

            # Warn if user set max_turn_silence (will be overridden)
            if settings.max_turn_silence is not None:
                logger.warning(
                    f"Your max_turn_silence value ({settings.max_turn_silence}ms) will be "
                    f"OVERRIDDEN in Pipecat mode (vad_force_turn_endpoint=True). It will be set to "
                    f"{min_silence}ms (matching min_turn_silence) and SENT to "
                    f"AssemblyAI to avoid double turn detection. To use your max_turn_silence as-is, "
                    f"switch to AssemblyAI turn detection mode (vad_force_turn_endpoint=False)."
                )

            settings.min_turn_silence = min_silence
            settings.max_turn_silence = min_silence
        else:
            # universal-streaming: Different configuration (works differently)
            settings.end_of_turn_confidence_threshold = 1.0
            settings.min_turn_silence = 160

    @abstractmethod
    def _transport_is_open(self) -> bool:
        """Return whether messages can be sent to AssemblyAI now."""
        pass

    @abstractmethod
    async def _transport_send_audio(self, audio: bytes):
        """Send an audio chunk to AssemblyAI."""
        pass

    @abstractmethod
    async def _transport_send_text(self, text: str):
        """Send a JSON control message, already serialized, to AssemblyAI."""
        pass

    def can_generate_metrics(self) -> bool:
        """Check if the service can generate metrics.

        Returns:
            True if metrics generation is supported.
        """
        return True

    def service_metadata_frame(self) -> STTMetadataFrame:
        """Request external turn strategies in AssemblyAI's turn-detection mode.

        With ``vad_force_turn_endpoint=False`` AssemblyAI's model decides turn
        endings and emits ``ProposedUserStarted/StoppedSpeakingFrame``, so the user
        aggregator resolves those rather than running local VAD/smart-turn. In the
        default Pipecat mode (``vad_force_turn_endpoint=True``) the STT proposes no
        turns, so the defaults are left in place. Applied unless the user passed
        their own ``user_turn_strategies``.
        """
        frame = super().service_metadata_frame()
        if not self._vad_force_turn_endpoint:
            frame.user_turn_strategies = ExternalUserTurnStrategies(
                enable_interruptions=self._should_interrupt,
            )
        return frame

    async def _update_settings(self, delta: Settings) -> dict[str, Any]:
        """Apply a settings delta and apply the changes to the live session.

        Most settings are connection-time query parameters, so changing them
        reconnects. The fields in ``HOT_UPDATABLE_SETTINGS`` are the exception:
        they are applied live via an ``UpdateConfiguration`` message and do not
        require a reconnect. ``LOCAL_SETTINGS`` only affect how transcripts are
        formatted, so they need neither.

        Args:
            delta: A settings delta with updated values.

        Returns:
            Dict mapping changed field names to their previous values.
        """
        if isinstance(delta.language_codes, list):
            try:
                _prepare_language_codes(delta.language_codes)
            except ValueError as e:
                # An over-long list closes the session server-side rather than
                # being ignored, and one that reached _settings would fail every
                # later reconnect too. Drop the field and leave steering as-is.
                logger.warning(f"{self} ignoring language_codes update: {e}")
                delta = replace(delta, language_codes=NOT_GIVEN)

        # Outside manual mode, the turn silences Pipecat mode configured would
        # end turns on every short pause, so a session can't enter it here.
        if delta.mode == "manual" and not self._manual_mode:
            logger.warning(
                f"{self} ignoring mode update: switching into 'manual' is only supported "
                "at construction."
            )
            delta = replace(delta, mode=NOT_GIVEN)
        # An explicit mode="manual" stays, so drop what it can't run with.
        if self._settings.mode == "manual" and delta.mode in (NOT_GIVEN, "manual"):
            if delta.speaker_labels:
                logger.warning(
                    f"{self} ignoring speaker_labels update: mode='manual' doesn't support it yet."
                )
                delta = replace(delta, speaker_labels=NOT_GIVEN)
            if is_given(delta.model) and not is_manual_mode_model(delta.model):
                logger.warning(
                    f"{self} ignoring model update: mode='manual' isn't supported with "
                    f"'{delta.model}'."
                )
                delta = replace(delta, model=NOT_GIVEN)

        changed = await super()._update_settings(delta)

        if not changed:
            return changed

        if self._manual_mode and not _uses_manual_mode(
            self._settings, self._vad_force_turn_endpoint
        ):
            # A preset, a model without manual mode, or speaker labels left it.
            # Each is a connect-time field, so the reconnect below applies this.
            self._manual_mode = False
            self._configure_pipecat_turn_mode(self._settings, is_u3_pro_model(self._settings.model))

        if set(changed) - HOT_UPDATABLE_SETTINGS - LOCAL_SETTINGS:
            # A connect-time-only field changed (they become query params, which
            # can only be set when the connection is opened). Reconnect; the new
            # connection's query re-seeds the hot-updatable fields too.
            await self._disconnect()
            await self._connect()
            return changed

        if "agent_context" in changed and isinstance(self._settings.agent_context, str):
            # update_agent_context() guards on model and clips.
            await self.update_agent_context(self._settings.agent_context)
        if "language_codes" in changed and isinstance(self._settings.language_codes, list):
            # _update_language_codes() guards on model.
            await self._update_language_codes(self._settings.language_codes)

        return changed

    async def _update_language_codes(self, language_codes: list[Language]):
        """Re-steer the live session toward a new set of declared languages.

        Steering is prompt-based and therefore U3 Pro-only; AssemblyAI discards a
        mid-session change for any other model, so don't bother sending one.
        Reconnecting wouldn't help either — those models aren't steered at all.

        Args:
            language_codes: Declared languages, or an empty list to clear steering
                back to the model default.
        """
        if not is_u3_pro_model(self._settings.model):
            if not self._language_codes_warned:
                self._language_codes_warned = True
                logger.warning(
                    f"{self} language_codes steering is only supported by U3 Pro models; "
                    f"ignoring mid-session change for model '{self._settings.model}'."
                )
            return

        await self._send_update_configuration(
            language_codes=_prepare_language_codes(language_codes)
        )

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the service and connect.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        self._chunk_size_bytes = int(self._chunk_size_ms * self.sample_rate * 2 / 1000)
        await self._connect()

    async def stop(self, frame: EndFrame):
        """Stop the speech-to-text service.

        Args:
            frame: End frame to stop processing.
        """
        await super().stop(frame)
        await self._disconnect()

    async def cancel(self, frame: CancelFrame):
        """Cancel the speech-to-text service.

        Args:
            frame: Cancel frame to abort processing.
        """
        await super().cancel(frame)
        await self._disconnect()

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        """Process audio data for speech-to-text conversion.

        Args:
            audio: Raw audio bytes to process.

        Yields:
            None (transcripts arrive as messages from AssemblyAI).
        """
        self._audio_buffer.extend(audio)

        if self._transport_is_open():
            await self._send_buffered_chunks()
        elif self._max_buffered_audio_ms is not None:
            limit = int(self._max_buffered_audio_ms * self.sample_rate * 2 / 1000)
            excess = len(self._audio_buffer) - limit
            if excess > 0:
                # Keep whole 16-bit samples.
                del self._audio_buffer[: excess + excess % 2]

        yield None

    async def _send_buffered_chunks(self):
        """Send the buffered audio in full chunks, keeping any remainder."""
        while len(self._audio_buffer) >= self._chunk_size_bytes:
            chunk = bytes(self._audio_buffer[: self._chunk_size_bytes])
            self._audio_buffer = self._audio_buffer[self._chunk_size_bytes :]
            try:
                await self._transport_send_audio(chunk)
            except Exception as e:
                logger.warning(f"{self}: send failed: {e}")
                break

    def _min_audio_chunk_bytes(self) -> int:
        """Return the size of the shortest audio chunk AssemblyAI accepts."""
        return int(MIN_AUDIO_CHUNK_MS * self.sample_rate * 2 / 1000)

    async def _send_audio_tail(self):
        """Send the audio buffered since the last full chunk.

        A tail shorter than the shortest chunk AssemblyAI accepts stays buffered
        and starts the next chunk. Padding it would insert audio and shift the
        timestamp of every later word.
        """
        if not self._audio_buffer or len(self._audio_buffer) < self._min_audio_chunk_bytes():
            return
        tail = bytes(self._audio_buffer)
        self._audio_buffer.clear()
        await self._transport_send_audio(tail)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Forward a Pipecat-detected turn end to AssemblyAI as a ForceEndpoint.

        Args:
            frame: Frame to process.
            direction: Direction of frame processing.
        """
        await super().process_frame(frame, direction)
        if isinstance(frame, VADUserStoppedSpeakingFrame) and self._vad_force_turn_endpoint:
            await self._force_endpoint()

    async def _force_endpoint(self):
        """End the current turn with the audio sent so far."""
        if not self._transport_is_open():
            return
        self.request_finalize()
        # The final covers only the audio sent before the ForceEndpoint.
        await self._send_audio_tail()
        await self._transport_send_text(json.dumps({"type": "ForceEndpoint"}))

    async def _terminate_session(self):
        """End the session: send the buffered audio and wait for AssemblyAI's Termination.

        Whoever receives the transport's messages must still be running, since it
        sets the event on the Termination.
        """
        try:
            if self._audio_buffer:
                # No audio follows the last tail, so a short one is padded
                # with silence up to the shortest chunk AssemblyAI accepts.
                silence = b"\xff" if self._encoding == "pcm_mulaw" else b"\x00"
                tail = bytes(self._audio_buffer).ljust(self._min_audio_chunk_bytes(), silence)
                await self._transport_send_audio(tail)
                self._audio_buffer.clear()

            self._termination_event.clear()
            await self._transport_send_text(json.dumps({"type": "Terminate"}))
            await asyncio.wait_for(self._termination_event.wait(), timeout=5.0)
        except TimeoutError:
            logger.warning(f"{self} timed out waiting for termination message from server")
        except Exception as e:
            await self.push_error(error_msg=f"Error terminating session: {e}", exception=e)

    @traced_stt
    async def _trace_transcription(self, transcript: str, is_final: bool, language: Language):
        """Record transcription event for tracing."""
        pass

    def _query_params(self) -> dict[str, Any]:
        """Return the session's connection parameters, as AssemblyAI names them.

        Values are ready to URL-encode: booleans lowercased and lists
        JSON-encoded. Unset parameters are left out.
        """
        s = self._settings
        params: dict[str, Any] = {}

        # Init-only audio config
        params["sample_rate"] = self.sample_rate
        params["encoding"] = self._encoding

        # Map model → speech_model (AssemblyAI API naming)
        if s.model is not None:
            params["speech_model"] = s.model

        # Settings fields (skip None values)
        optional_fields = {
            "formatted_finals": s.formatted_finals,
            "word_finalization_max_wait_time": s.word_finalization_max_wait_time,
            "end_of_turn_confidence_threshold": s.end_of_turn_confidence_threshold,
            "min_turn_silence": s.min_turn_silence,
            "max_turn_silence": s.max_turn_silence,
            "prompt": s.prompt,
            "language_detection": s.language_detection,
            "language_code": s.language_code,
            "format_turns": s.format_turns,
            "speaker_labels": s.speaker_labels,
            "max_speakers": s.max_speakers,
            "filter_profanity": s.filter_profanity,
            "vad_threshold": s.vad_threshold,
            "domain": s.domain,
        }

        # continuous_partials, interruption_delay, agent_context,
        # previous_context_n_turns, voice_focus(_threshold), mode, and
        # language_codes only apply to the U3 Pro family.
        if is_u3_pro_model(s.model):
            optional_fields["continuous_partials"] = s.continuous_partials
            optional_fields["interruption_delay"] = s.interruption_delay
            optional_fields["previous_context_n_turns"] = s.previous_context_n_turns
            optional_fields["voice_focus"] = s.voice_focus
            optional_fields["voice_focus_threshold"] = s.voice_focus_threshold
            optional_fields["mode"] = "manual" if self._manual_mode else s.mode
            # isinstance narrows away None/NOT_GIVEN for the typed clip call.
            if isinstance(s.agent_context, str):
                optional_fields["agent_context"] = self._clip_agent_context(s.agent_context)

        for k, v in optional_fields.items():
            if v is not None:
                if isinstance(v, bool):
                    params[k] = str(v).lower()
                else:
                    params[k] = v

        # List-valued parameters travel as JSON-encoded query values.
        if s.keyterms_prompt is not None:
            params["keyterms_prompt"] = json.dumps(s.keyterms_prompt)
        if is_u3_pro_model(s.model) and isinstance(s.language_codes, list):
            params["language_codes"] = json.dumps(_prepare_language_codes(s.language_codes))

        return params

    def _clip_agent_context(self, text: str) -> str:
        """Clip an agent_context value to the server-side character limit.

        Keeps the tail of the text (the part nearest the user's next turn) when
        the value is too long.

        Args:
            text: The agent context text to clip.

        Returns:
            The text, truncated to ``MAX_AGENT_CONTEXT_CHARS`` if necessary.
        """
        if len(text) > MAX_AGENT_CONTEXT_CHARS:
            logger.warning(
                f"{self} agent_context is {len(text)} chars; clipping to the last "
                f"{MAX_AGENT_CONTEXT_CHARS}."
            )
            return text[-MAX_AGENT_CONTEXT_CHARS:]
        return text

    async def _send_update_configuration(self, **fields: Any):
        """Send an UpdateConfiguration message with the given fields.

        Fields whose value is None are omitted. No-op if the transport is not
        currently open.

        Args:
            **fields: Configuration fields to update (e.g. ``agent_context``).
        """
        if not self._transport_is_open():
            return

        payload = {k: v for k, v in fields.items() if v is not None}
        if not payload:
            return

        try:
            await self._transport_send_text(json.dumps({"type": "UpdateConfiguration", **payload}))
        except Exception as e:
            logger.warning(f"{self}: failed to send UpdateConfiguration: {e}")

    async def update_agent_context(self, text: str):
        """Send the agent's latest spoken reply to AssemblyAI as carryover context.

        Context carryover (U3 Pro models only) gives the model a short memory of what
        the agent just said so it can better transcribe the user's reply — short
        answers, spelled-out entities (emails, IDs), and similar-sounding words.
        No-op for non-U3 Pro models.

        Args:
            text: The agent's spoken reply text. Clipped to ~1500 characters.
        """
        if not is_u3_pro_model(self._settings.model):
            if not self._agent_context_warned:
                self._agent_context_warned = True
                logger.warning(
                    f"{self} update_agent_context is only supported by U3 Pro models; "
                    f"ignoring for model '{self._settings.model}'."
                )
            return

        if not text:
            return

        text = self._clip_agent_context(text)
        # Store it so a later reconnect re-seeds the context.
        self._settings.agent_context = text
        await self._send_update_configuration(agent_context=text)

    async def _process_assistant_turn(self, text: str) -> None:
        """Feed the assistant's completed reply to AssemblyAI as carryover context.

        Called automatically when the assistant's turn ends.
        Delegates to :meth:`update_agent_context`.

        No-op for non-U3-Pro models or when ``previous_context_n_turns`` is ``0``
        (carryover explicitly disabled).

        Args:
            text: The assistant's aggregated spoken text for this turn.
        """
        # Context carryover is a U3 Pro-only feature.
        if not is_u3_pro_model(self._settings.model):
            return
        # previous_context_n_turns=0 means the user explicitly disabled carryover.
        if self._settings.previous_context_n_turns == 0:
            return
        await self.update_agent_context(text)

    def _parse_message(self, message: dict[str, Any]) -> BaseMessage:
        """Parse a raw message into the appropriate message type."""
        msg_type = message.get("type")

        if msg_type == "Begin":
            return BeginMessage.model_validate(message)
        elif msg_type == "Turn":
            return TurnMessage.model_validate(message)
        elif msg_type == "SpeechStarted":
            return SpeechStartedMessage.model_validate(message)
        elif msg_type == "Termination":
            return TerminationMessage.model_validate(message)
        elif msg_type == "SpeakerRevision":
            return SpeakerRevisionMessage.model_validate(message)
        elif msg_type == "Error":
            return ErrorMessage.model_validate(message)
        elif msg_type == "Warning":
            return WarningMessage.model_validate(message)
        else:
            raise ValueError(f"Unknown message type: {msg_type}")

    async def _handle_message(self, message: dict[str, Any]):
        """Handle a message from AssemblyAI."""
        try:
            parsed_message = self._parse_message(message)

            if isinstance(parsed_message, BeginMessage):
                logger.debug(
                    f"Session Begin: {parsed_message.id} (expires at {parsed_message.expires_at})"
                )
            elif isinstance(parsed_message, TurnMessage):
                await self._handle_transcription(parsed_message)
            elif isinstance(parsed_message, SpeechStartedMessage):
                await self._handle_speech_started(parsed_message)
            elif isinstance(parsed_message, TerminationMessage):
                await self._handle_termination(parsed_message)
            elif isinstance(parsed_message, SpeakerRevisionMessage):
                # The revised turns were already pushed, so their frames keep the
                # labels they were sent with.
                turns = [revision.get("turn_order") for revision in parsed_message.revisions]
                logger.debug(f"{self} speaker labels revised for turns {turns}")
            elif isinstance(parsed_message, ErrorMessage):
                await self._handle_error(parsed_message)
            elif isinstance(parsed_message, WarningMessage):
                logger.warning(
                    f"{self} AssemblyAI warning {parsed_message.warning_code}: "
                    f"{parsed_message.warning}"
                )
        except Exception as e:
            await self.push_error(error_msg=f"Unknown error occurred: {e}", exception=e)

    async def _handle_error(self, message: ErrorMessage):
        """Report an error AssemblyAI sent before closing the session."""
        await self.push_error(error_msg=f"AssemblyAI error {message.error_code}: {message.error}")

    async def _handle_speech_started(self, message: SpeechStartedMessage):
        """Handle SpeechStarted event — fast barge-in for AssemblyAI turn detection.

        Proposes a turn start, which the user turn strategies resolve into a
        ``UserStartedSpeakingFrame`` and an interruption. SpeechStarted fires
        before any transcript arrives, so the turn is cleanly started before any
        transcription frames are pushed.

        Only applies when using AssemblyAI's built-in turn detection. When using
        Pipecat turn detection, VAD + smart turn analyzer handle interruptions.
        """
        if self._vad_force_turn_endpoint:
            return  # Pipecat mode: handled by aggregator

        await self.broadcast_frame(ProposedUserStartedSpeakingFrame)
        self._user_speaking = True

    async def _handle_termination(self, message: TerminationMessage):
        """Handle termination message."""
        self._termination_event.set()

        logger.info(
            f"Session Terminated: Audio Duration={message.audio_duration_seconds}s, "
            f"Session Duration={message.session_duration_seconds}s"
        )

    def _is_final_turn(self, message: TurnMessage) -> bool:
        """Return whether a Turn message carries the turn's final transcript."""
        return message.end_of_turn and (
            not self._settings.format_turns or message.turn_is_formatted
        )

    async def _handle_transcription(self, message: TurnMessage):
        """Handle transcription results with two turn detection modes.

        Pipecat turn detection (vad_force_turn_endpoint=True):
            - No UserStarted/StoppedSpeakingFrame from STT
            - end_of_turn → TranscriptionFrame (finalized set by base class
              if this is a ForceEndpoint response)
            - else → InterimTranscriptionFrame

        AssemblyAI turn detection (vad_force_turn_endpoint=False):
            - UserStartedSpeakingFrame on first transcript
            - end_of_turn → TranscriptionFrame + UserStoppedSpeakingFrame
            - else → InterimTranscriptionFrame
        """
        is_final_turn = self._is_final_turn(message)

        if not message.transcript:
            # A ForceEndpoint gets a final even when nothing was said since the
            # last one. It still confirms the finalize, so the user turn doesn't
            # wait out the STT timeout for a transcript that isn't coming.
            if self._vad_force_turn_endpoint and is_final_turn:
                self.confirm_finalize()
                await self._push_transcription_finalized()
            return

        # Use detected language if available with sufficient confidence
        language = Language.EN
        if message.language_code and message.language_confidence:
            if message.language_confidence >= 0.7:
                language = map_language_from_assemblyai(message.language_code)
            else:
                logger.warning(
                    f"Low language detection confidence ({message.language_confidence:.2f}) "
                    f"for language '{message.language_code}', falling back to English"
                )

        # Only final turns carry speakers, so only they are split and formatted.
        runs = self._turn_runs(message) if is_final_turn else []
        transcript_text = " ".join(text for _, text in runs) or message.transcript

        if self._vad_force_turn_endpoint:
            # --- Pipecat turn detection mode ---
            # No UserStarted/StoppedSpeakingFrame — VAD + smart turn analyzer handle this
            if is_final_turn:
                finalize_confirmed = bool(message.turn_is_formatted)
                if finalize_confirmed:
                    self.confirm_finalize()
                logger.debug(f'{self} Transcript: "{transcript_text}"')
                # Report usage before the transcription frame so tracing can
                # attach it to the STT span the frame closes.
                await self.emit_stt_usage_metrics()
                await self._push_transcription_runs(runs, language=language, result=message)
                await self._trace_transcription(transcript_text, True, language)
                await self._call_event_handler("on_end_of_turn", transcript_text)
            else:
                await self.push_frame(
                    InterimTranscriptionFrame(
                        transcript_text,
                        self._user_id,
                        time_now_iso8601(),
                        language,
                        message,
                    )
                )
        else:
            # --- AssemblyAI turn detection mode ---
            # SpeechStarted always arrives before transcripts on U3 Pro models,
            # so UserStartedSpeakingFrame is guaranteed to be broadcast first.
            if is_final_turn:
                # AssemblyAI controls finalization, just mark as finalized
                # Report usage before the transcription frame so tracing can
                # attach it to the STT span the frame closes.
                await self.emit_stt_usage_metrics()
                await self._push_transcription_runs(
                    runs, language=language, result=message, finalized=True
                )
                await self._trace_transcription(transcript_text, True, language)
                # Propose the turn stop immediately. broadcast_frame pushes
                # downstream (same queue as TranscriptionFrame above, so ordering
                # is preserved) and upstream.
                await self.broadcast_frame(ProposedUserStoppedSpeakingFrame)
                self._user_speaking = False
                await self._call_event_handler("on_end_of_turn", transcript_text)
            else:
                await self.push_frame(
                    InterimTranscriptionFrame(
                        transcript_text,
                        self._user_id,
                        time_now_iso8601(),
                        language,
                        message,
                    )
                )

    def _turn_runs(self, message: TurnMessage) -> list[tuple[TranscriptionSpeaker | None, str]]:
        """Split a turn's transcript into runs by speaker, with formatted text.

        A turn can hold more than one speaker, so it is split by the speaker of
        each final word. A word whose speaker is not assigned yet takes the
        turn's label. Without word speakers, or when the words can't be matched
        to the transcript, the whole turn goes to the turn's label.
        """
        turn_label = message.speaker if message.speaker not in UNASSIGNED_SPEAKER_LABELS else None
        if any(word.speaker for word in message.words):
            words = [
                (
                    word.text,
                    word.speaker
                    if word.speaker and word.speaker not in UNASSIGNED_SPEAKER_LABELS
                    else turn_label,
                )
                for word in message.words
            ]
            runs = self._diarized_runs(message.transcript, words)
            if runs[0][0] is not None:
                return runs
        speaker = self._speaker(turn_label or None)
        return [(speaker, self._apply_speaker_format(message.transcript, speaker))]


class AssemblyAISTTService(AssemblyAIStreamingSTTBase, WebsocketSTTService):
    """AssemblyAI real-time speech-to-text service.

    Provides real-time speech transcription using AssemblyAI's WebSocket API.
    Supports both interim and final transcriptions with configurable parameters
    for audio processing and connection management.

    Event handlers available (in addition to WebsocketSTTService events):

    - on_end_of_turn(service, transcript): Called when AssemblyAI detects end of turn.

    Example::

        @service.event_handler("on_end_of_turn")
        async def on_end_of_turn(service, transcript):
            ...
    """

    Settings = AssemblyAISTTSettings
    _settings: Settings

    def __init__(
        self,
        *,
        api_key: str,
        language: Language | None = None,
        api_endpoint_base_url: str = "wss://streaming.assemblyai.com/v3/ws",
        sample_rate: int | None = None,
        encoding: str = "pcm_s16le",
        connection_params: AssemblyAIConnectionParams | None = None,
        vad_force_turn_endpoint: bool = True,
        should_interrupt: bool = True,
        speaker_format: str | None = None,
        settings: Settings | None = None,
        ttfs_p99_latency: float | None = ASSEMBLYAI_TTFS_P99,
        **kwargs,
    ):
        """Initialize the AssemblyAI STT service.

        Args:
            api_key: AssemblyAI API key for authentication.
            language: Language code for transcription. Defaults to English (Language.EN).

                .. deprecated:: 0.0.105
                    Use ``settings=AssemblyAISTTService.Settings(language=...)`` instead.
                    Will be removed in 2.0.0.

            api_endpoint_base_url: WebSocket endpoint URL. Defaults to AssemblyAI's streaming endpoint.
            sample_rate: Audio sample rate in Hz. If None, uses the input sample
                rate from the start frame.
            encoding: Audio encoding format. Defaults to "pcm_s16le".
            connection_params: Connection configuration parameters.

                .. deprecated:: 0.0.105
                    Use ``settings=AssemblyAISTTService.Settings(...)`` instead.
                    Will be removed in 2.0.0.

            vad_force_turn_endpoint: Controls turn detection mode.
                When True (Pipecat mode, default): Pipecat's turn detection (e.g., Smart
                Turn) decides when the user is done, and each VAD stop sends a
                ForceEndpoint. No UserStarted/StoppedSpeakingFrame is emitted from STT.
                - On assemblyai-stt-3-7-realtime-agent with ``mode`` unset, the session
                  uses ``mode="manual"``: AssemblyAI ends no turns on its own, each VAD
                  stop's ForceEndpoint ends the turn, and the turn silence values are
                  left to the server.
                - Otherwise AssemblyAI returns finals ASAP and the ForceEndpoint is the
                  ceiling: min_turn_silence defaults to 100ms (user can override) and
                  max_turn_silence is ALWAYS set equal to it.
                When False (AssemblyAI turn detection mode, U3 Pro models only): AssemblyAI's model
                controls turn endings using built-in turn detection.
                - Uses AssemblyAI API defaults for all parameters (unless user explicitly sets them)
                - Emits UserStarted/StoppedSpeakingFrame from STT
                - No ForceEndpoint on VAD stop
            should_interrupt: Whether to interrupt the bot when the user starts speaking
                in AssemblyAI turn detection mode (vad_force_turn_endpoint=False). Only applies
                when using AssemblyAI's built-in turn detection. Passed along to the
                user turn strategies this service recommends, which own the
                interruption; a user-supplied ``user_turn_strategies`` overrides the
                recommendation and this setting with it. Defaults to True.
            speaker_format: Optional format string for speaker labels when diarization is enabled.

                .. deprecated:: 1.16.0
                    Use ``settings=AssemblyAISTTService.Settings(speaker_format=...)``
                    instead. Will be removed in 2.0.0.

            settings: Runtime-updatable settings. When provided alongside deprecated
                parameters, ``settings`` values take precedence.
            ttfs_p99_latency: P99 latency from speech end to final transcript in seconds.
                Override for your deployment. See https://github.com/pipecat-ai/stt-benchmark
            **kwargs: Additional arguments passed to parent STTService class.
        """
        # 1. Initialize default_settings with hardcoded defaults
        default_settings = self._default_settings()

        # 2. Apply direct init arg overrides (deprecated)
        if language is not None:
            self._warn_init_param_moved_to_settings("language", "language")
            default_settings.language = language

        if speaker_format is not None:
            self._warn_init_param_moved_to_settings(
                "speaker_format", "speaker_format", deprecated_since="1.16.0"
            )
            default_settings.speaker_format = speaker_format

        # 3. Apply connection_params overrides (deprecated) — only if settings not provided
        if connection_params is not None:
            self._warn_init_param_moved_to_settings("connection_params")
            if not settings:
                sample_rate = connection_params.sample_rate
                encoding = connection_params.encoding
                default_settings.model = connection_params.speech_model
                # Note: `formatted_finals` and `word_finalization_max_wait_time`
                # were added to Settings after this deprecated input model
                # was frozen and have no equivalent on
                # AssemblyAIConnectionParams; they are only configurable via
                # the canonical `settings=...` API.
                default_settings.end_of_turn_confidence_threshold = (
                    connection_params.end_of_turn_confidence_threshold
                )
                default_settings.min_turn_silence = connection_params.min_turn_silence
                default_settings.max_turn_silence = connection_params.max_turn_silence
                default_settings.keyterms_prompt = connection_params.keyterms_prompt
                default_settings.prompt = connection_params.prompt
                default_settings.language_detection = connection_params.language_detection
                default_settings.format_turns = connection_params.format_turns
                default_settings.speaker_labels = connection_params.speaker_labels
                default_settings.vad_threshold = connection_params.vad_threshold

        # 4. Apply settings delta (canonical API, always wins)
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            settings=default_settings,
            vad_force_turn_endpoint=vad_force_turn_endpoint,
            should_interrupt=should_interrupt,
            encoding=encoding,
            sample_rate=sample_rate,
            ttfs_p99_latency=ttfs_p99_latency,
            **kwargs,
        )

        self._api_key = api_key
        self._api_endpoint_base_url = api_endpoint_base_url

        self._receive_task = None

    def _transport_is_open(self) -> bool:
        return self._websocket is not None and self._websocket.state is State.OPEN

    async def _transport_send_audio(self, audio: bytes):
        await self._get_websocket().send(audio)

    async def _transport_send_text(self, text: str):
        await self._get_websocket().send(text)

    def _build_ws_url(self) -> str:
        """Build the WebSocket URL with the session's query parameters."""
        params = self._query_params()
        if params:
            return f"{self._api_endpoint_base_url}?{urlencode(params)}"
        return self._api_endpoint_base_url

    async def _connect(self):
        """Connect to the AssemblyAI service.

        Establishes websocket connection and starts receive task.
        """
        await super()._connect()

        await self._connect_websocket()

        # Started even when the connection failed: with no socket the receive
        # loop goes straight to its reconnect path, which retries the connect.
        if not self._receive_task:
            self._receive_task = self.create_task(self._receive_task_handler(self._report_error))

    async def _disconnect(self):
        """Disconnect from the AssemblyAI service.

        On an open connection, sends any buffered audio and a termination
        message and waits for the acknowledgment. Then stops the receive loop,
        including a reconnect it has in progress, and closes the websocket.
        """
        await super()._disconnect()

        if self._transport_is_open():
            # The receive loop sets the event on the acknowledgment, so it
            # must still be running while we wait.
            await self._terminate_session()

        if self._receive_task:
            await self.cancel_task(self._receive_task)
            self._receive_task = None

        await self._disconnect_websocket()

    async def _connect_websocket(self):
        """Establish the websocket connection to AssemblyAI."""
        try:
            if self._websocket and self._websocket.state is State.OPEN:
                return

            logger.debug("Connecting to AssemblyAI WebSocket")

            ws_url = self._build_ws_url()
            headers = {
                "Authorization": self._api_key,
                "User-Agent": f"AssemblyAI/1.0 (integration=Pipecat/{pipecat_version()})",
            }
            self._websocket = await self._websocket_connect(
                ws_url,
                additional_headers=headers,
            )
            await self._call_event_handler("on_connected")
            logger.debug(f"{self} Connected to AssemblyAI WebSocket")
        except Exception as e:
            self._websocket = None
            await self.push_error(error_msg=f"Unable to connect to AssemblyAI: {e}", exception=e)

    async def _disconnect_websocket(self):
        """Close the websocket connection to AssemblyAI."""
        try:
            if self._websocket:
                logger.debug("Disconnecting from AssemblyAI WebSocket")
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
        """Receive and process websocket messages.

        Continuously processes messages from the websocket connection.
        """
        async for message in self._get_websocket():
            try:
                data = json.loads(message)
                # Log raw JSON for Turn messages to debug speaker_label
                if data.get("type") == "Turn":
                    logger.trace(f"{self} RAW JSON from AssemblyAI: {json.dumps(data, indent=2)}")
                await self._handle_message(data)
            except json.JSONDecodeError:
                logger.warning(f"Received non-JSON message: {message}")


# Default host for the Sync speech-to-text API.
ASSEMBLYAI_SYNC_BASE_URL = "https://sync.assemblyai.com"

# Sync API paths appended to the base URL.
ASSEMBLYAI_SYNC_TRANSCRIBE_PATH = "/v1/transcribe"
ASSEMBLYAI_SYNC_WARM_PATH = "/v1/warm"


@dataclass
class AssemblyAISyncSTTSettings(STTSettings):
    """Settings for :class:`AssemblyAISyncSTTService`.

    Parameters:
        prompt: A natural-language description of what the audio is about: the
            domain, the scenario, or details of the conversation. Prepended to the
            model's system prompt to guide transcription.
        keyterms_prompt: Key terms or phrases to bias the decoder toward.
        conversation_context: Prior turns from the same conversation, oldest
            first, giving the model the surrounding dialogue for better continuity
            and proper-noun consistency across a multi-turn conversation. A single
            string is treated as one turn. Setting this explicitly turns off the
            service's automatic context buffer and sends exactly this value; leave
            it unset to let the service manage context (see ``max_context_turns``).
        language_codes: Declared audio languages for multilingual or
            code-switching audio (e.g. ``[Language.EN, Language.ES]``). A
            single-element list pins one language. Regional variants resolve to
            their base code and duplicates are dropped, preserving declaration
            order. Bound in preference to the single ``language`` setting when
            both are set. Defaults to unset (the single ``language`` is used).
        timestamps: Whether to compute per-word ``start``/``end`` timestamps,
            returned on the ``words`` of the transcription result, at a small
            added latency. Left unset by default, so the API default of ``False``
            (no timestamps) applies.
    """

    prompt: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    keyterms_prompt: list[str] | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    conversation_context: str | list[str] | None | NotGiven = field(
        default_factory=lambda: NOT_GIVEN
    )
    language_codes: list[Language] | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    timestamps: bool | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)


class AssemblyAISyncSTTService(SegmentedSTTService):
    """AssemblyAI Sync speech-to-text service.

    Transcribes a complete speech segment in a single request/response against
    AssemblyAI's Sync API, rather than holding open a streaming WebSocket. It
    inherits from :class:`SegmentedSTTService`, which uses VAD events to buffer
    each utterance and calls :meth:`run_stt` once per segment with the audio as a
    WAV container. Each segment is POSTed as ``multipart/form-data`` and the
    transcript is returned directly — no upload step, no polling, no session to
    manage.

    Audio segments must be at most 120 seconds; the API rejects longer ones. This
    suits dictation, scribe, and voice-agent turns where the client detects
    speech locally and transcribes each turn on demand.

    The model is set with ``Settings(model=...)`` and sent as the ``X-AAI-Model``
    header.

    When pre-warming is enabled (the default), the service opens the connection
    as soon as the user starts speaking, so the transcription request skips the
    DNS, TCP, and TLS handshake once the utterance ends. Call :meth:`warm`
    directly to warm the connection at any other time.

    Because the Sync API is stateless, the service also carries recent
    conversation context automatically: it keeps a rolling buffer of the most
    recent turns — user transcripts and the agent's replies together, in the
    order spoken — and sends them as ``conversation_context`` on each request, so
    the model transcribes each turn with the surrounding dialogue. Agent replies
    are captured from the pipeline's assistant-turn frame, so this needs no
    wiring in a standard voice-agent pipeline. Set ``max_context_turns=0`` to
    disable it, or set ``conversation_context`` explicitly in ``settings`` to
    supply the context yourself (that value is honored as-is).
    """

    Settings = AssemblyAISyncSTTSettings
    _settings: Settings

    def __init__(
        self,
        *,
        api_key: str,
        aiohttp_session: aiohttp.ClientSession,
        base_url: str = ASSEMBLYAI_SYNC_BASE_URL,
        sample_rate: int | None = None,
        enable_prewarming: bool = True,
        max_context_turns: int = 5,
        max_context_chars: int = 1500,
        settings: Settings | None = None,
        ttfs_p99_latency: float | None = ASSEMBLYAI_SYNC_TTFS_P99,
        **kwargs,
    ):
        """Initialize the AssemblyAI Sync STT service.

        Args:
            api_key: AssemblyAI API key for authentication.
            aiohttp_session: aiohttp ClientSession for HTTP requests. Pre-warming
                only helps when the warm and transcribe requests share this
                session's connection pool, so keep one session for the service.
            base_url: Base URL for the Sync API. Override for a data-residency
                endpoint (e.g. ``https://sync.us.assemblyai.com`` or
                ``https://sync.eu.assemblyai.com``).
            sample_rate: Audio sample rate in Hz. If not provided, uses the
                pipeline's rate.
            enable_prewarming: Whether to open the connection when the user starts
                speaking so the transcription request avoids the connection
                handshake. Defaults to True.
            max_context_turns: Number of prior conversation turns — user
                transcripts and agent replies together, in one chronological
                buffer — automatically carried as ``conversation_context`` on each
                request, so the model transcribes each turn with the surrounding
                dialogue. Set to 0 to disable automatic context. Ignored when
                ``conversation_context`` is set explicitly in ``settings`` (that
                value is honored as-is). Defaults to 5.
            max_context_chars: Character budget for the same buffer; the oldest
                turns are dropped first once either cap is exceeded. Defaults to
                1500.
            settings: Runtime-updatable settings.
            ttfs_p99_latency: P99 latency from speech end to final transcript in
                seconds. Broadcast at pipeline start for downstream turn timing;
                set it to your measured value.
            **kwargs: Additional arguments passed to SegmentedSTTService.
        """
        default_settings = self.Settings(
            model="universal-3-6-pro",
            language=Language.EN,
            prompt=None,
            keyterms_prompt=None,
            conversation_context=None,
            language_codes=None,
            timestamps=None,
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
        self._base_url = base_url.rstrip("/")
        self._enable_prewarming = enable_prewarming
        self._warm_task: asyncio.Task | None = None

        # Rolling buffer of prior turns (user + agent) carried as
        # conversation_context (see _append_context_turn).
        self._max_context_turns = max_context_turns
        self._max_context_chars = max_context_chars
        self._context_turns: list[str] = []

    def can_generate_metrics(self) -> bool:
        """Whether this service generates processing metrics.

        Returns:
            True. The Sync API issues a discrete request per segment, so its
            duration is measured and reported.
        """
        return True

    def language_to_service_language(self, language: Language) -> str | None:
        """Convert a Pipecat Language to an AssemblyAI language code.

        Args:
            language: The language to convert.

        Returns:
            The AssemblyAI language code (base ISO code).
        """
        return language_to_assemblyai_language(language)

    def _model_header(self) -> dict[str, str]:
        """The routing header both endpoints send."""
        model = assert_given(self._settings.model)
        assert model is not None
        return {"X-AAI-Model": model}

    def _request_headers(self) -> dict[str, str]:
        return {"Authorization": self._api_key, **self._model_header()}

    def _build_config(self) -> dict:
        """Assemble the optional ``config`` part from the current settings."""
        config: dict[str, Any] = {}

        # ``language_codes`` (multilingual / code-switching) wins over the single
        # ``language`` when both are set; either way the wire field is a list.
        language_codes = self._settings.language_codes
        language = self._settings.language
        if is_given(language_codes) and language_codes:
            # The Sync API caps no declared-language list, so none is imposed here.
            config["language_codes"] = _prepare_language_codes(language_codes, max_codes=None)
        elif is_given(language) and language is not None:
            config["language_codes"] = [language]

        prompt = self._settings.prompt
        if is_given(prompt) and prompt is not None:
            config["prompt"] = prompt

        keyterms_prompt = self._settings.keyterms_prompt
        if is_given(keyterms_prompt) and keyterms_prompt:
            config["keyterms_prompt"] = list(keyterms_prompt)

        timestamps = self._settings.timestamps
        if is_given(timestamps) and timestamps is not None:
            config["timestamps"] = timestamps

        if self._context_is_manual():
            config["conversation_context"] = self._settings.conversation_context
        elif self._context_turns:
            config["conversation_context"] = list(self._context_turns)

        return config

    def _context_is_manual(self) -> bool:
        """Whether conversation_context was supplied explicitly in settings."""
        ctx = self._settings.conversation_context
        return is_given(ctx) and bool(ctx)

    def _append_context_turn(self, text: str) -> None:
        """Append a completed turn (user or agent) to the rolling context buffer.

        Both sides share one chronological buffer under a single turn/char cap,
        matching how the model consumes context (it draws no distinction between
        user and agent text). The oldest turns are evicted first once a cap is
        exceeded. No-op when automatic context is disabled or a manual
        conversation_context is set.
        """
        text = (text or "").strip()
        if not text or self._max_context_turns <= 0 or self._context_is_manual():
            return
        self._context_turns.append(text)
        while len(self._context_turns) > 1 and (
            len(self._context_turns) > self._max_context_turns
            or sum(len(t) for t in self._context_turns) > self._max_context_chars
        ):
            self._context_turns.pop(0)

    async def start(self, frame: StartFrame):
        """Start the service on an empty conversation context.

        The buffer holds one conversation, so an instance reused for another
        run starts it fresh.
        """
        await super().start(frame)
        self._context_turns.clear()

    async def _process_assistant_turn(self, text: str) -> None:
        """Feed the agent's completed reply into the conversation context.

        Called automatically by the base class when an assistant turn ends (an
        ``LLMContextAssistantTurnFrame`` reaches the service). The reply is
        appended to the same chronological buffer as user turns.
        """
        self._append_context_turn(text)

    async def warm(self):
        """Pre-warm the connection to the Sync API.

        Establishes the connection (DNS, TCP, TLS) ahead of a transcription
        request so the next :meth:`run_stt` starts uploading audio immediately.
        Best-effort: failures are logged and swallowed, since a failed warm-up
        only forfeits the latency saving. The warmed connection is reused only by
        requests that share this service's aiohttp session and base URL.
        """
        url = f"{self._base_url}{ASSEMBLYAI_SYNC_WARM_PATH}"
        try:
            # Route the warm with the same model as the transcription so the
            # opened connection lands on the right backend.
            async with self._session.get(url, headers=self._model_header()) as response:
                await response.read()
        except Exception as e:
            logger.debug(f"{self}: connection pre-warm failed (ignored): {e}")

    async def _handle_user_started_speaking(self, frame: VADUserStartedSpeakingFrame):
        await super()._handle_user_started_speaking(frame)
        if self._enable_prewarming and (self._warm_task is None or self._warm_task.done()):
            self._warm_task = self.create_task(self.warm())

    async def _transcribe(self, audio: bytes) -> dict:
        """POST an audio segment to the Sync API and return the parsed result.

        Args:
            audio: Raw audio bytes in WAV format (already converted by the base
                class).

        Returns:
            The decoded JSON transcription result.

        Raises:
            aiohttp.ClientResponseError: If the API returns a non-200 status.
        """
        url = f"{self._base_url}{ASSEMBLYAI_SYNC_TRANSCRIBE_PATH}"

        # The base class always hands run_stt a WAV container, so the audio part
        # is always sent as audio/wav.
        data = aiohttp.FormData()
        data.add_field(
            "audio",
            io.BytesIO(audio),
            filename="audio.wav",
            content_type="audio/wav",
        )
        config = self._build_config()
        if config:
            data.add_field(
                "config",
                json.dumps(config),
                content_type="application/json",
            )

        async with self._session.post(url, data=data, headers=self._request_headers()) as response:
            if response.status != 200:
                # The status rides on the exception so the framework can
                # classify the failure: a rejected key leaves the service
                # unusable, a rate limit or a server error does not.
                raise aiohttp.ClientResponseError(
                    response.request_info,
                    response.history,
                    status=response.status,
                    message=await self._error_detail(response),
                )
            return await response.json()

    async def _error_detail(self, response: aiohttp.ClientResponse) -> str:
        """Build a readable message from a non-200 response.

        Errors arrive either as a problem-details body (``title``/``detail``)
        or as ``{"error_code", "message"}``; surface whichever fields are
        present, falling back to the raw body. The status is carried by the
        exception this message goes on, so it isn't repeated here.
        """
        try:
            body = await response.json(content_type=None)
        except Exception:
            body = None
        if isinstance(body, dict):
            fields = (
                body.get("error_code"),
                body.get("title"),
                body.get("detail") or body.get("message"),
            )
            parts = [field for field in fields if field]
            if parts:
                return " - ".join(parts)
        return await response.text()

    @traced_stt
    async def _handle_transcription(
        self, transcript: str, is_final: bool, language: str | None = None
    ):
        """Handle a transcription result with tracing."""
        await self.stop_processing_metrics()

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        """Transcribe an audio segment using the AssemblyAI Sync API.

        Args:
            audio: Raw audio bytes in WAV format (already converted by the base
                class).

        Yields:
            Frame: A TranscriptionFrame with the transcribed text, or an
            ErrorFrame on failure. Only non-empty transcriptions are yielded.
        """
        try:
            await self.start_processing_metrics()

            result = await self._transcribe(audio)

            text = (result.get("text") or "").strip()
            if text:
                # Technically `_settings.language` could be a raw string, but
                # Language is a StrEnum so downstream handles either.
                language = cast("Language | None", assert_given(self._settings.language))
                await self._handle_transcription(text, True, language)
                logger.debug(f"Transcription: [{text}]")
                yield TranscriptionFrame(
                    text,
                    self._user_id,
                    time_now_iso8601(),
                    language,
                    result=result,
                )
                # Record this user turn for the next request's context. This
                # request's config was already built, so an utterance never
                # appears in its own context.
                self._append_context_turn(text)
        except Exception as e:
            logger.error(f"{self}: error transcribing audio: {e}")
            yield ErrorFrame(error=f"Sync transcription error: {e}", exception=e)

    async def cleanup(self):
        """Cancel any in-flight pre-warm task and clean up."""
        if self._warm_task is not None and not self._warm_task.done():
            await self.cancel_task(self._warm_task)
        self._warm_task = None
        await super().cleanup()
