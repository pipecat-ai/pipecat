#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Gemini Text-to-Speech service.

Provides :class:`GeminiTTSService`, which synthesizes speech with Gemini's
TTS-specific models through the Gemini API, including the Gemini Live API, or
through Cloud Text-to-Speech.
"""

import os

from pipecat.utils.tracing.service_decorators import traced_tts

# Suppress gRPC fork warnings
os.environ["GRPC_ENABLE_FORK_SUPPORT"] = "false"

from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any, cast

from loguru import logger
from pydantic import BaseModel

from pipecat.adapters.tts.base_expression_adapter import BaseExpressionAdapter
from pipecat.adapters.tts.services.gemini_adapter import Gemini38ExpressionAdapter
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    StartFrame,
    TTSStoppedFrame,
)
from pipecat.processors.frame_processor import FrameProcessorSetup
from pipecat.services.google.gemini_live.tts_sessions import GeminiLiveTTSSessions
from pipecat.services.google.utils import gemini_api_http_options
from pipecat.services.settings import TTSSettings
from pipecat.transcriptions.language import Language, resolve_language
from pipecat.utils.deprecation import deprecated
from pipecat.utils.errors import ErrorCategory
from pipecat.utils.types import NOT_GIVEN, NotGiven, assert_given, is_given

try:
    import google.genai as genai
    from google.cloud import texttospeech_v1
    from google.genai.types import HttpOptions

except ModuleNotFoundError as e:
    logger.error(f"Exception: {e}")
    logger.error(
        'In order to use Google AI, you need to `uv add "pipecat-ai[google]"`. Also, set `GOOGLE_APPLICATION_CREDENTIALS` environment variable.'
    )
    raise ImportError(f"Missing module: {e}") from e

from pipecat.services.google.tts import GoogleBaseTTSService


def language_to_gemini_tts_language(language: Language) -> str:
    """Convert a Language enum to Gemini TTS language code.

    Source:
    https://docs.cloud.google.com/text-to-speech/docs/gemini-tts#available_languages

    Args:
        language: The Language enum value to convert.

    Returns:
        The corresponding service language code. If ``language`` is not in
        the verified mapping, falls back to the full language code string and
        logs a warning (via ``resolve_language(..., use_base_code=False)``).
    """
    LANGUAGE_MAP = {
        # Afrikaans (Preview)
        Language.AF: "af-ZA",
        Language.AF_ZA: "af-ZA",
        # Albanian (Preview)
        Language.SQ: "sq-AL",
        Language.SQ_AL: "sq-AL",
        # Amharic (Preview)
        Language.AM: "am-ET",
        Language.AM_ET: "am-ET",
        # Arabic
        Language.AR: "ar-EG",  # GA: Egypt
        Language.AR_EG: "ar-EG",
        Language.AR_001: "ar-001",  # Preview: World
        # Armenian (Preview)
        Language.HY: "hy-AM",
        Language.HY_AM: "hy-AM",
        # Azerbaijani (Preview)
        Language.AZ: "az-AZ",
        Language.AZ_AZ: "az-AZ",
        # Basque (Preview)
        Language.EU: "eu-ES",
        Language.EU_ES: "eu-ES",
        # Belarusian (Preview)
        Language.BE: "be-BY",
        Language.BE_BY: "be-BY",
        # Bengali (GA)
        Language.BN: "bn-BD",
        Language.BN_BD: "bn-BD",
        # Bulgarian (Preview)
        Language.BG: "bg-BG",
        Language.BG_BG: "bg-BG",
        # Burmese (Preview)
        Language.MY: "my-MM",
        Language.MY_MM: "my-MM",
        # Catalan (Preview)
        Language.CA: "ca-ES",
        Language.CA_ES: "ca-ES",
        # Cebuano (Preview)
        Language.CEB: "ceb-PH",
        Language.CEB_PH: "ceb-PH",
        # Chinese (Mandarin)
        Language.ZH: "cmn-CN",  # Preview
        Language.ZH_CN: "cmn-CN",
        Language.ZH_TW: "cmn-TW",  # Preview
        # Croatian (Preview)
        Language.HR: "hr-HR",
        Language.HR_HR: "hr-HR",
        # Czech (Preview)
        Language.CS: "cs-CZ",
        Language.CS_CZ: "cs-CZ",
        # Danish (Preview)
        Language.DA: "da-DK",
        Language.DA_DK: "da-DK",
        # Dutch (GA)
        Language.NL: "nl-NL",
        Language.NL_NL: "nl-NL",
        # English
        Language.EN: "en-US",  # GA
        Language.EN_US: "en-US",
        Language.EN_AU: "en-AU",  # Preview
        Language.EN_GB: "en-GB",  # Preview
        Language.EN_IN: "en-IN",  # GA
        # Estonian (Preview)
        Language.ET: "et-EE",
        Language.ET_EE: "et-EE",
        # Filipino (Preview)
        Language.FIL: "fil-PH",
        Language.FIL_PH: "fil-PH",
        # Finnish (Preview)
        Language.FI: "fi-FI",
        Language.FI_FI: "fi-FI",
        # French
        Language.FR: "fr-FR",  # GA
        Language.FR_FR: "fr-FR",
        Language.FR_CA: "fr-CA",  # Preview
        # Galician (Preview)
        Language.GL: "gl-ES",
        Language.GL_ES: "gl-ES",
        # Georgian (Preview)
        Language.KA: "ka-GE",
        Language.KA_GE: "ka-GE",
        # German (GA)
        Language.DE: "de-DE",
        Language.DE_DE: "de-DE",
        # Greek (Preview)
        Language.EL: "el-GR",
        Language.EL_GR: "el-GR",
        # Gujarati (Preview)
        Language.GU: "gu-IN",
        Language.GU_IN: "gu-IN",
        # Haitian Creole (Preview)
        Language.HT: "ht-HT",
        Language.HT_HT: "ht-HT",
        # Hebrew (Preview)
        Language.HE: "he-IL",
        Language.HE_IL: "he-IL",
        # Hindi (GA)
        Language.HI: "hi-IN",
        Language.HI_IN: "hi-IN",
        # Hungarian (Preview)
        Language.HU: "hu-HU",
        Language.HU_HU: "hu-HU",
        # Icelandic (Preview)
        Language.IS: "is-IS",
        Language.IS_IS: "is-IS",
        # Indonesian (GA)
        Language.ID: "id-ID",
        Language.ID_ID: "id-ID",
        # Italian (GA)
        Language.IT: "it-IT",
        Language.IT_IT: "it-IT",
        # Japanese (GA)
        Language.JA: "ja-JP",
        Language.JA_JP: "ja-JP",
        # Javanese (Preview)
        Language.JV: "jv-JV",
        Language.JV_JV: "jv-JV",
        # Kannada (Preview)
        Language.KN: "kn-IN",
        Language.KN_IN: "kn-IN",
        # Konkani (Preview)
        Language.KOK: "kok-IN",
        Language.KOK_IN: "kok-IN",
        # Korean (GA)
        Language.KO: "ko-KR",
        Language.KO_KR: "ko-KR",
        # Lao (Preview)
        Language.LO: "lo-LA",
        Language.LO_LA: "lo-LA",
        # Latin (Preview)
        Language.LA: "la-VA",
        Language.LA_VA: "la-VA",
        # Latvian (Preview)
        Language.LV: "lv-LV",
        Language.LV_LV: "lv-LV",
        # Lithuanian (Preview)
        Language.LT: "lt-LT",
        Language.LT_LT: "lt-LT",
        # Luxembourgish (Preview)
        Language.LB: "lb-LU",
        Language.LB_LU: "lb-LU",
        # Macedonian (Preview)
        Language.MK: "mk-MK",
        Language.MK_MK: "mk-MK",
        # Maithili (Preview)
        Language.MAI: "mai-IN",
        Language.MAI_IN: "mai-IN",
        # Malagasy (Preview)
        Language.MG: "mg-MG",
        Language.MG_MG: "mg-MG",
        # Malay (Preview)
        Language.MS: "ms-MY",
        Language.MS_MY: "ms-MY",
        # Malayalam (Preview)
        Language.ML: "ml-IN",
        Language.ML_IN: "ml-IN",
        # Marathi (GA)
        Language.MR: "mr-IN",
        Language.MR_IN: "mr-IN",
        # Mongolian (Preview)
        Language.MN: "mn-MN",
        Language.MN_MN: "mn-MN",
        # Nepali (Preview)
        Language.NE: "ne-NP",
        Language.NE_NP: "ne-NP",
        # Norwegian
        Language.NO: "nb-NO",  # Preview: Bokmål
        Language.NB: "nb-NO",
        Language.NB_NO: "nb-NO",
        Language.NN: "nn-NO",  # Preview: Nynorsk
        Language.NN_NO: "nn-NO",
        # Odia (Preview)
        Language.OR: "or-IN",
        Language.OR_IN: "or-IN",
        # Pashto (Preview)
        Language.PS: "ps-AF",
        Language.PS_AF: "ps-AF",
        # Persian (Preview)
        Language.FA: "fa-IR",
        Language.FA_IR: "fa-IR",
        # Polish (GA)
        Language.PL: "pl-PL",
        Language.PL_PL: "pl-PL",
        # Portuguese
        Language.PT: "pt-BR",  # GA: Brazil
        Language.PT_BR: "pt-BR",
        Language.PT_PT: "pt-PT",  # Preview: Portugal
        # Punjabi (Preview)
        Language.PA: "pa-IN",
        Language.PA_IN: "pa-IN",
        # Romanian (GA)
        Language.RO: "ro-RO",
        Language.RO_RO: "ro-RO",
        # Russian (GA)
        Language.RU: "ru-RU",
        Language.RU_RU: "ru-RU",
        # Serbian (Preview)
        Language.SR: "sr-RS",
        Language.SR_RS: "sr-RS",
        # Sindhi (Preview)
        Language.SD: "sd-IN",
        Language.SD_IN: "sd-IN",
        # Sinhala (Preview)
        Language.SI: "si-LK",
        Language.SI_LK: "si-LK",
        # Slovak (Preview)
        Language.SK: "sk-SK",
        Language.SK_SK: "sk-SK",
        # Slovenian (Preview)
        Language.SL: "sl-SI",
        Language.SL_SI: "sl-SI",
        # Spanish
        Language.ES: "es-ES",  # GA
        Language.ES_ES: "es-ES",
        Language.ES_419: "es-419",  # Preview: Latin America
        Language.ES_MX: "es-MX",  # Preview: Mexico
        # Swahili (Preview)
        Language.SW: "sw-KE",
        Language.SW_KE: "sw-KE",
        # Swedish (Preview)
        Language.SV: "sv-SE",
        Language.SV_SE: "sv-SE",
        # Tamil (GA)
        Language.TA: "ta-IN",
        Language.TA_IN: "ta-IN",
        # Telugu (GA)
        Language.TE: "te-IN",
        Language.TE_IN: "te-IN",
        # Thai (GA)
        Language.TH: "th-TH",
        Language.TH_TH: "th-TH",
        # Turkish (GA)
        Language.TR: "tr-TR",
        Language.TR_TR: "tr-TR",
        # Ukrainian (GA)
        Language.UK: "uk-UA",
        Language.UK_UA: "uk-UA",
        # Urdu (Preview)
        Language.UR: "ur-PK",
        Language.UR_PK: "ur-PK",
        # Vietnamese (GA)
        Language.VI: "vi-VN",
        Language.VI_VN: "vi-VN",
    }

    return resolve_language(language, LANGUAGE_MAP, use_base_code=False)


@dataclass
class GeminiTTSSettings(TTSSettings):
    """Settings for GeminiTTSService.

    Parameters:
        prompt: Optional style instructions for how to synthesize the content.
            Supported on the GCP backend, and on the Gemini API backend by
            Gemini 3.8 TTS models (sent as a ``speech_metadata.style``
            annotation); older models on the Gemini API backend ignore it
            with a warning.
        multi_speaker: Whether to enable multi-speaker support (GCP backend only).
        speaker_configs: List of speaker configurations for multi-speaker mode.
    """

    prompt: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    multi_speaker: bool | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    speaker_configs: list[dict[str, Any]] | None | NotGiven = field(
        default_factory=lambda: NOT_GIVEN
    )


class GeminiTTSService(GoogleBaseTTSService):
    """Gemini Text-to-Speech streaming service using Gemini TTS models.

    Provides real-time text-to-speech synthesis using Gemini's TTS-specific models,
    with support for natural voice control, prompts for style instructions,
    expressive markup tags, and multi-speaker conversations.

    Model names differ by backend, and so does the default. Cloud Text-to-Speech
    takes ``gemini-3.1-flash-tts-preview``, ``gemini-2.5-flash-tts``,
    ``gemini-2.5-flash-lite-preview-tts`` and ``gemini-2.5-pro-tts``, and defaults
    to ``gemini-3.1-flash-tts-preview``; the Gemini API takes
    ``gemini-3.8-flash-tts`` and ``gemini-3.8-flash-lite-tts``, defaults to
    ``gemini-3.8-flash-lite-tts``, and shuts ``gemini-3.1-flash-tts-preview``
    down on December 18, 2026.

    Gemini 3.8 TTS models (Gemini API backend, google-genai >= 2.25.0) treat the
    input text strictly as a verbatim transcript: the ``prompt`` setting is sent
    as a structured ``speech_metadata.style`` annotation, and only momentary
    vocal events belong inline in the text as angle-bracket tags (``<laugh>``,
    ``<sigh>``, ``<short pause>``). Custom voices from Voice design are
    supported via their ``voice_...`` IDs.

    Three request paths serve the two backends:

    - Cloud Text-to-Speech (service account JSON, credentials file or default
      application credentials) uses its streaming synthesis API.
    - The Gemini API with a Gemini 3.8 model runs over the Gemini Live API. Each
      bot turn is one Live session, and its text streams in as it is produced, so
      the model speaks the whole reply as one continuous utterance. Word
      timestamps are not available on this path.
    - The Gemini API with any other model uses a streamed HTTP request per piece
      of text.

    Example::

        tts = GeminiTTSService(
            credentials_path="/path/to/service-account.json",
            settings=GeminiTTSService.Settings(
                model="gemini-3.1-flash-tts-preview",
                voice="Kore",
                language=Language.EN_US,
                prompt="Say this in a friendly and helpful tone"
            )
        )
    """

    Settings = GeminiTTSSettings
    _settings: Settings

    GOOGLE_SAMPLE_RATE = 24000  # Google TTS always outputs at 24kHz

    # List of available Gemini TTS voices
    AVAILABLE_VOICES = [
        "Achernar",
        "Achird",
        "Algenib",
        "Algieba",
        "Alnilam",
        "Aoede",
        "Autonoe",
        "Callirrhoe",
        "Charon",
        "Despina",
        "Enceladus",
        "Erinome",
        "Fenrir",
        "Gacrux",
        "Iapetus",
        "Kore",
        "Laomedeia",
        "Leda",
        "Orus",
        "Puck",
        "Pulcherrima",
        "Rasalgethi",
        "Sadachbia",
        "Sadaltager",
        "Schedar",
        "Sulafat",
        "Umbriel",
        "Vindemiatrix",
        "Zephyr",
        "Zubenelgenubi",
    ]

    @deprecated(
        "`GeminiTTSService.InputParams` is deprecated since 0.0.105 and will be removed in 2.0.0. "
        "Use `GeminiTTSService.Settings` instead."
    )
    class InputParams(BaseModel):
        """Input parameters for Gemini TTS configuration.

        .. deprecated:: 0.0.105
            Use ``GeminiTTSService.Settings`` directly via the ``settings`` parameter instead.
            Will be removed in 2.0.0.

        Parameters:
            language: Language for synthesis. Defaults to English.
            prompt: Optional style instructions for how to synthesize the content.
            multi_speaker: Whether to enable multi-speaker support.
            speaker_configs: List of speaker configurations for multi-speaker mode.
        """

        language: Language | None = Language.EN
        prompt: str | None = None
        multi_speaker: bool = False
        speaker_configs: list[dict] | None = None

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        credentials: str | None = None,
        credentials_path: str | None = None,
        location: str | None = None,
        voice_id: str | None = None,
        sample_rate: int | None = None,
        params: InputParams | None = None,
        settings: Settings | None = None,
        use_genai: bool | None = None,
        http_options: HttpOptions | None = None,
        **kwargs,
    ):
        """Initializes the Gemini TTS service.

        Args:
            model: Gemini TTS model to use, named as the chosen backend names it —
                   "gemini-3.1-flash-tts-preview" or "gemini-2.5-flash-tts" on
                   Cloud Text-to-Speech, "gemini-3.8-flash-lite-tts" on the Gemini API.

                .. deprecated:: 0.0.105
                    Use ``settings=GeminiTTSService.Settings(model=...)`` instead.
                    Will be removed in 2.0.0.

            api_key: Google AI API key for authentication when using GenAI.
            credentials: JSON string containing Google Cloud service account credentials.
            credentials_path: Path to Google Cloud service account JSON file.
            location: Google Cloud location for regional endpoint (e.g., "us-central1").
            voice_id: Voice name from the available Gemini voices.

                .. deprecated:: 0.0.105
                    Use ``settings=GeminiTTSService.Settings(voice=...)`` instead.
                    Will be removed in 2.0.0.

            sample_rate: Audio sample rate in Hz. If None, uses Google's default 24kHz.
            params: TTS configuration parameters.

                .. deprecated:: 0.0.105
                    Use ``settings=GeminiTTSService.Settings(...)`` instead.
                    Will be removed in 2.0.0.

            settings: Runtime-updatable settings. When provided alongside deprecated
                parameters, ``settings`` values take precedence.
            use_genai: Force use of the google-genai client if True.
            http_options: HTTP client options for the google-genai client.
            **kwargs: Additional arguments passed to parent TTSService.
        """
        # Backend selection: an explicit ``use_genai`` wins; otherwise passing an
        # ``api_key`` opts into the GenAI client. We deliberately don't auto-select
        # GenAI from the GOOGLE_API_KEY env var alone — that var is commonly set for
        # other Google services (e.g. the LLM), and reading it here would silently
        # flip the backend out from under a GCP-credentialed user.
        if use_genai is not None:
            self._use_genai = use_genai
        else:
            self._use_genai = api_key is not None

        # The API key (param, then env) is only meaningful for the GenAI backend.
        self._api_key = (api_key or os.environ.get("GOOGLE_API_KEY")) if self._use_genai else None
        self._http_options = http_options

        # The Gemini API backend resamples its 24 kHz stream to any rate.
        if not self._use_genai and sample_rate and sample_rate != self.GOOGLE_SAMPLE_RATE:
            logger.warning(
                f"Google TTS only supports {self.GOOGLE_SAMPLE_RATE}Hz sample rate. "
                f"Current rate of {sample_rate}Hz may cause issues."
            )

        # 1. Initialize default_settings with hardcoded defaults. The backends'
        # TTS catalogues are disjoint at the top: Cloud Text-to-Speech serves no
        # Gemini 3.8 model, and the Gemini API retires
        # gemini-3.1-flash-tts-preview on December 18, 2026 in favour of
        # gemini-3.8-flash-lite-tts.
        default_settings = self.Settings(
            model=(
                "gemini-3.8-flash-lite-tts" if self._use_genai else "gemini-3.1-flash-tts-preview"
            ),
            voice="Kore",
            language="en-US",
            prompt=None,
            multi_speaker=False,
            speaker_configs=None,
        )

        # 2. Apply direct init arg overrides (deprecated)
        if model is not None:
            self._warn_init_param_moved_to_settings("model", "model")
            default_settings.model = model
        if voice_id is not None:
            self._warn_init_param_moved_to_settings("voice_id", "voice")
            default_settings.voice = voice_id

        voice = assert_given(default_settings.voice)
        # Custom voice IDs begin with `voice_`
        if voice not in self.AVAILABLE_VOICES and not (voice and voice.startswith("voice_")):
            logger.warning(
                f"Voice '{default_settings.voice}' not in known voices list. Using anyway."
            )

        # 3. Apply params overrides — only if settings not provided
        if params is not None:
            self._warn_init_param_moved_to_settings("params")
            if not settings:
                if params.language is not None:
                    default_settings.language = params.language
                if params.prompt is not None:
                    default_settings.prompt = params.prompt
                if params.multi_speaker is not None:
                    default_settings.multi_speaker = params.multi_speaker
                if params.speaker_configs is not None:
                    default_settings.speaker_configs = params.speaker_configs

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

        self._location = location
        self._client = self._create_client(credentials, credentials_path)
        self._live_sessions = (
            GeminiLiveTTSSessions(self, cast("genai.Client", self._client))
            if self._use_genai
            else None
        )

        # Warn once now about settings the GenAI backend ignores, rather than on
        # every utterance in run_tts.
        self._warn_unsupported_genai_settings(
            multi_speaker=assert_given(default_settings.multi_speaker),
            prompt=assert_given(default_settings.prompt),
            model=assert_given(default_settings.model),
        )

        self._gemini_38_expression_adapter = Gemini38ExpressionAdapter()

    def get_expression_adapter(self) -> BaseExpressionAdapter:
        """The adapter for the model: Gemini 3.8 on the Gemini API, otherwise none.

        Returns:
            The expression adapter for the current model and backend.
        """
        model = self._settings.model
        if self._use_genai and isinstance(model, str) and self._is_gemini_38_tts(model):
            return self._gemini_38_expression_adapter
        return super().get_expression_adapter()

    def _create_client(
        self, credentials: str | None, credentials_path: str | None
    ) -> "texttospeech_v1.TextToSpeechAsyncClient | genai.Client":
        if self._use_genai:
            return genai.Client(
                api_key=self._api_key, http_options=gemini_api_http_options(self._http_options)
            )
        else:
            return super()._create_client(credentials, credentials_path)

    async def stop(self, frame: EndFrame):
        """Stop the Gemini TTS service.

        Args:
            frame: The end frame.
        """
        await super().stop(frame)
        await self._close_live_sessions()
        await self._close_client()

    async def cancel(self, frame: CancelFrame):
        """Cancel the Gemini TTS service.

        Args:
            frame: The cancel frame.
        """
        await super().cancel(frame)
        await self._close_live_sessions()
        await self._close_client()

    async def cleanup(self):
        """Release the service's Live sessions at teardown."""
        await super().cleanup()
        await self._close_live_sessions()

    async def flush_audio(self, context_id: str | None = None):
        """Close the Live turn so the model finishes speaking the text sent so far.

        Args:
            context_id: The context to flush. Defaults to the active context.
        """
        if self._live_sessions:
            flush_id = context_id or self.get_active_audio_context_id()
            if flush_id:
                await self._live_sessions.flush(flush_id)

    async def on_audio_context_interrupted(self, context_id: str):
        """Close the Live session of an interrupted context.

        Args:
            context_id: The context that was interrupted.
        """
        if self._live_sessions:
            await self.stop_all_metrics()
            self._live_sessions.forget(context_id)
            await self._live_sessions.close(context_id)
        await super().on_audio_context_interrupted(context_id)

    async def on_audio_context_completed(self, context_id: str):
        """Forget the failure state of a finished context.

        Args:
            context_id: The context that finished playing.
        """
        if self._live_sessions:
            self._live_sessions.forget(context_id)
        await super().on_audio_context_completed(context_id)

    async def _close_live_sessions(self):
        if self._live_sessions:
            await self._live_sessions.close_all()

    async def _close_client(self):
        # Only the GenAI client owns a closable async session; the GCP client
        # manages its own lifecycle.
        if self._use_genai:
            client = cast("genai.Client", self._client)
            try:
                await client.aio.aclose()
            except Exception:
                # Do nothing - we're shutting down anyway.
                pass

    @staticmethod
    def _is_gemini_38_tts(model: str | None) -> bool:
        """Whether the model follows the Gemini 3.8 TTS request contract.

        Gemini 3.8 TTS models treat input text as a verbatim transcript, take
        style instructions via ``speech_metadata``, and return WAV by default
        on unary requests (streaming returns raw L16 PCM).
        Covers the official ``gemini-3.8-*-tts`` names and the ``sonic-*``
        preview codenames.
        """
        if not model:
            return False
        return "-3.8-" in model or model.startswith("sonic-")

    def _warn_unsupported_genai_settings(
        self, *, multi_speaker: bool | None, prompt: str | None, model: str | None
    ) -> None:
        """Warn about settings the GenAI backend silently ignores.

        The Gemini API (GenAI) backend does not support multi-speaker output.
        Prompt/style instructions are supported only by Gemini 3.8 TTS models
        (sent as ``speech_metadata.style``). This is a no-op on the GCP backend.
        """
        if not self._use_genai:
            return
        if multi_speaker:
            logger.warning(
                f"{self}: Multi-speaker is not supported by the Gemini API (GenAI) TTS "
                "backend; using a single speaker."
            )
        if prompt and not self._is_gemini_38_tts(model):
            logger.warning(
                f"{self}: Prompt/style instructions require a Gemini 3.8 TTS model on "
                "the Gemini API (GenAI) backend."
            )

    def language_to_service_language(self, language: Language) -> str | None:
        """Convert a Language enum to Gemini TTS language format.

        Args:
            language: The language to convert.

        Returns:
            The Gemini TTS-specific language code, or None if not supported.
        """
        return language_to_gemini_tts_language(language)

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the service.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        # The Gemini API backend resamples its 24 kHz stream to any rate.
        if not self._use_genai and self.sample_rate != self.GOOGLE_SAMPLE_RATE:
            logger.warning(
                f"Google TTS requires {self.GOOGLE_SAMPLE_RATE}Hz sample rate. "
                f"Current rate of {self.sample_rate}Hz may cause issues."
            )

    async def start(self, frame: StartFrame):
        """Start the service.

        Args:
            frame: The start frame containing initialization parameters.
        """
        await super().start(frame)
        await self._check_genai_model_supported()

    async def _check_genai_model_supported(self):
        """Report the service unusable if the installed SDK can't drive its model.

        Gemini 3.8 TTS models need ``genai.types.SpeechMetadata``, added in
        google-genai 2.25.0. The error's category is permanent, so the service
        stops being given work until its settings change.
        """
        if not self._use_genai:
            return
        model = assert_given(self._settings.model)
        if self._is_gemini_38_tts(model) and not hasattr(genai.types, "SpeechMetadata"):
            await self.push_error(
                f"Gemini 3.8 TTS models require google-genai >= 2.25.0 (model: {model})",
                category=ErrorCategory.INVALID_REQUEST,
            )

    async def _update_settings(self, delta: TTSSettings) -> dict[str, Any]:
        """Apply a settings delta with voice validation.

        Args:
            delta: Settings delta. Can include 'voice', 'prompt', etc.

        Returns:
            Dict mapping changed field names to their previous values.
        """
        if (
            is_given(delta.voice)
            and delta.voice not in self.AVAILABLE_VOICES
            and not (delta.voice and delta.voice.startswith("voice_"))
        ):
            logger.warning(f"Voice '{delta.voice}' not in known voices list. Using anyway.")

        if isinstance(delta, self.Settings):
            model = delta.model if is_given(delta.model) else self._settings.model
            self._warn_unsupported_genai_settings(
                multi_speaker=delta.multi_speaker if is_given(delta.multi_speaker) else None,
                prompt=delta.prompt if is_given(delta.prompt) else None,
                model=model if is_given(model) else None,
            )

        changed = await super()._update_settings(delta)
        # Any settings change makes the service usable again, so check that the
        # model still works with the installed SDK.
        if changed:
            await self._check_genai_model_supported()
        return changed

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        """Generate streaming speech from text using Gemini TTS models.

        Gemini 3.8 TTS models treat the text as a verbatim transcript. Momentary
        vocal events may appear inline as angle-bracket tags (e.g. ``<laugh>``,
        ``<sigh>``, ``<short pause>``); sustained delivery style belongs in the
        ``prompt`` setting, not in the text. Older models accept square-bracket
        markup tags like ``[sigh]`` or ``[whispering]`` in the text instead.

        Args:
            text: The text to synthesize into speech.
            context_id: The context ID for tracking audio frames.

        Yields:
            Frame: Audio frames containing the synthesized speech as it's generated.
        """
        if self._use_genai:
            model = self._settings.model
            if is_given(model) and self._is_gemini_38_tts(model):
                async for frame in self._run_live_tts(text, context_id):
                    yield frame
            else:
                async for frame in self._run_genai_tts(text, context_id):
                    yield frame
        else:
            async for frame in self._run_gcp_tts(text, context_id):
                yield frame

    async def _run_gcp_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        logger.debug(f"{self}: Generating GCP TTS [{text}]")

        try:
            # Build voice selection params
            if self._settings.multi_speaker and self._settings.speaker_configs:
                # Multi-speaker mode
                speaker_voice_configs = []
                for speaker_config in assert_given(self._settings.speaker_configs):
                    speaker_voice_configs.append(
                        texttospeech_v1.MultispeakerPrebuiltVoice(
                            speaker_alias=speaker_config["speaker_alias"],
                            speaker_id=speaker_config.get("speaker_id", self._settings.voice),
                        )
                    )

                multi_speaker_voice_config = texttospeech_v1.MultiSpeakerVoiceConfig(
                    speaker_voice_configs=speaker_voice_configs
                )

                voice = texttospeech_v1.VoiceSelectionParams(
                    language_code=self._settings.language,
                    model_name=self._settings.model,
                    multi_speaker_voice_config=multi_speaker_voice_config,
                )
            else:
                # Single speaker mode
                voice = texttospeech_v1.VoiceSelectionParams(
                    language_code=self._settings.language,
                    name=self._settings.voice,
                    model_name=self._settings.model,
                )

            # Create streaming config
            streaming_config = texttospeech_v1.StreamingSynthesizeConfig(
                voice=voice,
                streaming_audio_config=texttospeech_v1.StreamingAudioConfig(
                    audio_encoding=texttospeech_v1.AudioEncoding.PCM,
                    sample_rate_hertz=self.sample_rate,
                ),
            )

            # Use base class streaming logic with prompt support
            async for frame in self._stream_tts(
                streaming_config, text, context_id, assert_given(self._settings.prompt)
            ):
                yield frame

        except Exception as e:
            yield ErrorFrame(error=f"Gemini GCP TTS generation error: {str(e)}")

    def _delivery_style(self) -> str | None:
        """The style a request asks for: the prompt, plus the expressive delivery."""
        prompt = self._settings.prompt
        styles = [
            style
            for style in (
                prompt if is_given(prompt) else None,
                self.expression_settings.get("style"),
            )
            if style
        ]
        return "; ".join(styles) or None

    async def _run_live_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        """Send text to the context's Live session; its audio arrives on the session's task."""
        sessions = cast("GeminiLiveTTSSessions", self._live_sessions)
        if sessions.has_failed(context_id):
            return
        logger.debug(f"{self}: Generating Live TTS [{text}]")

        # Sentences are parts of one turn, so a trailing space keeps them from
        # running together; streamed tokens carry their own whitespace.
        if not self._is_streaming_tokens and not text.endswith(" "):
            text += " "
        part_kwargs: dict[str, Any] = {"text": text}
        style = self._delivery_style()
        if style:
            part_kwargs["speech_metadata"] = genai.types.SpeechMetadata(style=style)

        speech_config_kwargs: dict[str, Any] = {
            "voice_config": genai.types.VoiceConfig(
                prebuilt_voice_config=genai.types.PrebuiltVoiceConfig(
                    voice_name=assert_given(self._settings.voice)
                )
            )
        }
        if is_given(self._settings.language) and self._settings.language:
            speech_config_kwargs["language_code"] = self._settings.language

        try:
            await sessions.send(
                context_id,
                genai.types.Content(role="user", parts=[genai.types.Part(**part_kwargs)]),
                model=cast("str", assert_given(self._settings.model)),
                config=genai.types.LiveConnectConfig(
                    response_modalities=[genai.types.Modality.AUDIO],
                    speech_config=genai.types.SpeechConfig(**speech_config_kwargs),
                ),
            )
            await self.start_tts_usage_metrics(text)
        except Exception as e:
            yield ErrorFrame(error=f"Gemini Live TTS error: {e}")
            yield TTSStoppedFrame(context_id=context_id)
            await self.remove_audio_context(context_id)
            return
        yield None

    async def _run_genai_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        logger.debug(f"{self}: Generating GenAI TTS [{text}]")

        try:
            model = assert_given(self._settings.model)
            assert model is not None

            config_kwargs: dict[str, Any] = {
                "response_modalities": ["AUDIO"],
                "speech_config": genai.types.SpeechConfig(
                    language_code=assert_given(self._settings.language),
                    voice_config=genai.types.VoiceConfig(
                        prebuilt_voice_config=genai.types.PrebuiltVoiceConfig(
                            voice_name=assert_given(self._settings.voice)
                        )
                    ),
                ),
            }

            config = genai.types.GenerateContentConfig(**config_kwargs)

            await self.start_tts_usage_metrics(text)

            client = cast("genai.Client", self._client)

            response = await client.aio.models.generate_content_stream(
                model=model,
                contents=text,
                config=config,
            )

            async def audio_chunks() -> AsyncGenerator[bytes, None]:
                first_chunk_for_ttfb = False
                buffer = bytearray()
                chunk_size = self.chunk_size
                async for chunk in response:
                    if not (
                        chunk.candidates
                        and chunk.candidates[0].content
                        and chunk.candidates[0].content.parts
                    ):
                        continue
                    for part in chunk.candidates[0].content.parts:
                        if part.inline_data and part.inline_data.data:
                            if not first_chunk_for_ttfb:
                                await self.stop_ttfb_metrics()
                                first_chunk_for_ttfb = True
                            buffer.extend(part.inline_data.data)
                            while len(buffer) >= chunk_size:
                                yield bytes(buffer[:chunk_size])
                                del buffer[:chunk_size]
                if buffer:
                    yield bytes(buffer)

            # Streamed audio is headerless 24 kHz L16 (WAV is only the unary
            # default), so the source rate is given rather than read from a header.
            async for frame in self._stream_audio_frames_from_iterator(
                audio_chunks(),
                in_sample_rate=self.GOOGLE_SAMPLE_RATE,
                context_id=context_id,
            ):
                yield frame

        except Exception as e:
            yield ErrorFrame(error=f"Gemini GenAI TTS generation error: {str(e)}")
