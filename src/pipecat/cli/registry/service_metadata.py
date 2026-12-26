#
# Copyright (c) 2025-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""SERVICE METADATA REGISTRY - SOURCE OF TRUTH.

⭐ THIS IS THE SOURCE OF TRUTH FOR ALL PIPECAT SERVICES ⭐

To add a new service:
  1. Add a ServiceDefinition to the appropriate list below
  2. Run: uv run scripts/cli/update_registry.py  (regenerates _imports.py and _configs.py)

DO NOT edit _configs.py or _imports.py directly - they are auto-generated from this file.

This module contains:
  - ServiceDefinition dataclass
  - Service lists (WEBRTC_TRANSPORTS, STT_SERVICES, LLM_SERVICES, etc.)
  - EXCLUDED_SERVICES: service classes the CLI deliberately doesn't offer
  - FEATURE_DEFINITIONS dict
  - MANUAL_SERVICE_CONFIGS for complex initialization

For operations on services, use ServiceLoader from service_loader.py.
"""

from dataclasses import dataclass
from typing import Literal

DEFAULT_SYSTEM_INSTRUCTION = "You are a helpful assistant in a voice conversation. Your responses will be spoken aloud, so avoid emojis, bullet points, or other formatting that can't be spoken. Respond to what the user said in a creative, helpful, and brief way."

from ._configs import SERVICE_CONFIGS, SETTING_DEFAULTS
from ._imports import BASE_IMPORTS, FEATURE_IMPORTS, IMPORTS

# Type aliases for service categorization
ServiceType = Literal["transport", "stt", "llm", "tts", "realtime"]
BotType = Literal["web", "telephony"]


@dataclass
class ServiceDefinition:
    """Service metadata definition.

    Parameters:
        value: Service identifier (e.g., "openai_llm").
        label: Human-readable name (e.g., "OpenAI").
        package: Python package requirement (e.g., "pipecat-ai[openai]").
        class_name: List of class names to import for this service.
        env_prefix: Prefix for environment variables (e.g., "OPENAI" -> "OPENAI_API_KEY")
        include_params: Constructor params that have defaults but should still appear in the
            generated config (e.g., "api_key" has a default but we want users to set it via
            env var). Controls *whether* a param is generated.
        settings_params: Params to wrap in a Service.Settings(...) block instead of passing
            as direct constructor args. Controls *where* a param goes. When set (even if
            empty), the generator uses the Settings pattern and adds system_instruction.
            Params listed here are implicitly included (no need to also list in include_params).
        manual_config: If True, config must be manually written (not auto-generated)
        recommended: If True, this service is marked as recommended in prompts
        additional_imports: List of full import statements that can't be auto-discovered
        param_defaults: Model or voice defaults the config generator can't read from the
            service's source, e.g. a voice picked by model or a service with no
            default voice. The generator reads every other model and voice default
            from the source, and a generated bot falls back to it with
            os.getenv("ENV_VAR") or "default".
        client_package: npm package a generated web client installs to connect over
            this transport (e.g., "@pipecat-ai/daily-transport"), with its version
            range in ``client_package_version``. Only web transports have one.
        client_package_version: Version range for ``client_package`` (e.g., "^1.6.9").
    """

    value: str
    label: str
    package: str
    class_name: list[str] | None = None
    env_prefix: str | None = None
    include_params: list[str] | None = None
    settings_params: list[str] | None = None
    manual_config: bool = False
    recommended: bool = False
    additional_imports: list[str] | None = None
    param_defaults: dict[str, str] | None = None
    client_package: str | None = None
    client_package_version: str | None = None

    def __post_init__(self):
        """Validate service definition after initialization."""
        if not self.value:
            raise ValueError("Service must have a value")
        if not self.label:
            raise ValueError("Service must have a label")
        if not self.package:
            raise ValueError("Service must have a package")
        if bool(self.client_package) != bool(self.client_package_version):
            raise ValueError("client_package and client_package_version go together")


# Service classes the CLI doesn't offer, keyed by class name, with the reason.
# scripts/cli/check_service_coverage.py fails CI for any concrete service class that
# is neither offered nor listed here. Base classes, deprecated classes and the HTTP
# versions of streaming services are skipped by that check and don't belong here.
EXCLUDED_SERVICES: dict[str, str] = {
    # Offered in another form
    "AssemblyAISyncSTTService": "The streaming AssemblyAISTTService is offered.",
    "DeepgramSegmentedSTTService": "The streaming DeepgramSTTService is offered.",
    "NvidiaSegmentedSTTService": "The streaming NvidiaSTTService is offered.",
    "WhisperSTTServiceMLX": "Runs only on Apple Silicon; WhisperSTTService is offered.",
    # Doesn't fit the CLI's bot templates
    "NvidiaOmniLLMService": (
        "Hears the user but replies with text, so it needs a TTS service and no STT; "
        "neither the cascade nor the realtime bot template fits that."
    ),
    "GradiumMultiSpeakerTTSService": (
        "Voices several characters from one LLM response, which needs a prompt "
        "written for them; the bot templates write a single-voice assistant."
    ),
}


# Feature definitions with metadata for auto-generation
# Maps feature names to the list of classes/functions that need to be imported
FEATURE_DEFINITIONS: dict[str, list[str]] = {
    "recording": [
        "AudioBufferProcessor",
        "datetime",
        "io",
        "wave",
        "aiofiles",
    ],
    "transcription": ["AssistantTurnStoppedMessage", "UserTurnStoppedMessage"],
    "pipeline": ["Pipeline", "WorkerRunner", "PipelineWorker"],
    # Only the cascade telephony pipeline sets non-default pipeline parameters.
    "pipeline_params": ["PipelineParams"],
    "context": ["LLMContext", "LLMContextAggregatorPair"],
    "runner": [
        "load_dotenv",
        "RunnerArguments",
        "BaseTransport",
    ],
    # Queued on connect to kick off the conversation. Dial-out bots wait for the
    # callee to answer/speak first, so they don't import or use it.
    "llm_run_frame": ["LLMRunFrame"],
    "observability": ["WhiskerObserver"],
    # Imported on the standard (non-PSTN/SIP) transport path: the collapsed bot()
    # calls create_transport. Dial-out and SIP construct their transports by hand.
    "create_transport": ["create_transport"],
    # Video input on a Daily or SmallWebRTC transport captures its sources from
    # video_in_sources.
    "video_in_sources": ["VideoInSourceParams"],
}


class ServiceRegistry:
    """Central registry for all Pipecat services and their configurations.

    This class contains only DATA - service definitions, import mappings,
    and feature configurations. All logic for querying and working with
    services has been moved to ServiceLoader for better separation of concerns.

    For operations like:
    - Finding services: use ServiceLoader.get_service_by_value()
    - Getting imports: use ServiceLoader.get_imports_for_services()
    - Extracting extras: use ServiceLoader.extract_extras_for_services()
    """

    # Service configs from separate module for better maintainability
    SERVICE_CONFIGS = SERVICE_CONFIGS
    SETTING_DEFAULTS = SETTING_DEFAULTS

    # Auto-generated imports from separate module (DO NOT EDIT - regenerate with update_imports.py)
    IMPORTS = IMPORTS
    FEATURE_IMPORTS = FEATURE_IMPORTS
    BASE_IMPORTS = BASE_IMPORTS

    # Feature definitions (defined at module level for consistency)
    FEATURE_DEFINITIONS = FEATURE_DEFINITIONS

    # Web/Mobile Transports (WebRTC)
    WEBRTC_TRANSPORTS: list[ServiceDefinition] = [
        ServiceDefinition(
            value="daily",
            label="Daily (WebRTC)",
            package="pipecat-ai[daily]",
            # Bots build transports with create_transport(), which needs no transport
            # imports; only the hand-built Daily flows import Daily classes.
            client_package="@pipecat-ai/daily-transport",
            client_package_version="^1.9.0",
        ),
        ServiceDefinition(
            value="livekit",
            label="LiveKit (WebRTC)",
            package="pipecat-ai[livekit]",
            client_package="@pipecat-ai/livekit-transport",
            client_package_version="^1.2.1",
        ),
        ServiceDefinition(
            value="smallwebrtc",
            label="SmallWebRTC",
            package="pipecat-ai[webrtc]",
            client_package="@pipecat-ai/small-webrtc-transport",
            client_package_version="^1.12.1",
        ),
        ServiceDefinition(
            value="websocket",
            label="WebSocket",
            package="pipecat-ai[websocket]",
            client_package="@pipecat-ai/websocket-transport",
            client_package_version="^1.9.1",
        ),
    ]

    # Web transports that carry video. Video input, video output and avatar
    # services are offered only when one of these is the main transport.
    VIDEO_TRANSPORTS: frozenset[str] = frozenset({"daily", "livekit", "smallwebrtc"})

    # Telephony Transports
    TELEPHONY_TRANSPORTS: list[ServiceDefinition] = [
        ServiceDefinition(
            value="twilio",
            label="Twilio",
            package="pipecat-ai[websocket]",
            # aiohttp and BaseModel are for the get_call_info() / CallInfo
            # personalization helper.
            additional_imports=["import aiohttp", "from pydantic import BaseModel"],
        ),
        ServiceDefinition(
            value="telnyx",
            label="Telnyx",
            package="pipecat-ai[websocket]",
        ),
        ServiceDefinition(
            value="plivo",
            label="Plivo",
            package="pipecat-ai[websocket]",
        ),
        ServiceDefinition(
            value="exotel",
            label="Exotel",
            package="pipecat-ai[websocket]",
        ),
        ServiceDefinition(
            value="daily_pstn_dialin",
            label="Daily PSTN (Dial-in)",
            package="pipecat-ai[daily]",
            # Dial-in uses the unified create_transport path: it arrives as a typed
            # DailyRunnerArguments and create_transport applies the dial-in settings
            # from the request body. DailyDialinRequest is used by the optional dial-in
            # personalization block.
            additional_imports=["from pipecat.runner.types import DailyDialinRequest"],
        ),
        ServiceDefinition(
            value="daily_pstn_dialout",
            label="Daily PSTN (Dial-out)",
            package="pipecat-ai[daily]",
            class_name=["DailyParams", "DailyTransport"],
            additional_imports=[
                "from server_utils import AgentRequest, DialoutSettings",
                "from typing import Any",
            ],
        ),
        ServiceDefinition(
            value="sip_dialin",
            label="SIP (Dial-in)",
            package="pipecat-ai[sip]",
        ),
        ServiceDefinition(
            value="sip_dialout",
            label="SIP (Dial-out)",
            package="pipecat-ai[sip]",
        ),
    ]

    # Speech-to-Text Services
    STT_SERVICES: list[ServiceDefinition] = [
        ServiceDefinition(
            value="assemblyai_stt",
            label="AssemblyAI",
            package="pipecat-ai[assemblyai]",
            class_name=["AssemblyAISTTService"],
            env_prefix="ASSEMBLYAI",
            include_params=["api_key"],
        ),
        ServiceDefinition(
            value="aws_transcribe_stt",
            label="AWS Transcribe",
            package="pipecat-ai[aws]",
            class_name=["AWSTranscribeSTTService"],
            env_prefix="AWS",
            include_params=["aws_access_key_id", "aws_session_token", "region"],
        ),
        ServiceDefinition(
            value="azure_stt",
            label="Azure Speech",
            package="pipecat-ai[azure]",
            class_name=["AzureSTTService"],
            env_prefix="AZURE_SPEECH",
            include_params=["api_key", "region"],
        ),
        ServiceDefinition(
            value="cartesia_stt",
            label="Cartesia",
            package="pipecat-ai[cartesia]",
            class_name=["CartesiaSTTService"],
            env_prefix="CARTESIA",
            include_params=["api_key"],
        ),
        ServiceDefinition(
            value="cartesia_turns_stt",
            label="Cartesia Turns",
            package="pipecat-ai[cartesia]",
            class_name=["CartesiaTurnsSTTService"],
            env_prefix="CARTESIA",
            include_params=["api_key"],
        ),
        ServiceDefinition(
            value="deepgram_stt",
            label="Deepgram",
            package="pipecat-ai[deepgram]",
            class_name=["DeepgramSTTService"],
            env_prefix="DEEPGRAM",
            include_params=["api_key"],
        ),
        ServiceDefinition(
            value="deepgram_flux_stt",
            label="Deepgram Flux",
            package="pipecat-ai[deepgram]",
            class_name=["DeepgramFluxSTTService"],
            env_prefix="DEEPGRAM",
            include_params=["api_key"],
        ),
        ServiceDefinition(
            value="deepgram_flux_sagemaker_stt",
            label="Deepgram Flux SageMaker",
            package="pipecat-ai[deepgram,sagemaker]",
            class_name=["DeepgramFluxSageMakerSTTService"],
            env_prefix="DEEPGRAM_FLUX_SAGEMAKER_STT",
            include_params=["endpoint_name", "region"],
        ),
        ServiceDefinition(
            value="deepgram_sagemaker_stt",
            label="Deepgram SageMaker",
            package="pipecat-ai[deepgram,sagemaker]",
            class_name=["DeepgramSageMakerSTTService"],
            env_prefix="DEEPGRAM_SAGEMAKER_STT",
            include_params=["endpoint_name", "region"],
        ),
        ServiceDefinition(
            value="elevenlabs_stt",
            label="ElevenLabs",
            package="pipecat-ai[elevenlabs]",
            class_name=["ElevenLabsSTTService"],
            env_prefix="ELEVENLABS",
            include_params=["api_key"],
        ),
        ServiceDefinition(
            value="elevenlabs_realtime_stt",
            label="ElevenLabs Realtime",
            package="pipecat-ai[elevenlabs]",
            class_name=["ElevenLabsRealtimeSTTService"],
            env_prefix="ELEVENLABS",
            include_params=["api_key"],
        ),
        ServiceDefinition(
            value="fal_stt",
            label="Fal (Wizper)",
            package="pipecat-ai[fal]",
            class_name=["FalSTTService"],
            env_prefix="FAL",
            include_params=["api_key"],
        ),
        ServiceDefinition(
            value="funasr_stt",
            label="FunASR (Local)",
            package="pipecat-ai[funasr]",
            class_name=["FunASRSTTService"],
            env_prefix="FUNASR",
        ),
        ServiceDefinition(
            value="gemini_stt",
            label="Gemini Transcribe Live",
            package="pipecat-ai[google]",
            class_name=["GeminiSTTService"],
            env_prefix="GOOGLE",
            include_params=["api_key"],
        ),
        ServiceDefinition(
            value="gladia_stt",
            label="Gladia",
            package="pipecat-ai[gladia]",
            class_name=["GladiaSTTService"],
            env_prefix="GLADIA",
            include_params=["api_key", "url"],
        ),
        ServiceDefinition(
            value="google_stt",
            label="Google Speech-to-Text",
            package="pipecat-ai[google]",
            class_name=["GoogleSTTService"],
            env_prefix="GOOGLE",
            include_params=["credentials"],
        ),
        ServiceDefinition(
            value="gradium_stt",
            label="Gradium",
            package="pipecat-ai[gradium]",
            class_name=["GradiumSTTService"],
            env_prefix="GRADIUM",
            include_params=["api_key"],
        ),
        ServiceDefinition(
            value="groq_stt",
            label="Groq (Whisper)",
            package="pipecat-ai[groq]",
            class_name=["GroqSTTService"],
            env_prefix="GROQ",
            include_params=["api_key"],
        ),
        ServiceDefinition(
            value="inworld_stt",
            label="Inworld",
            package="pipecat-ai[inworld]",
            class_name=["InworldSTTService"],
            env_prefix="INWORLD",
            include_params=["api_key"],
        ),
        ServiceDefinition(
            value="meta_stt",
            label="Meta",
            package="pipecat-ai[meta]",
            class_name=["MetaSTTService"],
            env_prefix="META",
            include_params=["api_key"],
        ),
        ServiceDefinition(
            value="mistral_stt",
            label="Mistral",
            package="pipecat-ai[mistral]",
            class_name=["MistralSTTService"],
            env_prefix="MISTRAL",
            include_params=["api_key"],
        ),
        ServiceDefinition(
            value="nvidia_stt",
            label="NVIDIA",
            package="pipecat-ai[nvidia]",
            class_name=["NvidiaSTTService"],
            env_prefix="NVIDIA",
            include_params=["api_key"],
        ),
        ServiceDefinition(
            value="nvidia_sagemaker_stt",
            label="NVIDIA SageMaker",
            package="pipecat-ai[aws,sagemaker]",
            class_name=["NvidiaSageMakerSTTService"],
            env_prefix="NVIDIA_SAGEMAKER_STT",
            include_params=["endpoint_name", "region"],
        ),
        ServiceDefinition(
            value="openai_stt",
            label="OpenAI (Whisper)",
            package="pipecat-ai[openai]",
            class_name=["OpenAISTTService"],
            env_prefix="OPENAI",
            include_params=["api_key"],
        ),
        ServiceDefinition(
            value="openai_realtime_stt",
            label="OpenAI Realtime",
            package="pipecat-ai[openai]",
            class_name=["OpenAIRealtimeSTTService"],
            env_prefix="OPENAI",
            include_params=["api_key"],
        ),
        ServiceDefinition(
            value="rime_stt",
            label="Rime",
            package="pipecat-ai[rime]",
            class_name=["RimeSTTService"],
            env_prefix="RIME",
            include_params=["api_key"],
        ),
        ServiceDefinition(
            value="sarvam_stt",
            label="Sarvam",
            package="pipecat-ai[sarvam]",
            class_name=["SarvamSTTService"],
            env_prefix="SARVAM",
            include_params=["api_key"],
        ),
        ServiceDefinition(
            value="plivo_stt",
            label="Plivo",
            package="pipecat-ai[plivo]",
            class_name=["PlivoSTTService"],
            env_prefix="PLIVO",
            include_params=["auth_id", "auth_token"],
        ),
        ServiceDefinition(
            value="sarvam_realtime_stt",
            label="Sarvam Realtime",
            package="pipecat-ai[sarvam]",
            class_name=["SarvamRealtimeSTTService"],
            env_prefix="SARVAM",
            include_params=["api_key"],
        ),
        ServiceDefinition(
            value="smallest_stt",
            label="Smallest",
            package="pipecat-ai[smallest]",
            class_name=["SmallestSTTService"],
            env_prefix="SMALLEST",
            include_params=["api_key"],
        ),
        ServiceDefinition(
            value="soniox_stt",
            label="Soniox",
            package="pipecat-ai[soniox]",
            class_name=["SonioxSTTService"],
            env_prefix="SONIOX",
            include_params=["api_key"],
        ),
        ServiceDefinition(
            value="speechmatics_stt",
            label="Speechmatics",
            package="pipecat-ai[speechmatics]",
            class_name=["SpeechmaticsSTTService"],
            env_prefix="SPEECHMATICS",
            include_params=["api_key"],
        ),
        ServiceDefinition(
            value="together_stt",
            label="Together",
            package="pipecat-ai[together]",
            class_name=["TogetherSTTService"],
            env_prefix="TOGETHER",
            include_params=["api_key"],
        ),
        ServiceDefinition(
            value="moonshine_stt",
            label="Moonshine",
            package="pipecat-ai[moonshine]",
            class_name=["MoonshineSTTService"],
            env_prefix="MOONSHINE",
            settings_params=["model"],
        ),
        ServiceDefinition(
            value="whisper_stt",
            label="Whisper (Local)",
            package="pipecat-ai[whisper]",
            class_name=["WhisperSTTService"],
            env_prefix="WHISPER",
            settings_params=["model"],
        ),
        ServiceDefinition(
            value="xai_stt",
            label="XAI",
            package="pipecat-ai[xai]",
            class_name=["XAISTTService"],
            env_prefix="XAI",
            include_params=["api_key"],
        ),
        ServiceDefinition(
            value="zoom_ai_stt",
            label="Zoom AI",
            package="pipecat-ai[zoom-ai]",
            class_name=["ZoomAISTTService"],
            env_prefix="ZOOM_AI",
            include_params=["api_key"],
        ),
    ]

    # Large Language Model Services
    LLM_SERVICES: list[ServiceDefinition] = [
        ServiceDefinition(
            value="anthropic_llm",
            label="Anthropic Claude",
            package="pipecat-ai[anthropic]",
            class_name=["AnthropicLLMService"],
            env_prefix="ANTHROPIC",
            include_params=["api_key"],
            settings_params=["model", "system_instruction"],
        ),
        ServiceDefinition(
            value="aws_bedrock_llm",
            label="AWS Bedrock",
            package="pipecat-ai[aws]",
            class_name=["AWSBedrockLLMService"],
            env_prefix="AWS",
            include_params=["aws_region"],
            settings_params=["model", "system_instruction"],
            manual_config=True,
        ),
        ServiceDefinition(
            value="azure_llm",
            label="Azure OpenAI",
            package="pipecat-ai[azure]",
            class_name=["AzureLLMService"],
            env_prefix="AZURE_CHATGPT",
            include_params=["api_key", "endpoint"],
            settings_params=["model", "system_instruction"],
        ),
        ServiceDefinition(
            value="baseten_llm",
            label="Baseten",
            package="pipecat-ai[baseten]",
            class_name=["BasetenLLMService"],
            env_prefix="BASETEN",
            include_params=["api_key"],
            settings_params=["model", "system_instruction"],
        ),
        ServiceDefinition(
            value="cerebras_llm",
            label="Cerebras",
            package="pipecat-ai[cerebras]",
            class_name=["CerebrasLLMService"],
            env_prefix="CEREBRAS",
            include_params=["api_key"],
            settings_params=["model", "system_instruction"],
        ),
        ServiceDefinition(
            value="crusoe_llm",
            label="Crusoe",
            package="pipecat-ai[crusoe]",
            class_name=["CrusoeLLMService"],
            env_prefix="CRUSOE",
            include_params=["api_key"],
            settings_params=["model", "system_instruction"],
        ),
        ServiceDefinition(
            value="deepgram_llm",
            label="Deepgram",
            package="pipecat-ai[deepgram]",
            class_name=["DeepgramLLMService"],
            env_prefix="DEEPGRAM",
            include_params=["api_key"],
            settings_params=["model", "system_instruction"],
        ),
        ServiceDefinition(
            value="deepseek_llm",
            label="DeepSeek",
            package="pipecat-ai[deepseek]",
            class_name=["DeepSeekLLMService"],
            env_prefix="DEEPSEEK",
            include_params=["api_key"],
            settings_params=["model", "system_instruction"],
        ),
        ServiceDefinition(
            value="fireworks_llm",
            label="Fireworks AI",
            package="pipecat-ai[fireworks]",
            class_name=["FireworksLLMService"],
            env_prefix="FIREWORKS",
            include_params=["api_key"],
            settings_params=["model", "system_instruction"],
        ),
        ServiceDefinition(
            value="google_gemini_llm",
            label="Google Gemini",
            package="pipecat-ai[google]",
            class_name=["GoogleLLMService"],
            env_prefix="GOOGLE",
            include_params=["api_key"],
            settings_params=["model", "system_instruction"],
        ),
        ServiceDefinition(
            value="google_interactions_llm",
            label="Google Gemini Interactions",
            package="pipecat-ai[google]",
            class_name=["GoogleInteractionsLLMService"],
            env_prefix="GOOGLE",
            include_params=["api_key"],
            settings_params=["model", "system_instruction"],
        ),
        ServiceDefinition(
            value="google_interactions_vertex_llm",
            label="Google Vertex AI Interactions",
            package="pipecat-ai[google]",
            class_name=["GoogleInteractionsVertexLLMService"],
            env_prefix="GOOGLE",
            include_params=["credentials", "location", "project_id"],
            settings_params=["model", "system_instruction"],
        ),
        ServiceDefinition(
            value="google_vertex_llm",
            label="Google Vertex AI",
            package="pipecat-ai[google]",
            class_name=["GoogleVertexLLMService"],
            env_prefix="GOOGLE",
            include_params=["credentials", "location", "project_id"],
            settings_params=["model", "system_instruction"],
        ),
        ServiceDefinition(
            value="xai_llm",
            label="Grok",
            package="pipecat-ai[xai]",
            class_name=["GrokLLMService"],
            env_prefix="XAI",
            include_params=["api_key"],
            settings_params=["model", "system_instruction"],
        ),
        ServiceDefinition(
            value="groq_llm",
            label="Groq",
            package="pipecat-ai[groq]",
            class_name=["GroqLLMService"],
            env_prefix="GROQ",
            include_params=["api_key"],
            settings_params=["model", "system_instruction"],
        ),
        ServiceDefinition(
            value="mistral_llm",
            label="Mistral",
            package="pipecat-ai[mistral]",
            class_name=["MistralLLMService"],
            env_prefix="MISTRAL",
            include_params=["api_key"],
            settings_params=["model", "system_instruction"],
        ),
        ServiceDefinition(
            value="modal_llm",
            label="Modal",
            package="pipecat-ai[modal]",
            class_name=["ModalLLMService"],
            env_prefix="MODAL",
            include_params=["api_key"],
            settings_params=["model", "system_instruction"],
            manual_config=True,
        ),
        ServiceDefinition(
            value="nebius_llm",
            label="Nebius",
            package="pipecat-ai[nebius]",
            class_name=["NebiusLLMService"],
            env_prefix="NEBIUS",
            include_params=["api_key"],
            settings_params=["model", "system_instruction"],
        ),
        ServiceDefinition(
            value="novita_llm",
            label="Novita",
            package="pipecat-ai[novita]",
            class_name=["NovitaLLMService"],
            env_prefix="NOVITA",
            include_params=["api_key"],
            settings_params=["model", "system_instruction"],
        ),
        ServiceDefinition(
            value="nvidia_llm",
            label="NVIDIA",
            package="pipecat-ai[nvidia]",
            class_name=["NvidiaLLMService"],
            env_prefix="NVIDIA",
            include_params=["api_key"],
            settings_params=["model", "system_instruction"],
        ),
        ServiceDefinition(
            value="ollama_llm",
            label="Ollama",
            package="pipecat-ai",
            class_name=["OLLamaLLMService"],
            env_prefix="OLLAMA",
            settings_params=["model", "system_instruction"],
        ),
        ServiceDefinition(
            value="openai_llm",
            label="OpenAI",
            package="pipecat-ai[openai]",
            class_name=["OpenAILLMService"],
            env_prefix="OPENAI",
            include_params=["api_key"],
            settings_params=["model", "system_instruction"],
        ),
        ServiceDefinition(
            value="openai_responses_llm",
            label="OpenAI Responses",
            package="pipecat-ai[openai]",
            class_name=["OpenAIResponsesLLMService"],
            env_prefix="OPENAI",
            include_params=["api_key"],
            settings_params=["model", "system_instruction"],
        ),
        ServiceDefinition(
            value="openrouter_llm",
            label="OpenRouter",
            package="pipecat-ai[openrouter]",
            class_name=["OpenRouterLLMService"],
            env_prefix="OPENROUTER",
            include_params=["api_key"],
            settings_params=["model", "system_instruction"],
        ),
        ServiceDefinition(
            value="perplexity_llm",
            label="Perplexity",
            package="pipecat-ai[perplexity]",
            class_name=["PerplexityAgentHttpLLMService"],
            env_prefix="PERPLEXITY",
            include_params=["api_key"],
            settings_params=["model", "system_instruction"],
        ),
        ServiceDefinition(
            value="qwen_llm",
            label="Qwen",
            package="pipecat-ai[qwen]",
            class_name=["QwenLLMService"],
            env_prefix="QWEN",
            include_params=["api_key"],
            settings_params=["model", "system_instruction"],
        ),
        ServiceDefinition(
            value="sambanova_llm",
            label="SambaNova",
            package="pipecat-ai[sambanova]",
            class_name=["SambaNovaLLMService"],
            env_prefix="SAMBANOVA",
            include_params=["api_key"],
            settings_params=["model", "system_instruction"],
        ),
        ServiceDefinition(
            value="sarvam_llm",
            label="Sarvam",
            package="pipecat-ai[sarvam]",
            class_name=["SarvamLLMService"],
            env_prefix="SARVAM",
            include_params=["api_key"],
            settings_params=["model", "system_instruction"],
        ),
        ServiceDefinition(
            value="smallest_llm",
            label="Smallest",
            package="pipecat-ai[smallest]",
            class_name=["SmallestLLMService"],
            env_prefix="SMALLEST",
            include_params=["api_key"],
            settings_params=["model", "system_instruction"],
        ),
        ServiceDefinition(
            value="together_llm",
            label="Together AI",
            package="pipecat-ai[together]",
            class_name=["TogetherLLMService"],
            env_prefix="TOGETHER",
            include_params=["api_key"],
            settings_params=["model", "system_instruction"],
        ),
    ]

    # Text-to-Speech Services
    TTS_SERVICES: list[ServiceDefinition] = [
        ServiceDefinition(
            value="assemblyai_tts",
            label="AssemblyAI",
            package="pipecat-ai[assemblyai]",
            class_name=["AssemblyAITTSService"],
            env_prefix="ASSEMBLYAI",
            include_params=["api_key"],
            settings_params=["voice"],
            param_defaults={"voice": "aai-montgomery"},
        ),
        ServiceDefinition(
            value="asyncai_tts",
            label="Async",
            package="pipecat-ai[asyncai]",
            class_name=["AsyncAITTSService"],
            env_prefix="ASYNCAI",
            include_params=["api_key"],
            settings_params=["voice"],
        ),
        ServiceDefinition(
            value="aws_polly_tts",
            label="AWS Polly",
            package="pipecat-ai[aws]",
            class_name=["AWSPollyTTSService"],
            env_prefix="AWS",
            include_params=["region"],
            settings_params=["voice"],
        ),
        ServiceDefinition(
            value="azure_tts",
            label="Azure TTS",
            package="pipecat-ai[azure]",
            class_name=["AzureTTSService"],
            env_prefix="AZURE_SPEECH",
            include_params=["api_key", "region"],
            settings_params=["voice"],
        ),
        ServiceDefinition(
            value="camb_tts",
            label="Camb",
            package="pipecat-ai[camb]",
            class_name=["CambTTSService"],
            env_prefix="CAMB",
            include_params=["api_key"],
            settings_params=["voice"],
        ),
        ServiceDefinition(
            value="bland_tts",
            label="Bland",
            package="pipecat-ai[bland]",
            class_name=["BlandTTSService"],
            env_prefix="BLAND",
            include_params=["api_key"],
            settings_params=["voice"],
        ),
        ServiceDefinition(
            value="cartesia_tts",
            label="Cartesia",
            package="pipecat-ai[cartesia]",
            class_name=["CartesiaTTSService"],
            env_prefix="CARTESIA",
            include_params=["api_key"],
            settings_params=["voice"],
            param_defaults={"voice": "86e30c1d-714b-4074-a1f2-1cb6b552fb49"},
        ),
        ServiceDefinition(
            value="deepgram_tts",
            label="Deepgram",
            package="pipecat-ai[deepgram]",
            class_name=["DeepgramTTSService"],
            env_prefix="DEEPGRAM",
            include_params=["api_key"],
            settings_params=["voice"],
        ),
        ServiceDefinition(
            value="deepgram_flux_tts",
            label="Deepgram Flux",
            package="pipecat-ai[deepgram]",
            class_name=["DeepgramFluxTTSService"],
            env_prefix="DEEPGRAM",
            include_params=["api_key"],
            settings_params=["voice"],
        ),
        ServiceDefinition(
            value="deepgram_flux_sagemaker_tts",
            label="Deepgram Flux SageMaker",
            package="pipecat-ai[deepgram,sagemaker]",
            class_name=["DeepgramFluxSageMakerTTSService"],
            env_prefix="DEEPGRAM_FLUX_SAGEMAKER_TTS",
            include_params=["endpoint_name", "region"],
            settings_params=["voice"],
        ),
        ServiceDefinition(
            value="deepgram_sagemaker_tts",
            label="Deepgram SageMaker",
            package="pipecat-ai[deepgram,sagemaker]",
            class_name=["DeepgramSageMakerTTSService"],
            env_prefix="DEEPGRAM_SAGEMAKER_TTS",
            include_params=["endpoint_name", "region"],
            settings_params=["voice"],
        ),
        ServiceDefinition(
            value="elevenlabs_tts",
            label="ElevenLabs",
            package="pipecat-ai[elevenlabs]",
            class_name=["ElevenLabsTTSService"],
            env_prefix="ELEVENLABS",
            include_params=["api_key"],
            settings_params=["voice"],
        ),
        ServiceDefinition(
            value="elevenlabs_dialogue_tts",
            label="ElevenLabs Dialogue (v3)",
            package="pipecat-ai[elevenlabs]",
            class_name=["ElevenLabsDialogueTTSService"],
            env_prefix="ELEVENLABS",
            include_params=["api_key"],
            settings_params=["voice"],
        ),
        ServiceDefinition(
            value="fish_tts",
            label="Fish",
            package="pipecat-ai[fish]",
            class_name=["FishAudioTTSService"],
            env_prefix="FISH",
            include_params=["api_key"],
            settings_params=["voice"],
        ),
        ServiceDefinition(
            value="gemini_tts",
            label="Gemini TTS",
            package="pipecat-ai[google]",
            class_name=["GeminiTTSService"],
            env_prefix="GOOGLE",
            include_params=["credentials"],
            settings_params=["voice"],
        ),
        ServiceDefinition(
            value="google_tts",
            label="Google TTS",
            package="pipecat-ai[google]",
            class_name=["GoogleTTSService"],
            env_prefix="GOOGLE",
            include_params=["credentials"],
            settings_params=["voice"],
        ),
        ServiceDefinition(
            value="gradium_tts",
            label="Gradium TTS",
            package="pipecat-ai[gradium]",
            class_name=["GradiumTTSService"],
            env_prefix="GRADIUM",
            include_params=["api_key"],
            settings_params=["voice"],
        ),
        ServiceDefinition(
            value="groq_tts",
            label="Groq TTS",
            package="pipecat-ai[groq]",
            class_name=["GroqTTSService"],
            env_prefix="GROQ",
            include_params=["api_key"],
            settings_params=["voice"],
        ),
        ServiceDefinition(
            value="heygen_tts",
            label="HeyGen TTS",
            package="pipecat-ai",
            class_name=["HeyGenTTSService"],
            env_prefix="HEYGEN",
            include_params=["api_key"],
            settings_params=["voice"],
        ),
        ServiceDefinition(
            value="inworld_tts",
            label="Inworld",
            package="pipecat-ai",
            class_name=["InworldTTSService"],
            env_prefix="INWORLD",
            include_params=["api_key"],
            settings_params=["voice"],
        ),
        ServiceDefinition(
            value="kokoro_tts",
            label="Kokoro",
            package="pipecat-ai[kokoro]",
            class_name=["KokoroTTSService"],
            env_prefix="KOKORO",
            settings_params=["voice"],
        ),
        ServiceDefinition(
            value="minimax_tts",
            label="MiniMax",
            package="pipecat-ai",
            class_name=["MiniMaxHttpTTSService"],
            env_prefix="MINIMAX",
            include_params=["api_key", "group_id"],
            settings_params=["voice"],
        ),
        ServiceDefinition(
            value="mistral_tts",
            label="Mistral",
            package="pipecat-ai[mistral]",
            class_name=["MistralTTSService"],
            env_prefix="MISTRAL",
            include_params=["api_key"],
            settings_params=["voice"],
        ),
        ServiceDefinition(
            value="neuphonic_tts",
            label="Neuphonic",
            package="pipecat-ai[neuphonic]",
            class_name=["NeuphonicTTSService"],
            env_prefix="NEUPHONIC",
            include_params=["api_key"],
            settings_params=["voice"],
        ),
        ServiceDefinition(
            value="nvidia_tts",
            label="NVIDIA",
            package="pipecat-ai[nvidia]",
            class_name=["NvidiaTTSService"],
            env_prefix="NVIDIA",
            include_params=["api_key"],
            settings_params=["voice"],
        ),
        ServiceDefinition(
            value="nvidia_sagemaker_tts",
            label="NVIDIA SageMaker",
            package="pipecat-ai[aws,sagemaker]",
            class_name=["NvidiaSageMakerTTSService"],
            env_prefix="NVIDIA_SAGEMAKER_TTS",
            include_params=["endpoint_name", "region"],
            settings_params=["voice"],
        ),
        ServiceDefinition(
            value="openai_tts",
            label="OpenAI TTS",
            package="pipecat-ai[openai]",
            class_name=["OpenAIRealtimeTTSService"],
            env_prefix="OPENAI",
            include_params=["api_key"],
            settings_params=["voice"],
        ),
        ServiceDefinition(
            value="piper_tts",
            label="Piper",
            package="pipecat-ai[piper]",
            class_name=["PiperTTSService"],
            env_prefix="PIPER",
            settings_params=["voice"],
        ),
        ServiceDefinition(
            value="plivo_tts",
            label="Plivo",
            package="pipecat-ai[plivo]",
            class_name=["PlivoTTSService"],
            env_prefix="PLIVO",
            include_params=["auth_id", "auth_token"],
            settings_params=["voice"],
        ),
        ServiceDefinition(
            value="pockettts_tts",
            label="Pocket TTS",
            package="pipecat-ai[pocket-tts]",
            class_name=["PocketTTSService"],
            env_prefix="POCKET_TTS",
            settings_params=["voice"],
        ),
        ServiceDefinition(
            value="resemble_tts",
            label="Resemble",
            package="pipecat-ai[resembleai]",
            class_name=["ResembleAITTSService"],
            env_prefix="RESEMBLE",
            include_params=["api_key"],
            settings_params=["voice"],
        ),
        ServiceDefinition(
            value="rime_tts",
            label="Rime",
            package="pipecat-ai[rime]",
            class_name=["RimeTTSService"],
            env_prefix="RIME",
            include_params=["api_key"],
            settings_params=["voice"],
        ),
        ServiceDefinition(
            value="rime_v1_tts",
            label="Rime (WebSocket v1)",
            package="pipecat-ai[rime]",
            class_name=["RimeV1TTSService"],
            env_prefix="RIME",
            include_params=["api_key"],
            settings_params=["model", "voice"],
            param_defaults={"model": "coda"},
        ),
        ServiceDefinition(
            value="sarvam_tts",
            label="Sarvam",
            package="pipecat-ai",
            class_name=["SarvamTTSService"],
            env_prefix="SARVAM",
            include_params=["api_key"],
            settings_params=["voice"],
        ),
        ServiceDefinition(
            value="smallest_tts",
            label="Smallest",
            package="pipecat-ai[smallest]",
            class_name=["SmallestTTSService"],
            env_prefix="SMALLEST",
            include_params=["api_key"],
            settings_params=["voice"],
            # The service picks its default voice by model.
            param_defaults={"voice": "meher"},
        ),
        ServiceDefinition(
            value="soniox_tts",
            label="Soniox",
            package="pipecat-ai[soniox]",
            class_name=["SonioxTTSService"],
            env_prefix="SONIOX",
            include_params=["api_key"],
            settings_params=["voice"],
        ),
        ServiceDefinition(
            value="speechmatics_tts",
            label="Speechmatics",
            package="pipecat-ai[speechmatics]",
            class_name=["SpeechmaticsTTSService"],
            env_prefix="SPEECHMATICS",
            include_params=["api_key"],
            settings_params=["voice"],
        ),
        ServiceDefinition(
            value="speechify_tts",
            label="Speechify",
            package="pipecat-ai",
            class_name=["SpeechifyHttpTTSService"],
            env_prefix="SPEECHIFY",
            include_params=["api_key"],
            settings_params=["voice"],
        ),
        ServiceDefinition(
            value="together_tts",
            label="Together",
            package="pipecat-ai[together]",
            class_name=["TogetherTTSService"],
            env_prefix="TOGETHER",
            include_params=["api_key"],
            settings_params=["voice"],
        ),
        ServiceDefinition(
            value="xai_tts",
            label="XAI",
            package="pipecat-ai[xai]",
            class_name=["XAITTSService"],
            env_prefix="XAI",
            include_params=["api_key"],
            settings_params=["voice"],
        ),
        ServiceDefinition(
            value="zoom_ai_tts",
            label="Zoom AI",
            package="pipecat-ai[zoom-ai]",
            class_name=["ZoomAIHttpTTSService"],
            env_prefix="ZOOM_AI",
            include_params=["api_key"],
            settings_params=["voice"],
        ),
    ]

    # Realtime (Speech-to-Speech) Services
    REALTIME_SERVICES: list[ServiceDefinition] = [
        ServiceDefinition(
            value="aws_nova_realtime",
            label="AWS Nova Sonic",
            package="pipecat-ai[aws-nova-sonic]",
            class_name=["AWSNovaSonicLLMService"],
            env_prefix="AWS",
            include_params=[],
            manual_config=True,
        ),
        ServiceDefinition(
            value="azure_realtime",
            label="Azure Realtime",
            package="pipecat-ai[azure]",
            class_name=["AzureRealtimeLLMService"],
            env_prefix="AZURE",
            include_params=[],
            manual_config=True,
            additional_imports=[
                "from pipecat.services.openai.realtime.events import SessionProperties, AudioConfiguration, AudioInput, InputAudioTranscription"
            ],
        ),
        ServiceDefinition(
            value="azure_voice_live",
            label="Azure Voice Live",
            package="pipecat-ai[azure]",
            class_name=["AzureVoiceLiveLLMService"],
            env_prefix="AZURE",
            include_params=[],
            manual_config=True,
            additional_imports=[
                "from pipecat.services.azure.voice_live.events import AzureStandardVoice, InputAudioTranscription, SessionProperties, TurnDetection"
            ],
        ),
        ServiceDefinition(
            value="gemini_live_realtime",
            label="Gemini Live",
            package="pipecat-ai[google]",
            class_name=["GeminiLiveLLMService"],
            env_prefix="GOOGLE",
            include_params=[],
            manual_config=True,
        ),
        ServiceDefinition(
            value="gemini_vertex_live_realtime",
            label="Gemini Vertex Live",
            package="pipecat-ai[google]",
            class_name=["GeminiLiveVertexLLMService"],
            env_prefix="GOOGLE_VERTEX",
            include_params=[],
            manual_config=True,
        ),
        ServiceDefinition(
            value="inworld_realtime",
            label="Inworld Realtime",
            package="pipecat-ai",
            class_name=["InworldRealtimeLLMService"],
            env_prefix="INWORLD",
            include_params=["api_key"],
            manual_config=True,
        ),
        ServiceDefinition(
            value="meta_realtime",
            label="Meta Muse Realtime Voice",
            package="pipecat-ai[meta]",
            class_name=["MetaRealtimeLLMService"],
            env_prefix="META",
            include_params=["api_key"],
            manual_config=True,
        ),
        ServiceDefinition(
            value="xai_realtime",
            label="Grok Realtime",
            package="pipecat-ai[xai]",
            class_name=["GrokRealtimeLLMService", "SessionProperties"],
            env_prefix="XAI",
            include_params=[],
            manual_config=True,
            # The default voice lives on SessionProperties, which several services define.
            param_defaults={"voice": "eve"},
        ),
        ServiceDefinition(
            value="openai_realtime",
            label="OpenAI Realtime",
            package="pipecat-ai[openai]",
            class_name=[
                "OpenAIRealtimeLLMService",
                "SessionProperties",
                "AudioConfiguration",
                "AudioInput",
                "InputAudioTranscription",
                "SemanticTurnDetection",
                "InputAudioNoiseReduction",
            ],
            env_prefix="OPENAI",
            include_params=[],
            manual_config=True,
        ),
        ServiceDefinition(
            value="openai_live_realtime",
            label="OpenAI Live",
            package="pipecat-ai[openai]",
            class_name=["OpenAILiveLLMService"],
            env_prefix="OPENAI",
            include_params=["api_key"],
            manual_config=True,
        ),
        ServiceDefinition(
            value="rime_realtime",
            label="Rime Realtime",
            package="pipecat-ai[rime]",
            class_name=["RimeRealtimeLLMService"],
            env_prefix="RIME",
            include_params=[],
            manual_config=True,
        ),
        ServiceDefinition(
            value="soniox_omnio_realtime",
            label="Soniox Omnio",
            package="pipecat-ai[soniox]",
            class_name=["SonioxOmnioLLMService"],
            env_prefix="SONIOX",
            include_params=[],
            manual_config=True,
        ),
        ServiceDefinition(
            value="zoom_ai_realtime",
            label="Zoom AI Voice Agent",
            package="pipecat-ai[zoom-ai]",
            class_name=["ZoomAIRealtimeLLMService"],
            env_prefix="ZOOM_AI",
            include_params=[],
            manual_config=True,
        ),
        ServiceDefinition(
            value="ultravox",
            label="Ultravox",
            package="pipecat-ai[ultravox]",
            class_name=["UltravoxRealtimeLLMService", "OneShotInputParams"],
            env_prefix="ULTRAVOX",
            include_params=["api_key"],
            manual_config=True,
            additional_imports=[
                "import datetime",
            ],
        ),
    ]

    # Video Services (Avatars)
    VIDEO_SERVICES: list[ServiceDefinition] = [
        ServiceDefinition(
            value="heygen_video",
            label="HeyGen",
            package="pipecat-ai[heygen]",
            class_name=["HeyGenVideoService"],
            env_prefix="HEYGEN",
            include_params=["api_key"],
            manual_config=True,
            additional_imports=[
                "from pipecat.services.heygen.api_liveavatar import LiveAvatarNewSessionRequest",
                "from pipecat.services.heygen.client import ServiceType",
            ],
        ),
        ServiceDefinition(
            value="tavus_video",
            label="Tavus",
            package="pipecat-ai[tavus]",
            class_name=["TavusVideoService"],
            env_prefix="TAVUS",
            include_params=["api_key", "replica_id"],
        ),
        ServiceDefinition(
            value="simli_video",
            label="Simli",
            package="pipecat-ai[simli]",
            class_name=["SimliVideoService"],
            env_prefix="SIMLI",
            include_params=["api_key", "face_id"],
        ),
        ServiceDefinition(
            value="icosia_video",
            label="ICOSIA",
            package="pipecat-ai[icosia]",
            class_name=["IcosiaVideoService"],
            env_prefix="ICOSIA",
            include_params=["api_key", "avatar_id"],
            additional_imports=[
                "from pipecat.services.icosia.api import IcosiaLiveKitConfig, IcosiaSessionParams",
            ],
        ),
    ]


# Manual service configurations for services that require custom initialization
# These services have complex initialization logic that cannot be auto-generated
# (e.g., nested InputParams, SessionProperties, or other special requirements)
MANUAL_SERVICE_CONFIGS = {
    "nvidia_sagemaker_stt": (
        "NvidiaSageMakerSTTService(\n"
        '    endpoint_name=os.getenv("NVIDIA_SAGEMAKER_STT_ENDPOINT_NAME"),\n'
        '    region=os.getenv("AWS_REGION")\n'
        ")"
    ),
    "nvidia_sagemaker_tts": (
        "NvidiaSageMakerTTSService(\n"
        '    endpoint_name=os.getenv("NVIDIA_SAGEMAKER_TTS_ENDPOINT_NAME"),\n'
        '    region=os.getenv("AWS_REGION"),\n'
        "    settings=NvidiaSageMakerTTSService.Settings(\n"
        '        voice=os.getenv("NVIDIA_SAGEMAKER_TTS_VOICE_ID"),\n'
        "    ),\n"
        ")"
    ),
    "aws_bedrock_llm": (
        "AWSBedrockLLMService(\n"
        '    aws_region=os.getenv("AWS_REGION"),\n'
        "    settings=AWSBedrockLLMService.Settings(\n"
        '        model=os.getenv("AWS_BEDROCK_MODEL"),\n'
        f'        system_instruction="{DEFAULT_SYSTEM_INSTRUCTION}",\n'
        "    ),\n"
        ")"
    ),
    "modal_llm": (
        "ModalLLMService(\n"
        '    api_key=os.getenv("MODAL_PROXY_TOKEN"),\n'
        "    settings=ModalLLMService.Settings(\n"
        '        model=os.getenv("MODAL_MODEL"),\n'
        f'        system_instruction="{DEFAULT_SYSTEM_INSTRUCTION}",\n'
        "    ),\n"
        ")"
    ),
    "azure_realtime": (
        "session_properties = SessionProperties(\n"
        "    audio=AudioConfiguration(\n"
        "        input=AudioInput(\n"
        '            transcription=InputAudioTranscription(model="whisper-1"),\n'
        "        )\n"
        "    ),\n"
        ")\n"
        "\n"
        "llm = AzureRealtimeLLMService(\n"
        '    api_key=os.getenv("AZURE_REALTIME_API_KEY"),\n'
        '    base_url=os.getenv("AZURE_REALTIME_BASE_URL"),\n'
        "    settings=AzureRealtimeLLMService.Settings(\n"
        "        session_properties=session_properties,\n"
        f'        system_instruction="{DEFAULT_SYSTEM_INSTRUCTION}",\n'
        "    ),\n"
        ")"
    ),
    "azure_voice_live": (
        "session_properties = SessionProperties(\n"
        '    voice=AzureStandardVoice(name="en-US-Ava:DragonHDLatestNeural"),\n'
        '    turn_detection=TurnDetection(type="azure_semantic_vad"),\n'
        '    input_audio_transcription=InputAudioTranscription(model="azure-speech"),\n'
        ")\n"
        "\n"
        "llm = AzureVoiceLiveLLMService(\n"
        '    api_key=os.getenv("AZURE_VOICE_LIVE_API_KEY"),\n'
        '    endpoint=os.getenv("AZURE_VOICE_LIVE_ENDPOINT"),\n'
        "    settings=AzureVoiceLiveLLMService.Settings(\n"
        '        model="gpt-4o-mini",\n'
        "        session_properties=session_properties,\n"
        f'        system_instruction="{DEFAULT_SYSTEM_INSTRUCTION}",\n'
        "    ),\n"
        ")"
    ),
    "openai_realtime": (
        "session_properties = SessionProperties(\n"
        "    audio=AudioConfiguration(\n"
        "        input=AudioInput(\n"
        "            transcription=InputAudioTranscription(),\n"
        "            turn_detection=SemanticTurnDetection(),\n"
        '            noise_reduction=InputAudioNoiseReduction(type="near_field"),\n'
        "        )\n"
        "    ),\n"
        ")\n"
        "\n"
        "llm = OpenAIRealtimeLLMService(\n"
        '    api_key=os.getenv("OPENAI_API_KEY"),\n'
        "    settings=OpenAIRealtimeLLMService.Settings(\n"
        "        session_properties=session_properties,\n"
        f'        system_instruction="{DEFAULT_SYSTEM_INSTRUCTION}",\n'
        "    ),\n"
        ")"
    ),
    "inworld_realtime": (
        "llm = InworldRealtimeLLMService(\n"
        '    api_key=os.getenv("INWORLD_API_KEY"),\n'
        '    llm_model=os.getenv("INWORLD_MODEL"),\n'
        '    voice=os.getenv("INWORLD_VOICE_ID"),\n'
        "    settings=InworldRealtimeLLMService.Settings(\n"
        f'        system_instruction="{DEFAULT_SYSTEM_INSTRUCTION}",\n'
        "    ),\n"
        ")"
    ),
    "meta_realtime": (
        "llm = MetaRealtimeLLMService(\n"
        '    api_key=os.getenv("META_API_KEY"),\n'
        "    settings=MetaRealtimeLLMService.Settings(\n"
        f'        system_instruction="{DEFAULT_SYSTEM_INSTRUCTION}",\n'
        "    ),\n"
        ")"
    ),
    "openai_live_realtime": (
        "llm = OpenAILiveLLMService(\n"
        '    api_key=os.getenv("OPENAI_API_KEY"),\n'
        "    settings=OpenAILiveLLMService.Settings(\n"
        f'        system_instruction="{DEFAULT_SYSTEM_INSTRUCTION}",\n'
        "    ),\n"
        ")"
    ),
    "rime_realtime": (
        "# The Rime SDK reads RIME_API_KEY from the environment.\n"
        "llm = RimeRealtimeLLMService(\n"
        "    settings=RimeRealtimeLLMService.Settings(\n"
        f'        system_instruction="{DEFAULT_SYSTEM_INSTRUCTION}",\n'
        "    ),\n"
        ")"
    ),
    "soniox_omnio_realtime": (
        "llm = SonioxOmnioLLMService(\n"
        '    api_key=os.getenv("SONIOX_API_KEY"),\n'
        "    settings=SonioxOmnioLLMService.Settings(\n"
        f'        system_instruction="{DEFAULT_SYSTEM_INSTRUCTION}",\n'
        "    ),\n"
        ")"
    ),
    "zoom_ai_realtime": (
        "llm = ZoomAIRealtimeLLMService(\n"
        '    api_key=os.getenv("ZOOM_AI_API_KEY"),\n'
        "    settings=ZoomAIRealtimeLLMService.Settings(\n"
        f'        system_instruction="{DEFAULT_SYSTEM_INSTRUCTION}",\n'
        "    ),\n"
        ")"
    ),
    "gemini_live_realtime": (
        "llm = GeminiLiveLLMService(\n"
        '    api_key=os.getenv("GOOGLE_API_KEY"),\n'
        "    settings=GeminiLiveLLMService.Settings(\n"
        '        model=os.getenv("GOOGLE_MODEL"),\n'
        '        voice=os.getenv("GOOGLE_VOICE_ID"),\n'
        f'        system_instruction="{DEFAULT_SYSTEM_INSTRUCTION}",\n'
        "    ),\n"
        ")"
    ),
    "gemini_vertex_live_realtime": (
        "llm = GeminiLiveVertexLLMService(\n"
        '        credentials=os.getenv("GOOGLE_APPLICATION_CREDENTIALS"),\n'
        '        project_id=os.getenv("GOOGLE_PROJECT_ID"),\n'
        '        location=os.getenv("GOOGLE_LOCATION"),\n'
        "        settings=GeminiLiveVertexLLMService.Settings(\n"
        '            model=os.getenv("GOOGLE_MODEL"),\n'
        '            voice=os.getenv("GOOGLE_VOICE_ID"),\n'
        f'            system_instruction="{DEFAULT_SYSTEM_INSTRUCTION}",\n'
        "        ),\n"
        ")"
    ),
    "xai_realtime": (
        "session_properties = SessionProperties(\n"
        '    voice=os.getenv("XAI_VOICE_ID"),\n'
        ")\n"
        "\n"
        "llm = GrokRealtimeLLMService(\n"
        '    api_key=os.getenv("XAI_API_KEY"),\n'
        "    settings=GrokRealtimeLLMService.Settings(\n"
        "        session_properties=session_properties,\n"
        f'        system_instruction="{DEFAULT_SYSTEM_INSTRUCTION}",\n'
        "    ),\n"
        ")"
    ),
    "aws_nova_realtime": (
        "llm = AWSNovaSonicLLMService(\n"
        '    secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),\n'
        '    access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),\n'
        '    region=os.getenv("AWS_REGION"),\n'
        '    session_token=os.getenv("AWS_SESSION_TOKEN"),\n'
        "    settings=AWSNovaSonicLLMService.Settings(\n"
        '        voice=os.getenv("AWS_VOICE_ID"),\n'
        f'        system_instruction="{DEFAULT_SYSTEM_INSTRUCTION}",\n'
        "    ),\n"
        ")"
    ),
    "heygen_video": (
        "HeyGenVideoService(\n"
        '    api_key=os.getenv("HEYGEN_API_KEY"),\n'
        "    service_type=ServiceType.LIVE_AVATAR,\n"
        "    session=session,\n"
        "    session_request=LiveAvatarNewSessionRequest(\n"
        '        avatar_id=os.getenv("HEYGEN_AVATAR_ID"),\n'
        "    ),\n"
        ")"
    ),
    "icosia_video": (
        "IcosiaVideoService(\n"
        '    api_key=os.getenv("ICOSIA_API_KEY"),\n'
        "    session=session,\n"
        "    session_params=IcosiaSessionParams(\n"
        '        avatar_id=os.getenv("ICOSIA_AVATAR_ID"),\n'
        "        livekit_config=IcosiaLiveKitConfig(\n"
        '            url=os.getenv("LIVEKIT_URL"),\n'
        '            room_name=os.getenv("LIVEKIT_ROOM_NAME", "icosia-avatar"),\n'
        '            api_key=os.getenv("LIVEKIT_API_KEY"),\n'
        '            api_secret=os.getenv("LIVEKIT_API_SECRET"),\n'
        "        ),\n"
        "    ),\n"
        ")"
    ),
    "ultravox": (
        "llm =UltravoxRealtimeLLMService(\n"
        "    params=OneShotInputParams(\n"
        '        api_key=os.getenv("ULTRAVOX_API_KEY"),\n'
        '        system_prompt=os.getenv("ULTRAVOX_SYSTEM_PROMPT"),\n'
        "        temperature=0.3,\n"
        "        max_duration=datetime.timedelta(minutes=3),\n"
        "    ),\n"
        ")"
    ),
}
