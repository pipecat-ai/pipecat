#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""STT service latency defaults.

This module contains P99 time-to-final-segment (TTFS) latency values for STT
services. TTFS measures the time from when speech ends to when the final
transcript is received.

These values are used by turn stop strategies to optimize timing. Each STT
service publishes its latency via STTMetadataFrame at pipeline start.

All built-in values were measured with VADParams.stop_secs=0.2, the recommended
default. If you change stop_secs, re-run the benchmark with your VAD settings
and pass the measured value to your STT service constructor.

To measure latency for your specific deployment (region, network conditions,
self-hosted instances), use the STT benchmark tool:
https://github.com/pipecat-ai/stt-benchmark

Run the TTFS benchmark for your service and configuration, then pass the
measured value to your STT service constructor:

    stt = DeepgramSTTService(api_key="...", ttfs_p99_latency=0.45)

Turn-based STT services (e.g. ``CartesiaTurnsSTTService``) have no meaningful
TTFS metric — the server defines the turn boundary directly, so there is no
separate "speech end → final transcript" interval to measure. Those services
override the ``STTService.supports_ttfs`` property to return False rather than
supplying a constant here.
"""

# Conservative fallback for services without measured values
DEFAULT_TTFS_P99: float = 1.0

# Measured P99 TTFS latency values (in seconds)
ASSEMBLYAI_TTFS_P99: float = 0.42
ASSEMBLYAI_SYNC_TTFS_P99: float = 0.65
AWS_TRANSCRIBE_TTFS_P99: float = 1.90
AZURE_TTFS_P99: float = 1.80
CARTESIA_TTFS_P99: float = 0.81
DEEPGRAM_TTFS_P99: float = 0.35
DEEPGRAM_SAGEMAKER_TTFS_P99: float = 0.35
ELEVENLABS_TTFS_P99: float = 2.01
ELEVENLABS_REALTIME_TTFS_P99: float = 0.41
FAL_TTFS_P99: float = 2.07
GEMINI_TTFS_P99: float = 0.60
GLADIA_TTFS_P99: float = 1.49
GOOGLE_TTFS_P99: float = 1.57
GRADIUM_TTFS_P99: float = 0.62
GROQ_TTFS_P99: float = 1.54
META_TTFS_P99: float = 1.92
MISTRAL_TTFS_P99: float = 1.89
OPENAI_TTFS_P99: float = 2.01
OPENAI_REALTIME_TTFS_P99: float = 1.66
SARVAM_TTFS_P99: float = 1.17
SMALLEST_TTFS_P99: float = 1.59
SONIOX_TTFS_P99: float = 0.35
SPEECHMATICS_TTFS_P99: float = 0.74
XAI_TTFS_P99: float = 2.14
TOGETHER_TTFS_P99: float = 1.00
# Pipecat turn detection mode (vad_force_turn_endpoint=True), default model.
ZOOM_AI_TTFS_P99: float = 0.53

# These services run locally and should be replaced with measured values
DEEPGRAM_FLUX_TTFS_P99: float = 1.00
NVIDIA_TTFS_P99: float = DEFAULT_TTFS_P99
SARVAM_HTTP_TTFS_P99: float = DEFAULT_TTFS_P99
SARVAM_REALTIME_TTFS_P99: float = DEFAULT_TTFS_P99
WHISPER_TTFS_P99: float = DEFAULT_TTFS_P99

# Not yet measured
DEEPGRAM_SEGMENTED_TTFS_P99: float = DEFAULT_TTFS_P99
FISH_TTFS_P99: float = DEFAULT_TTFS_P99
INWORLD_TTFS_P99: float = DEFAULT_TTFS_P99
PLIVO_TTFS_P99: float = DEFAULT_TTFS_P99
RIME_TTFS_P99: float = DEFAULT_TTFS_P99
