#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Gradium Text-to-Speech services."""

from pipecat.services.gradium.tts.multi_speaker import (
    GradiumMultiSpeakerTTSService,
    GradiumMultiSpeakerTTSSettings,
)
from pipecat.services.gradium.tts.single import GradiumTTSService, GradiumTTSSettings

__all__ = [
    "GradiumMultiSpeakerTTSService",
    "GradiumMultiSpeakerTTSSettings",
    "GradiumTTSService",
    "GradiumTTSSettings",
]
