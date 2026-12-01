#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Gradium Text-to-Speech services."""

from pipecat.services.gradium.tts.common import GradiumTTSJsonConfig
from pipecat.services.gradium.tts.multi import GradiumMultiTTSService, GradiumMultiTTSSettings
from pipecat.services.gradium.tts.single import GradiumTTSService, GradiumTTSSettings

__all__ = [
    "GradiumMultiTTSService",
    "GradiumMultiTTSSettings",
    "GradiumTTSJsonConfig",
    "GradiumTTSService",
    "GradiumTTSSettings",
]
