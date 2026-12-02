#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Voice agents: pipeline workers that build a voice pipeline with good defaults.

A voice agent takes the services and the transport, builds the pipeline, and
chooses defaults for what it isn't given, logging each choice with its reason.
Anything passed explicitly wins over the defaults.
"""

from pipecat.agents.base_cascade_voice_agent import BaseCascadeVoiceAgent
from pipecat.agents.base_voice_agent import BaseVoiceAgent, VoiceAgentDefault, VoiceAgentProfile
from pipecat.agents.cascade_multi_agent_voice_agent import CascadeMultiAgentVoiceAgent
from pipecat.agents.cascade_voice_agent import CascadeVoiceAgent

__all__ = [
    "BaseCascadeVoiceAgent",
    "BaseVoiceAgent",
    "CascadeMultiAgentVoiceAgent",
    "CascadeVoiceAgent",
    "VoiceAgentDefault",
    "VoiceAgentProfile",
]
