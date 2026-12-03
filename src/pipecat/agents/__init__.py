#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Voice agents: pipeline workers that build a voice pipeline with good defaults.

A voice agent takes the services and the transport, builds the pipeline, and
chooses defaults for what it isn't given, logging each choice with its reason.
Anything passed explicitly wins over the defaults. An agent is configured with
sections (:class:`CascadeServices`, :class:`FirstTurn`, :class:`Turns`,
:class:`Features`, :class:`CascadeProcessors`), each grouping what belongs together.
"""

from pipecat.agents.base_cascade_voice_agent import BaseCascadeVoiceAgent
from pipecat.agents.base_voice_agent import BaseVoiceAgent, VoiceAgentDefault
from pipecat.agents.cascade_multi_agent_voice_agent import CascadeMultiAgentVoiceAgent
from pipecat.agents.cascade_voice_agent import CascadeVoiceAgent
from pipecat.agents.config import (
    CascadeProcessors,
    CascadeServices,
    Features,
    FirstTurn,
    Idle,
    Turns,
    Voicemail,
)

__all__ = [
    "BaseCascadeVoiceAgent",
    "BaseVoiceAgent",
    "CascadeMultiAgentVoiceAgent",
    "CascadeVoiceAgent",
    "Features",
    "FirstTurn",
    "Idle",
    "CascadeProcessors",
    "CascadeServices",
    "Turns",
    "VoiceAgentDefault",
    "Voicemail",
]
