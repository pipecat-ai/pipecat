#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Voice agents: describe the agent and VoiceAgent builds the pipeline.

:class:`VoiceAgent` takes the transport, the services and the agent's sections
(:class:`FirstTurn`, :class:`Turns`, :class:`Features`), builds the voice
pipeline, and fills in what isn't given with the settings Pipecat recommends,
logging each choice with its reason. It reports what happens through its events.
"""

from pipecat.agents.config import (
    CascadeServices,
    EndCall,
    Features,
    FirstTurn,
    Idle,
    Phone,
    TranscriptMessage,
    Turns,
    Voicemail,
)
from pipecat.agents.voice_agent import VoiceAgent, VoiceAgentDefault

__all__ = [
    "CascadeServices",
    "EndCall",
    "Features",
    "FirstTurn",
    "Idle",
    "Phone",
    "TranscriptMessage",
    "Turns",
    "VoiceAgent",
    "VoiceAgentDefault",
    "Voicemail",
]
