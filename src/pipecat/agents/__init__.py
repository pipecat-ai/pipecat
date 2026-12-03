#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Voice agents: a pipeline worker that builds a voice bot with good defaults.

:class:`VoiceAgent` takes the services and the transport, builds the pipeline,
and chooses defaults for what it isn't given, logging each choice with its
reason. It is configured through sections (:class:`CascadeServices`,
:class:`FirstTurn`, :class:`Turns`, :class:`Features`), each grouping what
belongs together, and reports what happens through its events.
"""

from pipecat.agents.config import (
    CascadeServices,
    EndCall,
    Features,
    FirstTurn,
    Idle,
    Recording,
    Transcript,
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
    "Recording",
    "Transcript",
    "TranscriptMessage",
    "Turns",
    "VoiceAgent",
    "VoiceAgentDefault",
    "Voicemail",
]
