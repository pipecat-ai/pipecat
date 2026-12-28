#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Frames carrying Soniox Omnio's application messages through a pipeline.

:class:`~pipecat.services.soniox.omnio.llm.SonioxOmnioLLMService` sends event
and state frames to the interaction in frame order; those that arrive before
the interaction is ready are sent once it is.
"""

from dataclasses import dataclass, field
from typing import Literal

from pipecat.frames.frames import DataFrame, SystemFrame


@dataclass
class SonioxOmnioEventFrame(DataFrame):
    """Frame that tells Omnio about something other than the user's speech.

    Needs ``user_events_enabled`` or ``system_events_enabled`` in the
    service settings, by ``source``. Uninterruptible, so an interruption
    doesn't drop it on its way to the service.

    Parameters:
        content: What happened, such as "The user clicked Checkout."
        source: ``user`` for something the user did, ``system`` for something
            that happened elsewhere.
        allow_interrupting_user: Whether Omnio may respond while the user is
            speaking.
    """

    interruptible: bool = field(default=False, init=False)

    content: str
    source: Literal["user", "system"] = "system"
    allow_interrupting_user: bool = False


@dataclass
class SonioxOmnioStateFrame(DataFrame):
    """Frame that sets one named part of the application state Omnio knows.

    Uninterruptible, so an interruption doesn't drop it on its way to the
    service.

    Parameters:
        state_name: The state's name: 1 to 64 letters, digits, ``_``, ``.`` or ``-``.
        content: Its value, or ``None`` when that part of the application is gone.
    """

    interruptible: bool = field(default=False, init=False)

    state_name: str
    content: str | None


@dataclass
class SonioxOmnioPlaybackFrame(SystemFrame):
    """Frame that reports how much of an Omnio output the listener has heard.

    With ``auto_playback_reports=False``, the app pushes these (e.g. with
    ``worker.queue_frame``) from its real playback, and the service sends them
    as ``position`` reports. Output indexes come from the service's
    ``on_agent_output_start`` handler. Each output needs one report with
    ``done``: until it arrives, Omnio's turn stays open and its next output is
    held back. With ``auto_playback_reports=True`` the
    service reports by itself and ignores these frames.

    Parameters:
        output_index: The output reported on.
        played_secs: Seconds of the output heard, from its start.
        done: Whether the output has played to its end, or playback stopped.
            A ``done`` before Omnio has sent the output's end counts as
            progress only; report ``done`` again once it has ended.
    """

    output_index: int
    played_secs: float
    done: bool = False
