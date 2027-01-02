#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Gradium expression adapter for Pipecat."""

import re

from pipecat.adapters.tts.base_expression_adapter import BaseExpressionAdapter, delivery_tags
from pipecat.expressive.expression import (
    EMPHASIS_DELIVERY,
    ExpressionCapabilities,
    ExpressionDelivery,
    ExpressionSound,
    ExpressionTerm,
)

# The emotions Gradium's multi-stream model performs.
_EMOTIONS = [
    "affectionate",
    "afraid",
    "amused",
    "angry",
    "apologetic",
    "assertive",
    "bored",
    "calm",
    "confused",
    "crying",
    "curious",
    "disappointed",
    "disgusted",
    "dramatic",
    "embarrassed",
    "encouraging",
    "envious",
    "excited",
    "flirtatious",
    "frustrated",
    "grateful",
    "guilty",
    "happy",
    "hesitant",
    "laughing",
    "mumbling",
    "nostalgic",
    "playful",
    "proud",
    "relieved",
    "sad",
    "sarcastic",
    "screaming",
    "shouting",
    "singing",
    "soothing",
    "surprised",
    "whispering",
]

# The sounds it speaks in place, in the voice of the line's speaker.
_SOUNDS = ["laughter", "breath", "throatclearing", "lipsmack", "groan"]

# Punctuation after stressed words, kept outside the asterisks.
_TRAILING_PUNCTUATION = re.compile(r"[.,!?;:]+$")


class GradiumExpressionAdapter(BaseExpressionAdapter):
    """Formats expression tags as Gradium multi-stream markup.

    Part of expressive conversation (alpha). A delivery is an emotion tag, such
    as ``[amused]``, written where the delivery changes and at the start of
    each sentence or speaker's part, which Gradium needs, since it starts
    each speaker's turn neutral; ``[none]`` returns to the voice's baseline. Sounds are
    written in place, ``[laughter]``, another speaker's reaction as a
    backchannel, ``[[oh no]]``, stressed words in double asterisks, and pauses
    as ``<break>`` tags.

    Each piece of bracketed markup, and each pair of asterisks, is held in
    ``<...>``, which word tracking passes over, so only spoken words are
    matched against the text sent. ``GradiumMultiSpeakerTTSService`` attaches
    held markup to the word after it for word tracking, and takes the angle
    brackets off before sending.
    """

    def __init__(self, reactions: bool = True):
        """Initialize the adapter.

        Args:
            reactions: Whether another speaker can react, which needs a second voice.
        """
        self._reactions = reactions

    def capabilities(self) -> ExpressionCapabilities:
        """Gradium's emotions and sounds, emphasis, pauses and, with several voices, reactions."""
        return ExpressionCapabilities(
            sounds=[ExpressionTerm(name) for name in _SOUNDS],
            delivery=[ExpressionTerm(name) for name in _EMOTIONS],
            pause_range_ms=(100, 2000),
            emphasis=True,
            reactions=self._reactions,
            service_vocabulary={
                ExpressionSound.LAUGH: ["laughter"],
                ExpressionSound.CLEAR_THROAT: ["throatclearing"],
                ExpressionSound.LIP_SMACK: ["lipsmack"],
                ExpressionDelivery.SCARED: ["afraid"],
                ExpressionDelivery.FEARFUL: ["afraid"],
                ExpressionDelivery.CONFIDENT: ["assertive"],
                ExpressionDelivery.MUTTERING: ["mumbling"],
                ExpressionDelivery.REASSURING: ["soothing"],
            },
        )

    def format_text(
        self, text: str, delivery: list[str], previous_delivery: list[str] | None
    ) -> str:
        """Write the delivery where it changes and where a unit starts, and stress words."""
        if EMPHASIS_DELIVERY in delivery:
            text = _stress(text)
        tags = delivery_tags(delivery, {})
        # A unit states its delivery from its start, the baseline as [none],
        # since Gradium keeps a delivery from one message to the next.
        if tags != delivery_tags(previous_delivery, {}) or previous_delivery is None:
            text = f"{_held(tags or ['none'])} {text.lstrip()}"
        return text

    def format_sound(self, name: str) -> str:
        """Format a sound, set apart from the words around it."""
        return f" {_held([name])} "

    def format_reaction(self, words: str) -> str:
        """Format another speaker's reaction as a backchannel, set apart like a sound."""
        # A backchannel holding a tilde fails the session.
        backchannel = "[" + words.replace("~", "") + "]"
        return f" {_held([backchannel])} "

    def format_pause(self, duration_ms: int) -> str:
        """Format a break, set apart from the words."""
        return f' <break time="{duration_ms / 1000:g}s"/> '


def _held(tags: list[str]) -> str:
    """Gradium tags, each held in ``<...>``."""
    return "".join(f"<[{tag}]>" for tag in tags)


def _stress(text: str) -> str:
    """Wrap words in held double asterisks, their spacing and closing punctuation outside."""
    words = text.strip()
    if not words:
        return text
    punctuation = _TRAILING_PUNCTUATION.search(words)
    closing = punctuation.group(0) if punctuation else ""
    words = words[: len(words) - len(closing)]
    leading = text[: len(text) - len(text.lstrip())]
    trailing = text[len(text.rstrip()) :]
    return f"{leading}<**>{words}<**>{closing}{trailing}"
