#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Camb.ai expression adapter for Pipecat."""

from pipecat.adapters.tts.base_expression_adapter import BaseExpressionAdapter, delivery_tags
from pipecat.expressive.expression import (
    ExpressionCapabilities,
    ExpressionDelivery,
    ExpressionSound,
    ExpressionTerm,
)

# The inline tags mars-instruct performs that Pipecat has a universal name for, from
# Camb's emotional voice control guide. Its gradation ladders list further shades
# of these that no universal name covers, and a shade that has one is declared here
# and mapped in ``service_vocabulary``.
_DELIVERY = [
    ExpressionTerm(name)
    for name in (
        "affectionate amazed angry annoyed anxious ashamed bored calm confident confused "
        "curious delighted depressed determined disgusted doubtful embarrassed empathetic "
        "excited fearful flirty frustrated grateful guilty happy hesitant ironic melancholic "
        "mocking nervous panicked peaceful playful proud relaxed relieved resigned sad "
        "sarcastic satisfied scared serene shouting skeptical surprised uncertain urgent "
        "warm whispering"
    ).split()
]

# The sound effect tags mars-instruct performs within a sentence.
_SOUNDS = [ExpressionTerm("laughing"), ExpressionTerm("sighing")]


class CambExpressionAdapter(BaseExpressionAdapter):
    """Performs expression tags with Camb.ai's mars-instruct model.

    Part of expressive conversation (alpha). Delivery and sounds are inline tags
    in the text, such as ``[happy]`` or ``[laughing]``, which guide the words after
    them, so a delivery can change anywhere. Several deliveries at once are written
    as one comma-separated tag, ``[happy, excited]``. Its tags are the ones Camb
    documents for ``mars-instruct``. Pauses are ``<break>`` tags. There is no tag
    for the voice's baseline, so a return to it writes none and the delivery before
    it continues to the end of the request. It doesn't stress words.
    """

    def capabilities(self) -> ExpressionCapabilities:
        """Camb's emotion and delivery tags, its two sounds, and pauses."""
        return ExpressionCapabilities(
            sounds=list(_SOUNDS),
            delivery=list(_DELIVERY),
            # Pipecat clamps a requested pause into this range. Camb documents no
            # bounds, so it matches Inworld's, the other service taking <break> tags.
            pause_range_ms=(100, 10000),
            service_vocabulary={
                ExpressionDelivery.FLIRTATIOUS: ["flirty"],
                ExpressionDelivery.SYMPATHETIC: ["empathetic"],
                ExpressionSound.LAUGH: ["laughing"],
                ExpressionSound.SIGH: ["sighing"],
            },
        )

    def format_text(
        self, text: str, delivery: list[str], previous_delivery: list[str] | None
    ) -> str:
        """Prefix one tag where the delivery changes."""
        tags = delivery_tags(delivery, {})
        if tags and tags != delivery_tags(previous_delivery, {}):
            return f"[{', '.join(tags)}] {text}"
        return text

    def format_sound(self, name: str) -> str:
        """Format a sound tag, set apart from the words."""
        return f" [{name}] "

    def format_pause(self, duration_ms: int) -> str:
        """Format a break as Camb's guide writes it, set apart from the words."""
        return f" <break time='{duration_ms}ms'/> "
