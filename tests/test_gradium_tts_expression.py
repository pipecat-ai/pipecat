#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for Gradium's expression adapter."""

from pipecat.adapters.tts.services.gradium_adapter import GradiumExpressionAdapter
from pipecat.expressive.expression import DeliveryScope


class TestGradiumExpressionAdapter:
    def test_capabilities(self):
        capabilities = GradiumExpressionAdapter().capabilities()
        assert not capabilities.allows_free_text_sounds
        assert not capabilities.allows_free_text_delivery
        assert capabilities.emphasis
        assert capabilities.reactions
        assert capabilities.pause_range_ms == (100, 2000)
        assert capabilities.delivery_scope == DeliveryScope.ANYWHERE
        assert capabilities.sound_name("laugh") == "laughter"
        assert capabilities.sound_name("clear throat") == "throatclearing"
        assert capabilities.delivery_name("amused") == "amused"
        assert capabilities.delivery_name("reassuring") == "soothing"
        # A name Gradium doesn't perform isn't sent.
        assert capabilities.delivery_name("warm") is None

    def test_the_delivery_is_held_where_it_changes_and_where_a_sentence_starts(self):
        adapter = GradiumExpressionAdapter()
        assert adapter.format_text("Hi.", ["amused"], None) == "<[amused]> Hi."
        assert adapter.format_text("Hi.", ["amused"], ["amused"]) == "Hi."
        assert adapter.format_text("Hi.", ["sad"], ["amused"]) == "<[sad]> Hi."
        # Gradium keeps a delivery between messages, so the baseline is stated.
        assert adapter.format_text("Bye.", [], ["amused"]) == "<[none]> Bye."
        assert adapter.format_text("Bye.", [], None) == "<[none]> Bye."
        assert adapter.format_text("Bye.", [], []) == "Bye."

    def test_sounds_pauses_and_emphasis(self):
        adapter = GradiumExpressionAdapter()
        assert adapter.format_sound("laughter") == " <[laughter]> "
        assert adapter.format_pause(800) == ' <break time="0.8s"/> '
        # A backchannel holding a tilde fails Gradium's session.
        assert adapter.format_reaction("oh~ no") == " <[[oh no]]> "
        assert adapter.format_text("really.", ["emphasis"], ["emphasis"]) == "<**>really<**>."
