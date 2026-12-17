#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for Gradium's multi-speaker TTS in expressive conversation."""

import pytest

from pipecat.adapters.tts.services.gradium_adapter import GradiumExpressionAdapter
from pipecat.expressive.expression import DeliveryScope
from pipecat.expressive.formatter import ExpressionFormatter
from pipecat.services.gradium.tts import GradiumMultiSpeakerTTSService
from pipecat.services.gradium.tts.common import _GradiumRequest
from pipecat.utils.text.base_text_aggregator import TextType


async def same(words, text_type):
    return words


async def sent(text: str) -> str:
    """The request for ``text``, as the service sends it to Gradium."""
    formatter = ExpressionFormatter(lambda: GradiumExpressionAdapter(), owner="tts")
    request = await formatter.format(formatter.parse(text), TextType.SENTENCE, same, lambda t: t)
    return request.text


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


@pytest.mark.asyncio
async def test_the_service_sends_the_request_in_gradium_markup():
    service = GradiumMultiSpeakerTTSService(api_key="key")
    service._requests["ctx"] = _GradiumRequest(voices=2)

    request = await sent("<<amused>> I tried it [[laugh]] ^^twice^^.")
    msgs = service._build_text_msgs(service._prepare_text_for_tts(request), "ctx")

    assert [m["text"] for m in msgs] == ["[amused] I tried it [laughter] **twice**."]


@pytest.mark.asyncio
async def test_emphasis_inside_a_sentence_keeps_the_space_after_it():
    service = GradiumMultiSpeakerTTSService(api_key="key")
    service._requests["ctx"] = _GradiumRequest(voices=2)

    request = await sent("That is ^^very^^ good news.")
    msgs = service._build_text_msgs(service._prepare_text_for_tts(request), "ctx")

    assert [m["text"] for m in msgs] == ["[none] That is **very** good news."]
