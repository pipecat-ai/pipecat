#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for Camb.ai TTS in expressive conversation."""

from unittest.mock import patch

import pytest

from pipecat.adapters.tts.base_expression_adapter import BaseExpressionAdapter
from pipecat.adapters.tts.services.camb_adapter import CambExpressionAdapter
from pipecat.expressive.expression import DeliveryScope
from pipecat.expressive.formatter import ExpressionFormatter
from pipecat.frames.frames import LLMFullResponseEndFrame, LLMFullResponseStartFrame, LLMTextFrame
from pipecat.pipeline.worker import PipelineParams
from pipecat.tests.utils import run_test
from pipecat.utils.text.base_text_aggregator import TextType


async def same(words, text_type):
    return words


def formatter() -> ExpressionFormatter:
    return ExpressionFormatter(lambda: CambExpressionAdapter(), owner="tts")


class TestCambExpressionAdapter:
    def test_capabilities(self):
        capabilities = CambExpressionAdapter().capabilities()
        assert not capabilities.allows_free_text_sounds
        assert not capabilities.allows_free_text_delivery
        assert not capabilities.emphasis
        assert capabilities.delivery_scope == DeliveryScope.ANYWHERE
        assert capabilities.sound_name("laugh") == "laughing"
        assert capabilities.sound_name("sigh") == "sighing"
        assert capabilities.delivery_name("warm") == "warm"
        assert capabilities.delivery_name("sympathetic") == "empathetic"
        assert capabilities.delivery_name("flirty") == "flirty"
        assert capabilities.delivery_name("flirtatious") == "flirty"
        # A name the adapter doesn't declare isn't performed.
        assert capabilities.sound_name("beatbox") is None
        assert capabilities.delivery_name("british accent") is None

    def test_a_tag_where_the_delivery_changes(self):
        adapter = CambExpressionAdapter()
        assert adapter.format_text("Hi.", ["happy"], None) == "[happy] Hi."
        assert adapter.format_text("Hi.", ["happy"], ["happy"]) == "Hi."
        assert adapter.format_text("Hi.", ["sad"], ["happy"]) == "[sad] Hi."

    def test_several_deliveries_are_one_comma_separated_tag(self):
        adapter = CambExpressionAdapter()
        # Camb's guide combines deliveries as "[happy, excited] We're going to Paris!".
        assert adapter.format_text("Hi.", ["happy", "excited"], None) == "[happy, excited] Hi."
        assert adapter.format_text("Hi.", ["happy", "excited"], ["happy"]) == (
            "[happy, excited] Hi."
        )

    def test_a_return_to_the_baseline_writes_no_tag(self):
        adapter = CambExpressionAdapter()
        assert adapter.format_text("Bye.", [], ["happy"]) == "Bye."
        assert adapter.format_text("Bye.", [], None) == "Bye."
        assert adapter.format_end(["happy"]) == ""

    def test_sounds_and_pauses(self):
        adapter = CambExpressionAdapter()
        assert adapter.format_sound("laughing") == " [laughing] "
        # The break as Camb's emotional voice control guide writes it, spaced apart.
        assert adapter.format_pause(600) == " <break time='600ms'/> "


@pytest.mark.parametrize(
    "model, adapter",
    [
        ("mars-instruct", CambExpressionAdapter),
        ("mars-flash", BaseExpressionAdapter),
        ("mars-pro", BaseExpressionAdapter),
        # The 8.1 beta models take a different, smaller tag set.
        ("mars-8.1-flash-beta", BaseExpressionAdapter),
    ],
)
def test_expression_adapter_follows_the_model(model, adapter):
    tts = pytest.importorskip("pipecat.services.camb.tts", exc_type=ImportError)
    service = tts.CambTTSService(api_key="key", settings=tts.CambTTSService.Settings(model=model))
    assert type(service.get_expression_adapter()) is adapter


@pytest.mark.asyncio
async def test_a_delivery_is_written_as_camb_tags_it_performs():
    expression = formatter()
    segments = expression.parse("<<warm>> It's [[laugh]] back. [[pause 600]]", whole=True)

    formatted = await expression.format(segments, TextType.SENTENCE, same, lambda w: w)

    assert formatted.text == "[warm] It's [laughing] back. <break time='600ms'/>"


@pytest.mark.asyncio
async def test_sympathetic_is_written_as_the_tag_camb_performs():
    expression = formatter()
    segments = expression.parse("<<sympathetic>> I'm sorry about the wait.", whole=True)

    formatted = await expression.format(segments, TextType.SENTENCE, same, lambda w: w)

    # Camb performs the delivery as "[empathetic]", the name its guide lists.
    assert formatted.text == "[empathetic] I'm sorry about the wait."


@pytest.mark.asyncio
async def test_flirtatious_is_written_as_the_tag_camb_performs():
    expression = formatter()
    segments = expression.parse("<<flirtatious>> Well, aren't you forward.", whole=True)

    formatted = await expression.format(segments, TextType.SENTENCE, same, lambda w: w)

    # Camb's Flirtation ladder names the delivery "[flirty]".
    assert formatted.text == "[flirty] Well, aren't you forward."


@pytest.mark.asyncio
async def test_a_pause_is_clamped_into_the_range_pipecat_offers():
    for written, sent in ((5, 100), (600, 600), (20000, 10000)):
        expression = formatter()
        segments = expression.parse(f"Hi. [[pause {written}]]", whole=True)

        formatted = await expression.format(segments, TextType.SENTENCE, same, lambda w: w)

        assert formatted.text == f"Hi. <break time='{sent}ms'/>"


@pytest.mark.asyncio
async def test_an_unknown_delivery_leaves_the_words_spoken():
    expression = formatter()
    segments = expression.parse("<<british accent>> Hello there.", whole=True)

    formatted = await expression.format(segments, TextType.SENTENCE, same, lambda w: w)

    # The delivery isn't performed, but the words still are.
    assert formatted.text == "Hello there."


class _RecordingCamb:
    """Records each request's parameters, yielding silence."""

    def __init__(self):
        self.payloads: list[dict] = []
        self.text_to_speech = self

    async def tts(self, **kwargs):
        self.payloads.append(kwargs)
        yield b"\x00\x00" * 100


@pytest.mark.asyncio
async def test_the_tags_are_sent_in_the_text_the_vendor_reads():
    tts = pytest.importorskip("pipecat.services.camb.tts", exc_type=ImportError)
    client = _RecordingCamb()
    service = tts.CambTTSService(
        api_key="key", settings=tts.CambTTSService.Settings(model="mars-instruct")
    )
    with patch("pipecat.services.camb.tts.AsyncCambAI", return_value=client):
        await run_test(
            service,
            frames_to_send=[
                LLMFullResponseStartFrame(),
                LLMTextFrame("<<warm>> It's [[laugh]] back."),
                LLMFullResponseEndFrame(),
            ],
            pipeline_params=PipelineParams(enable_expressive_conversation=True),
        )

    # mars-instruct reads the tags in the text, so the service sends them as written.
    assert [p["text"] for p in client.payloads] == ["[warm] It's [laughing] back."]
