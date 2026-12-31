#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""Sentence language selection from ordered TTS settings in streaming text."""

import pytest

from pipecat.frames.frames import (
    AggregatedTextFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSTextFrame,
    TTSUpdateSettingsFrame,
)
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transcriptions.language import Language
from pipecat.utils.context.aggregated_frame_sequencer import AggregatedFrameSequencer
from pipecat.utils.string import match_endofsentence, resolve_sentence_tokenizer_language
from pipecat.utils.text.base_text_aggregator import TextType
from pipecat.utils.text.simple_text_aggregator import SimpleTextAggregator


def promoted_sentences(frames) -> list[str]:
    """The sentences a streaming sequencer announced among *frames*."""
    return [f.text.strip() for f in frames if type(f) is AggregatedTextFrame]


class RecordingTTS(TTSService):
    """Capture aggregation results without a provider connection."""

    def __init__(self, language=Language.DE, **kwargs):
        super().__init__(settings=TTSSettings(language=language, voice=None, model=None), **kwargs)
        self.sentences = []

    def language_to_service_language(self, language):
        return f"provider-{language.value}"

    async def run_tts(self, text, context_id):
        yield None

    async def _handle_aggregated_text(self, frame: AggregatedTextFrame, *args, **kwargs):
        self.sentences.append((frame.text, self.text_aggregation_language))


@pytest.mark.parametrize(
    ("language", "model"),
    [
        (Language.DE, "de"),
        ("de-DE", "de"),
        ("de_AT", "de"),
        ("pt-BR", "pt"),
        (Language.TR_TR, "tr"),
        ("nb-NO", "nb"),
        ("nn", "nn"),
        ("sl", "sl"),
        ("ml", "ml"),
        ("unknown", "unknown"),
        ("ja", "ja"),
        ("auto", "en"),
        (None, "en"),
    ],
)
def test_language_resolution(language, model):
    assert resolve_sentence_tokenizer_language(language) == model


def test_tts_preserves_language_before_provider_conversion():
    tts = RecordingTTS(language=Language.DE)
    assert tts.settings.language == "provider-de"
    assert tts.text_aggregation_language == "de"


@pytest.mark.asyncio
async def test_streaming_models_are_independent():
    german = SimpleTextAggregator(language="de")
    english = SimpleTextAggregator(language="en")
    assert [a.text async for a in german.aggregate("Das ist bzw. w")] == []
    assert [a.text async for a in english.aggregate("Das ist bzw. w")] == ["Das ist bzw."]
    assert [a.text async for a in german.aggregate("ichtig. Weiter")] == ["Das ist bzw. wichtig."]
    assert match_endofsentence("こんにちは。次", language="ja") == len("こんにちは。")


@pytest.mark.asyncio
async def test_language_update_applies_to_following_text_and_preserves_buffer():
    tts = RecordingTTS()
    frames = [
        LLMFullResponseStartFrame(),
        LLMTextFrame("Das ist bzw."),
        TTSUpdateSettingsFrame(delta=TTSSettings(language=Language.EN)),
        LLMTextFrame(" wichtig."),
        LLMFullResponseEndFrame(),
        LLMFullResponseStartFrame(),
        LLMTextFrame("Das ist bzw. wichtig."),
        LLMFullResponseEndFrame(),
    ]
    await run_test(tts, frames_to_send=frames)
    assert tts.sentences == [
        ("Das ist bzw.", "en"),
        ("wichtig.", "en"),
        ("Das ist bzw.", "en"),
        ("wichtig.", "en"),
    ]


@pytest.mark.asyncio
async def test_unspecified_language_defaults_to_english_and_updates_without_start_frame():
    tts = RecordingTTS(language=None)
    assert tts.text_aggregation_language == "en"
    await run_test(
        tts,
        frames_to_send=[
            LLMTextFrame("Das ist bzw. wichtig."),
            LLMFullResponseEndFrame(),
            TTSUpdateSettingsFrame(delta=TTSSettings(language=Language.DE)),
            LLMTextFrame("Das ist bzw. wichtig."),
            LLMFullResponseEndFrame(),
            TTSUpdateSettingsFrame(delta=TTSSettings(language=None)),
            LLMTextFrame("Das ist bzw. wichtig."),
            LLMFullResponseEndFrame(),
        ],
    )
    assert tts.sentences == [
        ("Das ist bzw.", "en"),
        ("wichtig.", "en"),
        ("Das ist bzw. wichtig.", "de"),
        ("Das ist bzw.", "en"),
        ("wichtig.", "en"),
    ]


@pytest.mark.asyncio
async def test_parallel_channels_use_the_same_language_for_slicing():
    sequencer = AggregatedFrameSequencer(streaming=True)
    text = "Das ist bzw. wichtig. Weiter geht es. N"
    frames = await sequencer.register_spoken(
        AggregatedTextFrame(text, TextType.TOKEN),
        "context",
        text,
        append_to_context=True,
        language="de",
    )
    sentences = ["Das ist bzw. wichtig.", "Weiter geht es."]
    assert promoted_sentences(frames) == sentences
    assert [f.raw_text.strip() for f in frames] == sentences
    # With no words reported, the rest of each sentence's TTS text is emitted.
    spoken = sequencer.force_complete("context", last_word_pts=0)
    assert [f.text for f in spoken if isinstance(f, TTSTextFrame)] == sentences


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tokens", "sentences"),
    [
        (
            ["（「你好。」）下", "一句。", "（「再见。」）", "然后", "走了。", "好"],
            ["（「你好。」）", "下一句。", "（「再见。」）", "然后走了。"],
        ),
        (["（「你好。", "」）", "下一句。", "好"], ["（「你好。」）", "下一句。"]),
        (["（「你好。」）下一句。好"], ["（「你好。」）", "下一句。"]),
    ],
)
async def test_parallel_channels_keep_closers_with_their_sentence(tokens, sentences):
    sequencer = AggregatedFrameSequencer(streaming=True)
    frames = []
    for token in tokens:
        frames.extend(
            await sequencer.register_spoken(
                AggregatedTextFrame(token, TextType.TOKEN),
                "context",
                token,
                append_to_context=True,
                language="zh",
            )
        )
    assert promoted_sentences(frames) == sentences
    assert [f.raw_text for f in frames] == sentences
    spoken = sequencer.force_complete("context", last_word_pts=0)
    assert [f.text for f in spoken if isinstance(f, TTSTextFrame)] == sentences


@pytest.mark.asyncio
async def test_targeted_update_does_not_change_other_service():
    tts = RecordingTTS()
    other = RecordingTTS(language=Language.EN)
    await run_test(
        tts,
        frames_to_send=[
            TTSUpdateSettingsFrame(service=other, delta=TTSSettings(language=Language.EN)),
            LLMFullResponseStartFrame(),
            LLMTextFrame("Das ist bzw. wichtig."),
            LLMFullResponseEndFrame(),
        ],
    )
    assert tts.sentences == [("Das ist bzw. wichtig.", "de")]


@pytest.mark.asyncio
async def test_interruption_discards_buffer_and_allows_new_language():
    tts = RecordingTTS()
    await run_test(
        tts,
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame("Das ist bzw."),
            SleepFrame(sleep=0.05),
            InterruptionFrame(),
            SleepFrame(sleep=0.05),
            TTSUpdateSettingsFrame(delta=TTSSettings(language=Language.EN)),
            LLMFullResponseStartFrame(),
            LLMTextFrame("Das ist bzw. wichtig."),
            LLMFullResponseEndFrame(),
        ],
    )
    assert tts.sentences == [("Das ist bzw.", "en"), ("wichtig.", "en")]


@pytest.mark.asyncio
async def test_streaming_context_retains_language_after_another_context_starts():
    sequencer = AggregatedFrameSequencer(streaming=True)

    async def feed(context, text, language):
        return await sequencer.register_spoken(
            AggregatedTextFrame(text, TextType.TOKEN),
            context,
            text,
            append_to_context=True,
            language=language,
        )

    frames = await feed("de", "Das ist bzw.", "de")
    frames += await feed("en", "Hello. Next", "en")
    frames += await feed("de", " wichtig. Weiter", "de")
    assert promoted_sentences(frames) == [
        "Hello.",
        "Das ist bzw. wichtig.",
    ]


@pytest.mark.asyncio
async def test_streaming_context_language_updates_with_incoming_text():
    sequencer = AggregatedFrameSequencer(streaming=True)
    frames = []
    for text, language in [("Das ist bzw.", "de"), (" wichtig. Weiter", "en")]:
        frames += await sequencer.register_spoken(
            AggregatedTextFrame(text, TextType.TOKEN),
            "context",
            text,
            append_to_context=True,
            language=language,
        )
    assert promoted_sentences(frames) == ["Das ist bzw.", "wichtig."]
