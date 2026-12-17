#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for TTS services that voice several speakers.

The LLM tags each line with its speaker; the TTS service reads the tags out of
the text it speaks and shows clients, carries the speaker on its frames, and
the assistant aggregator writes the tags back into the context.
"""

from collections.abc import AsyncGenerator

import pytest

from pipecat.frames.frames import (
    AggregatedTextFrame,
    AggregatedTextProgressFrame,
    Frame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
    TTSMetadataFrame,
    TTSTextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMAssistantAggregator
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.tts_service import TTSService
from pipecat.tests.utils import run_test
from pipecat.utils.text.base_text_aggregator import TextType
from pipecat.utils.text.speakers import speaker_instructions

_SAMPLE_RATE = 16000


class _TwoVoiceTTSService(TTSService):
    """Voices Ana and Bo, and reports each word it speaks."""

    def __init__(self, speakers: list[str] | None = None, **kwargs):
        super().__init__(
            push_start_frame=True,
            push_stop_frames=True,
            push_text_frames=False,
            sample_rate=_SAMPLE_RATE,
            **kwargs,
        )
        self._voices = speakers
        self.sent: list[tuple[str, str | None]] = []

    @property
    def speakers(self) -> list[str] | None:
        return self._voices

    def can_generate_metrics(self) -> bool:
        return False

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        speaker = self.current_speaker(context_id)
        self.sent.append((text.strip(), speaker.label if speaker else None))
        words = text.split()
        await self.add_word_timestamps(
            [(word, i * 0.1) for i, word in enumerate(words)], context_id=context_id
        )
        yield TTSAudioRawFrame(b"\x00" * 320, _SAMPLE_RATE, 1, context_id=context_id)


def _response(text: str) -> list[Frame]:
    return [LLMFullResponseStartFrame(), LLMTextFrame(text), LLMFullResponseEndFrame()]


@pytest.mark.asyncio
async def test_each_speakers_part_is_spoken_and_shown_without_its_tag():
    """The service speaks each speaker's part as that speaker, and clients are
    shown it without the tag, each word with its speaker."""
    service = _TwoVoiceTTSService(speakers=["Ana", "Bo"])

    downstream, _ = await run_test(service, frames_to_send=_response("Hi.<s1>Hello there.<s0>Bye."))

    # Text before the first tag is the first speaker's.
    assert service.sent == [("Hi.", "Ana"), ("Hello there.", "Bo"), ("Bye.", "Ana")]
    sentences = [(f.text, f.speaker.label) for f in downstream if type(f) is AggregatedTextFrame]
    assert sentences == [("Hi.", "Ana"), ("Hello there.", "Bo"), ("Bye.", "Ana")]
    words = [
        (f.text, f.speaker.label, f.speaker.number)
        for f in downstream
        if isinstance(f, TTSTextFrame) and f.text_type == TextType.WORD
    ]
    assert words == [
        ("Hi.", "Ana", 1),
        ("Hello", "Bo", 2),
        ("there.", "Bo", 2),
        ("Bye.", "Ana", 1),
    ]
    progress = [
        (f.accumulated_text, f.speaker.label)
        for f in downstream
        if isinstance(f, AggregatedTextProgressFrame)
    ]
    assert progress == [
        ("Hi.", "Ana"),
        ("Hello", "Bo"),
        ("Hello there.", "Bo"),
        ("Bye.", "Ana"),
    ]


@pytest.mark.asyncio
async def test_a_tag_streamed_in_pieces_is_read_whole():
    service = _TwoVoiceTTSService(speakers=["Ana", "Bo"])
    frames = [
        LLMFullResponseStartFrame(),
        *map(LLMTextFrame, ["Hi.", " <", "s", "1", ">Hello", " there.", "<s0", ">Bye."]),
        LLMFullResponseEndFrame(),
    ]

    await run_test(service, frames_to_send=frames)

    assert service.sent == [("Hi.", "Ana"), ("Hello there.", "Bo"), ("Bye.", "Ana")]


@pytest.mark.asyncio
async def test_a_less_than_sign_that_is_no_tag_holds_nothing_back():
    """Text with a "<s" that isn't a speaker tag is still spoken sentence by sentence."""
    service = _TwoVoiceTTSService(speakers=["Ana", "Bo"])

    await run_test(service, frames_to_send=_response("Is 3 <sure? Yes. Then go.<s1>Ok."))

    assert service.sent == [
        ("Is 3 <sure?", "Ana"),
        ("Yes.", "Ana"),
        ("Then go.", "Ana"),
        ("Ok.", "Bo"),
    ]


@pytest.mark.asyncio
async def test_a_tag_naming_no_speaker_falls_back_to_the_first():
    service = _TwoVoiceTTSService(speakers=["Ana", "Bo"])

    await run_test(service, frames_to_send=_response("<s1>Hi.<s5>Hello."))

    assert service.sent == [("Hi.", "Bo"), ("Hello.", "Ana")]


@pytest.mark.asyncio
async def test_the_context_gets_the_tags_back_where_the_speaker_changes():
    """The assistant aggregator writes each speaker's tag where the speaker
    changes, so the LLM reads who said what."""
    context = LLMContext()
    pipeline = Pipeline(
        [_TwoVoiceTTSService(speakers=["Ana", "Bo"]), LLMAssistantAggregator(context)]
    )

    await run_test(
        pipeline,
        frames_to_send=_response("<s0>Hi. Again.<s1>Hello there."),
    )

    assert context.get_messages()[-1]["content"] == "<s0>Hi. Again. <s1>Hello there."


def test_a_service_broadcasts_the_speakers_it_voices():
    """A service that voices several speakers broadcasts them, so the LLM is
    taught the tags, with or without expressive conversation."""
    several = _TwoVoiceTTSService(speakers=["Ana", "Bo"])
    single = _TwoVoiceTTSService()

    assert several.service_metadata_frame().speakers == ["Ana", "Bo"]
    assert single.service_metadata_frame() is None


@pytest.mark.asyncio
async def test_the_llm_is_taught_the_speaker_tags_after_the_prompt():
    llm = OpenAILLMService(
        api_key="test", settings=OpenAILLMService.Settings(system_instruction="APP")
    )

    await run_test(
        llm,
        frames_to_send=[TTSMetadataFrame(service_name="tts", speakers=["Ana", "Bo"])],
        frames_to_send_direction=FrameDirection.UPSTREAM,
    )

    assert llm._settings.system_instruction == f"APP\n\n{speaker_instructions(['Ana', 'Bo'])}"
