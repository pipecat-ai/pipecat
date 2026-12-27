#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for Speechify TTS speech-mark and Server-Sent Events handling."""

import base64
import json
from typing import Any, cast

import aiohttp
import pytest

from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
    TTSTextFrame,
)
from pipecat.services.speechify.tts import (
    SpeechifyHttpTTSService,
    language_to_speechify_language,
)
from pipecat.tests.utils import run_test
from pipecat.transcriptions.language import Language

TEXT = "Hello world."

AUDIO = b"\x00\x01" * 2400


class _FakeResponse:
    """A streamed Speechify response whose body is read line by line."""

    def __init__(self, body: str):
        self.status = 200
        self._lines = body.encode().splitlines(keepends=True)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    @property
    def content(self):
        async def lines():
            for line in self._lines:
                yield line

        return lines()


class _FakeSession:
    """Answers each request with the next body and records the request payloads."""

    def __init__(self, bodies: list[str]):
        self._bodies = list(bodies)
        self.payloads: list[dict[str, Any]] = []

    def post(self, url, json=None, headers=None):
        self.payloads.append(json)
        return _FakeResponse(self._bodies.pop(0))


def event(name: str, data: dict[str, Any]) -> str:
    """Build one Server-Sent Events block."""
    return f"event: {name}\ndata: {json.dumps(data)}\n\n"


def chunk(marks: list[dict[str, Any]] | None = None, audio: bytes = AUDIO) -> str:
    """Build a speech.chunk event carrying audio and speech marks."""
    return event("speech.chunk", {"audio": base64.b64encode(audio).decode(), "speech_marks": marks})


def done(audio_duration_ms: int) -> str:
    """Build a speech.done event."""
    return event("speech.done", {"audio_duration_ms": audio_duration_ms})


def mark(value, start, end, start_time=0, end_time=0):
    """Build a word speech mark."""
    return {
        "type": "word",
        "value": value,
        "start": start,
        "end": end,
        "start_time": start_time,
        "end_time": end_time,
    }


# The speech marks Speechify streams for TEXT.
STREAMING_MARKS = [
    mark("Hello", 0, 5, start_time=0, end_time=469),
    mark("world.", 6, 12, start_time=469, end_time=1152),
]


async def speak(
    *bodies: str, sentences: list[str] | None = None, sample_rate: int | None = None
) -> tuple[list[Frame], list[Frame], _FakeSession]:
    """Speak one bot reply, one sentence per response body.

    Returns:
        The frames pushed downstream and upstream, and the session that served them.
    """
    sentences = sentences or [TEXT] * len(bodies)
    session = _FakeSession(list(bodies))
    service = SpeechifyHttpTTSService(
        api_key="test-key",
        aiohttp_session=cast(aiohttp.ClientSession, session),
        sample_rate=sample_rate,
    )
    down, up = await run_test(
        service,
        frames_to_send=[
            LLMFullResponseStartFrame(),
            *[LLMTextFrame(f"{sentence} ") for sentence in sentences],
            LLMFullResponseEndFrame(),
        ],
    )
    return list(down), list(up), session


def word_times(frames: list[Frame]) -> list[tuple[str, float]]:
    """The spoken words, each with its time in seconds after the first word."""
    words = [frame for frame in frames if isinstance(frame, TTSTextFrame)]
    if not words:
        return []
    first = cast(int, words[0].pts)
    return [(word.text, round((cast(int, word.pts) - first) / 1e9, 3)) for word in words]


def words(frames: list[Frame]) -> list[str]:
    """The spoken words."""
    return [word for word, _ in word_times(frames)]


class TestSpeechMarks:
    """Speech marks become words timed from the start of the turn."""

    @pytest.mark.asyncio
    async def test_marks_convert_milliseconds_to_seconds(self):
        down, _, _ = await speak(chunk(STREAMING_MARKS))

        assert word_times(down) == [("Hello", 0.0), ("world.", 0.469)]

    @pytest.mark.asyncio
    async def test_later_utterances_are_offset_by_the_earlier_ones(self):
        """Speech-mark times restart for each request within a turn."""
        down, _, _ = await speak(chunk(STREAMING_MARKS), chunk(STREAMING_MARKS))

        assert word_times(down) == [
            ("Hello", 0.0),
            ("world.", 0.469),
            ("Hello", 1.152),
            ("world.", 1.621),
        ]

    @pytest.mark.asyncio
    async def test_utterance_duration_is_the_last_marks_end(self):
        """Each utterance adds its own duration once, not the offset it started at."""
        down, _, _ = await speak(
            chunk(STREAMING_MARKS), chunk(STREAMING_MARKS), chunk(STREAMING_MARKS)
        )

        assert word_times(down)[4] == ("Hello", 2.304)

    @pytest.mark.asyncio
    async def test_non_word_marks_are_skipped(self):
        marks = [
            {"type": "sentence", "start": 0, "end": 12, "start_time": 0, "end_time": 1152},
            *STREAMING_MARKS,
        ]
        down, _, _ = await speak(chunk(marks))

        assert words(down) == ["Hello", "world."]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("marks", [None, [], [{}], [{"type": "word", "value": ""}]])
    async def test_empty_marks_time_no_words(self, marks):
        """Text no mark times is still spoken, as one piece at the end."""
        down, _, _ = await speak(chunk(marks))

        assert words(down) == [TEXT]


class TestWordRecovery:
    """Words come from the synthesized text, not from the mark's normalized value."""

    @pytest.mark.asyncio
    async def test_normalized_value_is_replaced_by_the_original_spelling(self):
        """Speechify flattens typographic apostrophes; the offsets recover them."""
        down, _, _ = await speak(chunk([mark("you'd", 0, 5)]), sentences=["you’d like."])

        assert words(down) == ["you’d", "like."]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "unusable",
        [
            {},  # No offsets at all.
            {"start": 6, "end": 99},  # End past the text.
            {"start": 6, "end": 6},  # Empty span.
            {"start": "6", "end": "12"},  # Offsets not integers.
        ],
    )
    async def test_unusable_offsets_fall_back_to_the_value(self, unusable):
        unusable_mark = {"type": "word", "value": "world.", "start_time": 469, **unusable}
        down, _, _ = await speak(chunk([STREAMING_MARKS[0], unusable_mark]))

        assert word_times(down) == [("Hello", 0.0), ("world.", 0.469)]


class TestSplitWords:
    """Marks that abut in the text are one word, even across chunk boundaries."""

    # Speechify marks "text-to-speech" as five separate marks.
    HYPHENATED = "I like text-to-speech systems."

    # The marks for "I like", which precede the hyphenated word.
    LEADING_MARKS = [mark("I", 0, 1), mark("like", 2, 6)]

    @pytest.mark.asyncio
    async def test_abutting_marks_join_into_one_word(self):
        marks = [
            *self.LEADING_MARKS,
            mark("text", 7, 11),
            mark("-", 11, 12),
            mark("to", 12, 14),
            mark("-", 14, 15),
            mark("speech", 15, 21),
            mark("systems.", 22, 30),
        ]
        down, _, _ = await speak(chunk(marks), sentences=[self.HYPHENATED])

        assert words(down) == ["I", "like", "text-to-speech", "systems."]

    @pytest.mark.asyncio
    async def test_a_split_word_is_joined_across_chunks(self):
        """A run of abutting marks can straddle two speech.chunk events."""
        body = chunk(
            [
                *self.LEADING_MARKS,
                mark("text", 7, 11),
                mark("-", 11, 12),
                mark("to", 12, 14),
                mark("-", 14, 15),
            ]
        ) + chunk([mark("speech", 15, 21), mark("systems.", 22, 30)])
        down, _, _ = await speak(body, sentences=[self.HYPHENATED])

        assert words(down) == ["I", "like", "text-to-speech", "systems."]

    @pytest.mark.asyncio
    async def test_a_joined_word_keeps_the_first_marks_timestamp(self):
        marks = [
            *self.LEADING_MARKS,
            mark("text", 7, 11, start_time=500),
            mark("-", 11, 12, start_time=900),
        ]
        down, _, _ = await speak(chunk(marks), sentences=[self.HYPHENATED])

        assert word_times(down)[:3] == [("I", 0.0), ("like", 0.0), ("text-", 0.5)]

    @pytest.mark.asyncio
    async def test_a_word_is_released_as_soon_as_the_text_shows_it_cannot_continue(self):
        """Only words the text can still extend are held back for the next chunk."""
        body = chunk(self.LEADING_MARKS) + chunk([mark("text", 7, 11), mark("-", 11, 12)])
        down, _, _ = await speak(body, sentences=[self.HYPHENATED])

        spoken = [
            frame.text if isinstance(frame, TTSTextFrame) else "<audio>"
            for frame in down
            if isinstance(frame, (TTSTextFrame, TTSAudioRawFrame))
        ]
        assert spoken[:5] == ["<audio>", "I", "like", "<audio>", "text-"]

    @pytest.mark.asyncio
    async def test_a_word_left_pending_at_the_end_of_the_stream_is_flushed(self):
        """The text ends mid-run when the trailing mark is not the final character."""
        marks = [*self.LEADING_MARKS, mark("text", 7, 11), mark("-", 11, 12)]
        down, _, _ = await speak(chunk(marks), sentences=[self.HYPHENATED])

        # The words no mark timed follow, untimed.
        assert words(down) == ["I", "like", "text-", "to-speech systems."]


class TestSSEParsing:
    """Server-Sent Events blocks decode to an event name and payload."""

    @pytest.mark.asyncio
    async def test_chunk_with_audio_and_marks(self):
        down, _, _ = await speak(chunk(STREAMING_MARKS, audio=b"\x01\x02" * 100))

        audio = [frame.audio for frame in down if isinstance(frame, TTSAudioRawFrame)]
        assert audio == [b"\x01\x02" * 100]
        assert words(down) == ["Hello", "world."]

    @pytest.mark.asyncio
    async def test_done_event_sets_the_utterance_duration(self):
        down, _, _ = await speak(chunk(STREAMING_MARKS) + done(4350), chunk(STREAMING_MARKS))

        assert word_times(down)[2] == ("Hello", 4.35)

    @pytest.mark.asyncio
    async def test_unknown_event_is_ignored(self):
        unknown = event(
            "speech.something-new",
            {"audio": base64.b64encode(AUDIO).decode(), "audio_duration_ms": 4350},
        )
        down, up, _ = await speak(unknown + chunk(STREAMING_MARKS), chunk(STREAMING_MARKS))

        assert len([frame for frame in down if isinstance(frame, TTSAudioRawFrame)]) == 2
        assert word_times(down)[2] == ("Hello", 1.152)
        assert not [frame for frame in up if isinstance(frame, ErrorFrame)]

    @pytest.mark.asyncio
    async def test_multi_line_data_is_joined(self):
        body = chunk(STREAMING_MARKS) + 'event: speech.done\ndata: {"audio_duration_ms":\n'
        body += "data: 4350}\n\n"
        down, _, _ = await speak(body, chunk(STREAMING_MARKS))

        assert word_times(down)[2] == ("Hello", 4.35)

    @pytest.mark.asyncio
    async def test_comment_lines_are_ignored(self):
        body = chunk(STREAMING_MARKS) + ": keep-alive\n" + done(4350)
        down, _, _ = await speak(body, chunk(STREAMING_MARKS))

        assert word_times(down)[2] == ("Hello", 4.35)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "block",
        [
            "event: speech.done\n\n",  # No data field.
            'data: {"audio":\n\n',  # Truncated JSON.
            "\n",
        ],
    )
    async def test_undecodable_blocks_are_skipped(self, block):
        down, up, _ = await speak(block + chunk(STREAMING_MARKS))

        assert words(down) == ["Hello", "world."]
        assert not [frame for frame in up if isinstance(frame, ErrorFrame)]


class TestOutputFormat:
    """Sample rates map to Speechify's PCM output formats."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("sample_rate", [8000, 16000, 22050, 24000, 44100, 48000])
    async def test_supported_sample_rates_pass_through(self, sample_rate):
        down, _, session = await speak(chunk(STREAMING_MARKS), sample_rate=sample_rate)

        assert session.payloads[0]["output_format"] == f"pcm_{sample_rate}"
        rates = {frame.sample_rate for frame in down if isinstance(frame, TTSAudioRawFrame)}
        assert rates == {sample_rate}

    @pytest.mark.asyncio
    async def test_unsupported_sample_rate_falls_back(self):
        """Speechify has no pcm_32000, so its 24 kHz audio is resampled to 32 kHz."""
        down, _, session = await speak(chunk(STREAMING_MARKS), sample_rate=32000)

        assert session.payloads[0]["output_format"] == "pcm_24000"
        audio = [frame for frame in down if isinstance(frame, TTSAudioRawFrame)]
        assert {frame.sample_rate for frame in audio} == {32000}
        assert sum(len(frame.audio) for frame in audio) > len(AUDIO)


class TestLanguageMapping:
    """Languages resolve to the regional tags Speechify documents."""

    def test_base_languages_resolve_to_supported_regional_tags(self):
        assert language_to_speechify_language(Language.EN) == "en-US"
        assert language_to_speechify_language(Language.PT) == "pt-BR"
        assert language_to_speechify_language(Language.DE) == "de-DE"

    def test_regional_variants_are_preserved(self):
        assert language_to_speechify_language(Language.ES_MX) == "es-MX"
        assert language_to_speechify_language(Language.EN_GB) == "en-GB"

    def test_unmapped_languages_pass_through_as_bcp47_tags(self):
        assert language_to_speechify_language(Language.JA_JP) == "ja-JP"
