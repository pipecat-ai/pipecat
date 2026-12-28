#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for SmallestTTSService word-timestamp and continuation handling."""

import asyncio
import base64
import json
from typing import cast

import pytest
from websockets.protocol import State

from pipecat.frames.frames import (
    AggregatedTextFrame,
    Frame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSTextFrame,
)
from pipecat.services.smallest.tts import SmallestTTSService
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transcriptions.language import Language

AUDIO = b"\x00\x01" * 1600


class _FakeSmallest:
    """A Smallest socket that records each message and answers each text request.

    Each request is answered with audio and the timestamps of its words, as
    ``(word, start, end)`` from ``words``, or with its first word at 0 s.
    Every request gets its own ``request_id``.
    """

    def __init__(self, words: list[list[tuple[str, float, float]]] | None = None):
        self.state = State.OPEN
        self.sent: list[dict] = []
        self.words = list(words or [])
        self.requests = 0
        self.messages: asyncio.Queue[str] = asyncio.Queue()

    @property
    def texts(self) -> list[dict]:
        """The messages that ask for text to be synthesized or flushed."""
        return [message for message in self.sent if "context_id" in message]

    async def send(self, data: str):
        message = json.loads(data)
        self.sent.append(message)
        if "context_id" not in message:
            return
        if message["text"].strip():
            self._answer(message["text"])
        elif message["continue"] is False:
            self.messages.put_nowait(json.dumps({"status": "complete"}))

    def _answer(self, text: str):
        words = self.words.pop(0) if self.words else [(text.split()[0], 0.0, 0.1)]
        request_id = f"request-{self.requests}"
        self.requests += 1
        audio = base64.b64encode(AUDIO).decode()
        self.messages.put_nowait(json.dumps({"status": "chunk", "data": {"audio": audio}}))
        for word_id, (word, start, end) in enumerate(words):
            data = {"id": word_id, "word": word, "start": start, "end": end}
            message = {"request_id": request_id, "status": "word_timestamp", "data": data}
            self.messages.put_nowait(json.dumps(message))

    async def close(self):
        self.state = State.CLOSED

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        return await self.messages.get()


@pytest.fixture
def smallest(monkeypatch) -> _FakeSmallest:
    fake = _FakeSmallest()

    async def websocket_connect(*args, **kwargs):
        return fake

    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", websocket_connect)
    return fake


def _reply(*sentences: str) -> list[Frame]:
    """An LLM reply, one sentence per text frame."""
    return [
        LLMFullResponseStartFrame(),
        *[LLMTextFrame(f"{sentence} ") for sentence in sentences],
        LLMFullResponseEndFrame(),
    ]


async def _speak(frames: list[Frame], **kwargs) -> list[Frame]:
    # Smallest doesn't say when a context's audio is done; it ends once audio stops.
    kwargs.setdefault("stop_frame_timeout_s", 0.2)
    service = SmallestTTSService(api_key="test-key", sample_rate=16000, **kwargs)
    down, _ = await run_test(service, frames_to_send=[*frames, SleepFrame(sleep=0.2)])
    return list(down)


async def _first_text_message(smallest: _FakeSmallest, **kwargs) -> dict:
    """The first text request a service built with ``kwargs`` sends."""
    await _speak([TTSSpeakFrame("Hi.")], **kwargs)
    return smallest.texts[0]


def _word_times(frames: list[Frame]) -> list[tuple[str, float]]:
    """Each spoken word with its time, in seconds, after the first word."""
    words = [frame for frame in frames if isinstance(frame, TTSTextFrame)]
    first = cast(int, words[0].pts)
    return [(word.text, round((cast(int, word.pts) - first) / 1e9, 3)) for word in words]


@pytest.mark.asyncio
async def test_word_timestamps_enabled_by_default(smallest):
    """Word timestamps are on by default and the word events produce the text frames."""
    smallest.words = [[("Hello", 0.0, 0.3), ("there.", 0.3, 0.6)]]

    down = await _speak([TTSSpeakFrame("Hello there.")])

    assert smallest.texts[0]["word_timestamps"] is True
    assert [f.text for f in down if isinstance(f, TTSTextFrame)] == ["Hello", "there."]


@pytest.mark.asyncio
async def test_word_timestamps_disabled_pushes_whole_text(smallest):
    """Disabling word timestamps flips the service back to whole-text frames."""
    smallest.words = [[]]

    down = await _speak([TTSSpeakFrame("Hello there.")], word_timestamps=False)

    assert "word_timestamps" not in smallest.texts[0]
    # The whole text is pushed as it is sent, ahead of its audio.
    spoken = [type(f) for f in down if isinstance(f, (TTSTextFrame, TTSAudioRawFrame))]
    assert spoken == [TTSTextFrame, TTSAudioRawFrame]
    assert [f.text for f in down if isinstance(f, TTSTextFrame)] == ["Hello there."]


@pytest.mark.asyncio
async def test_fragments_continue_the_context_until_the_flush_closes_it(smallest):
    """A turn's fragments share its context; the flush is an empty `continue: false` one."""
    await _speak(_reply("Hello.", "World."))

    hello, world, flush = smallest.texts
    assert (hello["text"], hello["continue"]) == ("Hello.", True)
    assert (world["text"], world["continue"]) == ("World.", True)
    assert (flush["text"], flush["continue"]) == ("", False)
    assert hello["context_id"] == world["context_id"] == flush["context_id"]


@pytest.mark.asyncio
async def test_flush_audio_is_a_noop_without_a_connection():
    """No message is sent if the websocket isn't connected."""
    service = SmallestTTSService(api_key="test-key")

    # Should not raise even though there's nowhere to send.
    await service.flush_audio("ctx-1")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field", ["max_buffer_delay_ms", "content_filter", "number_pronunciation_language"]
)
async def test_optional_fields_are_omitted_by_default(smallest, field):
    """The server's own defaults apply unless a value is set."""
    assert field not in await _first_text_message(smallest)


@pytest.mark.asyncio
async def test_complete_backoff_is_omitted_by_default(smallest):
    """The server's own backoff before the `complete` status applies unless set."""
    assert "complete_backoff_ms" not in await _first_text_message(smallest)


@pytest.mark.asyncio
async def test_buffer_delay_is_sent_when_set(smallest):
    message = await _first_text_message(smallest, max_buffer_delay_ms=1500)

    assert message["max_buffer_delay_ms"] == 1500


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["reject", "flag"])
async def test_content_filter_is_enabled_with_its_action(smallest, action):
    message = await _first_text_message(
        smallest, settings=SmallestTTSService.Settings(content_filter=action)
    )

    assert message["content_filter"] == {"enabled": True, "action": action}


@pytest.mark.asyncio
@pytest.mark.parametrize("language,code", [(Language.HI_IN, "hi"), ("auto", "auto")])
async def test_number_pronunciation_language_is_mapped(smallest, language, code):
    """A Language is mapped to the provider's code, a raw code is sent as-is."""
    message = await _first_text_message(
        smallest, settings=SmallestTTSService.Settings(number_pronunciation_language=language)
    )

    assert message["number_pronunciation_language"] == code


@pytest.mark.asyncio
async def test_complete_backoff_is_sent_when_set(smallest):
    message = await _first_text_message(
        smallest, settings=SmallestTTSService.Settings(complete_backoff_ms=500)
    )

    assert message["complete_backoff_ms"] == 500


@pytest.mark.asyncio
async def test_pronunciation_dicts_are_omitted_by_default(smallest):
    """No dictionary is applied unless the IDs are set."""
    assert "pronunciation_dicts" not in await _first_text_message(smallest)


@pytest.mark.asyncio
async def test_pronunciation_dicts_are_sent_when_set(smallest):
    message = await _first_text_message(
        smallest,
        settings=SmallestTTSService.Settings(pronunciation_dicts=["dict-1", "dict-2"]),
    )

    assert message["pronunciation_dicts"] == ["dict-1", "dict-2"]


@pytest.mark.asyncio
async def test_word_timestamps_offset_across_requests(smallest):
    """Later requests in a turn are shifted onto the turn's playback timeline.

    Smallest reports per-request timestamps that reset to ~0 each request and
    only emits one ``complete`` for the whole turn, so the request boundary is
    detected by a change in ``request_id``. The second request's words must be
    offset by the prior request's last-word ``end``.
    """
    smallest.words = [[("Hello.", 0.0, 0.5)], [("World.", 0.1, 0.4)]]

    down = await _speak(_reply("Hello.", "World."))

    assert _word_times(down) == [("Hello.", 0.0), ("World.", 0.6)]


@pytest.mark.asyncio
async def test_offset_accumulates_across_multiple_requests(smallest):
    """The offset compounds across three sequential requests in one turn."""
    smallest.words = [
        [("One.", 0.0, 1.0)],
        [("Two.", 0.0, 2.0)],  # offset by 1.0
        [("Three.", 0.5, 1.0)],  # offset by 1.0 + 2.0
    ]

    down = await _speak(_reply("One.", "Two.", "Three."))

    assert _word_times(down) == [("One.", 0.0), ("Two.", 1.0), ("Three.", 3.5)]


@pytest.mark.asyncio
async def test_multiple_words_in_one_request_share_offset(smallest):
    """All words within a request use the same offset; only `end` grows."""
    smallest.words = [
        [("Hi", 0.0, 0.4), ("there.", 0.4, 0.9)],
        [("Bye.", 0.1, 0.5)],  # offset by 0.9
    ]

    down = await _speak(_reply("Hi there.", "Bye."))

    assert _word_times(down) == [("Hi", 0.0), ("there.", 0.4), ("Bye.", 1.0)]


@pytest.mark.asyncio
async def test_word_timestamp_offset_resets_on_new_turn(smallest):
    """A new LLM turn starts its words at its own start, not after the last turn's."""
    smallest.words = [[("Hello.", 0.0, 3.0)], [("Fresh.", 0.0, 0.3)]]

    down = await _speak([*_reply("Hello."), SleepFrame(sleep=0.2), *_reply("Fresh.")])

    # The second turn's text is timed from when it is spoken; its word is due then too.
    spoken = next(f for f in down if isinstance(f, AggregatedTextFrame) and f.text == "Fresh.")
    fresh = next(f for f in down if isinstance(f, TTSTextFrame) and f.text == "Fresh.")
    assert cast(int, fresh.pts) - cast(int, spoken.pts) < 1e9


@pytest.mark.asyncio
async def test_speaks_with_word_timestamps(smallest):
    """Spoken text produces audio and a word frame for each timed word."""
    down = await asyncio.wait_for(_speak([TTSSpeakFrame("Hello.")]), timeout=5)

    assert any(isinstance(f, TTSAudioRawFrame) for f in down)
    assert [f.text for f in down if isinstance(f, TTSTextFrame)] == ["Hello."]
