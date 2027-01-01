#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import base64
import json
from collections.abc import Callable, Sequence

import pytest
from websockets.protocol import State

from pipecat.frames.frames import (
    AggregatedTextProgressFrame,
    ErrorFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSSpeakFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    TTSUpdateSettingsFrame,
)
from pipecat.services.soniox.tts import SonioxTTSService, language_to_soniox_tts_language
from pipecat.services.tts_service import TextAggregationMode
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transcriptions.language import Language
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.utils.errors import ErrorCategory
from pipecat.utils.string import TextPartForConcatenation, concatenate_aggregated_text
from tests.frame_processor_helpers import frame_processor_setup

Replies = Callable[[str, str], list[dict]]


def _timestamps(text: str, start: float = 0.0) -> dict:
    chars = list(text)
    return {
        "characters": chars,
        "character_start_times_seconds": [round(start + i * 0.1, 1) for i in range(len(chars))],
    }


def _audio(stream_id: str) -> dict:
    return {"stream_id": stream_id, "audio": base64.b64encode(b"\x00\x00" * 240).decode()}


def _terminated(stream_id: str) -> dict:
    return {"stream_id": stream_id, "terminated": True}


def _spoken(stream_id: str, text: str) -> list[dict]:
    """Audio, a timestamp for every character of ``text`` and the stream's end."""
    return [
        _audio(stream_id),
        {"stream_id": stream_id, "timestamps": _timestamps(text + " ")},
        _terminated(stream_id),
    ]


def _replying_in_chunks(*chunks: dict) -> Replies:
    """Answer a finished stream with audio, the given timestamp chunks and its end."""
    return lambda stream_id, _text: [
        _audio(stream_id),
        *({"stream_id": stream_id, "timestamps": chunk} for chunk in chunks),
        _terminated(stream_id),
    ]


def _stream_not_found(stream_id: str) -> dict:
    return {
        "stream_id": stream_id,
        "error_code": 400,
        "error_type": "invalid_stream_state",
        "error_message": f"Stream {stream_id} not found. Send a start message first.",
    }


class _FakeSoniox:
    """A Soniox TTS connection that records what the service sends and answers it.

    ``greeting`` is sent as soon as the connection opens. When a stream ends
    (``text_end``), ``on_text_end(stream_id, text)`` gives the messages to send
    back, and when one is cancelled, ``on_cancel(stream_id)`` does.
    """

    def __init__(
        self,
        *,
        greeting: Sequence[dict] = (),
        on_text_end: Replies = _spoken,
        on_cancel: Callable[[str], list[dict]] = lambda _stream_id: [],
    ):
        self.state = State.OPEN
        self.sent: list[dict] = []
        self._on_text_end = on_text_end
        self._on_cancel = on_cancel
        self._texts: dict[str, str] = {}
        self._incoming: asyncio.Queue[str | None] = asyncio.Queue()
        self._reply(list(greeting))

    def _reply(self, messages: list[dict]):
        for message in messages:
            self._incoming.put_nowait(json.dumps(message))

    async def send(self, data: str):
        message = json.loads(data)
        self.sent.append(message)
        stream_id = message.get("stream_id")
        if "text" in message:
            self._texts[stream_id] = self._texts.get(stream_id, "") + message["text"]
        if message.get("text_end"):
            self._reply(self._on_text_end(stream_id, self._texts.get(stream_id, "")))
        if message.get("cancel"):
            self._reply(self._on_cancel(stream_id))

    async def ping(self):
        pass

    async def close(self):
        self.state = State.CLOSED
        self._incoming.put_nowait(None)

    async def __aiter__(self):
        while (message := await self._incoming.get()) is not None:
            yield message


class _FailingSoniox(_FakeSoniox):
    async def send(self, data: str):
        raise ConnectionError("socket closed")


def _connect_to(monkeypatch, *connections: _FakeSoniox):
    """Have the service connect to ``connections``, one per connection it opens."""
    pending = list(connections)

    async def fake_websocket_connect(*args, **kwargs):
        return pending.pop(0) if len(pending) > 1 else pending[0]

    monkeypatch.setattr(
        "pipecat.services.websocket_service.websocket_connect", fake_websocket_connect
    )


async def _run(
    monkeypatch,
    frames: Sequence[Frame],
    *,
    language: str = "en",
    text_aggregation_mode: TextAggregationMode | None = None,
    **fake_kwargs,
) -> tuple[Sequence[Frame], Sequence[Frame], _FakeSoniox]:
    fake = _FakeSoniox(**fake_kwargs)
    _connect_to(monkeypatch, fake)
    service = SonioxTTSService(
        api_key="test-key",
        settings=SonioxTTSService.Settings(language=language),
        text_aggregation_mode=text_aggregation_mode,
    )
    down, up = await asyncio.wait_for(run_test(service, frames_to_send=frames), timeout=5)
    return down, up, fake


def _words(frames: Sequence[Frame]) -> list[TTSTextFrame]:
    return [frame for frame in frames if isinstance(frame, TTSTextFrame)]


def _word_times(frames: Sequence[Frame]) -> list[tuple[str, float]]:
    """Each word with its start, in seconds after the first word's."""
    words = _words(frames)
    first = words[0].pts if words else 0
    return [(word.text, round(((word.pts or 0) - (first or 0)) / 1e9, 1)) for word in words]


def _errors(frames: Sequence[Frame]) -> list[ErrorFrame]:
    return [frame for frame in frames if isinstance(frame, ErrorFrame)]


@pytest.mark.asyncio
async def test_soniox_english_characters_assemble_into_words(monkeypatch):
    down, _, _ = await _run(monkeypatch, [TTSSpeakFrame("Hi world.")])

    assert _word_times(down) == [("Hi", 0.0), ("world.", 0.3)]


@pytest.mark.asyncio
async def test_soniox_audio_tag_is_one_word_with_its_spaces(monkeypatch):
    down, _, _ = await _run(monkeypatch, [TTSSpeakFrame("7. [neutral][long pause] Hi")])

    assert [word.text for word in _words(down)] == ["7.", "[neutral][long pause]", "Hi"]


@pytest.mark.asyncio
async def test_soniox_stressed_word_is_reported_without_its_asterisks(monkeypatch):
    down, _, _ = await _run(monkeypatch, [TTSSpeakFrame("*Really* good")])

    assert _word_times(down) == [("Really", 0.0), ("good", 0.8)]


@pytest.mark.asyncio
async def test_soniox_english_partial_word_carries_across_messages(monkeypatch):
    down, _, _ = await _run(
        monkeypatch,
        [TTSSpeakFrame("Hello you")],
        on_text_end=_replying_in_chunks(_timestamps("Hel"), _timestamps("lo you ", start=0.3)),
    )

    assert _word_times(down) == [("Hello", 0.0), ("you", 0.6)]


@pytest.mark.asyncio
async def test_soniox_english_final_partial_word_is_reported_when_the_stream_ends(monkeypatch):
    # No trailing space closes "you", so it is held until Soniox sends `terminated`.
    down, _, _ = await _run(
        monkeypatch,
        [TTSSpeakFrame("Hi you")],
        on_text_end=_replying_in_chunks(_timestamps("Hi you")),
    )

    assert _word_times(down) == [("Hi", 0.0), ("you", 0.3)]


@pytest.mark.asyncio
async def test_soniox_streams_buffer_partial_words_independently(monkeypatch):
    finished: list[str] = []

    def interleaved(stream_id: str, _text: str) -> list[dict]:
        finished.append(stream_id)
        if len(finished) < 2:
            return []
        first, second = finished

        def stamps(stream_id: str, text: str, start: float) -> dict:
            return {"stream_id": stream_id, "timestamps": _timestamps(text, start)}

        return [
            _audio(first),
            _audio(second),
            stamps(first, "Hel", 0.0),
            stamps(second, "wor", 1.0),
            stamps(first, "lo ", 0.3),
            stamps(second, "ld ", 1.3),
            _terminated(first),
            _terminated(second),
        ]

    down, _, _ = await _run(
        monkeypatch, [TTSSpeakFrame("Hello"), TTSSpeakFrame("world")], on_text_end=interleaved
    )

    assert len(finished) == 2
    assert _word_times(down) == [("Hello", 0.0), ("world", 1.0)]


@pytest.mark.asyncio
async def test_soniox_timestamp_length_mismatch_is_dropped(monkeypatch):
    down, _, _ = await _run(
        monkeypatch,
        [TTSSpeakFrame("Hi there")],
        on_text_end=_replying_in_chunks(
            {"characters": ["H", "i"], "character_start_times_seconds": [0.0]},
            _timestamps(" there ", start=0.2),
        ),
    )

    # The mismatched message times no word, so "Hi" goes out with the next one.
    assert [word.text for word in _words(down)] == ["Hi there"]


@pytest.mark.asyncio
async def test_soniox_japanese_timestamps_emit_per_character(monkeypatch):
    down, _, _ = await _run(monkeypatch, [TTSSpeakFrame("こんにちは、私")], language="ja")

    words = _words(down)
    assert _word_times(down) == [
        ("こ", 0.0),
        ("ん", 0.1),
        ("に", 0.2),
        ("ち", 0.3),
        ("は", 0.4),
        ("私", 0.6),
    ]
    assert all(word.includes_inter_frame_spaces for word in words)
    assert (
        concatenate_aggregated_text(
            [
                TextPartForConcatenation(
                    word.text, includes_inter_part_spaces=word.includes_inter_frame_spaces
                )
                for word in words
            ]
        )
        == "こんにちは私"
    )


@pytest.mark.asyncio
async def test_soniox_chinese_timestamps_emit_per_character(monkeypatch):
    down, _, _ = await _run(monkeypatch, [TTSSpeakFrame("你好，世界。")], language="zh")

    assert _word_times(down) == [("你", 0.0), ("好", 0.1), ("世", 0.3), ("界", 0.4)]


@pytest.mark.asyncio
async def test_soniox_japanese_punctuation_recovered_in_the_progress(monkeypatch):
    # Per-character words skip punctuation, and the progress frames still cover
    # the whole text, punctuation included.
    text = "こんにちは、私はAIです。"
    down, _, _ = await _run(monkeypatch, [TTSSpeakFrame(text)], language="ja")

    progress = [frame for frame in down if isinstance(frame, AggregatedTextProgressFrame)]
    assert progress[-1].accumulated_text == text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "delta",
    [SonioxTTSService.Settings(voice="Emma"), SonioxTTSService.Settings(speed=1.2)],
    ids=["voice", "speed"],
)
async def test_soniox_settings_change_finalizes_the_pending_sentence(monkeypatch, delta):
    # A mid-reply change opens a new stream for the rest of the reply. The old
    # stream's pending sentence is finalized first, so the words Soniox times
    # for it still reach the transcript.
    down, _, fake = await _run(
        monkeypatch,
        [
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hi"),
            LLMTextFrame(" there"),
            SleepFrame(0.1),
            TTSUpdateSettingsFrame(delta=delta),
            LLMTextFrame(" Bye."),
            LLMFullResponseEndFrame(),
        ],
        text_aggregation_mode=TextAggregationMode.TOKEN,
    )

    configs = [message for message in fake.sent if "model" in message]
    old, new = configs[0]["stream_id"], configs[1]["stream_id"]
    assert old != new
    assert {"text": "", "text_end": True, "stream_id": old} in fake.sent
    if delta.voice == "Emma":
        assert configs[1]["voice"] == "Emma"
    else:
        assert configs[1]["speed"] == 1.2

    old_words = [word.text for word in _words(down) if word.context_id == old]
    assert old_words == ["Hi", "there"]
    old_progress = [
        frame.accumulated_text
        for frame in down
        if isinstance(frame, AggregatedTextProgressFrame) and frame.context_id == old
    ]
    assert old_progress == ["Hi", "Hi there"]


@pytest.mark.asyncio
async def test_soniox_run_tts_configures_a_stream_it_has_not_opened(monkeypatch):
    # A stream ID first seen on this connection (e.g. after a reconnect) must
    # be configured before its text, or Soniox rejects it.
    fake = _FakeSoniox(on_text_end=lambda _stream_id, _text: [])
    _connect_to(monkeypatch, fake)
    service = SonioxTTSService(api_key="test-key")
    manager = TaskManager()
    await service.setup(frame_processor_setup(manager))
    try:
        async for _ in service.run_tts("Hello.", "stream-1"):
            pass
        async for _ in service.run_tts("Again.", "stream-1"):
            pass
    finally:
        await service.cleanup()
        for task in list(manager.current_tasks()):
            await manager.cancel_task(task)

    assert [m.get("stream_id") for m in fake.sent] == ["stream-1"] * 3
    assert "text" not in fake.sent[0]
    assert [m.get("text") for m in fake.sent[1:]] == ["Hello.", "Again."]


@pytest.mark.asyncio
async def test_soniox_error_code_sets_category(monkeypatch):
    _, up, _ = await _run(
        monkeypatch,
        [SleepFrame(0.2)],
        greeting=[
            {"error_code": 402, "error_type": "organization_balance_exhausted"},
            {"error_code": 401, "error_type": "unauthorized"},
            {"error_code": "oops"},
        ],
    )

    assert [error.category for error in _errors(up)] == [
        ErrorCategory.QUOTA,
        ErrorCategory.AUTHENTICATION,
        ErrorCategory.UNKNOWN,
    ]


@pytest.mark.asyncio
async def test_soniox_cancel_crossing_the_stream_end_is_not_an_error(monkeypatch):
    # The stream ends on Soniox's side as the interruption cancels it: Soniox's
    # `terminated` is on its way, and the cancel then finds no stream.
    _, up, fake = await _run(
        monkeypatch,
        [
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hello."),
            SleepFrame(0.1),
            InterruptionFrame(),
            SleepFrame(0.1),
        ],
        text_aggregation_mode=TextAggregationMode.TOKEN,
        on_text_end=lambda _stream_id, _text: [],
        on_cancel=lambda stream_id: [_terminated(stream_id), _stream_not_found(stream_id)],
    )

    stream_id = fake.sent[0]["stream_id"]
    assert {"stream_id": stream_id, "cancel": True} in fake.sent
    assert _errors(up) == []


@pytest.mark.asyncio
async def test_soniox_stream_not_found_for_a_stream_not_cancelled_is_an_error(monkeypatch):
    _, up, _ = await _run(monkeypatch, [SleepFrame(0.2)], greeting=[_stream_not_found("stream-1")])

    assert [error.category for error in _errors(up)] == [ErrorCategory.INVALID_REQUEST]


@pytest.mark.asyncio
async def test_soniox_run_tts_send_failure_yields_error_with_exception(monkeypatch):
    _connect_to(monkeypatch, _FailingSoniox(), _FakeSoniox())
    service = SonioxTTSService(api_key="test-key")
    manager = TaskManager()
    await service.setup(frame_processor_setup(manager))
    try:
        frames = [frame async for frame in service.run_tts("Hello.", "stream-1")]
    finally:
        await service.cleanup()
        for task in list(manager.current_tasks()):
            await manager.cancel_task(task)

    assert isinstance(frames[0], ErrorFrame)
    assert isinstance(frames[0].exception, ConnectionError)
    assert isinstance(frames[1], TTSStoppedFrame)


@pytest.mark.asyncio
async def test_soniox_connect_failure_reports_error_with_exception(monkeypatch):
    async def failing_websocket_connect(*args, **kwargs):
        raise TimeoutError("no answer")

    monkeypatch.setattr(
        "pipecat.services.websocket_service.websocket_connect", failing_websocket_connect
    )
    service = SonioxTTSService(api_key="test-key")

    _, up = await asyncio.wait_for(
        run_test(service, frames_to_send=[TTSSpeakFrame("Hello.")]), timeout=5
    )

    # The first error is the connection failing as the service starts, and it
    # carries the exception that failed it.
    assert isinstance(_errors(up)[0].exception, TimeoutError)


@pytest.mark.parametrize("language", [Language.NB, Language.NB_NO])
def test_norwegian_bokmal_maps_to_soniox_norwegian(language):
    assert language_to_soniox_tts_language(language) == "no"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode, tokens",
    [
        (TextAggregationMode.SENTENCE, ["Your total is $5.", " 10 people are ahead."]),
        (TextAggregationMode.TOKEN, ["Your", " total", " is", " $5", ".", " 10", " people", "."]),
    ],
)
async def test_soniox_texts_of_a_turn_join_with_the_spaces_of_the_reply(monkeypatch, mode, tokens):
    # Soniox joins the texts of a stream without a separator.
    _, _, fake = await _run(
        monkeypatch,
        [
            LLMFullResponseStartFrame(),
            *(LLMTextFrame(token) for token in tokens),
            LLMFullResponseEndFrame(),
        ],
        text_aggregation_mode=mode,
    )

    texts = [message for message in fake.sent if message.get("text")]
    assert len(texts) > 1
    assert len({message["stream_id"] for message in texts}) == 1
    assert "".join(message["text"] for message in texts).rstrip() == "".join(tokens)
