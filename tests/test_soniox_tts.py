#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import json
import unittest

import pytest
from websockets.protocol import State

from pipecat.frames.frames import (
    AggregatedTextFrame,
    AggregatedTextProgressFrame,
    TextType,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.services.settings import TTSSettings
from pipecat.services.soniox.tts import SonioxTTSService, language_to_soniox_tts_language
from pipecat.transcriptions.language import Language
from pipecat.utils.context.aggregated_frame_sequencer import AggregatedFrameSequencer
from pipecat.utils.context.word_completion_tracker import WordCompletionTracker
from pipecat.utils.string import TextPartForConcatenation, concatenate_aggregated_text


def _service(language: str | None) -> SonioxTTSService:
    service = SonioxTTSService.__new__(SonioxTTSService)
    service._name = "SonioxTTSService#0"
    service._settings = TTSSettings(language=language)
    service._partials = {}
    return service


def _timestamps(text: str, start: float = 0.0) -> dict:
    chars = list(text)
    return {
        "characters": chars,
        "character_start_times_seconds": [round(start + i * 0.1, 1) for i in range(len(chars))],
    }


def test_soniox_english_characters_assemble_into_words():
    service = _service("en")

    assert service._to_word_times("s1", _timestamps("Hi world. ")) == [
        ("Hi", 0.0),
        ("world.", 0.3),
    ]


def test_soniox_audio_tag_is_one_word_with_its_spaces():
    service = _service("en")

    assert [
        w for w, _ in service._to_word_times("s1", _timestamps("7. [neutral][long pause] Hi "))
    ] == [
        "7.",
        "[neutral][long pause]",
        "Hi",
    ]


def test_soniox_stressed_word_is_reported_without_its_asterisks():
    service = _service("en")

    assert [w for w, _ in service._to_word_times("s1", _timestamps("*Really* good "))] == [
        "Really",
        "good",
    ]


def test_soniox_english_partial_word_carries_across_messages():
    service = _service("en")

    assert service._to_word_times("s1", _timestamps("Hel")) == []
    assert service._to_word_times("s1", _timestamps("lo you ", start=0.3)) == [
        ("Hello", 0.0),
        ("you", 0.6),
    ]


def test_soniox_english_final_partial_word_is_buffered_for_terminated():
    service = _service("en")

    assert service._to_word_times("s1", _timestamps("Hi you")) == [("Hi", 0.0)]
    # The receive loop flushes this buffered word when Soniox sends `terminated`.
    assert service._partials["s1"] == ("you", 0.3)


def test_soniox_streams_buffer_partial_words_independently():
    service = _service("en")

    service._to_word_times("s1", _timestamps("Hel"))
    service._to_word_times("s2", _timestamps("wor", start=1.0))

    assert service._partials["s1"] == ("Hel", 0.0)
    assert service._partials["s2"] == ("wor", 1.0)

    assert service._to_word_times("s1", _timestamps("lo ", start=0.3)) == [("Hello", 0.0)]
    assert service._to_word_times("s2", _timestamps("ld ", start=1.3)) == [("world", 1.0)]


def test_soniox_timestamp_length_mismatch_returns_empty():
    service = _service("en")

    assert (
        service._to_word_times(
            "s1", {"characters": ["H", "i"], "character_start_times_seconds": [0.0]}
        )
        == []
    )
    assert "s1" not in service._partials


def test_soniox_japanese_timestamps_emit_per_character():
    service = _service("ja")

    assert service._to_word_times("s1", _timestamps("こんにちは、私")) == [
        ("こ", 0.0),
        ("ん", 0.1),
        ("に", 0.2),
        ("ち", 0.3),
        ("は", 0.4),
        ("私", 0.6),
    ]
    assert "s1" not in service._partials


def test_soniox_chinese_timestamps_emit_per_character():
    service = _service("zh")

    assert service._to_word_times("s1", _timestamps("你好，世界。")) == [
        ("你", 0.0),
        ("好", 0.1),
        ("世", 0.3),
        ("界", 0.4),
    ]


def test_soniox_japanese_tokens_concatenate_without_spaces():
    service = _service("ja")
    tokens = service._to_word_times("s1", _timestamps("こんにちは、私"))

    includes_inter_frame_spaces = service._is_chinese_or_japanese_language()
    assert (
        concatenate_aggregated_text(
            [
                TextPartForConcatenation(
                    word, includes_inter_part_spaces=includes_inter_frame_spaces
                )
                for word, _start in tokens
            ]
        )
        == "こんにちは私"
    )


def test_soniox_japanese_punctuation_recovered_by_word_tracker():
    # CJK tokens drop punctuation (isalnum filter), which is safe: the frame
    # sequencer's WordCompletionTracker matches tokens by alphanumeric content
    # only and commits spans of the original text, sweeping adjacent punctuation
    # into each consumed span.
    text = "こんにちは、私はAIです。"
    service = _service("ja")
    tokens = service._to_word_times("s1", _timestamps(text))

    tracker = WordCompletionTracker(text)
    complete = False
    for word, _start in tokens:
        complete = tracker.add_word_and_check_complete(word)

    assert complete
    assert tracker.get_accumulated_user_facing_text() == text


class TestSonioxUpdateSettingsFinalizesOldContext(unittest.IsolatedAsyncioTestCase):
    """A mid-reply voice/model/language/speed change re-mints the turn context. The
    old context's still-pending sentence must be finalized first, or the
    already-heard prefix's word-timestamps land on no slot and drop from the
    transcript.
    """

    async def _service_with_pending_prefix(self, old_ctx: str):
        service = SonioxTTSService.__new__(SonioxTTSService)
        service._name = "SonioxTTSService#0"
        service._settings = SonioxTTSService.Settings(
            model="tts-rt-v2",
            voice="Adrian",
            language=Language.EN,
            speed=None,
        )
        # Applying a settings delta reports the service usable again.
        service._is_usable = True
        service._expression_formatter = None
        # Real streaming sequencer with a mid-sentence prefix pending on the turn ctx.
        seq = AggregatedFrameSequencer(name=service._name, streaming=True)
        service._aggregated_frame_sequencer = seq
        service._turn_context_id = old_ctx
        for token in ("Hi", " there"):
            frame = AggregatedTextFrame(token, TextType.SENTENCE, raw_text=token)
            await seq.register_spoken(frame, old_ctx, token, append_to_context=True)
        assert seq._slots == []  # nothing promoted — sentence has no boundary yet

        pushed: list = []

        async def fake_push(frames, context_id):
            pushed.extend(frames)

        async def fake_flush(context_id=None):
            service._flushed = context_id

        service._flushed = None
        service._push_sequencer_frames = fake_push
        service.flush_audio = fake_flush
        service.audio_context_available = lambda context_id: True
        service.create_context_id = lambda: "ctx-new"
        return service, seq, pushed

    async def test_voice_change_finalizes_and_rescues_prefix(self):
        old_ctx = "ctx-old"
        service, seq, pushed = await self._service_with_pending_prefix(old_ctx)

        await service._update_settings(SonioxTTSService.Settings(voice="Emma"))

        # The old context's pending sentence was force-promoted into a real slot.
        self.assertEqual([s.frame.text for s in seq._slots], ["Hi there"])
        self.assertEqual(seq._slots[0].context_id, old_ctx)
        self.assertTrue(
            any(isinstance(f, AggregatedTextFrame) and f.text == "Hi there" for f in pushed)
        )
        self.assertEqual(service._flushed, old_ctx)
        self.assertEqual(service._turn_context_id, "ctx-new")

        # A word-timestamp for the flushed prefix (on the OLD context) still finds
        # the promoted slot and emits a progress frame.
        result = seq.process_word("Hi", pts=10, context_id=old_ctx)
        self.assertTrue(any(isinstance(f, TTSTextFrame) and f.text == "Hi" for f in result))
        progress = [f for f in result if isinstance(f, AggregatedTextProgressFrame)]
        self.assertEqual(len(progress), 1)
        self.assertEqual(progress[0].accumulated_text, "Hi")

    async def test_speed_change_also_finalizes(self):
        # Soniox additionally re-mints on a speed change, so it must finalize too.
        old_ctx = "ctx-old"
        service, seq, pushed = await self._service_with_pending_prefix(old_ctx)

        await service._update_settings(SonioxTTSService.Settings(speed=1.2))

        self.assertEqual([s.frame.text for s in seq._slots], ["Hi there"])
        self.assertEqual(service._turn_context_id, "ctx-new")


class _FakeWebsocket:
    state = State.OPEN

    def __init__(self):
        self.sent: list[dict] = []

    async def send(self, message: str):
        self.sent.append(json.loads(message))


@pytest.mark.asyncio
async def test_soniox_run_tts_configures_a_stream_it_has_not_opened():
    # A stream ID first seen on this connection (e.g. after a reconnect) must
    # be configured before its text, or Soniox rejects it.
    service = SonioxTTSService(api_key="test-key")
    service._websocket = _FakeWebsocket()

    async for _ in service.run_tts("Hello.", "stream-1"):
        pass
    async for _ in service.run_tts("Again.", "stream-1"):
        pass

    sent = service._websocket.sent
    assert [m.get("stream_id") for m in sent] == ["stream-1"] * 3
    assert "text" not in sent[0]
    assert [m.get("text") for m in sent[1:]] == ["Hello.", "Again."]


class _FakeReceivingWebsocket(_FakeWebsocket):
    def __init__(self, messages: list[dict]):
        super().__init__()
        self._messages = messages

    async def __aiter__(self):
        for message in self._messages:
            yield json.dumps(message)


@pytest.mark.asyncio
async def test_soniox_error_code_sets_category(monkeypatch):
    from pipecat.utils.errors import ErrorCategory

    service = SonioxTTSService(api_key="test-key")
    categories = []

    async def fake_push_error(*args, **kwargs):
        categories.append(kwargs.get("category"))

    monkeypatch.setattr(service, "push_error", fake_push_error)
    service._websocket = _FakeReceivingWebsocket(
        [
            {"error_code": 402, "error_type": "organization_balance_exhausted"},
            {"error_code": 401, "error_type": "unauthorized"},
            {"error_code": "oops"},
        ]
    )

    await service._receive_messages()

    assert categories == [ErrorCategory.QUOTA, ErrorCategory.AUTHENTICATION, None]


def _stream_not_found(stream_id: str) -> dict:
    return {
        "stream_id": stream_id,
        "error_code": 400,
        "error_type": "invalid_stream_state",
        "error_message": f"Stream {stream_id} not found. Send a start message first.",
    }


@pytest.mark.asyncio
async def test_soniox_cancel_crossing_the_stream_end_is_not_an_error(monkeypatch):
    # The stream ends on Soniox's side as the interruption cancels it: Soniox's
    # `terminated` is on its way, and the cancel then finds no stream.
    service = SonioxTTSService(api_key="test-key")
    errors = []

    async def fake_push_error(*args, **kwargs):
        errors.append(kwargs)

    monkeypatch.setattr(service, "push_error", fake_push_error)
    service._websocket = _FakeReceivingWebsocket(
        [{"stream_id": "stream-1", "terminated": True}, _stream_not_found("stream-1")]
    )

    await service._send_config("stream-1")
    await service.on_audio_context_interrupted("stream-1")
    await service._receive_messages()

    assert service._websocket.sent[-1] == {"stream_id": "stream-1", "cancel": True}
    assert errors == []


@pytest.mark.asyncio
async def test_soniox_stream_not_found_for_a_stream_not_cancelled_is_an_error(monkeypatch):
    from pipecat.utils.errors import ErrorCategory

    service = SonioxTTSService(api_key="test-key")
    categories = []

    async def fake_push_error(*args, **kwargs):
        categories.append(kwargs.get("category"))

    monkeypatch.setattr(service, "push_error", fake_push_error)
    service._websocket = _FakeReceivingWebsocket([_stream_not_found("stream-1")])

    await service._receive_messages()

    assert categories == [ErrorCategory.INVALID_REQUEST]


@pytest.mark.asyncio
async def test_soniox_run_tts_send_failure_yields_error_with_exception(monkeypatch):
    from pipecat.frames.frames import ErrorFrame

    class _FailingWebsocket(_FakeWebsocket):
        async def send(self, message: str):
            raise ConnectionError("socket closed")

    service = SonioxTTSService(api_key="test-key")
    service._websocket = _FailingWebsocket()

    async def fake_noop(*args, **kwargs):
        pass

    monkeypatch.setattr(service, "_connect", fake_noop)
    monkeypatch.setattr(service, "_disconnect", fake_noop)

    frames = [frame async for frame in service.run_tts("Hello.", "stream-1")]

    assert isinstance(frames[0], ErrorFrame)
    assert isinstance(frames[0].exception, ConnectionError)
    assert isinstance(frames[1], TTSStoppedFrame)


@pytest.mark.asyncio
async def test_soniox_connect_failure_reports_error_with_exception():
    from websockets.asyncio.server import serve
    from websockets.exceptions import InvalidStatus

    from pipecat.frames.frames import ErrorFrame, TTSSpeakFrame
    from pipecat.tests.utils import run_test

    async def refuse(connection, request):
        return connection.respond(503, "unavailable")

    async with serve(lambda websocket: None, "127.0.0.1", 0, process_request=refuse) as server:
        port = server.sockets[0].getsockname()[1]
        service = SonioxTTSService(api_key="test-key", url=f"ws://127.0.0.1:{port}")
        _, up_frames = await run_test(
            service,
            frames_to_send=[TTSSpeakFrame("Hello.")],
            expected_down_frames=None,
            expected_up_frames=None,
        )

    refused = [f for f in up_frames if isinstance(f, ErrorFrame) and "HTTP 503" in f.error]
    assert refused
    assert all(isinstance(f.exception, InvalidStatus) for f in refused)


@pytest.mark.parametrize("language", [Language.NB, Language.NB_NO])
def test_norwegian_bokmal_maps_to_soniox_norwegian(language):
    assert language_to_soniox_tts_language(language) == "no"
