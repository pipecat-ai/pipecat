#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the ElevenLabs TTS services."""

import asyncio
import base64
import json
import unittest
import unittest.mock
from collections.abc import Callable, Sequence
from typing import Any

import pytest
from loguru import logger
from websockets.exceptions import ConnectionClosedOK
from websockets.frames import Close
from websockets.protocol import State

from pipecat.adapters.tts.base_expression_adapter import BaseExpressionAdapter
from pipecat.adapters.tts.services.elevenlabs_adapter import ElevenLabsAudioTagExpressionAdapter
from pipecat.clocks.system_clock import SystemClock
from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
    TTSMetadataFrame,
    TTSSpeakFrame,
    TTSTextFrame,
    TTSUpdateSettingsFrame,
)
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.frame_processor import FrameProcessorSetup
from pipecat.services.elevenlabs.tts import (
    ElevenLabsHttpTTSService,
    ElevenLabsTTSService,
    PronunciationDictionaryLocator,
    calculate_word_times,
)
from pipecat.services.elevenlabs.tts_base import (
    ELEVENLABS_MODEL_LANGUAGES,
    ELEVENLABS_V2_5_LANGUAGES,
    ELEVENLABS_V3_LANGUAGES,
    ELEVENLABS_V4_LANGUAGES,
    elevenlabs_language_code,
    language_to_elevenlabs_language,
)
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transcriptions.language import Language
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.utils.string import TextPartForConcatenation, concatenate_aggregated_text

#: 0.1s of 24 kHz silence, base64-encoded as the server sends audio.
_AUDIO = base64.b64encode(b"\x00\x00" * 2400).decode("ascii")


def _chunk(text: str, ms: int = 100) -> dict[str, list[Any]]:
    """A websocket alignment chunk giving each character ``ms`` milliseconds."""
    chars = list(text)
    return {
        "chars": chars,
        "charStartTimesMs": [i * ms for i in range(len(chars))],
        "charDurationsMs": [ms for _ in chars],
    }


def _alignments(*texts: str) -> list[dict]:
    return [{"alignment": _chunk(text)} for text in texts]


class _FakeWebSocket:
    """Stands in for the ElevenLabs multi-stream websocket.

    Records what the service sends and answers each message with
    ``replies_to()``: by default, a closed context gets its isFinal.
    """

    def __init__(self):
        self.state = State.OPEN
        self.sent: list[dict] = []
        self._incoming: asyncio.Queue[str] = asyncio.Queue()

    async def send(self, data: str):
        message = json.loads(data)
        self.sent.append(message)
        for reply in self.replies_to(message):
            self.receive(reply)

    def replies_to(self, message: dict) -> list[dict]:
        if message.get("close_context"):
            return [{"contextId": message["context_id"], "isFinal": True}]
        return []

    def receive(self, message: dict):
        self._incoming.put_nowait(json.dumps(message))

    async def wait_closed(self):
        pass

    async def close(self):
        self.state = State.CLOSED

    async def __aiter__(self):
        while True:
            yield await self._incoming.get()


class _SpeakingWebSocket(_FakeWebSocket):
    """Answers each text with audio, one message per entry of ``alignments``."""

    def __init__(self, alignments: list[dict]):
        super().__init__()
        self._alignments = alignments

    def replies_to(self, message: dict) -> list[dict]:
        if message.get("text", "").strip():
            context_id = message["context_id"]
            return [
                {"contextId": context_id, "audio": _AUDIO, **alignment}
                for alignment in self._alignments
            ]
        return super().replies_to(message)


def _serve(monkeypatch, websocket_factory: Callable[[], _FakeWebSocket]) -> list[str]:
    """Connect the service to fake websockets; returns the URLs it connects to."""
    urls = []

    async def connect(uri, **kwargs):
        urls.append(uri)
        return websocket_factory()

    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", connect)
    return urls


def _make_service(**kwargs) -> ElevenLabsTTSService:
    return ElevenLabsTTSService(
        api_key="test-key",
        settings=ElevenLabsTTSService.Settings(
            voice="test-voice",
            stability=0.55,
            similarity_boost=0.85,
            use_speaker_boost=True,
            speed=0.81,
        ),
        **kwargs,
    )


def _text_frames(frames: Sequence[Frame]) -> list[TTSTextFrame]:
    return [f for f in frames if isinstance(f, TTSTextFrame)]


def _words(frames: Sequence[Frame]) -> list[str]:
    return [f.text for f in _text_frames(frames)]


def _starts(frames: Sequence[Frame]) -> dict[str, float]:
    """Each word's start, in seconds from the first word's."""
    text_frames = _text_frames(frames)
    first = text_frames[0].pts
    return {f.text: (f.pts - first) / 1e9 for f in text_frames}


async def _speak(
    monkeypatch,
    text: str,
    alignments: list[dict],
    *,
    service: ElevenLabsTTSService | None = None,
) -> list[TTSTextFrame]:
    """Speak ``text`` to a server that answers with ``alignments``; returns the words.

    Words the alignment doesn't time come last, as one frame of the text left.
    """
    _serve(monkeypatch, lambda: _SpeakingWebSocket(alignments))
    down, _ = await run_test(service or _make_service(), frames_to_send=[TTSSpeakFrame(text)])
    return _text_frames(down)


def _concatenate(frames: list[TTSTextFrame]) -> str:
    return concatenate_aggregated_text(
        [
            TextPartForConcatenation(
                f.text, includes_inter_part_spaces=f.includes_inter_frame_spaces
            )
            for f in frames
        ]
    )


@pytest.mark.asyncio
async def test_elevenlabs_flash_alignment_preserves_inter_word_chunk_space(monkeypatch):
    frames = await _speak(
        monkeypatch,
        "Why did the math book look so sad? Because it had too many problems.",
        _alignments(
            " Why did the math book",
            " look so sad? ",
            " Because it had too m",
            "any problems. ",
        ),
    )

    assert [f.text for f in frames] == [
        "Why",
        "did",
        "the",
        "math",
        "book",
        "look",
        "so",
        "sad?",
        "Because",
        "it",
        "had",
        "too",
        "many",
        "problems.",
    ]


def _service_in(language: Language) -> ElevenLabsTTSService:
    return ElevenLabsTTSService(
        api_key="test-key",
        settings=ElevenLabsTTSService.Settings(voice="test-voice", language=language),
    )


@pytest.mark.asyncio
async def test_elevenlabs_japanese_timestamp_chunks_reassemble_without_spaces(monkeypatch):
    frames = await _speak(
        monkeypatch,
        "どんなことでも気軽に相談してくださいね。",
        _alignments("どんなことでも気 ", "軽に相談してくださいね。 "),
        service=_service_in(Language.JA),
    )

    assert [f.text for f in frames] == ["どんなことでも気", "軽に相談してくださいね。"]
    assert _concatenate(frames) == "どんなことでも気軽に相談してくださいね。"


@pytest.mark.asyncio
async def test_elevenlabs_chinese_timestamp_chunks_reassemble_without_spaces(monkeypatch):
    frames = await _speak(
        monkeypatch,
        "你好，我是你的智能助手。",
        _alignments("你好，我是 ", "你的智能助手。 "),
        service=_service_in(Language.ZH_CN),
    )

    assert [f.text for f in frames] == ["你好，我是", "你的智能助手。"]
    assert _concatenate(frames) == "你好，我是你的智能助手。"


@pytest.mark.asyncio
async def test_elevenlabs_english_timestamp_chunks_reassemble_with_spaces(monkeypatch):
    frames = await _speak(
        monkeypatch, "Hello world.", _alignments("Hello world. "), service=_service_in(Language.EN)
    )

    assert _concatenate(frames) == "Hello world."


@pytest.mark.parametrize(
    "language, includes_spaces",
    [
        (Language.JA, True),
        (Language.ZH_CN, True),
        (Language.YUE, True),
        (Language.EN, False),
    ],
)
@pytest.mark.asyncio
async def test_elevenlabs_timestamp_spacing_languages(monkeypatch, language, includes_spaces):
    frames = await _speak(monkeypatch, "Hi", _alignments("Hi "), service=_service_in(language))

    assert [f.includes_inter_frame_spaces for f in frames] == [includes_spaces]


@pytest.mark.asyncio
async def test_elevenlabs_alignment_strips_only_utterance_leading_spaces(monkeypatch):
    # A space leading a later chunk separates the word cut off before it.
    frames = await _speak(monkeypatch, "Hello world", _alignments("  Hello", " world"))

    assert [f.text for f in frames] == ["Hello", "world"]


# Both alignments time the same words: "there." starts 0.6s in by the original
# alignment and 1.2s in by the normalized one.
_ORIGINAL = _chunk("Hello there. ")
_NORMALIZED = _chunk("Hello there. ", ms=200)


async def _there_start(monkeypatch, message: dict, service: ElevenLabsTTSService) -> float | None:
    """When "there." starts, or None when no alignment timed it."""
    frames = await _speak(monkeypatch, "Hello there.", [message], service=service)
    if [f.text for f in frames] == ["Hello there."]:
        return None
    return _starts(frames)["there."]


@pytest.mark.parametrize(
    "message, expected",
    [
        pytest.param(
            {"alignment": _ORIGINAL, "normalizedAlignment": _NORMALIZED}, 0.6, id="prefers-original"
        ),
        pytest.param({"normalizedAlignment": _NORMALIZED}, 1.2, id="missing"),
        pytest.param({"alignment": None, "normalizedAlignment": _NORMALIZED}, 1.2, id="null"),
        pytest.param({}, None, id="both-missing"),
    ],
)
@pytest.mark.asyncio
async def test_alignment_choice_by_default(monkeypatch, message, expected):
    """The original alignment is used, falling back to the normalized one."""
    start = await _there_start(monkeypatch, message, _make_service())

    assert start == pytest.approx(expected)


def _service_with_dictionary() -> ElevenLabsTTSService:
    with pytest.warns(DeprecationWarning):
        return _make_service(
            pronunciation_dictionary_locators=[
                PronunciationDictionaryLocator(pronunciation_dictionary_id="dict", version_id="1")
            ]
        )


@pytest.mark.parametrize(
    "message, expected",
    [
        pytest.param(
            {"alignment": _ORIGINAL, "normalizedAlignment": _NORMALIZED},
            1.2,
            id="prefers-normalized",
        ),
        pytest.param({"alignment": _ORIGINAL}, 0.6, id="missing"),
        pytest.param({"alignment": None, "normalizedAlignment": None}, None, id="both-null"),
    ],
)
@pytest.mark.asyncio
async def test_alignment_choice_with_a_pronunciation_dictionary(monkeypatch, message, expected):
    """A pronunciation dictionary makes the normalized alignment the one used."""
    start = await _there_start(monkeypatch, message, _service_with_dictionary())

    assert start == pytest.approx(expected)


# ---------------------------------------------------------------------------
# Keepalive vs context-init race
#
# The keepalive must only stamp a context_id once its context-init (carrying
# voice_settings) has been sent. Stamping it earlier makes the keepalive the
# context's first message, with no voice_settings, and ElevenLabs rejects the
# later context-init with a 1008 policy violation.
# ---------------------------------------------------------------------------


@pytest.fixture
def fast_keepalive(monkeypatch):
    """Send the service's 10-second keepalive every 20ms."""
    sleep = asyncio.sleep
    shortened = []

    async def fast_sleep(delay, *args, **kwargs):
        if delay == 10:
            shortened.append(delay)
            delay = 0.02
        return await sleep(delay, *args, **kwargs)

    monkeypatch.setattr(asyncio, "sleep", fast_sleep)
    yield
    assert shortened, "the keepalive interval is no longer 10 s"


def _is_keepalive(message: dict) -> bool:
    return message.get("text") == ""


async def _keepalives(monkeypatch, frames: list[Frame]) -> tuple[list[dict], list[dict], str]:
    """Run ``frames``; returns the keepalives sent before and after the context-init,
    and the context it opened."""
    websocket = _SpeakingWebSocket(_alignments("Hello there. "))
    _serve(monkeypatch, lambda: websocket)
    await run_test(_make_service(), frames_to_send=frames)

    init = next(
        (i for i, m in enumerate(websocket.sent) if "voice_settings" in m), len(websocket.sent)
    )
    context_id = websocket.sent[init]["context_id"] if init < len(websocket.sent) else ""
    before = [m for m in websocket.sent[:init] if _is_keepalive(m)]
    after = [m for m in websocket.sent[init:] if _is_keepalive(m)]
    return before, after, context_id


@pytest.mark.asyncio
async def test_keepalive_does_not_stamp_context_before_init(monkeypatch, fast_keepalive):
    """During the pre-init window the keepalive must not stamp the new context_id."""
    # The turn's context exists from the start of the LLM response, before any
    # text opens it on the server.
    before, _, _ = await _keepalives(
        monkeypatch,
        [LLMFullResponseStartFrame(), SleepFrame(sleep=0.2), LLMFullResponseEndFrame()],
    )

    assert before
    assert all(m == {"text": ""} for m in before)


@pytest.mark.asyncio
async def test_keepalive_stamps_context_after_init(monkeypatch, fast_keepalive):
    """Once the context-init has been sent, the keepalive targets that context."""
    _, after, context_id = await _keepalives(
        monkeypatch,
        [
            LLMFullResponseStartFrame(),
            # The first sentence goes out once the next one starts.
            LLMTextFrame("Hello there. Bye"),
            SleepFrame(sleep=0.2),
            LLMFullResponseEndFrame(),
        ],
    )

    assert after
    assert after[0] == {"text": "", "context_id": context_id}


@pytest.mark.asyncio
async def test_keepalive_without_active_context_sends_empty(monkeypatch, fast_keepalive):
    """With no active context, the keepalive sends a plain empty message."""
    before, after, _ = await _keepalives(monkeypatch, [SleepFrame(sleep=0.2)])

    assert before
    assert after == []
    assert all(m == {"text": ""} for m in before)


class _FakeHttpResponse:
    """A 200 response streaming the given JSON lines."""

    status = 200

    def __init__(self, lines: list[dict]):
        self.content = self._lines([json.dumps(line).encode() + b"\n" for line in lines])

    async def _lines(self, lines):
        for line in lines:
            yield line

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


class _FakeHttpSession:
    """Records each POST and answers it with ``lines``."""

    def __init__(self, lines: list[dict] | None = None):
        self.payloads: list[dict] = []
        self.params: list[dict] = []
        self._lines = lines or []

    def post(self, url, json=None, headers=None, params=None):
        self.payloads.append(json)
        self.params.append(params)
        return _FakeHttpResponse(self._lines)


async def _http_payloads_for_model(model: str) -> list[dict]:
    """The payloads of a two-sentence turn."""
    session = _FakeHttpSession([{"audio_base64": _AUDIO}])
    service = ElevenLabsHttpTTSService(
        api_key="test-key",
        aiohttp_session=session,
        settings=ElevenLabsHttpTTSService.Settings(voice="test-voice", model=model),
    )
    await run_test(
        service,
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hello! "),
            LLMTextFrame("How can I assist you today?"),
            LLMFullResponseEndFrame(),
        ],
    )
    return session.payloads


@pytest.mark.asyncio
async def test_http_payload_includes_previous_text_when_supported():
    payloads = await _http_payloads_for_model("eleven_flash_v2_5")
    assert "previous_text" not in payloads[0]
    assert payloads[1]["previous_text"] == "Hello!"


@pytest.mark.parametrize("model", ["eleven_v3", "eleven_v3_conversational"])
@pytest.mark.asyncio
async def test_http_payload_omits_previous_text_for_eleven_v3_models(model: str):
    payloads = await _http_payloads_for_model(model)
    assert len(payloads) == 2
    assert all("previous_text" not in payload for payload in payloads)


# ---------------------------------------------------------------------------
# Disconnect vs server-initiated close race
#
# When the server closes the websocket first (normal during teardown), the
# close-handshake send on disconnect raises ConnectionClosed. That must not be
# reported as a pipeline error: a non-fatal ErrorFrame here can e.g. trigger a
# spurious ServiceSwitcherStrategyFailover switch on shutdown.
# ---------------------------------------------------------------------------


class _ClosedByServerWebSocket(_FakeWebSocket):
    """A websocket the server has closed: asking it to close fails with a normal close."""

    async def send(self, data: str):
        await super().send(data)
        if self.sent[-1].get("close_socket"):
            raise ConnectionClosedOK(Close(1001, "going away"), Close(1001, "going away"), True)


@pytest.mark.asyncio
async def test_disconnect_does_not_push_error_when_server_closed_first(monkeypatch):
    """A ConnectionClosed during the disconnect handshake is not a pipeline error."""
    websocket = _ClosedByServerWebSocket()
    _serve(monkeypatch, lambda: websocket)

    _, up = await run_test(_make_service(), frames_to_send=[])

    assert {"close_socket": True} in websocket.sent
    assert not [f for f in up if isinstance(f, ErrorFrame)]


class _DisconnectWebSocket(_FakeWebSocket):
    """Fake websocket that records sends and closes once it is told to."""

    async def wait_closed(self):
        pass

    async def close(self):
        self.state = State.CLOSED


@pytest.mark.asyncio
async def test_disconnect_closes_every_context_before_close_socket():
    """ElevenLabs ignores close_socket while a context is open, the default one included."""
    service = _make_service()
    websocket = _DisconnectWebSocket()
    service._websocket = websocket
    service.get_audio_contexts = lambda: ["ctx-1", "ctx-2"]

    await service._disconnect_websocket()

    assert websocket.sent == [
        {"close_context": True},
        {"context_id": "ctx-1", "close_context": True},
        {"context_id": "ctx-2", "close_context": True},
        {"close_socket": True},
    ]
    assert service._websocket is None


@pytest.mark.asyncio
async def test_disconnect_closes_default_context_when_no_audio_context_is_open():
    service = _make_service()
    websocket = _DisconnectWebSocket()
    service._websocket = websocket

    await service._disconnect_websocket()

    assert websocket.sent == [{"close_context": True}, {"close_socket": True}]


if __name__ == "__main__":
    unittest.main()


@pytest.mark.asyncio
async def test_text_normalization_change_reconnects(monkeypatch):
    """apply_text_normalization is a query parameter of the websocket URL."""
    urls = _serve(monkeypatch, _FakeWebSocket)

    await run_test(
        _make_service(),
        frames_to_send=[
            TTSUpdateSettingsFrame(
                delta=ElevenLabsTTSService.Settings(apply_text_normalization="on")
            )
        ],
    )

    assert len(urls) == 2
    assert "apply_text_normalization" not in urls[0]
    assert "apply_text_normalization=on" in urls[1]


def test_v3_language_set_extends_the_v2_5_set():
    """Eleven v3 adds languages; it never drops one Flash and Turbo support."""
    assert ELEVENLABS_V2_5_LANGUAGES < ELEVENLABS_V3_LANGUAGES
    assert len(ELEVENLABS_V2_5_LANGUAGES) == 32
    assert len(ELEVENLABS_V3_LANGUAGES) == 74


def test_v4_language_set_extends_the_v3_set():
    """Eleven v4 adds languages; it never drops one Eleven v3 supports."""
    assert ELEVENLABS_V3_LANGUAGES < ELEVENLABS_V4_LANGUAGES
    assert len(ELEVENLABS_V4_LANGUAGES) == 84


def test_language_code_is_gated_by_model():
    """A language the model doesn't cover is dropped rather than sent."""
    # Welsh is v3-only.
    assert elevenlabs_language_code("eleven_v3_conversational", "cy") == "cy"
    assert elevenlabs_language_code("eleven_flash_v2_5", "cy") is None
    # German is common to both.
    assert elevenlabs_language_code("eleven_flash_v2_5", "de") == "de"
    assert elevenlabs_language_code("eleven_v3", "de") == "de"
    # Cantonese is v4-only.
    assert elevenlabs_language_code("eleven_v4_turbo", "yue") == "yue"
    assert elevenlabs_language_code("eleven_v4", "yue") == "yue"
    assert elevenlabs_language_code("eleven_v3", "yue") is None


def test_models_without_language_support_send_no_code():
    """Models absent from the mapping take no language code at all."""
    assert "eleven_multilingual_v2" not in ELEVENLABS_MODEL_LANGUAGES
    assert elevenlabs_language_code("eleven_multilingual_v2", "de") is None
    assert elevenlabs_language_code(None, "de") is None


def test_no_language_requested_is_not_a_warning_case():
    """Omitting a language is normal, not a mismatch."""
    assert elevenlabs_language_code("eleven_v3", None) is None
    assert elevenlabs_language_code("eleven_v3", "") is None


def test_every_mapped_language_is_accepted_by_some_model():
    """The enum map and the per-model sets can't drift apart."""

    for language in Language:
        code = language_to_elevenlabs_language(language)
        if code in ELEVENLABS_V3_LANGUAGES:
            assert elevenlabs_language_code("eleven_v3", code) == code
        if code in ELEVENLABS_V4_LANGUAGES:
            assert elevenlabs_language_code("eleven_v4_turbo", code) == code


@pytest.mark.parametrize("model", ["eleven_v3", "eleven_v4_turbo"])
def test_websocket_service_warns_on_v3_v4_models(model):
    """The multi-stream TTS endpoint serves no v3/v4 model; the handshake
    rejects one with a 400 that leaves the processor unusable, so a clear
    warning with a pointer to the classes that do serve them beats it."""
    warnings: list[str] = []
    handler_id = logger.add(lambda message: warnings.append(str(message)), level="WARNING")
    try:
        service = ElevenLabsTTSService(
            api_key="test-key",
            settings=ElevenLabsTTSService.Settings(voice="test-voice", model=model),
        )
    finally:
        logger.remove(handler_id)

    assert service.settings.model == model
    assert any(model in w and "ElevenLabsDialogueTTSService" in w for w in warnings)


def test_websocket_service_accepts_flash_models_without_a_warning():
    warnings: list[str] = []
    handler_id = logger.add(lambda message: warnings.append(str(message)), level="WARNING")
    try:
        ElevenLabsTTSService(
            api_key="test-key",
            settings=ElevenLabsTTSService.Settings(voice="test-voice", model="eleven_flash_v2_5"),
        )
    finally:
        logger.remove(handler_id)

    assert not [w for w in warnings if "v3/v4" in w or "does not serve" in w]


@pytest.mark.asyncio
async def test_wordless_alignment_still_advances_the_clock(monkeypatch):
    """Trailing punctuation can arrive on its own; its span must not be dropped."""
    frames = await _speak(monkeypatch, "Hi there! Bye", _alignments("Hi there", "!", " Bye "))

    assert [f.text for f in frames] == ["Hi", "there!", "Bye"]
    # "Bye" starts after the 8 characters of the first chunk, the "!", and its space.
    assert _starts(frames)["Bye"] == pytest.approx(0.8 + 0.1 + 0.1)


def test_word_ends_run_to_the_end_of_the_following_space():
    """A word ends where the space after it ends, even when it spans two chunks."""
    first, partial, start = calculate_word_times(_chunk("Hi the"), 0.0, word_ends=True)
    assert first == [("Hi", 0.0, pytest.approx(0.3))]

    second, _, _ = calculate_word_times(_chunk("re "), 0.6, partial, start, word_ends=True)
    # "re " starts 0.6s in; its space starts 0.2s later and lasts 0.1s.
    assert second == [("there", pytest.approx(0.3), pytest.approx(0.9))]


class _HeldFinalWebSocket(_SpeakingWebSocket):
    """Holds back the first context's isFinal; logs what goes each way.

    With ``until_second``, the isFinal waits for "Second." to arrive, so the
    service sends it while the first context is still open. Without it, the
    isFinal comes a moment after the context closes.
    """

    def __init__(self, until_second: bool):
        super().__init__(_alignments("Hi "))
        self.log: list[tuple[str, dict]] = []
        self._until_second = until_second
        self._held: dict | None = None
        self._first_closed = False

    async def send(self, data: str):
        self.log.append(("sent", json.loads(data)))
        await super().send(data)

    def replies_to(self, message: dict) -> list[dict]:
        if message.get("text") == "Second." and self._held:
            self.receive(self._held)
            self._held = None
        if message.get("close_context") and not self._first_closed:
            self._first_closed = True
            final = {"contextId": message["context_id"], "isFinal": True}
            if self._until_second:
                self._held = final
            else:
                asyncio.get_running_loop().call_later(0.1, self.receive, final)
            return []
        return super().replies_to(message)

    def receive(self, message: dict):
        self.log.append(("received", message))
        super().receive(message)


@pytest.mark.parametrize("pause", [False, True])
@pytest.mark.asyncio
async def test_pause_frame_processing_is_configurable(monkeypatch, pause):
    """Contexts overlap by default; turning the pause on holds frames per turn."""
    # Unpaused, "Second." has to go out while the first context is open. A
    # service that pauses waits for the context to end, which the long stop
    # frame timeout puts past the test's own.
    websocket = _HeldFinalWebSocket(until_second=not pause)
    _serve(monkeypatch, lambda: websocket)

    async with asyncio.timeout(5):
        await run_test(
            _make_service(pause_frame_processing=pause, stop_frame_timeout_s=10),
            frames_to_send=[TTSSpeakFrame("First."), TTSSpeakFrame("Second.")],
        )

    first_final = next(
        i for i, (way, m) in enumerate(websocket.log) if way == "received" and m.get("isFinal")
    )
    second_text = next(
        i
        for i, (way, m) in enumerate(websocket.log)
        if way == "sent" and m.get("text") == "Second."
    )
    assert (second_text > first_final) is pause


class _TwoContextWebSocket(_FakeWebSocket):
    """Answers once two contexts have sent text, interleaving their alignment.

    Each entry of ``script`` is the index of a context, in the order its text
    arrived, and an alignment chunk for it.
    """

    def __init__(self, script: list[tuple[int, str]]):
        super().__init__()
        self._script = script
        self._contexts: list[str] = []
        self._closed: list[str] = []

    def replies_to(self, message: dict) -> list[dict]:
        if message.get("close_context"):
            self._closed.append(message["context_id"])
        elif message.get("text", "").strip():
            self._contexts.append(message["context_id"])
        if len(self._contexts) < 2:
            return []
        replies = [
            {"contextId": self._contexts[index], "audio": _AUDIO, "alignment": _chunk(text)}
            for index, text in self._script
        ]
        replies += [{"contextId": context_id, "isFinal": True} for context_id in self._closed]
        self._script, self._closed = [], []
        return replies


@pytest.mark.asyncio
async def test_interleaved_contexts_align_words_independently(monkeypatch):
    """Alignment for concurrent contexts arrives interleaved on one socket; a word
    split across one context's chunks must not pick up another context's
    characters or clock."""
    websocket = _TwoContextWebSocket([(0, "Hello wor"), (1, "Good mor"), (0, "ld "), (1, "ning ")])
    _serve(monkeypatch, lambda: websocket)

    down, _ = await run_test(
        _make_service(),
        frames_to_send=[TTSSpeakFrame("Hello world."), TTSSpeakFrame("Good morning.")],
    )

    frames = _text_frames(down)
    assert [f.text for f in frames] == ["Hello", "world", "Good", "morning"]
    # "world" starts at "wor" in the first context's first chunk; "morning" at
    # "mor" in the second's.
    assert _starts(frames[:2])["world"] == pytest.approx(0.6)
    assert _starts(frames[2:])["morning"] == pytest.approx(0.5)


class _LateAlignmentWebSocket(_SpeakingWebSocket):
    """Keeps sending a context's alignment after the service closes it again."""

    def __init__(self):
        super().__init__(_alignments("Hello "))
        self._closes = 0

    def replies_to(self, message: dict) -> list[dict]:
        if not message.get("close_context"):
            return super().replies_to(message)
        self._closes += 1
        if self._closes < 2:
            return []
        context_id = message["context_id"]
        return [
            {"contextId": context_id, "alignment": _chunk("there wor")},
            {"contextId": context_id, "alignment": _chunk("ld ")},
            {"contextId": context_id, "isFinal": True},
        ]


@pytest.mark.asyncio
async def test_interrupted_context_late_alignment_is_ignored(monkeypatch):
    """Alignment the server sends after an interruption must not bring back the
    context's word clock, which nothing would remove again."""
    websocket = _LateAlignmentWebSocket()
    _serve(monkeypatch, lambda: websocket)
    service = _make_service()

    down, _ = await run_test(
        service,
        frames_to_send=[
            TTSSpeakFrame("Hello there world."),
            SleepFrame(sleep=0.2),
            InterruptionFrame(),
            SleepFrame(sleep=0.2),
        ],
    )

    assert _words(down) == ["Hello"]
    # Word clocks aren't public; a late chunk re-creating one would leak it.
    assert not service._word_clocks, "late alignment re-created the word clock"


@pytest.mark.parametrize(
    "model, adapter",
    [
        ("eleven_flash_v2_5", BaseExpressionAdapter),
        ("eleven_multilingual_v2", BaseExpressionAdapter),
        ("eleven_v3", ElevenLabsAudioTagExpressionAdapter),
        ("eleven_v4_turbo", ElevenLabsAudioTagExpressionAdapter),
    ],
)
def test_http_expression_adapter_follows_the_model(model, adapter):
    service = ElevenLabsHttpTTSService(
        api_key="test-key",
        aiohttp_session=_FakeHttpSession(),
        settings=ElevenLabsHttpTTSService.Settings(voice="test-voice", model=model),
    )
    assert type(service.get_expression_adapter()) is adapter


@pytest.mark.asyncio
async def test_http_model_change_to_one_without_audio_tags_is_broadcast():
    service = ElevenLabsHttpTTSService(
        api_key="test-key",
        aiohttp_session=_FakeHttpSession(),
        settings=ElevenLabsHttpTTSService.Settings(voice="test-voice", model="eleven_v3"),
    )

    _, up = await run_test(
        service,
        frames_to_send=[
            TTSUpdateSettingsFrame(
                delta=ElevenLabsHttpTTSService.Settings(model="eleven_flash_v2_5")
            )
        ],
        pipeline_params=PipelineParams(enable_expressive_conversation=True),
    )

    metadata = [f for f in up if isinstance(f, TTSMetadataFrame)]
    assert metadata[0].expression is not None
    assert metadata[-1].expression is None


def _http_chunk(text: str) -> dict:
    return {
        "alignment": {
            "characters": list(text),
            "character_start_times_seconds": [i * 0.1 for i in range(len(text))],
            "character_end_times_seconds": [(i + 1) * 0.1 for i in range(len(text))],
        }
    }


async def _http_reported_words(
    service: ElevenLabsHttpTTSService, text: str, *, expressive: bool
) -> list[str]:
    """The words run_tts reports for ``text``."""
    reported = []

    async def _record(word_times, *args, **kwargs):
        reported.extend(word for word, *_ in word_times)

    service.add_word_timestamps = _record
    await service.setup(
        FrameProcessorSetup(
            clock=SystemClock(),
            task_manager=TaskManager(),
            pipeline_worker=unittest.mock.MagicMock(),
            enable_expressive_conversation=expressive,
        )
    )
    async for _ in service.run_tts(text, "ctx-1"):
        pass
    return reported


def _http_service(session: _FakeHttpSession, **kwargs) -> ElevenLabsHttpTTSService:
    return ElevenLabsHttpTTSService(
        api_key="test-key",
        aiohttp_session=session,
        settings=ElevenLabsHttpTTSService.Settings(voice="test-voice", model="eleven_v3"),
        **kwargs,
    )


@pytest.mark.asyncio
async def test_http_word_timestamps_report_audio_tags_as_words():
    chunks = ["It's ", "[excited]", " back [sh", "ort pause] up."]
    service = _http_service(_FakeHttpSession([_http_chunk(c) for c in chunks]))

    reported = await _http_reported_words(
        service, "It's [excited] back [short pause] up.", expressive=True
    )

    assert reported[:4] == ["It's", "[excited]", "back", "[short pause]"]


@pytest.mark.asyncio
async def test_http_audio_tag_ending_the_reply_is_reported_whole():
    chunks = ["Thanks. [inhales ", "deeply]"]
    service = _http_service(_FakeHttpSession([_http_chunk(c) for c in chunks]))

    reported = await _http_reported_words(service, "Thanks. [inhales deeply]", expressive=True)

    assert reported == ["Thanks.", "[inhales deeply]"]


@pytest.mark.asyncio
async def test_http_alignment_is_left_as_is_without_expressive_conversation():
    service = _http_service(_FakeHttpSession([_http_chunk("Press [ to open the menu now.")]))

    reported = await _http_reported_words(
        service, "Press [ to open the menu now.", expressive=False
    )

    assert reported == ["Press", "[", "to", "open", "the", "menu", "now."]


@pytest.mark.parametrize(
    "dictionary, expected",
    [(False, ["Hi"]), (True, ["Hola"])],
)
@pytest.mark.asyncio
async def test_http_alignment_choice(dictionary, expected):
    """The HTTP stream's alignment fields are chosen the same way as the websocket's."""
    session = _FakeHttpSession(
        [
            {
                **_http_chunk("Hi "),
                "normalized_alignment": _http_chunk("Hola ")["alignment"],
            }
        ]
    )
    if dictionary:
        with pytest.warns(DeprecationWarning):
            locators = [
                PronunciationDictionaryLocator(pronunciation_dictionary_id="dict", version_id="1")
            ]
            service = _http_service(session, pronunciation_dictionary_locators=locators)
    else:
        service = _http_service(session)

    reported = await _http_reported_words(service, "Hi", expressive=False)

    assert reported == expected


@pytest.mark.asyncio
async def test_http_audio_at_unsupported_rate_is_resampled_to_the_pipeline_rate():
    """ElevenLabs has no pcm_12000, so it synthesizes at 24 kHz. That audio must be
    labeled 24 kHz so it gets resampled, not played as 12 kHz (at half speed)."""
    session = _FakeHttpSession([{"audio_base64": _AUDIO}])
    service = ElevenLabsHttpTTSService(
        api_key="test-key",
        aiohttp_session=session,
        settings=ElevenLabsHttpTTSService.Settings(voice="test-voice"),
    )

    down, _ = await run_test(
        service,
        frames_to_send=[TTSSpeakFrame(text="Hello there.")],
        pipeline_params=PipelineParams(audio_out_sample_rate=12000),
    )

    assert session.params[0]["output_format"] == "pcm_24000"
    audio_frames = [f for f in down if isinstance(f, TTSAudioRawFrame)]
    assert audio_frames
    assert all(f.sample_rate == 12000 for f in audio_frames)
    # 0.1s at 12 kHz is 2400 bytes (plus the resampler's tail); unresampled
    # 24 kHz audio would be 4800.
    assert sum(len(f.audio) for f in audio_frames) == pytest.approx(2400, rel=0.1)


@pytest.mark.asyncio
async def test_websocket_audio_at_unsupported_rate_is_resampled_to_the_pipeline_rate(
    monkeypatch,
):
    """The websocket service must label its audio with the rate it asked ElevenLabs
    for, so the base class resamples it to the pipeline's rate."""
    urls = _serve(monkeypatch, lambda: _SpeakingWebSocket([{}]))

    down, _ = await run_test(
        _make_service(),
        frames_to_send=[TTSSpeakFrame(text="Hello there.")],
        pipeline_params=PipelineParams(audio_out_sample_rate=12000),
    )

    assert "output_format=pcm_24000" in urls[0]
    audio_frames = [f for f in down if isinstance(f, TTSAudioRawFrame)]
    assert audio_frames
    assert all(f.sample_rate == 12000 for f in audio_frames)
    # 0.1s at 12 kHz is 2400 bytes (plus the resampler's tail).
    assert sum(len(f.audio) for f in audio_frames) == pytest.approx(2400, rel=0.1)
