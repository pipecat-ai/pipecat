#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
from unittest.mock import MagicMock, patch

import pytest

from pipecat.frames.frames import (
    ErrorFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.pipeline.worker import PipelineParams
from pipecat.services.google.gemini_live.tts import GeminiTTSService
from pipecat.tests.utils import SleepFrame, run_test


class _Part:
    def __init__(self, data: bytes):
        self.inline_data = MagicMock(data=data)


class _Message:
    def __init__(self, *, audio: bytes | None = None, turn_complete: bool = False):
        parts = [_Part(audio)] if audio else []
        self.server_content = MagicMock(
            model_turn=MagicMock(parts=parts) if parts else None,
            turn_complete=turn_complete,
        )


class FakeSession:
    """A Live session that answers once its turn is closed."""

    def __init__(self, audio_chunks: list[bytes]):
        self.audio_chunks = audio_chunks
        self.sent: list[tuple[object, bool | None]] = []
        self.turn_closed = asyncio.Event()

    async def send_client_content(self, turns=None, turn_complete=None):
        self.sent.append((turns, turn_complete))
        if turn_complete:
            self.turn_closed.set()

    async def receive(self):
        await self.turn_closed.wait()
        for chunk in self.audio_chunks:
            yield _Message(audio=chunk)
        yield _Message(turn_complete=True)


class FakeConnection:
    def __init__(self, session: FakeSession | None = None, *, fail_with: Exception | None = None):
        self.session = session
        self.fail_with = fail_with
        self.entered = 0
        self.exited = 0

    async def __aenter__(self):
        self.entered += 1
        if self.fail_with:
            raise self.fail_with
        return self.session

    async def __aexit__(self, *exc):
        self.exited += 1


def _service(connections: list[FakeConnection], **kwargs) -> GeminiTTSService:
    client = MagicMock()
    client.aio.live.connect.side_effect = connections
    client.aio.aclose = MagicMock(side_effect=lambda: asyncio.sleep(0))
    settings = kwargs.pop("settings", None) or GeminiTTSService.Settings(
        model="gemini-3.8-flash-lite-tts"
    )
    with patch("google.genai.Client", return_value=client):
        service = GeminiTTSService(api_key="test-key", settings=settings, **kwargs)
    service._test_client = client
    return service


def _turn(*sentences: str):
    return [
        LLMFullResponseStartFrame(),
        *[LLMTextFrame(s) for s in sentences],
        LLMFullResponseEndFrame(),
    ]


@pytest.mark.asyncio
async def test_turn_streams_over_one_session():
    session = FakeSession([b"\x01\x00" * 480, b"\x02\x00" * 480])
    connection = FakeConnection(session)
    service = _service([connection])

    down, _ = await run_test(service, frames_to_send=_turn("First one. ", "Second one. "))

    # One session carries every sentence; only the last message closes the turn.
    assert service._test_client.aio.live.connect.call_count == 1
    assert [complete for _, complete in session.sent] == [False, False, True]
    texts = [turns.parts[0].text for turns, complete in session.sent if turns]
    assert texts == ["First one. ", "Second one. "]

    audio = [f for f in down if isinstance(f, TTSAudioRawFrame)]
    assert [len(f.audio) for f in audio] == [960, 960]
    assert {f.sample_rate for f in audio} == {24000}
    assert sum(isinstance(f, TTSStartedFrame) for f in down) == 1
    assert sum(isinstance(f, TTSStoppedFrame) for f in down) == 1
    assert connection.exited == 1
    assert service._live_sessions.open_contexts == []


@pytest.mark.asyncio
async def test_prompt_is_sent_as_speech_metadata():
    session = FakeSession([b"\x01\x00" * 480])
    service = _service(
        [FakeConnection(session)],
        settings=GeminiTTSService.Settings(
            model="gemini-3.8-flash-lite-tts", prompt="Warm and relaxed."
        ),
    )

    await run_test(service, frames_to_send=_turn("Hello. "))

    turns, _ = session.sent[0]
    assert turns.parts[0].speech_metadata.style == "Warm and relaxed."


@pytest.mark.asyncio
async def test_no_prompt_sends_plain_text():
    session = FakeSession([b"\x01\x00" * 480])
    service = _service([FakeConnection(session)])

    await run_test(service, frames_to_send=_turn("Hello. "))

    turns, _ = session.sent[0]
    assert not turns.parts[0].speech_metadata


@pytest.mark.asyncio
async def test_each_turn_opens_its_own_session():
    first = FakeConnection(FakeSession([b"\x01\x00" * 480]))
    second = FakeConnection(FakeSession([b"\x02\x00" * 480]))
    service = _service([first, second])

    down, _ = await run_test(service, frames_to_send=_turn("One. ") + _turn("Two. "))

    assert service._test_client.aio.live.connect.call_count == 2
    assert first.exited == 1 and second.exited == 1
    assert sum(isinstance(f, TTSStoppedFrame) for f in down) == 2


@pytest.mark.asyncio
async def test_connect_failure_reports_error_and_drops_the_rest_of_the_turn():
    failing = FakeConnection(fail_with=RuntimeError("boom"))
    service = _service([failing])

    down, up = await run_test(service, frames_to_send=_turn("One. ", "Two. "))

    errors = [f for f in [*down, *up] if isinstance(f, ErrorFrame)]
    assert any("boom" in e.error for e in errors)
    # The second sentence does not open a session whose audio has nowhere to go.
    assert service._test_client.aio.live.connect.call_count == 1
    assert not any(isinstance(f, TTSAudioRawFrame) for f in down)


@pytest.mark.asyncio
async def test_stalled_handshake_is_retried():
    stalled = FakeConnection(fail_with=TimeoutError("timed out during opening handshake"))
    session = FakeSession([b"\x01\x00" * 480])
    service = _service([stalled, FakeConnection(session)])

    down, _ = await run_test(service, frames_to_send=_turn("Hello. "))

    assert service._test_client.aio.live.connect.call_count == 2
    assert any(isinstance(f, TTSAudioRawFrame) for f in down)
    assert not any(isinstance(f, ErrorFrame) for f in down)


class _NeverAnswers(FakeSession):
    async def receive(self):
        await asyncio.Event().wait()
        yield  # pragma: no cover


@pytest.mark.asyncio
async def test_interruption_closes_the_session():
    connection = FakeConnection(_NeverAnswers([]))
    service = _service([connection])

    # Only the interruption may close the session: shutdown's own cleanup and
    # the receive task's are stubbed out.
    async def _idle(context_id, turn):
        await asyncio.Event().wait()

    service._live_sessions._receive = _idle
    service._close_live_sessions = lambda: asyncio.sleep(0)

    # The aggregator releases a sentence once the next one starts, so the
    # session is open by the time the interruption arrives.
    await run_test(
        service,
        frames_to_send=[
            *_turn("Hello. ", "World. ")[:3],
            SleepFrame(sleep=0.2),
            InterruptionFrame(),
            SleepFrame(sleep=0.2),
        ],
    )

    assert connection.entered == 1
    assert connection.exited == 1
    assert service._live_sessions.open_contexts == []


@pytest.mark.asyncio
async def test_ending_the_pipeline_mid_turn_closes_the_session():
    connection = FakeConnection(_NeverAnswers([]))
    service = _service([connection])

    await run_test(
        service, frames_to_send=[*_turn("Hello. ", "World. ")[:3], SleepFrame(sleep=0.2)]
    )

    assert connection.entered == 1
    assert connection.exited == 1
    assert service._live_sessions.open_contexts == []


@pytest.mark.asyncio
async def test_each_request_adds_its_delivery_to_the_prompt():
    session = FakeSession([b"\x01\x00" * 480])
    service = _service(
        [FakeConnection(session)],
        settings=GeminiTTSService.Settings(
            model="gemini-3.8-flash-tts", voice="Kore", prompt="A friendly host"
        ),
    )

    await run_test(
        service,
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame("<<sympathetic>> I'm sorry. [[sigh]] It's <<slow: A B 7>>."),
            LLMTextFrame(" <<neutral>> ^^Anything^^ else?"),
            LLMFullResponseEndFrame(),
        ],
        pipeline_params=PipelineParams(enable_expressive_conversation=True),
    )

    parts = [turns.parts[0] for turns, _ in session.sent if turns]
    assert [(part.text.strip(), part.speech_metadata.style) for part in parts] == [
        ("I'm sorry.", "A friendly host; sympathetic"),
        ("<sigh> It's A B 7.", "A friendly host; sympathetic, speaking slowly"),
        ("ANYTHING else?", "A friendly host"),
    ]


@pytest.mark.asyncio
async def test_other_models_use_streamed_http():
    service = _service(
        [], settings=GeminiTTSService.Settings(model="gemini-3.1-flash-tts-preview", voice="Puck")
    )
    generate = MagicMock()

    async def stream(*args, **kw):
        generate(*args, **kw)
        return
        yield

    service._test_client.aio.models.generate_content_stream = MagicMock(
        side_effect=lambda **kw: stream(**kw)
    )

    async def call(**kw):
        return stream(**kw)

    service._test_client.aio.models.generate_content_stream = call

    await run_test(service, frames_to_send=_turn("Hello. "))

    assert service._test_client.aio.live.connect.call_count == 0
    assert generate.call_count == 1


@pytest.mark.parametrize(
    "name", ["GeminiTTSService", "GeminiTTSSettings", "language_to_gemini_tts_language"]
)
def test_google_tts_module_still_serves_the_moved_names(name):
    from pipecat.services.google import tts as old_module
    from pipecat.services.google.gemini_live import tts as new_module
    from pipecat.utils import deprecation

    deprecation._warned_sites.clear()
    with pytest.warns(DeprecationWarning, match="gemini_live.tts"):
        moved = getattr(old_module, name)
    assert moved is getattr(new_module, name)

    # `from ... import` goes through the same lookup.
    deprecation._warned_sites.clear()
    with pytest.warns(DeprecationWarning, match="gemini_live.tts"):
        namespace: dict = {}
        exec(f"from pipecat.services.google.tts import {name}", namespace)
    assert namespace[name] is moved


def test_google_tts_module_has_no_other_missing_names():
    from pipecat.services.google import tts as old_module

    with pytest.raises(AttributeError):
        _ = old_module.NotAThing
