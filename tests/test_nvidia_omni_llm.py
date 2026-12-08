#
# Copyright (c) 2026, Daily
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the NVIDIA Nemotron Omni LLM service and adapter."""

import asyncio
import base64
import io
import wave
from collections.abc import Awaitable, Callable
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
import pytest_asyncio
from openai import BadRequestError

from pipecat.adapters.llm.base_llm_adapter import LLMContextConversionError
from pipecat.frames.frames import (
    AudioRawFrame,
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMRunFrame,
    LLMTextFrame,
    LLMThoughtEndFrame,
    LLMThoughtStartFrame,
    LLMThoughtTextFrame,
    StartFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext, LLMSpecificMessage
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.nvidia.omni.llm import (
    DEFAULT_AUDIO_RESPONSE_INSTRUCTION,
    NvidiaOmniLLMService,
)
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.utils.errors import ErrorCategory
from pipecat.utils.http import TIMEOUT_EXCEPTIONS
from tests.frame_processor_helpers import frame_processor_setup

# 16 kHz mono 16-bit audio, as the frames these tests send.
BYTES_PER_SECOND = 32000


def _chunk(content=None, *, tool_calls=None, reasoning_content=None):
    delta = SimpleNamespace(
        content=content, tool_calls=tool_calls, reasoning_content=reasoning_content
    )
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta)], usage=None, model=None)


async def _stream(*chunks):
    for chunk in chunks:
        yield chunk


class _FakeStream:
    """A completion stream of a list of chunks, or of an async iterator of them."""

    def __init__(self, chunks):
        self._chunks = chunks

    def __aiter__(self):
        if isinstance(self._chunks, list):
            return _stream(*self._chunks)
        return self._chunks

    async def close(self):
        pass


class _FakeClient:
    """An OpenAI client recording each request, whose replies the test can hold.

    While ``hold`` is set, a streamed reply waits for the test to release it
    before streaming its chunks, after streaming ``lead`` if the test set it
    for that request. A reply that reaches that wait is recorded in ``held``,
    one cancelled there in ``cancelled``, and one that streams its whole reply
    in ``completed``. ``errors`` are raised by the next requests, in order.
    """

    def __init__(self, *, hold: bool = False, create: Callable[..., Awaitable] | None = None):
        self.hold = hold
        self.lead: list = []
        self.errors: list[Exception] = []
        self.on_request: Callable[[], Awaitable[None]] | None = None
        self.requests: list[dict] = []
        self.held: list[int] = []
        self.cancelled: list[int] = []
        self.completed: list[int] = []
        self._releases: list[asyncio.Event] = []
        self._replies: list[list] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=create or self._create))

    async def close(self):
        pass

    def release(self, index: int, *chunks):
        """Let a held reply stream ``chunks``, or a plain answer without them."""
        if chunks:
            self._replies[index] = list(chunks)
        self._releases[index].set()

    def release_all(self):
        self.hold = False
        for release in self._releases:
            release.set()

    async def wait_for(self, count: int):
        async with asyncio.timeout(2.0):
            while len(self.requests) < count:
                await asyncio.sleep(0.005)

    async def _create(self, **kwargs):
        index = len(self.requests)
        self.requests.append(kwargs)
        release = asyncio.Event()
        if not self.hold:
            release.set()
        self._releases.append(release)
        self._replies.append([_chunk("ok")])
        if self.on_request:
            await self.on_request()
        if self.errors:
            raise self.errors.pop(0)
        if not kwargs.get("stream"):
            message = SimpleNamespace(content="ok")
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])
        lead, self.lead = self.lead, []
        return _FakeStream(self._reply(index, lead, release))

    async def _reply(self, index: int, lead: list, release: asyncio.Event):
        for chunk in lead:
            yield chunk
        self.held.append(index)
        try:
            await release.wait()
        except asyncio.CancelledError:
            self.cancelled.append(index)
            raise
        for chunk in self._replies[index]:
            yield chunk
        self.completed.append(index)


def _service(
    *, audio_input: bool = True, client=None, context=None, **settings
) -> NvidiaOmniLLMService:
    with patch.object(NvidiaOmniLLMService, "create_client", return_value=client or _FakeClient()):
        return NvidiaOmniLLMService(
            base_url="http://localhost:8000/v1",
            audio_input=audio_input,
            context=context,
            settings=NvidiaOmniLLMService.Settings(**settings) if settings else None,
        )


def _bad_request() -> BadRequestError:
    response = httpx.Response(400, request=httpx.Request("POST", "http://localhost:8000/v1"))
    return BadRequestError("bad file", response=response, body=None)


def _tool_messages(content="sunny", tool_call_id="call_1"):
    return [
        {"role": "user", "content": "weather?"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": tool_call_id,
                    "type": "function",
                    "function": {"name": "w", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": tool_call_id, "content": content},
    ]


class _Omni:
    """A started service driven frame by frame, recording what it pushes."""

    def __init__(self, service: NvidiaOmniLLMService, client: _FakeClient):
        self.service = service
        self.client = client
        self.pushed: list[tuple[Frame, FrameDirection]] = []

        async def capture(frame, direction=FrameDirection.DOWNSTREAM):
            self.pushed.append((frame, direction))

        service.push_frame = capture

    async def send(self, *frames: Frame):
        for frame in frames:
            await self.service.process_frame(frame, FrameDirection.DOWNSTREAM)

    async def settle(self):
        """Release every reply and end the service once its turns finish."""
        self.client.release_all()
        await self.send(EndFrame())

    def frames(self, *types: type, direction=FrameDirection.DOWNSTREAM) -> list:
        return [f for f, d in self.pushed if d == direction and isinstance(f, types)]

    def spoken(self) -> str:
        return "".join(f.text for f in self.frames(LLMTextFrame))

    def transcripts(self) -> list[str]:
        return [f.text for f in self.frames(TranscriptionFrame, direction=FrameDirection.UPSTREAM)]

    async def wait_until(self, predicate: Callable[[], bool]):
        async with asyncio.timeout(2.0):
            while not predicate():
                await asyncio.sleep(0.005)

    async def wait_for_responses(self, count: int):
        await self.wait_until(lambda: len(self.frames(LLMFullResponseEndFrame)) >= count)


@pytest_asyncio.fixture
async def start_omni():
    started: list[_Omni] = []

    async def start(*, hold: bool = True, **kwargs) -> _Omni:
        client = _FakeClient(hold=hold)
        service = _service(client=client, **kwargs)
        omni = _Omni(service, client)
        await service.setup(frame_processor_setup(TaskManager()))
        await omni.send(StartFrame())
        omni.pushed.clear()
        started.append(omni)
        return omni

    yield start
    for omni in started:
        omni.client.release_all()
        await omni.service.cleanup()


def _utterance(audio: bytes, *, start_turn: bool = True, interrupt: bool = False) -> list[Frame]:
    """The frames of one utterance, as the user aggregator and VAD send them."""
    frames: list[Frame] = [VADUserStartedSpeakingFrame()]
    if start_turn:
        frames.append(UserStartedSpeakingFrame())
    if interrupt:
        frames.append(InterruptionFrame())
    frames += [
        InputAudioRawFrame(audio=audio, sample_rate=16000, num_channels=1),
        VADUserStoppedSpeakingFrame(),
    ]
    if start_turn:
        frames.append(UserStoppedSpeakingFrame())
    return frames


async def _speak(omni: _Omni, audio: bytes | None = None, *, start_turn: bool = True):
    await omni.send(*_utterance(audio or b"\x00" * BYTES_PER_SECOND, start_turn=start_turn))


async def _speak_over_the_bot(omni: _Omni, audio: bytes):
    await omni.send(*_utterance(audio, interrupt=True))


async def _answer_speech(omni: _Omni, transcript: str):
    """Speak, and have Omni transcribe the speech and answer it."""
    index = len(omni.client.requests)
    responses = len(omni.frames(LLMFullResponseEndFrame))
    await _speak(omni)
    await omni.client.wait_for(index + 1)
    omni.client.release(
        index,
        _chunk(f"<transcript>{transcript}</transcript>"),
        _chunk("<response>ok</response>"),
    )
    await omni.wait_for_responses(responses + 1)


def _turn_message(request: dict) -> dict:
    """The user message a turn adds to its request."""
    return request["messages"][-1]


def _sent_audio(request: dict) -> bytes:
    url = _turn_message(request)["content"][0]["audio_url"]["url"]
    wav = base64.b64decode(url.removeprefix("data:audio/wav;base64,"))
    with wave.open(io.BytesIO(wav)) as reader:
        return reader.readframes(reader.getnframes())


async def _assert_queued_behind_the_first_turn(client: _FakeClient):
    await asyncio.sleep(0.01)
    assert len(client.requests) == 1
    assert client.cancelled == []

    client.release(0)
    await client.wait_for(2)
    assert client.completed == [0]


@pytest.mark.asyncio
async def test_speech_between_user_turn_frames_starts_an_audio_turn(start_omni):
    omni = await start_omni()

    await _speak(omni)

    await omni.client.wait_for(1)
    content = _turn_message(omni.client.requests[0])["content"]
    assert content[0]["type"] == "audio_url"
    assert content[1] == {"type": "text", "text": DEFAULT_AUDIO_RESPONSE_INSTRUCTION}


@pytest.mark.asyncio
async def test_audio_turn_waits_for_the_turn_in_progress(start_omni):
    omni = await start_omni()
    await _speak(omni)
    await omni.client.wait_for(1)

    await _speak(omni)

    await _assert_queued_behind_the_first_turn(omni.client)


@pytest.mark.asyncio
async def test_text_turn_waits_for_the_turn_in_progress(start_omni):
    omni = await start_omni(context=LLMContext([{"role": "user", "content": "hi"}]))
    await omni.send(LLMRunFrame())
    await omni.client.wait_for(1)

    await omni.send(LLMRunFrame())

    await _assert_queued_behind_the_first_turn(omni.client)


@pytest.mark.asyncio
async def test_context_frame_during_an_audio_turn_is_answered_after_it(start_omni):
    omni = await start_omni()
    await _speak(omni)
    await omni.client.wait_for(1)

    await omni.send(
        LLMContextFrame(
            LLMContext([{"role": "developer", "content": "Mention the opening hours."}])
        )
    )

    await _assert_queued_behind_the_first_turn(omni.client)


@pytest.mark.asyncio
async def test_interruption_cancels_every_queued_turn(start_omni):
    omni = await start_omni(context=LLMContext([{"role": "user", "content": "hi"}]))
    await omni.send(LLMRunFrame())
    await omni.client.wait_for(1)
    await omni.send(LLMContextFrame(LLMContext(_tool_messages())))

    await omni.send(InterruptionFrame())
    await omni.settle()

    assert omni.client.cancelled == [0]
    assert len(omni.client.requests) == 1


@pytest.mark.asyncio
async def test_failed_turn_does_not_block_the_queue(start_omni):
    omni = await start_omni(context=LLMContext([{"role": "user", "content": "hi"}]))
    omni.client.errors.append(_bad_request())
    await omni.send(LLMRunFrame())
    await omni.client.wait_for(1)

    await omni.send(LLMRunFrame())

    await omni.client.wait_for(2)


@pytest.mark.asyncio
async def test_short_utterance_is_ignored(start_omni):
    omni = await start_omni()
    await _speak(omni)
    await omni.client.wait_for(1)

    await _speak(omni, b"\x00" * (BYTES_PER_SECOND // 20))
    await omni.settle()

    assert len(omni.client.requests) == 1
    assert omni.client.cancelled == []


@pytest.mark.asyncio
async def test_utterance_before_any_context_is_answered_without_history(start_omni):
    omni = await start_omni()
    await _speak(omni)
    await omni.client.wait_for(1)

    assert omni.client.requests[0]["messages"] == [_turn_message(omni.client.requests[0])]


@pytest.mark.asyncio
async def test_typed_user_turn_is_completed_with_audio_input(start_omni):
    omni = await start_omni()
    await omni.send(LLMContextFrame(LLMContext([{"role": "user", "content": "hi"}])))
    await omni.client.wait_for(1)


@pytest.mark.asyncio
async def test_tool_result_is_completed_once_across_context_frames(start_omni):
    omni = await start_omni()
    context = LLMContext(_tool_messages())
    await omni.send(LLMContextFrame(context))
    await omni.client.wait_for(1)
    omni.client.release(0)

    await omni.send(LLMContextFrame(context))
    await omni.settle()

    assert len(omni.client.requests) == 1


@pytest.mark.asyncio
async def test_follow_up_waits_for_a_running_tool(start_omni):
    omni = await start_omni()
    running = _tool_messages(content="IN_PROGRESS", tool_call_id="call_2")[2]
    await omni.send(LLMContextFrame(LLMContext([*_tool_messages(), running])))
    await omni.send(
        LLMContextFrame(LLMContext([*_tool_messages(), {**running, "content": "rain"}]))
    )
    await omni.settle()

    assert len(omni.client.requests) == 1
    assert omni.client.requests[0]["messages"][-1]["content"] == "rain"


@pytest.mark.asyncio
async def test_async_tool_result_replacing_its_started_message_is_completed(start_omni):
    omni = await start_omni()
    await omni.send(LLMContextFrame(LLMContext(_tool_messages(content="started"))))
    await omni.client.wait_for(1)
    omni.client.release(0)

    await omni.send(LLMContextFrame(LLMContext(_tool_messages(content="sunny"))))
    await omni.client.wait_for(2)


@pytest.mark.asyncio
async def test_developer_instruction_is_completed_with_audio_input(start_omni):
    omni = await start_omni()
    context = LLMContext([{"role": "developer", "content": "Introduce yourself."}])
    await omni.send(LLMContextFrame(context))
    await omni.client.wait_for(1)


@pytest.mark.asyncio
async def test_answered_context_is_not_completed(start_omni):
    omni = await start_omni()
    context = LLMContext(
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    )
    await omni.send(LLMContextFrame(context))
    await omni.settle()

    assert omni.client.requests == []


@pytest.mark.asyncio
async def test_context_frame_recording_a_spoken_turn_is_not_answered_again(start_omni):
    omni = await start_omni()
    await _answer_speech(omni, "where is the tower?")

    await omni.send(
        LLMContextFrame(LLMContext([{"role": "user", "content": "where is the tower?"}]))
    )
    await omni.settle()

    assert len(omni.client.requests) == 1


@pytest.mark.asyncio
async def test_later_frame_repeating_the_spoken_turn_is_answered(start_omni):
    omni = await start_omni()
    await _answer_speech(omni, "where is the tower?")
    context = LLMContext([{"role": "user", "content": "where is the tower?"}])
    await omni.send(LLMContextFrame(context))

    await omni.send(LLMContextFrame(context))
    await omni.client.wait_for(2)


@pytest.mark.asyncio
async def test_developer_message_after_a_spoken_turn_is_answered(start_omni):
    omni = await start_omni()
    await _answer_speech(omni, "where is the tower?")
    context = LLMContext(
        [
            {"role": "user", "content": "where is the tower?"},
            {"role": "developer", "content": "Mention the opening hours."},
        ]
    )
    await omni.send(LLMContextFrame(context))
    await omni.client.wait_for(2)


@pytest.mark.asyncio
async def test_late_spoken_turn_frame_and_tool_result_frame_complete_the_result_once(start_omni):
    omni = await start_omni()
    await _answer_speech(omni, "weather?")
    context = LLMContext(_tool_messages())
    await omni.send(LLMContextFrame(context))
    await omni.client.wait_for(2)
    omni.client.release(1)

    await omni.send(LLMContextFrame(context))
    await omni.settle()

    assert len(omni.client.requests) == 2


@pytest.mark.asyncio
async def test_tool_follow_up_carries_a_spoken_turn_missing_from_the_context(start_omni):
    omni = await start_omni()
    await _answer_speech(omni, "what is the weather?")

    await omni.send(LLMContextFrame(LLMContext(_tool_messages()[1:])))
    await omni.client.wait_for(2)

    assert _turn_message(omni.client.requests[1]) == {
        "role": "user",
        "content": [{"type": "text", "text": "what is the weather?"}],
    }


@pytest.mark.asyncio
async def test_tool_follow_up_waits_for_the_turn_that_requested_it(start_omni):
    omni = await start_omni(context=LLMContext([{"role": "user", "content": "hi"}]))
    await omni.send(LLMRunFrame())
    await omni.client.wait_for(1)

    await omni.send(LLMContextFrame(LLMContext(_tool_messages())))

    await _assert_queued_behind_the_first_turn(omni.client)


@pytest.mark.asyncio
async def test_interruption_cancels_the_turn_and_drops_buffered_audio(start_omni):
    omni = await start_omni()
    stop_all_metrics = AsyncMock(wraps=omni.service.stop_all_metrics)
    omni.service.stop_all_metrics = stop_all_metrics
    await _speak(omni)
    await omni.client.wait_for(1)
    await omni.send(InputAudioRawFrame(audio=b"\x01" * 320, sample_rate=16000, num_channels=1))

    await omni.send(InterruptionFrame())

    assert omni.client.cancelled == [0]
    stop_all_metrics.assert_awaited()
    second = b"\x02" * BYTES_PER_SECOND
    await _speak(omni, second)
    await omni.client.wait_for(2)
    assert _sent_audio(omni.client.requests[1]) == second


@pytest.mark.asyncio
async def test_speech_interrupted_before_its_transcript_is_answered_with_the_next_utterance(
    start_omni,
):
    omni = await start_omni()
    first = b"\x01" * BYTES_PER_SECOND
    second = b"\x02" * BYTES_PER_SECOND
    await _speak(omni, first)
    await omni.client.wait_for(1)

    await _speak_over_the_bot(omni, second)
    await omni.client.wait_for(2)

    assert omni.client.cancelled == [0]
    assert _sent_audio(omni.client.requests[1]) == first + second


@pytest.mark.asyncio
async def test_transcribed_speech_is_not_answered_again_after_an_interruption(start_omni):
    omni = await start_omni()
    omni.client.lead = [_chunk("<transcript>What's the weather?</transcript>")]
    second = b"\x02" * BYTES_PER_SECOND
    await _speak(omni)
    await omni.wait_until(omni.transcripts)

    await _speak_over_the_bot(omni, second)
    await omni.client.wait_for(2)

    assert omni.transcripts() == ["What's the weather?"]
    assert _sent_audio(omni.client.requests[1]) == second


@pytest.mark.asyncio
async def test_speech_of_a_finished_turn_is_not_answered_again(start_omni):
    omni = await start_omni()
    second = b"\x02" * BYTES_PER_SECOND
    await _speak(omni)
    await omni.client.wait_for(1)
    omni.client.release(0)
    await omni.wait_for_responses(1)

    await _speak_over_the_bot(omni, second)
    await omni.client.wait_for(2)

    assert _sent_audio(omni.client.requests[1]) == second


@pytest.mark.asyncio
async def test_speech_that_starts_no_user_turn_is_dropped(start_omni):
    omni = await start_omni()
    await _speak(omni, b"\x00" * (2 * BYTES_PER_SECOND), start_turn=False)
    await omni.send(UserStoppedSpeakingFrame())

    await _speak(omni)
    await omni.client.wait_for(1)

    assert len(_sent_audio(omni.client.requests[0])) < 2 * BYTES_PER_SECOND


@pytest.mark.asyncio
async def test_pre_speech_buffer_keeps_only_the_most_recent_audio(start_omni):
    omni = await start_omni()
    chunks = [bytes([i]) * (BYTES_PER_SECOND // 10) for i in range(10)]
    for chunk in chunks:
        await omni.send(InputAudioRawFrame(audio=chunk, sample_rate=16000, num_channels=1))
    speech = b"\xff" * BYTES_PER_SECOND

    await _speak(omni, speech)
    await omni.client.wait_for(1)

    # The default pre-speech buffer holds 0.2 s: the last two chunks.
    assert _sent_audio(omni.client.requests[0]) == chunks[8] + chunks[9] + speech


@pytest.mark.asyncio
async def test_run_frame_completes_an_answered_context(start_omni):
    omni = await start_omni(
        context=LLMContext(
            [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
        )
    )
    await omni.send(LLMRunFrame())
    await omni.client.wait_for(1)


@pytest.mark.asyncio
async def test_completion_before_any_context_is_ignored(start_omni):
    omni = await start_omni()
    await omni.send(LLMRunFrame())
    await omni.settle()

    assert omni.client.requests == []


@pytest.mark.asyncio
async def test_context_without_a_user_turn_is_not_completed(start_omni):
    omni = await start_omni()
    context = LLMContext([LLMSpecificMessage(llm="other", message={"role": "user"})])
    await omni.send(LLMContextFrame(context))
    await omni.settle()

    assert omni.client.requests == []


@pytest.mark.asyncio
async def test_cancel_frame_cancels_the_turn_in_progress(start_omni):
    omni = await start_omni()
    await _speak(omni)
    await omni.client.wait_for(1)

    await omni.send(CancelFrame())

    assert omni.client.cancelled == [0]


@pytest.mark.asyncio
async def test_custom_audio_response_instruction_is_sent(start_omni):
    omni = await start_omni(audio_response_instruction="Answer in one word.")
    await _speak(omni)
    await omni.client.wait_for(1)

    content = _turn_message(omni.client.requests[0])["content"]
    assert content[1] == {"type": "text", "text": "Answer in one word."}


class TestTurnErrors:
    @staticmethod
    async def _fail(start_omni, error: Exception) -> tuple[_Omni, LLMContext]:
        omni = await start_omni(hold=False)
        omni.client.errors.append(error)
        context = LLMContext([{"role": "user", "content": "hi"}])
        context.remove_invalid_file_message = Mock(return_value=True)
        await omni.send(LLMContextFrame(context))
        await omni.wait_for_responses(1)
        return omni, context

    @staticmethod
    def _error(omni: _Omni) -> ErrorFrame:
        (error,) = omni.frames(ErrorFrame, direction=FrameDirection.UPSTREAM)
        return error

    @pytest.mark.asyncio
    async def test_timeout_is_reported(self, start_omni):
        timeouts = []
        omni = await start_omni(hold=False)

        @omni.service.event_handler("on_completion_timeout")
        async def on_completion_timeout(service):
            timeouts.append(service)

        omni.client.errors.append(TIMEOUT_EXCEPTIONS[0]("timed out"))
        await omni.send(LLMContextFrame(LLMContext([{"role": "user", "content": "hi"}])))
        await omni.wait_for_responses(1)
        await omni.settle()

        assert timeouts == [omni.service]
        assert self._error(omni).error == "LLM completion timeout"
        assert [
            type(f) for f in omni.frames(LLMFullResponseStartFrame, LLMFullResponseEndFrame)
        ] == [
            LLMFullResponseStartFrame,
            LLMFullResponseEndFrame,
        ]

    @pytest.mark.asyncio
    async def test_unconvertible_context_drops_the_invalid_file(self, start_omni):
        omni, context = await self._fail(start_omni, LLMContextConversionError("bad media"))

        context.remove_invalid_file_message.assert_called_once()
        assert self._error(omni).error.endswith("bad media")

    @pytest.mark.asyncio
    async def test_rejected_file_is_an_application_error(self, start_omni):
        omni, context = await self._fail(start_omni, _bad_request())

        context.remove_invalid_file_message.assert_called_once()
        assert self._error(omni).category == ErrorCategory.APPLICATION

    @pytest.mark.asyncio
    async def test_audio_turn_forgets_the_previous_transcript(self, start_omni):
        omni = await start_omni()
        await _answer_speech(omni, "an earlier question")
        omni.client.errors.append(_bad_request())
        await _speak(omni)
        await omni.wait_for_responses(2)

        await omni.send(LLMContextFrame(LLMContext(_tool_messages()[1:])))
        await omni.settle()

        assert _turn_message(omni.client.requests[2])["role"] == "tool"


class TestStreamHandling:
    @staticmethod
    async def _answer_speech(start_omni, *chunks) -> _Omni:
        omni = await start_omni()
        await _speak(omni)
        await omni.client.wait_for(1)
        omni.client.release(0, *chunks)
        await omni.wait_for_responses(1)
        return omni

    @staticmethod
    def _content_frames(omni: _Omni) -> list:
        return omni.frames(
            LLMThoughtStartFrame, LLMThoughtTextFrame, LLMThoughtEndFrame, LLMTextFrame
        )

    @pytest.mark.asyncio
    async def test_transcript_is_split_from_the_spoken_reply(self, start_omni):
        omni = await self._answer_speech(
            start_omni,
            _chunk("<transcript>Where is the "),
            _chunk("Eiffel Tower?</transcript>"),
            _chunk("<response>It is in Paris."),
            _chunk("</response>"),
        )

        assert omni.transcripts() == ["Where is the Eiffel Tower?"]
        assert omni.spoken() == "It is in Paris."

    @pytest.mark.asyncio
    async def test_untagged_reply_still_reaches_tts(self, start_omni):
        omni = await self._answer_speech(start_omni, _chunk("It is in Paris."))

        assert omni.transcripts() == []
        assert omni.spoken() == "It is in Paris."

    @pytest.mark.asyncio
    async def test_reply_held_back_at_stream_end_is_flushed(self, start_omni):
        omni = await self._answer_speech(
            start_omni, _chunk("<transcript>Hi</transcript><response>Hello the"), _chunk("re.")
        )

        assert omni.spoken() == "Hello there."

    @pytest.mark.asyncio
    async def test_think_tags_and_transcript_compose(self, start_omni):
        omni = await self._answer_speech(
            start_omni,
            _chunk("<think>They asked for a city.</think>"),
            _chunk("<transcript>Where is it?</transcript>"),
            _chunk("<response>In Paris.</response>"),
        )

        frames = self._content_frames(omni)
        thought = "".join(f.text for f in frames if isinstance(f, LLMThoughtTextFrame))
        assert thought == "They asked for a city."
        assert isinstance(frames[0], LLMThoughtStartFrame)
        assert any(isinstance(f, LLMThoughtEndFrame) for f in frames)
        assert omni.transcripts() == ["Where is it?"]
        assert omni.spoken() == "In Paris."

    @pytest.mark.asyncio
    async def test_reasoning_content_stays_out_of_the_transcript(self, start_omni):
        omni = await self._answer_speech(
            start_omni,
            _chunk(reasoning_content="Thinking hard."),
            _chunk("<transcript>Hi</transcript><response>Hello.</response>"),
        )

        frames = self._content_frames(omni)
        assert isinstance(frames[0], LLMThoughtStartFrame)
        assert frames[1].text == "Thinking hard."
        assert omni.transcripts() == ["Hi"]
        assert omni.spoken() == "Hello."

    @pytest.mark.asyncio
    async def test_transcript_cut_off_by_an_interruption_is_not_reported(self, start_omni):
        omni = await start_omni()
        omni.client.lead = [_chunk("<transcript>Where is the")]
        await _speak(omni)
        await omni.wait_until(lambda: omni.client.held == [0])

        await omni.send(InterruptionFrame())

        assert omni.client.cancelled == [0]
        assert omni.transcripts() == []

    @pytest.mark.asyncio
    async def test_plain_text_is_not_rewritten(self, start_omni):
        omni = await start_omni()
        await omni.send(LLMContextFrame(LLMContext([{"role": "user", "content": "hi"}])))
        await omni.client.wait_for(1)
        omni.client.release(0, _chunk("Hello"), _chunk(" there."))
        await omni.wait_for_responses(1)

        assert [f.text for f in omni.frames(LLMTextFrame)] == ["Hello", " there."]

    @pytest.mark.parametrize("tail", ["", "<", "</trans", "</transcript"])
    @pytest.mark.asyncio
    async def test_unclosed_transcript_is_reported_at_stream_end(self, start_omni, tail):
        chunks = [_chunk("<transcript>Where is the tower")] + ([_chunk(tail)] if tail else [])
        omni = await self._answer_speech(start_omni, *chunks)

        assert omni.transcripts() == ["Where is the tower"]
        assert omni.spoken() == ""

    @pytest.mark.asyncio
    async def test_angle_bracket_in_an_unclosed_transcript_is_kept(self, start_omni):
        omni = await self._answer_speech(start_omni, _chunk("<transcript>Is 3 < 5"))

        assert omni.transcripts() == ["Is 3 < 5"]

    @pytest.mark.asyncio
    async def test_tags_split_across_chunks_and_whitespace(self, start_omni):
        chunks = ["  ", "<trans", "cript>Hi</transcript>", "\n", "<resp", "onse>Hello.</response>"]
        omni = await self._answer_speech(start_omni, *[_chunk(c) for c in chunks + ["x"]])

        assert omni.transcripts() == ["Hi"]
        assert omni.spoken() == "Hello."

    @pytest.mark.asyncio
    async def test_untagged_text_after_the_transcript_is_the_response(self, start_omni):
        omni = await self._answer_speech(
            start_omni, _chunk("<transcript>Hi</transcript> Hello there.")
        )

        assert omni.transcripts() == ["Hi"]
        assert omni.spoken() == "Hello there."


@pytest.mark.asyncio
async def test_spoken_turn_is_transcribed_and_answered_in_a_pipeline():
    create = AsyncMock(
        return_value=_FakeStream(
            [
                _chunk("<transcript>Where is the tower?</transcript>"),
                _chunk("<response>In Paris.</response>"),
            ]
        )
    )
    service = _service(client=_FakeClient(create=create))
    audio = b"\x00" * BYTES_PER_SECOND

    down_frames, up_frames = await run_test(
        service,
        frames_to_send=[
            VADUserStartedSpeakingFrame(),
            UserStartedSpeakingFrame(),
            InputAudioRawFrame(audio=audio, sample_rate=16000, num_channels=1),
            # The user aggregator ends the turn after VAD stops, and
            # LLMService tracks VAD speaking state separately from Omni.
            VADUserStoppedSpeakingFrame(),
            UserStoppedSpeakingFrame(),
            SleepFrame(sleep=0.2),
        ],
    )

    spoken = "".join(f.text for f in down_frames if isinstance(f, LLMTextFrame))
    assert spoken == "In Paris."
    assert any(isinstance(f, LLMFullResponseStartFrame) for f in down_frames)
    assert any(isinstance(f, LLMFullResponseEndFrame) for f in down_frames)
    assert [f.text for f in up_frames if isinstance(f, TranscriptionFrame)] == [
        "Where is the tower?"
    ]
    request_parts = create.call_args.kwargs["messages"][-1]["content"]
    assert request_parts[0]["type"] == "audio_url"


@pytest.mark.asyncio
async def test_transcript_is_pushed_upstream_and_not_written_to_the_context(start_omni):
    context = LLMContext([{"role": "assistant", "content": "How can I help?"}])
    omni = await start_omni(context=context)

    await _answer_speech(omni, "where is the tower?")

    assert [m["role"] for m in context.get_messages()] == ["assistant"]
    frame, direction = next((f, d) for f, d in omni.pushed if isinstance(f, TranscriptionFrame))
    assert frame.text == "where is the tower?"
    assert direction == FrameDirection.UPSTREAM


def test_audio_input_announces_an_audio_input_service():
    metadata = _service().service_metadata_frame()
    assert metadata.is_audio_input_service
    assert not metadata.is_realtime_service
    assert not _service(audio_input=False).service_metadata_frame().is_audio_input_service


def test_reports_ttfat_in_both_modes():
    assert _service().reports_ttfat
    assert _service(audio_input=False).reports_ttfat


@pytest.mark.asyncio
async def test_text_llm_ignores_user_audio(start_omni):
    omni = await start_omni(audio_input=False)
    await _speak(omni)
    await omni.settle()

    assert omni.client.requests == []


class _SlowStream:
    def __aiter__(self):
        async def chunks():
            await asyncio.sleep(0.2)
            yield _chunk("Goodbye!")

        return chunks()

    async def close(self):
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize("audio_input", [True, False])
async def test_reply_requested_before_the_end_frame_is_completed(audio_input):
    client = _FakeClient(create=AsyncMock(return_value=_SlowStream()))
    service = _service(audio_input=audio_input, client=client)

    down_frames, _ = await run_test(
        service,
        frames_to_send=[
            LLMContextFrame(LLMContext([{"role": "developer", "content": "Say goodbye."}]))
        ],
    )

    assert "".join(f.text for f in down_frames if isinstance(f, LLMTextFrame)) == "Goodbye!"


@pytest.mark.asyncio
async def test_current_turn_has_user_audio_only_during_an_audio_turn(start_omni):
    omni = await start_omni(hold=False, context=LLMContext([{"role": "user", "content": "hi"}]))
    during_turns = []

    async def on_request():
        during_turns.append(omni.service.current_turn_has_user_audio())

    omni.client.on_request = on_request

    await _speak(omni)
    await omni.send(LLMRunFrame())
    await omni.settle()

    assert during_turns == [True, False]
    assert not omni.service.current_turn_has_user_audio()


@pytest.mark.asyncio
async def test_audio_turn_is_appended_without_changing_the_context(start_omni):
    context = LLMContext([{"role": "user", "content": "hi"}])
    omni = await start_omni(context=context)

    await _speak(omni)
    await omni.client.wait_for(1)

    messages = omni.client.requests[0]["messages"]
    assert messages[0] == {"role": "user", "content": "hi"}
    assert messages[-1]["content"][0]["type"] == "audio_url"
    assert context.get_messages() == [{"role": "user", "content": "hi"}]


def test_unset_token_limits_are_not_sent():
    params = _service().build_chat_completion_params({"messages": []})
    assert "max_tokens" not in params
    assert "max_completion_tokens" not in params


def _capture_requests() -> tuple[dict, _FakeClient]:
    sent: dict = {}

    async def create(**kwargs):
        sent.update(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])

    return sent, _FakeClient(create=create)


@pytest.mark.asyncio
async def test_run_inference_sends_one_token_limit_and_no_audio_turn(start_omni):
    omni = await start_omni(max_tokens=8192)
    inference_requests = []
    has_user_audio_after = []

    async def run_inference_during_the_turn():
        if len(omni.client.requests) > 1:
            return
        await omni.service.run_inference(
            LLMContext([{"role": "user", "content": "hi"}]), max_tokens=2048
        )
        inference_requests.append(omni.client.requests[-1])
        has_user_audio_after.append(omni.service.current_turn_has_user_audio())

    omni.client.on_request = run_inference_during_the_turn
    await _speak(omni)
    await omni.settle()

    (sent,) = inference_requests
    assert sent["max_tokens"] == 2048
    assert "max_completion_tokens" not in sent
    assert sent["messages"] == [{"role": "user", "content": "hi"}]
    assert has_user_audio_after == [True]


@pytest.mark.asyncio
async def test_developer_messages_are_sent_as_user_messages():
    sent, client = _capture_requests()
    service = _service(client=client)

    await service.run_inference(
        LLMContext([{"role": "developer", "content": "Introduce yourself."}])
    )

    assert sent["messages"] == [{"role": "user", "content": "Introduce yourself."}]


@pytest.mark.asyncio
async def test_turn_parts_are_only_sent_by_the_task_running_the_turn(start_omni):
    omni = await start_omni()
    await _speak(omni)
    await omni.client.wait_for(1)

    concurrent = omni.service.build_chat_completion_params({"messages": []})["messages"]

    assert concurrent == []
    assert _turn_message(omni.client.requests[0])["content"][0]["type"] == "audio_url"


@pytest.mark.asyncio
async def test_multimodal_inference_returns_text_and_reasoning():
    sent: dict = {}

    async def create(**kwargs):
        sent.update(kwargs)
        message = SimpleNamespace(content=" Berlin. ", reasoning_content="Capital of Germany.")
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])

    service = _service(client=_FakeClient(create=create), max_tokens=8192)

    result = await service.run_multimodal_inference(
        LLMContext([{"role": "user", "content": "Capital?"}]), max_tokens=256, reasoning_budget=64
    )

    assert result.text == "Berlin."
    assert result.reasoning == "Capital of Germany."
    assert result.finish_reason == "stop"
    assert sent["max_tokens"] == 256
    assert sent["extra_body"]["reasoning_budget"] == 64
    assert sent["stream"] is False


@pytest.mark.asyncio
async def test_multimodal_inference_reads_content_parts_and_extra_reasoning():
    message = SimpleNamespace(
        content=[{"type": "text", "text": "Berlin."}, {"type": "image_url"}],
        model_extra={"reasoning": "Capital of Germany."},
    )

    async def create(**kwargs):
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])

    service = _service(client=_FakeClient(create=create))

    result = await service.run_multimodal_inference(
        LLMContext([{"role": "user", "content": "Capital?"}])
    )

    assert (result.text, result.reasoning) == ("Berlin.", "Capital of Germany.")


@pytest.mark.asyncio
async def test_streamed_multimodal_inference_reports_deltas():
    def chunk(content=None, reasoning=None, finish_reason=None):
        delta = SimpleNamespace(content=content, reasoning_content=reasoning)
        return SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)])

    create = AsyncMock(
        return_value=_stream(
            SimpleNamespace(choices=[]),
            chunk(reasoning="Hmm."),
            chunk("Ber"),
            chunk("lin.", finish_reason="stop"),
        )
    )
    service = _service(client=_FakeClient(create=create))
    text_deltas, reasoning_deltas = [], []

    async def on_text(delta):
        text_deltas.append(delta)

    async def on_reasoning(delta):
        reasoning_deltas.append(delta)

    result = await service.run_multimodal_inference(
        LLMContext([{"role": "user", "content": "Capital?"}]),
        temperature=0.2,
        stream=True,
        on_text_delta=on_text,
        on_reasoning_delta=on_reasoning,
    )

    assert create.call_args.kwargs["temperature"] == 0.2
    assert (result.text, result.reasoning, result.finish_reason) == ("Berlin.", "Hmm.", "stop")
    assert text_deltas == ["Ber", "lin."]
    assert reasoning_deltas == ["Hmm."]


@pytest.mark.asyncio
async def test_text_only_service_works_as_a_plain_llm_in_a_pipeline():
    create = AsyncMock(return_value=_FakeStream([_chunk("Hello there.")]))
    service = _service(audio_input=False, client=_FakeClient(create=create))
    audio = b"\x00" * BYTES_PER_SECOND

    down_frames, up_frames = await run_test(
        service,
        frames_to_send=[
            UserStartedSpeakingFrame(),
            InputAudioRawFrame(audio=audio, sample_rate=16000, num_channels=1),
            UserStoppedSpeakingFrame(),
            LLMContextFrame(LLMContext([{"role": "user", "content": "hi"}])),
            SleepFrame(sleep=0.2),
        ],
    )

    assert "".join(f.text for f in down_frames if isinstance(f, LLMTextFrame)) == "Hello there."
    assert not any(isinstance(f, TranscriptionFrame) for f in up_frames)
    assert create.await_count == 1
    assert create.call_args.kwargs["messages"] == [{"role": "user", "content": "hi"}]


@pytest.mark.asyncio
async def test_subclass_can_report_transcripts_it_parses_itself():
    reported = []

    class Subclass(NvidiaOmniLLMService):
        async def _emit_user_transcript(self, transcript):
            reported.append(transcript)
            await super()._emit_user_transcript(transcript)

    client = _FakeClient(hold=True)
    with patch.object(NvidiaOmniLLMService, "create_client", return_value=client):
        service = Subclass(base_url="http://localhost:8000/v1")
    omni = _Omni(service, client)
    await service.setup(frame_processor_setup(TaskManager()))
    try:
        await omni.send(StartFrame())
        await _answer_speech(omni, "hello")
    finally:
        await service.cleanup()

    assert reported == ["hello"]
    assert omni.transcripts() == ["hello"]


class TestAdapter:
    async def _converted_part(self, message):
        params = (
            await _service()
            .get_llm_adapter()
            .get_llm_invocation_params(LLMContext([message]), convert_developer_to_user=False)
        )
        return params["messages"][0]["content"][-1]

    @pytest.mark.asyncio
    async def test_input_audio_becomes_an_audio_url(self):
        audio = AudioRawFrame(audio=b"\x00\x00", sample_rate=16000, num_channels=1)
        message = await LLMContext.create_audio_message(audio_frames=[audio])

        part = await self._converted_part(message)

        assert part["type"] == "audio_url"
        assert part["audio_url"]["url"].startswith("data:audio/wav;base64,")
        assert message["content"][-1]["type"] == "input_audio"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("mime_type", "part_type"),
        [("audio/mpeg", "audio_url"), ("video/mp4", "video_url"), ("image/png", "image_url")],
    )
    async def test_media_files_use_the_part_omni_reads(self, mime_type, part_type):
        data_url = f"data:{mime_type};base64,{base64.b64encode(b'media').decode()}"
        message = await LLMContext.create_file_message(
            type="bytes", format=mime_type, file=data_url, text="Describe this."
        )

        part = await self._converted_part(message)

        assert part == {"type": part_type, part_type: {"url": data_url}}
