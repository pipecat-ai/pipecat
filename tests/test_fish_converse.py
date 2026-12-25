#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Fish Audio Converse in a whole pipeline, with a stand-in for the Duplex API."""

import asyncio
import copy
import re
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Literal

import ormsgpack
import pytest
from websockets.exceptions import ConnectionClosedError, InvalidStatus
from websockets.frames import Close
from websockets.http11 import Response
from websockets.protocol import State

from pipecat import version as pipecat_version
from pipecat.frames.frames import (
    EndFrame,
    ErrorFrame,
    Frame,
    FunctionCallCancelFrame,
    FunctionCallFromLLM,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
    LLMTextFrame,
    OutputAudioRawFrame,
    STTMuteFrame,
    STTUpdateSettingsFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSUpdateSettingsFrame,
    UserBackchannelFrame,
    UserMuteStartedFrame,
    UserMuteStoppedFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    UserTurnResponseCancelFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.fish.converse import (
    FishAudioConverse,
    FishAudioConverseSTTService,
    FishAudioConverseTTSService,
)
from pipecat.services.llm_service import FunctionCallParams, LLMService
from pipecat.services.settings import LLMSettings
from pipecat.transcriptions.language import Language
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import TransportParams
from pipecat.turns.user_mute import AlwaysUserMuteStrategy
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies
from pipecat.workers.runner import WorkerRunner

IN_RATE = 16000
OUT_RATE = 24000

# 100 ms of the voice's audio.
VOICE = b"\x00\x10" * (OUT_RATE // 10)
SILENCE = bytes(len(VOICE))

GREETING = "Hello, this is Clara."
STORY = "Once upon a time there was a lighthouse keeper. He lived on an island."


# Why a session doesn't start: the connection fails, Fish Audio closes it with a
# code and a message, or it never answers.
Refusal = Exception | tuple[int, str] | Literal["silent"]


@dataclass
class SpokenReply:
    """A reply the session was given text for."""

    reply_id: str
    text: str = ""
    last: bool = False
    messages: int = 0
    cancelled: bool = False


class FakeSession:
    """A Duplex API session: records what it is sent and says what the test tells it to."""

    def __init__(self, refusal: Refusal | None = None):
        self.refusal = refusal
        self.state = State.OPEN
        self.start: dict[str, Any] = {}
        self.messages: list[dict[str, Any]] = []
        self.caller_audio = bytearray()
        self.largest_audio_message = 0
        self.replies: list[SpokenReply] = []
        self.turns = 0
        self.incoming: asyncio.Queue[bytes | Exception | None] = asyncio.Queue()

    @property
    def reply(self) -> SpokenReply | None:
        """The reply text was last sent for."""
        return self.replies[-1] if self.replies else None

    # The connection, as the service uses it.

    async def send(self, data: bytes):
        message = ormsgpack.unpackb(data)
        kind = message["type"]
        if kind == "audio":
            self.caller_audio.extend(message["data"])
            self.largest_audio_message = max(self.largest_audio_message, len(message["data"]))
            return
        self.messages.append(message)
        if kind == "session.start":
            self.start = message
            self._answer_start()
        elif kind == "reply.text":
            if not self.reply or self.reply.reply_id != message["reply_id"]:
                self.replies.append(SpokenReply(message["reply_id"]))
            self.replies[-1].text += message["text"]
            self.replies[-1].last = message.get("last", False)
            self.replies[-1].messages += 1
        elif kind == "reply.cancel":
            self.replies[-1].cancelled = True

    def _answer_start(self):
        if not self.refusal:
            self.event("session.started", session_id="test")
            return
        if not isinstance(self.refusal, tuple):
            return
        close_code, message = self.refusal
        self.event("error", code="invalid_session_start", message=message, recoverable=False)
        self.drop(close_code)

    async def recv(self) -> bytes:
        item = await self.incoming.get()
        if isinstance(item, Exception):
            raise item
        assert item is not None
        return item

    def __aiter__(self):
        return self

    async def __anext__(self) -> bytes:
        item = await self.incoming.get()
        if item is None:
            raise StopAsyncIteration
        if isinstance(item, Exception):
            raise item
        return item

    async def ping(self):
        pass

    async def close(self):
        self.state = State.CLOSED
        self.incoming.put_nowait(None)

    # What Fish Audio does.

    def event(self, event: str, **fields):
        self.incoming.put_nowait(ormsgpack.packb({"type": event, **fields}))

    def drop(self, close_code: int):
        self.state = State.CLOSED
        self.incoming.put_nowait(ConnectionClosedError(Close(close_code, ""), None))

    def _turn_event(self, event: str, text: str, language: str = "en", **fields):
        self.event(event, turn_id=f"t{self.turns}", text=text, language=language, **fields)

    def interim(self, text: str, language: str = "en"):
        self._turn_event("turn.interim", text, language)

    def eager(self, text: str):
        self._turn_event("turn.eager", text, eager_id=f"e{self.turns}")

    def resumed(self):
        self.event("turn.resumed", eager_id=f"e{self.turns}")

    def commit(self, text: str, kind: str = "turn", language: str = "en"):
        self._turn_event("turn.committed", text, language, kind=kind)
        self.speech_ended()

    def drop_turn(self):
        self.event("turn.dropped", turn_id=f"t{self.turns}", reason="nonuser")
        self.speech_ended()

    def speech_ended(self):
        """End the user's speech. An "um" gets nothing but this."""
        self.event("turn.speech_ended", turn_id=f"t{self.turns}")
        self.turns += 1

    def noise(self, text: str, ending: str):
        """Hear words that turn out to be no turn."""
        self.interim(text)
        if ending == "aside":
            self.commit(text, kind="aside")
        elif ending == "dropped":
            self.drop_turn()
        elif ending == "empty":
            self.commit("")
        else:
            self.speech_ended()

    def turn(self, text: str):
        self.interim(text)
        self.eager(text)
        self.commit(text)

    def _reply_event(self, event: str, reply: SpokenReply | None = None, **fields):
        reply = reply or self.reply
        assert reply
        self.event(event, reply_id=reply.reply_id, **fields)

    def speak(self, heard: str = ""):
        """Start speaking the reply, up to the words given."""
        self._reply_event("reply.started", at_ms=0)
        self.event("audio", data=VOICE)
        if heard:
            self._reply_event("reply.progress", spoken_chars=len(heard))

    def finish(self):
        """Finish speaking the reply."""
        assert self.reply
        self.event("audio", data=VOICE)
        text = self.reply.text
        self._reply_event("reply.done", status="completed", heard_text=text, unheard_text="")

    def stop_early(self, heard: str):
        """Fall silent in the middle of the reply, after the words given."""
        early = {"status": "partial", "reason": "stopped_early"}
        self._reply_event("reply.done", heard_text=heard, **early)

    def end_session(self, heard: str):
        """Close the session in the middle of the reply, after the words given."""
        ended = {"status": "failed", "reason": "session_ended"}
        self._reply_event("reply.done", heard_text=heard, **ended)
        self.drop(4413)

    def discard(self):
        """Drop a reply that was sent before the user's turn was committed."""
        self._reply_event("reply.done", status="interrupted", by="caller", heard_text="")

    def cut(
        self,
        heard: str,
        by: str = "caller",
        at_first: str | None = None,
        reply: SpokenReply | None = None,
    ):
        """Stop speaking a reply, after the words given, or fewer in the first report."""
        self.start_cut(heard if at_first is None else at_first, by, reply)
        self.end_cut(heard, by, reply)

    def start_cut(self, heard: str, by: str = "caller", reply: SpokenReply | None = None):
        cut = {"by": by, "heard_text": heard}
        self._reply_event("reply.interrupted", reply, final=False, **cut)

    def end_cut(self, heard: str, by: str = "caller", reply: SpokenReply | None = None):
        cut = {"by": by, "heard_text": heard}
        self._reply_event("reply.interrupted", reply, final=True, **cut)
        self._reply_event("reply.done", reply, status="interrupted", **cut)


class FakeFish:
    """Stands in for ``websocket_connect``."""

    def __init__(self, refusals: list[Refusal | None]):
        self.refusals = refusals
        self.sessions: list[FakeSession] = []
        self.attempts = 0
        self.user_agent: str | None = None

    async def connect(self, url: str, **kwargs) -> FakeSession:
        self.attempts += 1
        self.user_agent = kwargs.get("user_agent_header")
        refusal = self.refusals.pop(0) if self.refusals else None
        if isinstance(refusal, Exception):
            raise refusal
        session = FakeSession(refusal)
        self.sessions.append(session)
        return session


class ScriptedLLM(LLMService):
    """Gives the next of its answers to each inference: words to write, or a tool to call."""

    def __init__(self, answers: list[str]):
        super().__init__(settings=LLMSettings(model="test-model"))
        self.answers = answers
        self.contexts: list[list[Any]] = []
        # Cleared by a test to stop the LLM where its answer has a "|".
        self.writing = asyncio.Event()
        self.writing.set()
        self.tool_calls = 0
        # What the tool says before it looks, and whether it has found the answer.
        self.announcement = ""
        self.found = asyncio.Event()
        self.found.set()
        self.register_function("get_weather", self.get_weather)

    async def get_weather(self, params: FunctionCallParams):
        self.tool_calls += 1
        if self.announcement:
            await self.push_frame(TTSSpeakFrame(self.announcement))
        await self.found.wait()
        await params.result_callback({"conditions": "sunny"})

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if not isinstance(frame, LLMContextFrame):
            await self.push_frame(frame, direction)
            return
        self.contexts.append(copy.deepcopy(frame.context.messages))
        answer = self.answers.pop(0)
        await self.push_frame(LLMFullResponseStartFrame())
        for word in re.findall(r"\||\s*[^\s|]+", answer):
            if word == "|":
                await self.writing.wait()
            elif word.lstrip().startswith("get_"):
                name = word.lstrip()
                call = FunctionCallFromLLM(
                    function_name=name, tool_call_id=name, arguments={}, context=frame.context
                )
                await self.run_function_calls([call])
            else:
                await self.push_frame(LLMTextFrame(word))
        await self.push_frame(LLMFullResponseEndFrame())


class Speaker(BaseOutputTransport):
    """An output transport that keeps the audio it plays."""

    def __init__(self):
        params = TransportParams(audio_out_enabled=True, audio_out_end_silence_secs=0)
        super().__init__(params)
        self.reply_audio = bytearray()
        self.other_audio = bytearray()
        # Whether audio takes as long as it does on a real device.
        self.real_time = False

    async def start(self, frame):
        await super().start(frame)
        await self.set_transport_ready(frame)

    async def write_frame(self, frame: Frame) -> bool:
        if isinstance(frame, TTSAudioRawFrame):
            self.reply_audio.extend(frame.audio)
        elif isinstance(frame, OutputAudioRawFrame):
            self.other_audio.extend(frame.audio)
        if self.real_time and isinstance(frame, OutputAudioRawFrame):
            await asyncio.sleep(len(frame.audio) / (2 * frame.sample_rate))
        return True


class Watcher(BaseObserver):
    """Keeps every frame pushed, once."""

    def __init__(self):
        super().__init__()
        self.frames: list[Frame] = []

    async def on_push_frame(self, data: FramePushed):
        if all(data.frame is not frame for frame in self.frames[-50:]):
            self.frames.append(data.frame)


class Call:
    """A running pipeline and everything around it."""

    def __init__(
        self,
        fish: FakeFish,
        answers: list[str],
        user_params: LLMUserAggregatorParams | None,
        stores_replies: bool,
        **options,
    ):
        self.fish = fish
        self.converse = FishAudioConverse(api_key="test-key", **options)
        self.llm = ScriptedLLM(answers)
        self.context = LLMContext()
        self.speaker = Speaker()
        self.watcher = Watcher()
        user, assistant = LLMContextAggregatorPair(self.context, user_params=user_params)
        processors = [
            self.converse.stt(),
            user,
            self.llm,
            self.converse.tts(),
            self.speaker,
        ]
        if stores_replies:
            processors.append(assistant)
        self.worker = PipelineWorker(
            Pipeline(processors),
            params=PipelineParams(audio_in_sample_rate=IN_RATE, audio_out_sample_rate=OUT_RATE),
            observers=[self.watcher],
            cancel_on_idle_timeout=False,
        )
        self.started = asyncio.Event()
        self.ended = asyncio.Event()
        self.turn_events: list[tuple[str, ...]] = []
        for name in ("on_aside", "on_eager_end_of_turn", "on_turn_resumed"):
            self.converse.stt().add_event_handler(name, self._turn_event_handler(name))

        @self.worker.event_handler("on_pipeline_started")
        async def on_pipeline_started(worker, frame):
            self.started.set()

        @self.worker.event_handler("on_pipeline_finished")
        async def on_pipeline_finished(worker, frame):
            self.ended.set()

    def _turn_event_handler(self, name: str):
        async def handler(service, *transcript):
            self.turn_events.append((name, *transcript))

        return handler

    @property
    def session(self) -> FakeSession:
        return self.fish.sessions[-1]

    @property
    def messages(self) -> list[Any]:
        return self.context.messages

    def pushed(self, kind: type[Frame]) -> list[Any]:
        return [frame for frame in self.watcher.frames if isinstance(frame, kind)]

    async def until(self, condition, timeout: float = 5):
        async with asyncio.timeout(timeout):
            while not condition():
                await asyncio.sleep(0.005)

    async def until_sent(self, text: str) -> FakeSession:
        """Wait until the session has been given a whole reply."""

        def sent():
            reply = self.session.reply
            return reply and reply.text == text and reply.last

        await self.until(sent)
        return self.session

    async def settle(self):
        """Let what the session sent take effect.

        A pipeline flush would wait for the reply being spoken to end.
        """
        await self.until(lambda: self.session.incoming.empty())
        await asyncio.sleep(0.05)

    async def finish(self):
        """Have the reply spoken to its end, and wait until the pipeline is done with it."""
        self.session.finish()
        await self.settle()
        await self.worker.flush_pipeline()

    async def greet(self, heard: str = "", text: str = STORY) -> FakeSession:
        """Have the bot start a reply on its own, and speak it up to the words given."""
        await self.worker.queue_frame(TTSSpeakFrame(text))
        session = await self.until_sent(text)
        session.speak(heard)
        await self.until(lambda: self.speaker.reply_audio)
        await self.settle()
        return session

    async def interrupt(self, heard: str, text: str):
        """Have the user take the floor from the bot, and finish their turn."""
        session = self.session
        session.cut(heard)
        session.interim(text)
        await self.until(lambda: self.pushed(UserStartedSpeakingFrame))
        await self.settle()
        session.turn(text)


@pytest.fixture
def start_call(monkeypatch):
    """Start calls whose sessions the test drives, and end them with the test."""

    @asynccontextmanager
    async def start(answers=(), refusals=(), user_params=None, stores_replies=True, **options):
        fish = FakeFish(list(refusals))
        monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", fish.connect)
        call = Call(fish, list(answers), user_params, stores_replies, **options)
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(call.worker)
        task = asyncio.create_task(runner.run())
        await asyncio.wait_for(call.started.wait(), 5)
        try:
            yield call
        finally:
            await runner.cancel()
            await task

    return start


@pytest.mark.asyncio
async def test_connection_names_pipecat_in_its_user_agent(start_call):
    async with start_call() as call:
        assert call.fish.user_agent == f"pipecat/{pipecat_version()}"


# Turns


@pytest.mark.asyncio
async def test_turn_is_answered_in_the_bots_voice(start_call):
    async with start_call(["It is sunny."], enable_eager_end_of_turn=False) as call:
        call.session.interim("What's the")
        call.session.commit("What's the weather?")
        session = await call.until_sent("It is sunny.")
        session.speak("It is")
        await call.finish()

        assert session.start["turns"]["eager"] is False
        assert call.messages == [
            {"role": "user", "content": "What's the weather?"},
            {"role": "assistant", "content": "It is sunny."},
        ]
        assert len(call.llm.contexts) == 1
        assert len(call.pushed(UserStartedSpeakingFrame)) == 2
        assert len(call.pushed(UserStoppedSpeakingFrame)) == 2
        # The reply starts after 200 ms of silence, which covers late audio.
        silence = bytes(2 * len(VOICE))
        assert bytes(call.speaker.reply_audio) == silence + VOICE + VOICE


@pytest.mark.asyncio
async def test_predicted_end_of_turn_is_answered_ahead_of_the_commit(start_call):
    async with start_call(["It is sunny."]) as call:
        call.session.interim("What's the weather?")
        call.session.eager("What's the weather?")
        await call.until(lambda: call.llm.contexts)
        # Written already, but not spoken until the turn is over.
        await asyncio.sleep(0.05)
        assert call.session.replies == []

        call.session.commit("What's the weather?")
        await call.until_sent("It is sunny.")

        assert len(call.llm.contexts) == 1


@pytest.mark.asyncio
async def test_withdrawn_prediction_is_never_spoken(start_call):
    async with start_call(["A table for how many?", "Friday it is."]) as call:
        call.session.interim("Book a table")
        call.session.eager("Book a table")
        await call.until(lambda: len(call.llm.contexts) == 1)
        call.session.resumed()
        await call.until(lambda: call.pushed(UserTurnResponseCancelFrame), timeout=1)
        call.session.interim("Book a table for four on Friday")
        call.session.eager("Book a table for four on Friday")
        call.session.commit("Book a table for four on Friday")
        await call.until_sent("Friday it is.")

        assert call.turn_events == [
            ("on_eager_end_of_turn", "Book a table"),
            ("on_turn_resumed",),
            ("on_eager_end_of_turn", "Book a table for four on Friday"),
        ]
        assert len(call.session.replies) == 1
        assert call.messages == [{"role": "user", "content": "Book a table for four on Friday"}]


@pytest.mark.asyncio
async def test_prediction_with_other_words_is_answered_again(start_call):
    async with start_call(["For two.", "For ten."]) as call:
        call.session.interim("A table for")
        call.session.eager("A table for two")
        await call.until(lambda: len(call.llm.contexts) == 1)
        call.session.commit("A table for ten")
        await call.until_sent("For ten.")

        assert len(call.session.replies) == 1
        assert call.llm.contexts[-1] == [{"role": "user", "content": "A table for ten"}]


@pytest.mark.asyncio
async def test_tool_runs_only_once_the_turn_is_committed(start_call):
    async with start_call(["get_weather", "get_weather", "It is sunny."]) as call:
        call.session.interim("What's the weather?")
        call.session.eager("What's the weather?")
        await call.until(lambda: call.llm.contexts)
        await asyncio.sleep(0.05)
        assert call.llm.tool_calls == 0

        call.session.commit("What's the weather?")
        await call.until_sent("It is sunny.")

        assert call.llm.tool_calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["aside", "dropped", "empty", "um"])
async def test_sound_that_is_no_turn_is_not_answered(start_call, ending):
    async with start_call(["Withdrawn."]) as call:
        session = await call.greet(text=GREETING)
        await call.finish()
        call.session.interim("Close the window")
        call.session.eager("Close the window")
        await call.until(lambda: call.llm.contexts)
        call.session.noise("Close the window", ending)
        await call.until(lambda: call.pushed(UserStoppedSpeakingFrame))
        await call.worker.flush_pipeline()

        assert call.messages == [{"role": "assistant", "content": GREETING}]
        assert len(session.replies) == 1


@pytest.mark.asyncio
async def test_transcript_carries_the_language(start_call):
    async with start_call(["Es ist sonnig.", "Bonan tagon."]) as call:
        call.session.interim("Wie ist", language="de")
        call.session.commit("Wie ist das Wetter?", language="de")
        await call.until_sent("Es ist sonnig.")
        call.session.commit("Kio?", language="a language Pipecat doesn't know")
        await call.until_sent("Bonan tagon.")

        [interim] = call.pushed(InterimTranscriptionFrame)
        assert (interim.text, interim.language) == ("Wie ist", Language.DE)
        assert len(call.fish.sessions) == 1
        german, unknown = call.pushed(TranscriptionFrame)
        assert (german.text, german.language) == ("Wie ist das Wetter?", Language.DE)
        assert (unknown.text, unknown.language) == ("Kio?", None)


# Ahead of the answer


@pytest.mark.asyncio
@pytest.mark.parametrize("announcement", ["", "One moment please."])
@pytest.mark.parametrize("ending", ["aside", "dropped", "um"])
async def test_sound_during_a_function_call_does_not_cancel_it(start_call, ending, announcement):
    answers = ["get_weather", "It is sunny."]
    async with start_call(answers, enable_eager_end_of_turn=False) as call:
        call.llm.found.clear()
        call.llm.announcement = announcement
        call.session.turn("What's the weather?")
        await call.until(lambda: call.llm.tool_calls)
        if announcement:
            await call.until_sent(announcement)
            call.session.speak()
            await call.finish()
        call.session.noise("Close the window", ending)
        await call.settle()
        call.llm.found.set()
        await call.until_sent("It is sunny.")

        assert not call.pushed(FunctionCallCancelFrame)
        assert call.llm.tool_calls == 1


@pytest.mark.asyncio
async def test_sound_does_not_cancel_a_function_call_the_llm_announced(start_call):
    """The announcement is heard before the LLM has written the call."""
    answers = ["One moment please.|get_weather", "It is sunny."]
    async with start_call(answers, enable_eager_end_of_turn=False) as call:
        call.llm.writing.clear()
        call.llm.found.clear()
        call.session.turn("What's the weather?")
        await call.until(lambda: call.session.reply)
        call.session.speak()
        await call.settle()
        call.llm.writing.set()
        await call.until(lambda: call.llm.tool_calls)
        await call.finish()
        call.session.noise("Close the window", "aside")
        await call.settle()
        call.llm.found.set()
        await call.until_sent("It is sunny.")

        assert not call.pushed(FunctionCallCancelFrame)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_on_interruption", [True, False])
@pytest.mark.parametrize("announced_by", ["function", "llm", "event handler"])
async def test_sound_does_not_cancel_the_answer_of_an_announced_function(
    start_call, announced_by, cancel_on_interruption
):
    """The function returns before its announcement is heard."""
    first = "One moment please.|get_weather" if announced_by == "llm" else "get_weather"
    async with start_call([first, "It is sunny."], enable_eager_end_of_turn=False) as call:
        call.llm.register_function(
            "get_weather", call.llm.get_weather, cancel_on_interruption=cancel_on_interruption
        )
        if announced_by == "function":
            call.llm.announcement = "One moment please."
        elif announced_by == "event handler":

            @call.llm.event_handler("on_function_calls_started")
            async def on_function_calls_started(service, function_calls):
                await call.converse.tts().queue_frame(TTSSpeakFrame("One moment please."))

        call.session.turn("What's the weather?")
        session = await call.until_sent("One moment please.")
        await call.until(lambda: call.pushed(FunctionCallResultFrame))
        session.speak("One moment please.")
        for _ in range(3):
            session.event("audio", data=SILENCE)
        await call.settle()
        interruptions = len(call.pushed(InterruptionFrame))
        session.noise("Close the window", "aside")
        await call.settle()
        session.finish()
        await call.until_sent("It is sunny.")

        assert len(call.pushed(InterruptionFrame)) == interruptions


@pytest.mark.asyncio
async def test_sound_does_not_cancel_the_answer_of_a_slow_uninterruptible_function(start_call):
    answers = ["get_weather", "It is sunny."]
    async with start_call(answers, enable_eager_end_of_turn=False) as call:
        call.llm.register_function(
            "get_weather", call.llm.get_weather, cancel_on_interruption=False
        )
        call.llm.found.clear()
        call.llm.announcement = "One moment please."
        call.session.turn("What's the weather?")
        session = await call.until_sent("One moment please.")
        session.speak()
        await call.finish()
        call.llm.found.set()
        await call.until_sent("It is sunny.")
        session.noise("Close the window", "aside")
        await call.settle()

        assert not session.reply.cancelled


@pytest.mark.asyncio
async def test_speech_during_a_function_call_leaves_it_protected(start_call):
    """The LLM says something for another reason while the function runs."""
    answers = ["get_weather", "Still looking.", "It is sunny."]
    async with start_call(answers, enable_eager_end_of_turn=False) as call:
        call.llm.found.clear()
        call.session.turn("What's the weather?")
        await call.until(lambda: call.llm.tool_calls)
        messages = [{"role": "developer", "content": "Say that you are still looking."}]
        await call.worker.queue_frame(LLMMessagesAppendFrame(messages, run_llm=True))
        session = await call.until_sent("Still looking.")
        session.speak()
        await call.finish()
        session.noise("Close the window", "aside")
        await call.settle()
        call.llm.found.set()
        await call.until_sent("It is sunny.")

        assert not call.pushed(FunctionCallCancelFrame)


@pytest.mark.asyncio
async def test_muted_users_turn_leaves_a_function_call_protected(start_call):
    params = LLMUserAggregatorParams(user_mute_strategies=[AlwaysUserMuteStrategy()])
    async with start_call(
        ["get_weather"], user_params=params, enable_eager_end_of_turn=False
    ) as call:
        call.llm.found.clear()
        call.llm.announcement = "One moment please."
        call.session.turn("What's the weather?")
        session = await call.until_sent("One moment please.")
        session.speak()
        await call.until(lambda: call.pushed(UserMuteStartedFrame))
        # Said right before the bot started speaking.
        session.turn("In Paris")
        await call.finish()
        await call.until(lambda: call.pushed(UserMuteStoppedFrame))
        session.noise("Close the window", "aside")
        await call.settle()

        assert not call.pushed(FunctionCallCancelFrame)


@pytest.mark.asyncio
async def test_answer_to_one_function_leaves_the_other_protected(start_call):
    answers = ["get_weather get_traffic", "It is sunny.", "The road is clear."]
    async with start_call(answers, enable_eager_end_of_turn=False) as call:
        traffic_found = asyncio.Event()

        async def get_traffic(params: FunctionCallParams):
            await traffic_found.wait()
            await params.result_callback({"traffic": "light"})

        call.llm.register_function("get_traffic", get_traffic)
        call.llm.found.clear()
        call.session.turn("How are the weather and the traffic?")
        await call.until(lambda: len(call.pushed(FunctionCallInProgressFrame)) == 4)
        call.llm.found.set()
        session = await call.until_sent("It is sunny.")
        session.speak()
        await call.finish()
        session.noise("Close the window", "aside")
        await call.settle()
        traffic_found.set()
        await call.until_sent("The road is clear.")

        assert not call.pushed(FunctionCallCancelFrame)


@pytest.mark.asyncio
async def test_function_that_never_reports_does_not_hold_up_later_turns(start_call):
    answers = ["get_weather", "I am here."]
    async with start_call(answers, enable_eager_end_of_turn=False) as call:

        async def get_weather(params: FunctionCallParams):
            pass

        call.llm.register_function("get_weather", get_weather)
        call.session.turn("What's the weather?")
        await call.until(lambda: call.pushed(FunctionCallInProgressFrame))
        call.session.turn("Hello?")
        session = await call.until_sent("I am here.")
        session.speak()
        await call.finish()
        turns = len(call.pushed(UserStartedSpeakingFrame))
        session.interim("What's")

        await call.until(lambda: len(call.pushed(UserStartedSpeakingFrame)) > turns)


@pytest.mark.asyncio
async def test_result_of_an_uninterruptible_function_waits_for_the_users_turn(start_call):
    answers = ["get_weather", "It is sunny."]
    async with start_call(answers, enable_eager_end_of_turn=False) as call:
        call.llm.register_function(
            "get_weather", call.llm.get_weather, cancel_on_interruption=False
        )
        call.llm.found.clear()
        call.llm.announcement = "One moment please."
        call.session.turn("What's the weather?")
        session = await call.until_sent("One moment please.")
        session.speak()
        await call.finish()
        turns = len(call.pushed(UserStartedSpeakingFrame))
        session.interim("Also")
        await call.until(lambda: len(call.pushed(UserStartedSpeakingFrame)) > turns)
        call.llm.found.set()
        await call.until(lambda: call.pushed(FunctionCallResultFrame))
        await call.settle()
        replies = len(session.replies)
        session.commit("Also tomorrow?")
        await call.until_sent("It is sunny.")

        assert replies == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("cancelled", [True, False])
async def test_words_after_a_function_call_open_a_turn(start_call, cancelled):
    answers = ["get_weather", "It is sunny."]
    async with start_call(answers, enable_eager_end_of_turn=False) as call:
        if cancelled:
            call.llm.found.clear()
        call.session.turn("What's the weather?")
        await call.until(lambda: call.llm.tool_calls)
        if cancelled:
            call.session.turn("And tomorrow?")
        await call.until_sent("It is sunny.")
        call.session.speak()
        await call.finish()
        turns = len(call.pushed(UserStartedSpeakingFrame))
        call.session.interim("And")
        await call.until(lambda: len(call.pushed(UserStartedSpeakingFrame)) > turns)

        assert len(call.pushed(FunctionCallCancelFrame)) == (2 if cancelled else 0)


@pytest.mark.asyncio
async def test_words_open_a_turn_after_the_app_cancels_a_function_call(start_call):
    async with start_call(["get_weather"], enable_eager_end_of_turn=False) as call:
        call.llm.found.clear()
        call.session.turn("What's the weather?")
        await call.until(lambda: call.llm.tool_calls)
        await call.worker.queue_frames([InterruptionFrame(), TTSSpeakFrame(GREETING)])
        await call.until(lambda: call.pushed(FunctionCallCancelFrame))
        session = await call.until_sent(GREETING)
        session.speak()
        await call.finish()
        turns = len(call.pushed(UserStartedSpeakingFrame))
        session.interim("And")

        await call.until(lambda: len(call.pushed(UserStartedSpeakingFrame)) > turns)


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["aside", "dropped", "um"])
async def test_sound_ahead_of_the_answer_does_not_cancel_it(start_call, ending):
    async with start_call(["It is sunny."]) as call:
        call.session.turn("What's the weather?")
        session = await call.until_sent("It is sunny.")
        session.noise("Close the window", ending)
        await call.settle()
        session.speak()
        await call.finish()

        assert not session.replies[0].cancelled
        assert call.messages == [
            {"role": "user", "content": "What's the weather?"},
            {"role": "assistant", "content": "It is sunny."},
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("eager", [True, False])
async def test_follow_up_during_a_function_call_cancels_it(start_call, eager):
    async with start_call(["get_weather", "Rain."], enable_eager_end_of_turn=eager) as call:
        call.llm.found.clear()
        call.session.commit("What's the weather?")
        # The question, the function call and its result, which is in progress.
        await call.until(lambda: len(call.messages) == 3)
        call.session.interim("And tomorrow?")
        if eager:
            call.session.eager("And tomorrow?")
            await call.until(lambda: call.pushed(FunctionCallCancelFrame))
        call.session.commit("And tomorrow?")
        await call.until_sent("Rain.")

        assert call.pushed(FunctionCallCancelFrame)
        # The LLM knows that the first question has no answer.
        _, _, result, follow_up = call.llm.contexts[-1]
        assert result["content"] == "CANCELLED"
        assert follow_up == {"role": "user", "content": "And tomorrow?"}


@pytest.mark.asyncio
async def test_turn_opens_at_its_first_words_once_the_answer_is_cancelled(start_call):
    async with start_call(["It is sunny.", "Pardon?"]) as call:
        call.session.commit("What's the weather?")
        session = await call.until_sent("It is sunny.")
        session.eager("Close the window")
        await call.until(lambda: session.replies[0].cancelled)
        session.cut("", by="client")
        session.drop_turn()
        await call.settle()
        turns = len(call.pushed(UserStartedSpeakingFrame))
        session.interim("And tomorrow?")

        await call.until(lambda: len(call.pushed(UserStartedSpeakingFrame)) > turns)


@pytest.mark.asyncio
@pytest.mark.parametrize("eager", [True, False])
async def test_turn_the_llm_did_not_answer_does_not_block_the_next(start_call, eager):
    async with start_call(["", "I am here."], enable_eager_end_of_turn=eager) as call:
        call.session.turn("Hello?")
        await call.until(lambda: call.llm.contexts)
        await call.worker.flush_pipeline()
        call.session.interim("Are you there?")
        if eager:
            call.session.eager("Are you there?")
        call.session.commit("Are you there?")

        await call.until_sent("I am here.")


# Interruptions


@pytest.mark.asyncio
async def test_user_interrupts_and_the_context_holds_what_they_heard(start_call):
    async with start_call(["What is it?"]) as call:
        session = await call.greet(heard="Once upon")
        await call.interrupt("Once upon a time", "Wait, I have a question")
        await call.until_sent("What is it?")

        assert call.pushed(InterruptionFrame)
        assert call.messages == [
            {"role": "assistant", "content": "Once upon a time"},
            {"role": "user", "content": "Wait, I have a question"},
        ]
        # Fish Audio stopped by itself, and has nothing left to cancel.
        assert not session.replies[0].cancelled


@pytest.mark.asyncio
@pytest.mark.parametrize("eager", [True, False])
async def test_llm_answers_an_interruption_knowing_what_was_heard(start_call, eager):
    async with start_call(["What is it?"], enable_eager_end_of_turn=eager) as call:
        session = await call.greet(heard="Once upon")
        # All of the user's words were heard before the voice stopped.
        session.interim("Wait")
        session.cut("Once upon a time")
        if eager:
            session.eager("Wait")
        else:
            session.commit("Wait")
        await call.until(lambda: call.llm.contexts)

        assert call.llm.contexts[0] == [
            {"role": "assistant", "content": "Once upon a time"},
            {"role": "user", "content": "Wait"},
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("eager", [True, False])
async def test_llm_knows_what_was_heard_when_uninterruptible_speech_follows(start_call, eager):
    async with start_call(["What is it?"], enable_eager_end_of_turn=eager) as call:
        session = await call.greet(heard="Once upon")
        notice = TTSSpeakFrame("This call is being recorded.")
        notice.interruptible = False
        await call.worker.queue_frame(notice)
        await call.until(lambda: len(call.pushed(TTSSpeakFrame)) == 2)
        await call.settle()
        session.cut("Once upon a time")
        session.turn("Wait")
        await call.until(lambda: call.llm.contexts)

        assert call.llm.contexts[0] == [
            {"role": "assistant", "content": "Once upon a time"},
            {"role": "user", "content": "Wait"},
        ]


@pytest.mark.asyncio
async def test_interruption_is_answered_without_an_assistant_aggregator(start_call):
    async with start_call(["What is it?"], stores_replies=False) as call:
        session = await call.greet(heard="Once upon")
        session.cut("Once upon a time")
        session.turn("Wait")

        await call.until_sent("What is it?")


@pytest.mark.asyncio
async def test_um_does_not_hide_a_later_interruption(start_call):
    async with start_call(["What is it?"]) as call:
        await call.greet(text=GREETING)
        await call.finish()
        call.session.noise("Um,", "um")
        await call.until(lambda: call.pushed(UserStoppedSpeakingFrame))
        before = len(call.pushed(InterruptionFrame))
        await call.greet(heard="Once upon")
        await call.interrupt("Once upon a time", "Wait")
        await call.until_sent("What is it?")

        assert len(call.pushed(InterruptionFrame)) > before


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "heard"),
    [
        ("It is sunny.", "It is"),
        ("See docs.pipecat.ai/getting-started/introduction.", "See"),
        ("Das sagt die Donaudampfschifffahrtsgesellschaft.", "Das sagt die"),
        ("明日は晴れるでしょう。", "明日は晴"),
        ("พรุ่งนี้แดดออก", "พรุ่งนี้"),
        ("We open at 10:30.", "We open at"),
    ],
)
async def test_user_talks_over_the_last_word(start_call, text, heard):
    """Fish Audio reports the end of the reply only after the user's turn."""
    async with start_call([text, "Rain."], enable_eager_end_of_turn=False) as call:
        call.speaker.real_time = True
        call.session.turn("What's the weather?")
        session = await call.until_sent(text)
        answer = session.reply
        session.speak(heard)
        session.event("audio", data=SILENCE)
        await call.settle()
        turns = len(call.pushed(UserStartedSpeakingFrame))
        session.interim("And")
        await call.settle()
        assert len(call.pushed(UserStartedSpeakingFrame)) == turns

        for _ in range(2):
            session.event("audio", data=SILENCE)
        session.interim("And tomorrow")
        await call.until(lambda: len(call.pushed(UserStartedSpeakingFrame)) > turns)
        session.commit("And tomorrow?")
        session.cut(text, by="client", reply=answer)
        await call.until_sent("Rain.")
        await call.settle()

        assert len(call.llm.contexts) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "heard"),
    [
        (STORY, "Once upon a time there was a lighthouse"),
        ("灯台守の話です。むかしむかし。", "灯台守の話で"),
        # The last sentence is one run of text.
        ("灯台守の話です。島に一人で住んでいました。", "灯台守の話です。"),
        ("我帮您查一下。星期五晚上还有四个人的位子。", "我帮您查一下。"),
        ("คนเฝ้าประภาคาร เขาอยู่คนเดียวบนเกาะ", "คนเฝ้าประภาคาร "),
        ("The order number is 4829103377.", "The order number is"),
    ],
)
async def test_pause_between_sentences_is_not_the_end(start_call, text, heard):
    async with start_call() as call:
        session = await call.greet(heard=heard, text=text)
        for _ in range(4):
            session.event("audio", data=SILENCE)
        session.interim("Mm-hmm.")
        await call.finish()

        assert not call.pushed(InterruptionFrame)
        assert len(session.replies) == 1


@pytest.mark.asyncio
async def test_user_interrupts_while_the_llm_is_writing(start_call):
    async with start_call([f"{STORY}| Its lamp was old.", "What is it?"]) as call:
        call.llm.writing.clear()
        call.session.turn("Tell me a story")
        await call.until(lambda: call.session.reply and call.session.reply.text == STORY)
        call.session.speak("Once upon")
        await call.interrupt("Once upon a time", "Wait")
        await call.until_sent("What is it?")

        assert call.messages[1] == {"role": "assistant", "content": "Once upon a time"}
        assert len(call.session.replies) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "reported", "heard"),
    [
        (STORY, "Once upon", "Once upon a time"),
        (STORY, "", "Once upon a time"),
        ("First line.\n\nSecond line, unheard.", "First", "First line.\n\nSecond"),
        ("灯台守の話です。むかしむかし。", "灯台守", "灯台守の話です。むかし"),
    ],
)
async def test_pipeline_interrupts_and_fish_audio_reports_what_was_heard(
    start_call, text, reported, heard
):
    async with start_call() as call:
        session = await call.greet(heard=reported, text=text)
        await call.worker.queue_frame(InterruptionFrame())
        await call.until(lambda: session.replies[0].cancelled)
        session.cut(heard, by="client")
        await call.settle()

        assert call.messages == [{"role": "assistant", "content": heard}]


@pytest.mark.asyncio
@pytest.mark.parametrize("reported", ["", "Once upon"])
async def test_words_reported_after_the_users_message_go_in_ahead_of_it(start_call, reported):
    async with start_call() as call:
        session = await call.greet(heard=reported)
        await call.worker.queue_frame(InterruptionFrame())
        await call.worker.flush_pipeline()
        message = {"role": "user", "content": "Wait"}
        await call.worker.queue_frame(LLMMessagesAppendFrame([message]))
        await call.until(lambda: message in call.messages)
        session.cut("Once upon a time", by="client")
        await call.settle()

        assert call.messages == [{"role": "assistant", "content": "Once upon a time"}, message]


@pytest.mark.asyncio
async def test_each_report_after_an_interruption_corrects_the_same_message(start_call):
    async with start_call() as call:
        session = await call.greet()
        await call.worker.queue_frame(InterruptionFrame())
        await call.until(lambda: session.replies[0].cancelled)
        session.cut("Once upon a time", by="client", at_first="Once upon")
        await call.settle()

        assert call.messages == [{"role": "assistant", "content": "Once upon a time"}]


@pytest.mark.asyncio
async def test_words_reported_during_the_next_speech_leave_it_in_the_context(start_call):
    async with start_call() as call:
        session = await call.greet(heard="Once upon")
        await call.worker.queue_frames([InterruptionFrame(), TTSSpeakFrame(GREETING)])
        await call.until_sent(GREETING)
        await call.until(lambda: len(call.pushed(TTSStartedFrame)) == 2)
        session.cut("Once upon a time", by="client", reply=session.replies[0])
        await call.settle()
        session.speak()
        await call.finish()

        assert call.messages == [
            {"role": "assistant", "content": "Once upon a time"},
            {"role": "assistant", "content": GREETING},
        ]


@pytest.mark.asyncio
async def test_interrupted_speech_stays_out_of_the_context_if_asked_to(start_call):
    async with start_call(["What is it?"]) as call:
        speech = TTSSpeakFrame(STORY, append_to_context=False)
        await call.worker.queue_frame(speech)
        session = await call.until_sent(STORY)
        session.speak("Once upon")
        await call.settle()
        await call.interrupt("Once upon a time", "Wait")
        await call.until_sent("What is it?")

        assert call.messages == [{"role": "user", "content": "Wait"}]


@pytest.mark.asyncio
async def test_turn_that_does_not_interrupt_the_reply_is_not_held_up(start_call):
    """The context changes only after the speech that is still to play."""
    strategies = ExternalUserTurnStrategies(enable_interruptions=False)
    user_params = LLMUserAggregatorParams(user_turn_strategies=strategies)
    async with start_call(user_params=user_params, enable_eager_end_of_turn=False) as call:
        call.speaker.real_time = True
        session = await call.greet(heard="Once upon")
        for _ in range(20):
            session.event("audio", data=VOICE)

        async def time_turn(text: str) -> float:
            before = time.monotonic()
            session.commit(text)
            await call.until(lambda: text in [t.text for t in call.pushed(TranscriptionFrame)])
            return time.monotonic() - before

        waits = [await time_turn("One"), await time_turn("Two"), await time_turn("Three")]

        assert not call.pushed(InterruptionFrame)
        # A busy machine can hold up one of them.
        assert min(waits) < 0.1


@pytest.mark.asyncio
async def test_interrupted_text_a_transformer_changed_is_stored_once(start_call):
    async def without_markup(text: str, text_type: str) -> str:
        return text.replace("*", "")

    async with start_call(["What is it?"]) as call:
        call.converse.tts().add_text_transformer(without_markup)
        await call.worker.queue_frame(TTSSpeakFrame("It is *really* sunny today."))
        session = await call.until_sent("It is really sunny today.")
        session.speak("It is really sunny")
        await call.settle()
        session.cut("It is really sunny")
        session.eager("Wait")
        await call.until(lambda: call.llm.contexts)

        assert call.llm.contexts[0] == [
            {"role": "assistant", "content": "It is *really* sunny"},
            {"role": "user", "content": "Wait"},
        ]


@pytest.mark.asyncio
async def test_voice_cut_off_is_not_heard_again(start_call):
    async with start_call(["What is it?"]) as call:
        session = await call.greet(heard="Once upon")
        await call.interrupt("Once upon a time", "Wait")
        await call.until_sent("What is it?")
        session.event("audio", data=VOICE[:96] + SILENCE)
        session.event("audio", data=SILENCE)
        await call.settle()
        assert not any(call.speaker.other_audio)

        for audio in (VOICE, SILENCE):
            session.event("audio", data=audio)
        await call.settle()
        assert VOICE in bytes(call.speaker.other_audio)


@pytest.mark.asyncio
@pytest.mark.parametrize("reported", ["", "Once upon"])
async def test_correction_leaves_earlier_messages_alone(start_call, reported):
    async with start_call() as call:
        session = await call.greet(text=GREETING)
        await call.finish()
        await call.worker.queue_frame(TTSSpeakFrame(STORY))
        await call.until_sent(STORY)
        session.speak(reported)
        await call.settle()
        await call.worker.queue_frame(InterruptionFrame())
        await call.until(lambda: session.replies[1].cancelled)
        session.cut("Once upon a time", by="client")
        await call.settle()

        assert call.messages == [
            {"role": "assistant", "content": GREETING},
            {"role": "assistant", "content": "Once upon a time"},
        ]


@pytest.mark.asyncio
async def test_turn_before_the_reply_is_heard_cancels_it(start_call):
    async with start_call(["It is sunny.", "Rain."]) as call:
        call.session.turn("What's the weather?")
        await call.until_sent("It is sunny.")
        call.session.interim("And tomorrow?")
        call.session.eager("And tomorrow?")
        await call.until(lambda: call.session.replies[0].cancelled)
        call.session.cut("", by="client")
        call.session.commit("And tomorrow?")
        await call.until_sent("Rain.")

        roles = [message["role"] for message in call.messages]
        assert roles == ["user", "user"]


@pytest.mark.asyncio
@pytest.mark.parametrize("sound", ["dropped", "aside"])
async def test_reply_cut_by_a_sound_that_is_no_turn_carries_on(start_call, sound):
    async with start_call() as call:
        session = await call.greet(heard="Once upon")
        session.cut("Once upon a time")
        await call.settle()
        assert len(session.replies) == 1

        if sound == "dropped":
            session.drop_turn()
        else:
            session.commit("Not you, honey", kind="aside")
        await call.until(lambda: len(session.replies) == 2 and session.replies[1].last)
        assert session.replies[1].text == STORY.removeprefix("Once upon a time")
        assert session.replies[1].reply_id != session.replies[0].reply_id

        session.speak()
        await call.finish()

        assert not call.pushed(InterruptionFrame)
        assert call.messages == [{"role": "assistant", "content": STORY}]


@pytest.mark.asyncio
async def test_reply_carries_on_when_the_sound_is_judged_before_the_last_report(start_call):
    async with start_call() as call:
        session = await call.greet(heard="Once upon")
        session.start_cut("Once upon")
        session.drop_turn()
        session.end_cut("Once upon a time")

        await call.until(lambda: len(session.replies) == 2 and session.replies[1].last)
        assert session.replies[1].text == STORY.removeprefix("Once upon a time")


@pytest.mark.asyncio
async def test_reply_that_carries_on_includes_what_the_llm_wrote_since(start_call):
    async with start_call([f"{STORY}| Its lamp was old."]) as call:
        call.llm.writing.clear()
        call.session.turn("Tell me a story")
        await call.until(lambda: call.session.reply and call.session.reply.text == STORY)
        session = call.session
        session.speak("Once upon")
        session.cut("Once upon a time")
        await call.settle()
        call.llm.writing.set()
        await call.settle()
        assert len(session.replies) == 1

        session.drop_turn()
        await call.until(lambda: len(session.replies) == 2 and session.replies[1].last)
        whole = f"{STORY} Its lamp was old."
        assert session.replies[1].text == whole.removeprefix("Once upon a time")

        session.speak()
        await call.finish()
        assert call.messages[-1] == {"role": "assistant", "content": whole}


@pytest.mark.asyncio
async def test_voice_that_falls_silent_carries_on(start_call):
    async with start_call() as call:
        session = await call.greet(heard="Once upon")
        session.stop_early("Once upon a time")
        rest = STORY.removeprefix("Once upon a time")
        await call.until_sent(rest)
        assert not call.pushed(ErrorFrame)

        # The user was still talking to somebody else.
        session.commit("Not you.", kind="aside")
        session.discard()
        await call.until(lambda: len(session.replies) == 3)
        await call.until_sent(rest)

        # With nothing more said, trying again would never end.
        session.stop_early("")
        await call.until(lambda: call.pushed(ErrorFrame))
        await call.settle()
        assert len(session.replies) == 3
        assert call.messages == [{"role": "assistant", "content": "Once upon a time"}]


@pytest.mark.asyncio
async def test_uninterruptible_speech_carries_on_after_the_users_turn(start_call):
    async with start_call(["Go ahead."]) as call:
        speech = TTSSpeakFrame(STORY)
        speech.interruptible = False
        await call.worker.queue_frame(speech)
        session = await call.until_sent(STORY)
        session.speak("Once upon")
        session.cut("Once upon a time")
        session.turn("Wait")
        await call.until(lambda: len(session.replies) == 2 and session.replies[1].last)
        assert session.replies[1].text == STORY.removeprefix("Once upon a time")

        session.speak()
        session.finish()
        await call.until_sent("Go ahead.")


@pytest.mark.asyncio
async def test_backchannel_leaves_the_bot_talking(start_call):
    async with start_call() as call:
        session = await call.greet(heard="Once upon")
        session.interim("Mm-hmm.")
        session.event("turn.backchannel", text="Mm-hmm.", at_ms=1000)
        session.commit("Mm-hmm.", kind="aside")
        await call.finish()

        [backchannel] = call.pushed(UserBackchannelFrame)
        assert backchannel.text == "Mm-hmm."
        assert call.turn_events == []
        assert not call.pushed(UserStartedSpeakingFrame)
        assert call.messages == [{"role": "assistant", "content": STORY}]


@pytest.mark.asyncio
async def test_aside_over_the_bot_is_reported(start_call):
    async with start_call() as call:
        session = await call.greet(heard="Once upon")
        session.event("turn.backchannel", text="Mm-hmm.", at_ms=1000)
        session.commit("Mm-hmm.", kind="aside")
        session.noise("Close the window", "aside")
        session.noise("Close the door", "dropped")
        await call.finish()

        assert call.turn_events == [("on_aside", "Close the window")]
        assert not call.pushed(UserStartedSpeakingFrame)
        assert call.messages == [{"role": "assistant", "content": STORY}]


# Speech


@pytest.mark.asyncio
async def test_replies_are_spoken_one_after_the_other(start_call):
    async with start_call() as call:
        session = await call.greet(text=GREETING)
        await call.worker.queue_frame(TTSSpeakFrame(STORY))
        await call.settle()
        # A second reply would replace the one playing.
        assert len(session.replies) == 1

        session.finish()
        await call.until_sent(STORY)


@pytest.mark.asyncio
async def test_uninterruptible_speech_follows_a_reply_the_app_interrupts(start_call):
    async with start_call() as call:
        session = await call.greet(heard="Once upon")
        notice = TTSSpeakFrame(GREETING)
        notice.interruptible = False
        await call.worker.queue_frame(notice)
        await call.until(lambda: len(call.pushed(TTSSpeakFrame)) == 2)
        await call.settle()
        assert len(session.replies) == 1

        await call.worker.queue_frame(InterruptionFrame())
        await call.until_sent(GREETING)
        assert session.replies[0].cancelled


@pytest.mark.asyncio
async def test_reply_that_is_never_spoken_makes_way_for_the_next(start_call, monkeypatch):
    async with start_call() as call:
        await call.worker.queue_frame(TTSSpeakFrame(STORY))
        session = await call.until_sent(STORY)
        await call.worker.queue_frame(TTSSpeakFrame(GREETING))
        await call.settle()
        assert len(session.replies) == 1

        # The bot waits longer for a reply than a test should.
        loop = asyncio.get_running_loop()
        monkeypatch.setattr(loop, "time", lambda: time.monotonic() + 60)
        await call.until_sent(GREETING)
        assert session.replies[0].cancelled


@pytest.mark.asyncio
async def test_end_of_a_reply_is_sent_once(start_call):
    async with start_call() as call:
        session = await call.greet(text=GREETING)
        await call.worker.queue_frame(TTSSpeakFrame(STORY))
        await call.until(lambda: len(call.pushed(TTSSpeakFrame)) == 2)
        await call.settle()

        # Its text and its end.
        assert session.replies[0].messages == 2


@pytest.mark.asyncio
async def test_long_text_is_sent_in_messages_fish_audio_takes(start_call):
    text = "灯台守の話。" * 1000
    async with start_call() as call:
        await call.worker.queue_frame(TTSSpeakFrame(text))
        session = await call.until_sent(text)

        texts = [m["text"] for m in session.messages if m["type"] == "reply.text"]
        assert max(len(text.encode()) for text in texts) <= 4096


@pytest.mark.asyncio
async def test_reply_fish_audio_cannot_speak_is_an_error(start_call):
    async with start_call() as call:
        await call.worker.queue_frames([TTSSpeakFrame("👍"), TTSSpeakFrame(GREETING)])
        session = await call.until_sent("👍")
        session.event(
            "reply.done",
            reply_id=session.replies[0].reply_id,
            status="failed",
            reason="empty_text",
            heard_text="",
        )
        await call.until_sent(GREETING)

        assert "empty_text" in call.pushed(ErrorFrame)[0].error
        assert call.converse.tts().is_usable


@pytest.mark.asyncio
async def test_sounds_between_replies_are_not_bot_speech(start_call):
    async with start_call() as call:
        call.session.event("audio", data=SILENCE)
        call.session.event("audio", data=VOICE)
        for _ in range(10):
            call.session.event("audio", data=SILENCE)
        await call.settle()

        assert VOICE in bytes(call.speaker.other_audio)
        # The silence around the sound isn't played for ever.
        assert len(call.speaker.other_audio) < 6 * len(VOICE)
        assert not call.speaker.reply_audio


# The user's audio


def caller_audio(sample: bytes = b"\x01\x00", ms: int = 20) -> InputAudioRawFrame:
    audio = sample * (IN_RATE * ms // 1000)
    return InputAudioRawFrame(audio=audio, sample_rate=IN_RATE, num_channels=1)


@pytest.mark.asyncio
@pytest.mark.parametrize("muted", [False, True])
async def test_silence_fills_the_gaps_in_the_users_audio(start_call, muted):
    async with start_call() as call:
        if muted:
            await call.worker.queue_frame(STTMuteFrame(mute=True))
        before = len(call.session.caller_audio)
        started = asyncio.get_running_loop().time()
        await call.worker.queue_frame(caller_audio())
        await asyncio.sleep(1)
        elapsed = asyncio.get_running_loop().time() - started
        sent = (len(call.session.caller_audio) - before) / (2 * IN_RATE)

        # The session's clock keeps to real time.
        assert elapsed - 0.25 < sent < elapsed + 0.1
        assert (b"\x01\x00" in call.session.caller_audio) is not muted


@pytest.mark.asyncio
async def test_late_audio_does_not_put_the_session_behind(start_call):
    async with start_call() as call:
        before = len(call.session.caller_audio)
        started = asyncio.get_running_loop().time()
        for _ in range(5):
            # A lost packet holds back the ones behind it.
            await asyncio.sleep(0.3)
            await call.worker.queue_frames([caller_audio() for _ in range(15)])
        await asyncio.sleep(0.3)
        elapsed = asyncio.get_running_loop().time() - started
        sent = (len(call.session.caller_audio) - before) / (2 * IN_RATE)

        assert elapsed - 0.25 < sent < elapsed + 0.35


@pytest.mark.asyncio
async def test_long_gap_is_filled_a_second_at_a_time(start_call):
    async with start_call() as call:
        await call.settle()
        before = len(call.session.caller_audio)
        time.sleep(1.5)  # noqa: ASYNC251
        await call.until(lambda: len(call.session.caller_audio) - before >= 3 * IN_RATE)

        assert call.session.largest_audio_message <= 2 * IN_RATE


@pytest.mark.asyncio
async def test_muted_user_does_not_stop_the_bot(start_call):
    params = LLMUserAggregatorParams(user_mute_strategies=[AlwaysUserMuteStrategy()])
    async with start_call(user_params=params) as call:
        session = await call.greet(heard="Once upon")
        await call.worker.queue_frame(caller_audio())
        await call.settle()
        assert b"\x01\x00" not in session.caller_audio

        await call.finish()
        await call.worker.queue_frame(caller_audio())
        await call.until(lambda: b"\x01\x00" in session.caller_audio)


@pytest.mark.asyncio
async def test_reply_carries_on_after_a_muted_users_turn(start_call):
    params = LLMUserAggregatorParams(user_mute_strategies=[AlwaysUserMuteStrategy()])
    async with start_call(["What is it?"], user_params=params) as call:
        session = await call.greet(heard="Once upon")
        # Said right before the bot started speaking.
        session.cut("Once upon a time")
        session.turn("Wait")
        await call.until(lambda: len(session.replies) == 2)

        assert session.replies[1].text == STORY.removeprefix("Once upon a time")
        assert not call.pushed(InterruptionFrame)

        # The rest isn't spoken yet, so the user is heard again.
        await call.until(lambda: call.pushed(UserMuteStoppedFrame))
        session.commit("Stop")
        await call.until(lambda: call.llm.contexts)
        assert call.llm.contexts[0] == [
            {"role": "assistant", "content": "Once upon a time"},
            {"role": "user", "content": "Stop"},
        ]


# Sessions


@pytest.mark.asyncio
@pytest.mark.parametrize("reported", [True, False])
async def test_reply_goes_on_in_a_new_session(start_call, reported):
    async with start_call() as call:
        lost = await call.greet(heard="Once upon a time")
        if reported:
            lost.end_session("Once upon a time")
        else:
            lost.drop(1012)
        await call.until(lambda: len(call.fish.sessions) == 2)
        rest = STORY.removeprefix("Once upon a time")
        session = await call.until_sent(rest)
        assert session.replies[0].reply_id != lost.replies[0].reply_id

        session.speak()
        await call.finish()
        assert not call.pushed(ErrorFrame)
        assert call.messages == [{"role": "assistant", "content": STORY}]


@pytest.mark.asyncio
async def test_reply_cut_in_a_lost_session_goes_on(start_call):
    async with start_call() as call:
        lost = await call.greet(heard="Once upon")
        lost.cut("Once upon a time")
        await call.settle()
        lost.drop(1012)
        await call.until(lambda: len(call.fish.sessions) == 2)

        await call.until_sent(STORY.removeprefix("Once upon a time"))


@pytest.mark.asyncio
async def test_turn_cut_short_by_a_lost_session_is_answered(start_call):
    async with start_call(["It is sunny."]) as call:
        call.session.interim("What's the weather")
        await call.until(lambda: call.pushed(UserStartedSpeakingFrame))
        call.session.drop(1006)
        await call.until(lambda: len(call.fish.sessions) == 2)
        await call.until_sent("It is sunny.")

        assert call.messages == [{"role": "user", "content": "What's the weather"}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "refusal",
    [
        (4400, "no voice-library voice has this reference_id"),
        (4002, "the key's spend limit is reached"),
        InvalidStatus(Response(401, "Unauthorized", {}, b"")),
        InvalidStatus(Response(402, "Payment Required", {}, b"")),
    ],
)
async def test_refused_session_is_not_retried(start_call, refusal):
    async with start_call(refusals=[refusal]) as call:
        await call.worker.queue_frame(TTSSpeakFrame(GREETING))
        await call.until(lambda: call.pushed(ErrorFrame))
        await asyncio.sleep(0.05)

        assert call.fish.attempts == 1
        assert not call.converse.stt().is_usable
        assert not call.converse.tts().is_usable
        if isinstance(refusal, tuple):
            assert refusal[1] in call.pushed(ErrorFrame)[0].error


@pytest.mark.asyncio
async def test_speech_for_a_refused_session_does_not_hold_up_the_end(start_call):
    async with start_call(["Hello."], refusals=[(4400, "no such voice")]) as call:
        await call.until(lambda: not call.converse.tts().is_usable)
        run = LLMMessagesAppendFrame([{"role": "user", "content": "Hi"}], run_llm=True)
        await call.worker.queue_frames([TTSSpeakFrame(GREETING), run, EndFrame()])

        await call.until(call.ended.is_set, timeout=3)


@pytest.mark.asyncio
async def test_error_from_fish_audio_is_reported(start_call):
    async with start_call() as call:
        call.session.event("error", code="bad_message", message="unknown type", recoverable=True)
        await call.until(lambda: call.pushed(ErrorFrame))

        assert "unknown type" in call.pushed(ErrorFrame)[0].error
        await call.greet(text=GREETING)


@pytest.mark.asyncio
async def test_reply_ends_when_no_new_session_can_start(start_call):
    async with start_call(refusals=[None, (4002, "the key's spend limit is reached")]) as call:
        lost = await call.greet(heard="Once upon a time")
        lost.drop(1012)
        await call.until(lambda: not call.converse.tts().is_usable)
        await call.worker.flush_pipeline(timeout=1)

        assert call.messages == [{"role": "assistant", "content": "Once upon a time"}]


@pytest.mark.asyncio
async def test_corrected_settings_bring_the_service_back(start_call):
    refusal = (4400, "no voice-library voice has this reference_id")
    async with start_call(refusals=[refusal]) as call:
        await call.until(lambda: call.pushed(ErrorFrame))
        delta = FishAudioConverseTTSService.Settings(voice="owen")
        await call.worker.queue_frame(TTSUpdateSettingsFrame(delta=delta))
        await call.until(lambda: len(call.fish.sessions) == 2)

        await call.greet(text=GREETING)
        assert call.converse.stt().is_usable


@pytest.mark.asyncio
async def test_session_starts_with_the_settings(start_call):
    async with start_call(
        stt_settings=FishAudioConverseSTTService.Settings(
            keyterms=["Pipecat"], noise_cancellation=True
        ),
        tts_settings=FishAudioConverseTTSService.Settings(
            voice="clara", language=Language.ES_MX, own_speech="quiet", backchannel_strength=3
        ),
    ) as call:
        assert call.session.start == {
            "type": "session.start",
            "audio": {
                "encoding": "pcm_s16le",
                "sample_rate": IN_RATE,
                "output_sample_rate": OUT_RATE,
                "noise_cancellation": True,
            },
            "turns": {
                "eager": True,
                "backchannel": True,
                "interim": True,
                "speech_started": True,
            },
            "keyterms": ["Pipecat"],
            "playback": {"delay_ms": 200},
            "voice": {"reference_id": "clara"},
            "language": "es",
            "own_speech": "quiet",
            "backchannel": {"strength": 3},
        }


@pytest.mark.asyncio
async def test_keyterms_are_updated_on_the_open_session(start_call):
    async with start_call() as call:
        delta = FishAudioConverseSTTService.Settings(keyterms=["Pipecat"])
        await call.worker.queue_frame(STTUpdateSettingsFrame(delta=delta))
        update = {"type": "session.keyterms", "keyterms": ["Pipecat"]}
        await call.until(lambda: call.session.messages[-1] == update)

        assert len(call.fish.sessions) == 1


@pytest.mark.asyncio
async def test_corrected_keyterms_start_a_new_session(start_call):
    refusal = (4400, "keyterms must be strings of 1 to 32 characters")
    async with start_call(refusals=[refusal]) as call:
        await call.until(lambda: not call.converse.stt().is_usable)
        delta = FishAudioConverseSTTService.Settings(keyterms=["Pipecat"])
        await call.worker.queue_frame(STTUpdateSettingsFrame(delta=delta))
        await call.until(lambda: len(call.fish.sessions) == 2)

        assert call.session.start["keyterms"] == ["Pipecat"]
        await call.greet(text=GREETING)


@pytest.mark.asyncio
async def test_keyterms_set_while_a_session_starts_are_kept(start_call):
    async with start_call(refusals=[None, "silent"]) as call:
        call.session.drop(1012)
        await call.until(lambda: len(call.fish.sessions) == 2 and call.session.start)
        delta = FishAudioConverseSTTService.Settings(keyterms=["Pipecat"])
        await call.worker.queue_frame(STTUpdateSettingsFrame(delta=delta))
        await call.until(lambda: len(call.fish.sessions) == 3 and call.session.start)

        assert call.session.start["keyterms"] == ["Pipecat"]


@pytest.mark.asyncio
async def test_new_voice_carries_on_in_a_new_session(start_call):
    async with start_call() as call:
        await call.greet(heard="Once upon a time")
        delta = FishAudioConverseTTSService.Settings(voice="owen")
        await call.worker.queue_frame(TTSUpdateSettingsFrame(delta=delta))
        await call.until(lambda: len(call.fish.sessions) == 2)
        await call.until_sent(STORY.removeprefix("Once upon a time"))

        assert call.session.start["voice"] == {"reference_id": "owen"}


@pytest.mark.asyncio
async def test_new_voice_after_a_muted_users_turn_starts_a_new_session(start_call):
    params = LLMUserAggregatorParams(user_mute_strategies=[AlwaysUserMuteStrategy()])
    async with start_call(user_params=params) as call:
        session = await call.greet(heard="Once upon")
        session.cut("Once upon a time")
        session.turn("Wait")
        await call.until(lambda: len(session.replies) == 2)
        delta = FishAudioConverseTTSService.Settings(voice="owen")
        await call.worker.queue_frame(TTSUpdateSettingsFrame(delta=delta))

        await call.until(lambda: len(call.fish.sessions) == 2)


@pytest.mark.asyncio
async def test_new_session_waits_for_the_end_of_the_users_turn(start_call):
    async with start_call(["It is sunny."]) as call:
        call.session.interim("What's the")
        await call.until(lambda: call.pushed(UserStartedSpeakingFrame))
        delta = FishAudioConverseSTTService.Settings(noise_cancellation=True)
        await call.worker.queue_frame(STTUpdateSettingsFrame(delta=delta))
        await call.worker.flush_pipeline()
        assert len(call.fish.sessions) == 1

        call.session.turn("What's the weather?")
        await call.until(lambda: len(call.fish.sessions) == 2)
        assert call.session.start["audio"]["noise_cancellation"] is True
        await call.until_sent("It is sunny.")
        assert call.messages == [{"role": "user", "content": "What's the weather?"}]


# The end


@pytest.mark.asyncio
async def test_bot_says_goodbye_before_the_session_ends(start_call):
    async with start_call() as call:
        await call.worker.queue_frames([TTSSpeakFrame(GREETING), EndFrame()])
        session = await call.until_sent(GREETING)
        session.speak()
        await asyncio.sleep(0.05)
        assert session.state is State.OPEN

        session.finish()
        await call.until(lambda: session.state is State.CLOSED)
        assert call.messages == [{"role": "assistant", "content": GREETING}]


@pytest.mark.asyncio
async def test_goodbye_the_user_talks_over_ends_the_session(start_call):
    async with start_call() as call:
        await call.worker.queue_frames([TTSSpeakFrame(STORY), EndFrame()])
        session = await call.until_sent(STORY)
        session.speak("Once upon")
        session.cut("Once upon a time")
        await call.until(lambda: session.state is State.CLOSED)

        assert call.messages == [{"role": "assistant", "content": "Once upon a time"}]


@pytest.mark.asyncio
async def test_user_who_talks_as_the_call_ends_does_not_hold_it_up(start_call):
    async with start_call() as call:
        await call.worker.queue_frames([TTSSpeakFrame(GREETING), EndFrame()])
        session = await call.until_sent(GREETING)
        await call.settle()
        session.turn("Wait")
        await call.settle()
        session.speak()
        session.finish()
        await call.until(call.ended.is_set)

        assert session.state is State.CLOSED
        assert call.messages == [{"role": "assistant", "content": GREETING}]


@pytest.mark.asyncio
async def test_goodbye_cut_before_it_was_heard_is_said_again(start_call):
    async with start_call() as call:
        await call.worker.queue_frames([TTSSpeakFrame(GREETING), EndFrame()])
        session = await call.until_sent(GREETING)
        await call.settle()
        session.speak()
        session.turn("Wait")
        session.cut("")
        await call.until(lambda: len(session.replies) == 2 and session.replies[1].last)
        session.speak()
        session.finish()
        await call.until(call.ended.is_set)

        assert call.messages == [{"role": "assistant", "content": GREETING}]


@pytest.mark.asyncio
async def test_call_ends_while_a_reply_is_cut(start_call):
    async with start_call() as call:
        session = await call.greet(heard="Once upon")
        session.cut("Once upon a time")
        await call.settle()
        await call.worker.queue_frame(EndFrame())
        await call.until(call.ended.is_set)

        assert call.messages == [{"role": "assistant", "content": "Once upon a time"}]


@pytest.mark.asyncio
async def test_uninterruptible_goodbye_is_spoken_in_full(start_call):
    async with start_call() as call:
        speech = TTSSpeakFrame(STORY)
        speech.interruptible = False
        await call.worker.queue_frames([speech, EndFrame()])
        session = await call.until_sent(STORY)
        session.speak("Once upon")
        session.cut("Once upon a time")
        await call.until_sent(STORY.removeprefix("Once upon a time"))
        session.speak()
        session.finish()
        await call.until(call.ended.is_set)

        assert call.messages == [{"role": "assistant", "content": STORY}]
