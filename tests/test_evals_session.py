#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the eval harness.

Two layers:

- :class:`TestTranslate` unit-tests the RTVI-server-message → friendly-event
  translation in isolation (pure, fast).
- :class:`TestEvalsHarnessIntegration` runs scenarios via :meth:`EvalScriptSession.from_scenario` against a fake
  RTVI WebSocket server that replies to ``client-ready``/``send-text`` with
  scripted RTVI server messages — exercising the handshake, send/receive, event
  matching, and context paths without a real bot pipeline.
- :class:`TestProgressEvent` covers the ``on_progress`` event and the deprecated
  callback that feeds it.
"""

import asyncio
import base64
import dataclasses
import inspect
import json
import socket
import tempfile
import time
import unittest
import warnings
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from http import HTTPStatus
from pathlib import Path
from typing import cast
from unittest.mock import patch

import websockets

import pipecat.processors.frameworks.rtvi.models as RTVI
from pipecat.evals import matcher as matcher_module
from pipecat.evals.audio import load_user_audio
from pipecat.evals.client import (
    HARNESS_ERROR_EVENT,
    EvalClient,
    EvalClientParams,
)
from pipecat.evals.events import EvalBotEndedError, EvalEventStream, EvalHarnessError
from pipecat.evals.matcher import ExpectationMatcher
from pipecat.evals.persona import EvalPersona
from pipecat.evals.results import EvalAssertionFailure, EvalScriptResult, EvalTrace
from pipecat.evals.scenario import (
    EvalClientFunction,
    EvalExpectation,
    EvalFunctionCall,
    EvalScriptScenario,
    EvalScriptTurn,
    EvalSendAfter,
)
from pipecat.evals.script_driver import EvalScriptDriver
from pipecat.evals.script_session import EvalScriptSession
from pipecat.evals.serializer import EVAL_CANCEL_MESSAGE_TYPE, EVAL_CONFIGURE_MESSAGE_TYPE
from pipecat.evals.tts import CachingTTSService
from pipecat.expressive.perception import PerceptionSignal
from pipecat.frames.frames import (
    DataFrame,
    ErrorFrame,
    Frame,
    FunctionCallInProgressFrame,
    InputAudioRawFrame,
    InputTransportMessageFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    MetricsFrame,
    OutputTransportMessageUrgentFrame,
    StartFrame,
    TextType,
    TranscriptionFrame,
    TranscriptionSpeaker,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMUserAggregator,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.llm_service import LLMService
from pipecat.services.settings import LLMSettings
from pipecat.services.stt_service import SegmentedSTTService, STTService
from pipecat.services.tts_service import TTSService
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import BaseTransport
from pipecat.turns.user_stop import (
    LLMTurnCompletionUserTurnStopStrategy,
    SpeechTimeoutUserTurnStopStrategy,
)
from pipecat.turns.user_turn_strategies import (
    FilterIncompleteUserTurnStrategies,
    UserTurnStrategies,
)


def _rtvi(msg_type: str, data: dict | None = None) -> str:
    return json.dumps({"label": RTVI.MESSAGE_LABEL, "type": msg_type, "data": data})


def _stream(bot_audio: bool = False) -> EvalEventStream:
    return EvalEventStream(bot_audio=bot_audio, trace=EvalTrace())


def _bot_message(msg_type: str, data: dict | None = None) -> dict:
    """One of the bot's RTVI messages."""
    message = {"label": RTVI.MESSAGE_LABEL, "type": msg_type}
    if data is not None:
        message["data"] = data
    return message


def _bot_report(msg_type: str, data: dict | None = None) -> InputTransportMessageFrame:
    """One of the bot's RTVI messages, as the frame the client receives it in."""
    return InputTransportMessageFrame(message=_bot_message(msg_type, data))


def _matcher(judge=None, bot_audio: bool = False) -> tuple[ExpectationMatcher, EvalEventStream]:
    """A matcher and the stream it reads the bot's events from."""
    stream = _stream(bot_audio)
    return ExpectationMatcher(stream=stream, judge=judge, trace=EvalTrace()), stream


def _client(
    bot_audio: bool = False, *, stream: EvalEventStream | None = None, **kwargs
) -> EvalClient:
    """A client for a text or audio run, reporting to ``stream`` when given."""
    return EvalClient(
        "ws://localhost:0",
        params=EvalClientParams(bot_audio=bot_audio),
        stream=stream or _stream(bot_audio),
        trace=EvalTrace(),
        **kwargs,
    )


class _Edge(FrameProcessor):
    """One end of a stand-in bot connection: records the frames that reach it."""

    def __init__(self):
        super().__init__()
        self.frames: list[Frame] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        self.frames.append(frame)
        await self.push_frame(frame, direction)


class _FakeBotConnection(BaseTransport):
    """Stands in for the client's connection to the bot, recording what the user's side sends."""

    def __init__(self):
        super().__init__()
        self._input = _Edge()
        self._output = _Edge()
        self._register_event_handler("on_bot_ready")
        self._register_event_handler("on_disconnected")

    def input(self) -> _Edge:
        return self._input

    def output(self) -> _Edge:
        return self._output


# The frames a user's turn reaches the bot's side as.
_USER_TURN_FRAMES = (
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
    InterruptionFrame,
)


async def _sent_by(client: EvalClient, send: Callable[[], Awaitable] | None = None) -> list:
    """Start ``client`` against a stand-in bot, await ``send``, and stop it.

    Returns:
        The frames of the user's turns that reached the client's output, in order.
    """
    connections: list[_FakeBotConnection] = []

    def connect(*args, **kwargs) -> _FakeBotConnection:
        connections.append(_FakeBotConnection())
        return connections[-1]

    with patch("pipecat.evals.client.EvalClientTransport", connect):
        await client.start()
    try:
        if send is not None:
            await send()
    finally:
        await client.stop()
    return [f for f in connections[0].output().frames if isinstance(f, _USER_TURN_FRAMES)]


class _RecordingAggregator(LLMUserAggregator):
    """A bot-turn aggregator recording the params it was built with, its resets and its transcripts."""

    def __init__(self, context: LLMContext, *, params: LLMUserAggregatorParams):
        super().__init__(context, params=params)
        self.built_with = params
        self.resets = 0
        self.transcripts: list[TranscriptionFrame] = []

    async def reset(self):
        self.resets += 1
        await super().reset()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        if isinstance(frame, TranscriptionFrame):
            self.transcripts.append(frame)
        await super().process_frame(frame, direction)


@contextmanager
def _bot_turn_aggregators(
    user_turn_strategies: UserTurnStrategies | None = None,
) -> Iterator[list[_RecordingAggregator]]:
    """Record the aggregators that the clients started in the block build for the bot's turns.

    Args:
        user_turn_strategies: Strategies to build them with instead of the client's.
    """
    built: list[_RecordingAggregator] = []

    def aggregator(context: LLMContext, *, params: LLMUserAggregatorParams):
        if user_turn_strategies is not None:
            params = dataclasses.replace(params, user_turn_strategies=user_turn_strategies)
        built.append(_RecordingAggregator(context, params=params))
        return built[-1]

    with patch("pipecat.evals.client.LLMUserAggregator", aggregator):
        yield built


@dataclasses.dataclass
class _Settled(DataFrame):
    """Sent after other frames: they have been handled once it arrives. Nothing drops it."""

    interruptible: bool = dataclasses.field(default=False, init=False)


async def _until(condition: Callable[[], bool], timeout: float = 5.0) -> None:
    """Wait for ``condition`` to hold, failing the test if it doesn't within ``timeout``."""
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("timed out waiting for the condition")
        await asyncio.sleep(0.005)


class _BotSTT(SegmentedSTTService):
    """Transcribes each segment of the bot's speech as the script says, once released.

    Each script entry is one segment's transcription frames, an empty list for
    a segment with no words in it. It reports no transcription latency, so a
    turn's speech timeout is the strategy's own.
    """

    def __init__(self, *script: list[TranscriptionFrame], released: bool = True):
        super().__init__(ttfs_p99_latency=0.0)
        self.script = list(script)
        self.released = asyncio.Event()
        if released:
            self.released.set()

    async def run_stt(self, audio: bytes):
        await self.released.wait()
        for frame in self.script.pop(0):
            yield frame


def _transcript(text: str, **kwargs) -> TranscriptionFrame:
    return TranscriptionFrame(text=text, user_id="bot", timestamp="t", **kwargs)


def _bot_audio() -> InputAudioRawFrame:
    """A chunk of the bot's audio, as the client receives it."""
    return InputAudioRawFrame(audio=b"\x01\x00" * 160, sample_rate=16000, num_channels=1)


class _PersonaLLM(LLMService):
    """A persona LLM that records what reaches it from the sink and answers nothing."""

    def __init__(self):
        super().__init__(settings=LLMSettings(model="stand-in"))
        self.frames: list[Frame] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM:
            self.frames.append(frame)
        if not isinstance(frame, LLMContextFrame):
            await self.push_frame(frame, direction)


class _RunningClient:
    """An eval client running against a stand-in bot connection.

    The test speaks for the bot at the client's input, for the VAD of the
    aggregator that cuts the bot's speech into turns, and for the persona's
    LLM, and reads what reached the persona's LLM and the bot.
    """

    def __init__(
        self,
        client: EvalClient,
        trace: EvalTrace,
        connection: _FakeBotConnection,
        aggregators: list[_RecordingAggregator],
        persona: EvalPersona | None,
    ):
        self.client = client
        self.trace = trace
        self.connection = connection
        self._aggregators = aggregators
        self.persona = persona

    @property
    def persona_llm(self) -> _PersonaLLM:
        """The persona's LLM (a simulation)."""
        assert self.persona is not None
        return cast(_PersonaLLM, self.persona.llm)

    @property
    def aggregator(self) -> _RecordingAggregator:
        """The aggregator that cuts the bot's transcribed speech into turns (audio mode)."""
        [aggregator] = self._aggregators
        return aggregator

    @property
    def reached_bot(self) -> list[Frame]:
        """The frames that reached the client's output since the client started, but metrics."""
        return [
            f
            for f in self.connection.output().frames
            if not isinstance(f, (_Settled, MetricsFrame))
        ]

    @property
    def reached_persona(self) -> list[Frame]:
        """The frames that reached the persona's LLM since the client started."""
        return [f for f in self.persona_llm.frames if not isinstance(f, _Settled)]

    @property
    def reached_bot_side(self) -> list[Frame]:
        """The frames that went upstream out of the client's input since the client started."""
        return [f for f in self.connection.input().frames if not isinstance(f, _Settled)]

    async def bot_sends(self, *frames: Frame) -> None:
        """Push frames in from the bot's side, one at a time, each handled before the next."""
        for frame in frames:
            await self.connection.input().push_frame(frame)
            await self.settle()

    async def bot_speaks(self) -> None:
        """One segment of the bot's speech: its audio, then the VAD hearing it start and stop."""
        await self.bot_sends(
            _bot_audio(), VADUserStartedSpeakingFrame(), VADUserStoppedSpeakingFrame()
        )

    async def vad_hears_start(self) -> None:
        """The aggregator's VAD hears the bot start a segment."""
        await self.aggregator.push_frame(VADUserStartedSpeakingFrame(), FrameDirection.UPSTREAM)
        await self.settle(FrameDirection.UPSTREAM)

    async def vad_hears_stop(self) -> None:
        """The aggregator's VAD hears the bot's segment end."""
        await self.aggregator.push_frame(VADUserStoppedSpeakingFrame(), FrameDirection.UPSTREAM)
        await self.settle(FrameDirection.UPSTREAM)

    async def aggregator_pushes(self, *frames: Frame) -> None:
        """Push frames downstream from the bot-turn aggregator, each handled before the next."""
        for frame in frames:
            await self.aggregator.push_frame(frame)
            await self.settle()

    async def persona_says(self, *frames: Frame, direction=FrameDirection.DOWNSTREAM) -> None:
        """Push frames from the persona's LLM, each handled before the next."""
        for frame in frames:
            await self.persona_llm.push_frame(frame, direction)
            await self.settle(direction)

    async def settle(self, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        """Wait until the frames pushed so far in ``direction`` have gone through the pipeline."""
        settled = _Settled()
        if direction == FrameDirection.DOWNSTREAM:
            await self.connection.input().push_frame(settled)
            edge = self.connection.output()
        else:
            await self.connection.output().push_frame(settled, FrameDirection.UPSTREAM)
            edge = self.connection.input()
        await _until(lambda: any(f is settled for f in edge.frames))


@asynccontextmanager
async def _running_client(
    stream: EvalEventStream,
    *,
    bot_stt: SegmentedSTTService | None = None,
    persona: bool = False,
    user_audio: bool = False,
    user_turn_strategies: UserTurnStrategies | None = None,
) -> AsyncIterator[_RunningClient]:
    """Run an eval client against a stand-in bot connection, stopping it on the way out.

    Args:
        stream: Where the client reports the bot's events.
        bot_stt: The STT for the bot's speech, for an audio run.
        persona: Whether a persona answers the bot (a simulation).
        user_audio: Whether the user's side speaks to the bot rather than sending text.
        user_turn_strategies: Strategies for the bot-turn aggregator instead of the client's.
    """
    trace = EvalTrace()
    caller = EvalPersona("A caller.", "A goal.", _PersonaLLM()) if persona else None
    client = EvalClient(
        "ws://localhost:0",
        params=EvalClientParams(bot_audio=bot_stt is not None, user_audio=user_audio),
        stream=stream,
        trace=trace,
        bot_stt=bot_stt,
        persona=caller,
    )
    connection = _FakeBotConnection()
    with (
        patch("pipecat.evals.client.EvalClientTransport", lambda *a, **kw: connection),
        _bot_turn_aggregators(user_turn_strategies) as aggregators,
    ):
        await client.start()
    try:
        await _until(lambda: any(isinstance(f, StartFrame) for f in connection.output().frames))
        running = _RunningClient(client, trace, connection, aggregators, caller)
        await running.settle()
        connection.input().frames.clear()
        connection.output().frames.clear()
        if caller is not None:
            running.persona_llm.frames.clear()
        yield running
    finally:
        await client.stop()
    if stream.harness_error is not None:
        raise AssertionError(f"the client's pipeline failed: {stream.harness_error}")


class TestRTVIMessagesToEvents(unittest.TestCase):
    """The bot's RTVI messages map to the scenario's events."""

    def _bare(self, event):
        self.assertIsNotNone(event)
        # The timing a reply carries for the measures is not what these tests map.
        return {k: v for k, v in event.items() if k != "started_at"}

    def test_a_reply_carries_the_time_of_its_first_token(self):
        s = _stream(bot_audio=False)
        s.rtvi_message_to_event(_bot_message("bot-llm-started"))
        s.rtvi_message_to_event(_bot_message("bot-llm-text", {"text": "Hello "}))
        s.rtvi_message_to_event(_bot_message("bot-llm-text", {"text": "world"}))
        event = s.rtvi_message_to_event(_bot_message("bot-llm-stopped"))
        self.assertIn("started_at", event)
        self.assertLessEqual(event["started_at"], s.elapsed())
        # A response with no text carries no time.
        s.rtvi_message_to_event(_bot_message("bot-llm-started"))
        event = s.rtvi_message_to_event(_bot_message("bot-llm-stopped"))
        self.assertNotIn("started_at", event)

    def test_llm_marker_is_its_own_event(self):
        s = _stream(bot_audio=False)
        s.rtvi_message_to_event(_bot_message("bot-llm-started"))
        s.rtvi_message_to_event(_bot_message("bot-llm-text", {"text": "Hello"}))
        self.assertEqual(
            s.rtvi_message_to_event(
                _bot_message(
                    "bot-llm-marker",
                    {"raw": "● Hello", "text": "●", "kind": "complete", "markers": ["●", "◐", "○"]},
                )
            ),
            {
                "type": "llm_marker",
                "text": "●",
                "kind": "complete",
                "raw": "● Hello",
                "markers": ["●", "◐", "○"],
            },
        )
        # The marker is not part of the reply's text.
        self.assertEqual(
            self._bare(s.rtvi_message_to_event(_bot_message("bot-llm-stopped"))),
            {"type": "llm_response", "text": "Hello"},
        )

    def test_llm_marker_before_the_reply_starts_is_dropped(self):
        s = _stream(bot_audio=False)
        s.input_sent()
        self.assertIsNone(
            s.rtvi_message_to_event(_bot_message("bot-llm-marker", {"raw": "◐", "text": "◐"}))
        )
        s.rtvi_message_to_event(_bot_message("bot-llm-started"))
        self.assertEqual(
            s.rtvi_message_to_event(
                _bot_message("bot-llm-marker", {"raw": "◐", "text": "◐", "kind": "short"})
            ),
            {"type": "llm_marker", "text": "◐", "kind": "short", "raw": "◐", "markers": []},
        )

    def test_llm_lifecycle_aggregates_text(self):
        s = _stream(bot_audio=False)
        self.assertEqual(
            s.rtvi_message_to_event(_bot_message("bot-llm-started")), {"type": "llm_started"}
        )
        self.assertIsNone(s.rtvi_message_to_event(_bot_message("bot-llm-text", {"text": "Hello "})))
        self.assertIsNone(s.rtvi_message_to_event(_bot_message("bot-llm-text", {"text": "world"})))
        self.assertEqual(
            self._bare(s.rtvi_message_to_event(_bot_message("bot-llm-stopped"))),
            {"type": "llm_response", "text": "Hello world"},
        )

    def test_interruption_suppresses_straggler(self):
        s = _stream(bot_audio=False)
        interrupt = _bot_message("bot-interrupted")
        s.rtvi_message_to_event(_bot_message("bot-llm-started"))
        s.rtvi_message_to_event(_bot_message("bot-llm-text", {"text": "Tell me about Paris"}))
        self.assertEqual(s.rtvi_message_to_event(interrupt), {"type": "bot_interrupted"})
        # Straggler from the interrupted response is dropped.
        self.assertIsNone(
            s.rtvi_message_to_event(_bot_message("bot-llm-text", {"text": " what would"}))
        )
        self.assertIsNone(s.rtvi_message_to_event(_bot_message("bot-llm-stopped")))
        # The genuinely new response.
        s.rtvi_message_to_event(_bot_message("bot-llm-started"))
        s.rtvi_message_to_event(_bot_message("bot-llm-text", {"text": "Tokyo"}))
        self.assertEqual(
            self._bare(s.rtvi_message_to_event(_bot_message("bot-llm-stopped"))),
            {"type": "llm_response", "text": "Tokyo"},
        )

    def test_raw_text_messages_are_no_events(self):
        # A bot that turned raw text on sends it alongside the bot-llm-text and
        # bot-tts-text the stream reads, so its text isn't counted twice.
        s = _stream(bot_audio=True)
        s.rtvi_message_to_event(_bot_message("bot-llm-started"))
        self.assertIsNone(s.rtvi_message_to_event(_bot_message("llm-raw-text", {"text": "Hello"})))
        s.rtvi_message_to_event(_bot_message("bot-llm-text", {"text": "Hello"}))
        self.assertEqual(
            self._bare(s.rtvi_message_to_event(_bot_message("bot-llm-stopped"))),
            {"type": "llm_response", "text": "Hello"},
        )
        self.assertIsNone(s.rtvi_message_to_event(_bot_message("tts-raw-text", {"text": "Hello"})))

    def test_the_deprecated_user_transcription_is_no_event(self):
        # user-input carries the same transcriptions.
        s = _stream()
        self.assertIsNone(
            s.rtvi_message_to_event(
                _bot_message("user-transcription", {"text": "hello", "final": True})
            )
        )

    def test_user_transcription_from_message(self):
        # The bot's reported user-input arrives as a raw RTVI message frame,
        # not a TranscriptionFrame (which the eval reserves for the bot's response).
        s = _stream()

        def msg(data):
            return _bot_message("user-input", data)

        self.assertEqual(
            s.rtvi_message_to_event(
                msg({"text": "hello", "input_type": "transcription", "final": True})
            ),
            {"type": "user_transcription", "transcript": "hello"},
        )
        # Interim transcriptions and chat text are ignored.
        self.assertIsNone(
            s.rtvi_message_to_event(
                msg({"text": "hel", "input_type": "transcription", "final": False})
            )
        )
        self.assertIsNone(
            s.rtvi_message_to_event(msg({"text": "hello", "input_type": "chat", "final": True}))
        )

    def test_backchannels_from_messages(self):
        # The bot's backchannel counts once it was spoken to the end; the user's
        # counts as soon as the bot reports it.
        s = _stream(bot_audio=True)

        def msg(msg_type, data):
            return _bot_message(msg_type, data)

        def bot_output(output_type, status, accumulated="Mm-hmm."):
            return msg(
                "bot-output",
                {
                    "text": "Mm-hmm.",
                    "output_type": output_type,
                    "spoken_status": status,
                    "spoken_progress": {"accumulated_text": accumulated, "remaining_text": ""},
                },
            )

        self.assertIsNone(s.rtvi_message_to_event(bot_output("backchannel", "new", accumulated="")))
        self.assertEqual(
            s.rtvi_message_to_event(bot_output("backchannel", "completed")),
            {"type": "bot_backchannel", "text": "Mm-hmm."},
        )
        self.assertIsNone(s.rtvi_message_to_event(bot_output("sentence", "completed")))
        self.assertEqual(
            s.rtvi_message_to_event(
                msg("user-input", {"text": "mhm", "input_type": "backchannel"})
            ),
            {"type": "user_backchannel", "text": "mhm"},
        )
        self.assertIsNone(
            s.rtvi_message_to_event(
                msg("user-input", {"text": "hello", "input_type": "transcription"})
            )
        )

    def test_expression_from_messages(self):
        # Expressive conversation reports what the TTS performed: where the delivery
        # of the spoken text change, and each event and pause.
        s = _stream(bot_audio=True)

        def bot_output(
            segment_id, text_type="sentence", text="words", delivery=None, status="in-progress"
        ):
            data = {
                "text": text,
                "text_type": text_type,
                "segment_id": segment_id,
                "will_be_spoken": True,
                "spoken_status": status,
            }
            if delivery is not None:
                data["delivery"] = delivery
            return _bot_message("bot-output", data)

        def expression(message):
            event = s.rtvi_message_to_event(message)
            return event and event["text"]

        s.rtvi_message_to_event(_bot_message("bot-llm-started"))
        # Spoken text counts as it is spoken, not when it is announced.
        self.assertIsNone(expression(bot_output(1, delivery=["excited"], status="new")))
        self.assertEqual(expression(bot_output(1, delivery=["excited"])), "<<excited>>")
        self.assertIsNone(expression(bot_output(1, delivery=["excited"], status="completed")))
        self.assertEqual(
            expression(bot_output(2, delivery=["excited", "emphasis"])), "<<excited, emphasis>>"
        )
        # Delivery can change within a segment, word by word.
        self.assertEqual(expression(bot_output(2, delivery=["calm"])), "<<calm>>")
        # An event counts when it is heard, once.
        self.assertIsNone(expression(bot_output(3, "expression_sound", "laughter", status="new")))
        self.assertEqual(
            expression(bot_output(3, "expression_sound", "laughter", status="completed")),
            "[[laughter]]",
        )
        self.assertIsNone(
            expression(bot_output(3, "expression_sound", "laughter", status="completed"))
        )
        self.assertEqual(
            expression(bot_output(4, "expression_pause", "600", status="completed")),
            "[[pause 600]]",
        )
        self.assertEqual(expression(bot_output(5, delivery=["excited"])), "<<excited>>")
        self.assertIsNone(expression(bot_output(6, delivery=["excited"])))
        self.assertEqual(expression(bot_output(7, delivery=[])), "<<neutral>>")
        # Without expressive conversation, spoken text carries no delivery.
        self.assertIsNone(expression(bot_output(8)))
        # Each response starts from the baseline.
        s.rtvi_message_to_event(_bot_message("bot-llm-started"))
        self.assertIsNone(expression(bot_output(9, delivery=[])))

    def test_reported_speaking_and_vad_events_from_messages(self):
        # The bot's reports about the harness (its raw VAD and turn-level speaking)
        # arrive as raw messages and map to the matching scenario events.
        s = _stream(bot_audio=True)

        def msg(msg_type):
            return _bot_message(msg_type)

        self.assertEqual(
            s.rtvi_message_to_event(msg("user-started-speaking")),
            {"type": "user_started_speaking"},
        )
        self.assertEqual(
            s.rtvi_message_to_event(msg("user-stopped-speaking")),
            {"type": "user_stopped_speaking"},
        )
        self.assertEqual(
            s.rtvi_message_to_event(msg("vad-user-started-speaking")),
            {"type": "vad_user_started_speaking"},
        )
        self.assertEqual(
            s.rtvi_message_to_event(msg("vad-user-stopped-speaking")),
            {"type": "vad_user_stopped_speaking"},
        )
        self.assertEqual(
            s.rtvi_message_to_event(msg("bot-interrupted")),
            {"type": "bot_interrupted"},
        )

    def test_user_started_speaking_message_discards_the_unfinished_response(self):
        # A new user turn drops the bot's response in progress, and what the
        # bot still says of it is not its reply. The queue is left as it is.
        s = _stream(bot_audio=True)
        s.rtvi_message_to_event(_bot_message("bot-llm-started"))
        s.rtvi_message_to_event(_bot_message("bot-llm-text", {"text": "greeting"}))
        msg = _bot_message("user-started-speaking")
        self.assertEqual(s.rtvi_message_to_event(msg), {"type": "user_started_speaking"})
        self.assertIsNone(
            s.rtvi_message_to_event(_bot_message("bot-llm-text", {"text": " and welcome"}))
        )
        self.assertIsNone(s.rtvi_message_to_event(_bot_message("bot-llm-stopped")))
        # The bot's next response holds none of the dropped one's text.
        s.rtvi_message_to_event(_bot_message("bot-llm-started"))
        s.rtvi_message_to_event(_bot_message("bot-llm-text", {"text": "Hi!"}))
        self.assertEqual(
            self._bare(s.rtvi_message_to_event(_bot_message("bot-llm-stopped"))),
            {"type": "llm_response", "text": "Hi!"},
        )

    def test_function_call(self):
        s = _stream()
        event = self._bare(
            s.rtvi_message_to_event(
                _bot_message(
                    "llm-function-call-in-progress",
                    {
                        "function_name": "get_weather",
                        "tool_call_id": "c",
                        "arguments": {"city": "Paris"},
                    },
                )
            )
        )
        self.assertEqual(
            event, {"type": "function_call", "name": "get_weather", "args": {"city": "Paris"}}
        )

    def test_tts_text_only_in_audio_mode(self):
        def tts(text):
            return _bot_message("bot-tts-text", {"text": text})

        self.assertIsNone(_stream(bot_audio=False).rtvi_message_to_event(tts("x")))
        self.assertEqual(
            _stream(bot_audio=True).rtvi_message_to_event(tts("spoken")),
            {"type": "tts_response", "text": "spoken"},
        )

    def test_empty_response_still_emitted(self):
        # An interrupted response (no text) emits an empty llm_response; the
        # matcher's aggregation decides whether that should pass or fail.
        s = _stream(bot_audio=False)
        self.assertEqual(
            s.rtvi_message_to_event(_bot_message("bot-llm-started")), {"type": "llm_started"}
        )
        self.assertEqual(
            self._bare(s.rtvi_message_to_event(_bot_message("bot-llm-stopped"))),
            {"type": "llm_response", "text": ""},
        )

    def test_unmapped_message_ignored(self):
        msg = _bot_message("bot-ready", {})
        self.assertIsNone(_stream().rtvi_message_to_event(msg))


class _FakeJudge:
    """Returns queued verdicts without calling a real LLM."""

    def __init__(self, verdicts: list[str]):
        self._verdicts = list(verdicts)
        self.calls: list[str] = []
        self.segments: list[str] = []
        # The calls judged.
        self.call_asks: list[tuple[str, dict | None, str]] = []
        self.closed = False

    async def close(self):
        self.closed = True

    def add_user_message(self, text):
        pass

    def add_assistant_message(self, text):
        self.segments.append(text)

    async def evaluate(self, criterion: str, *, allow_continue: bool | None = None):
        self.calls.append(criterion)
        return self._next_verdict()

    async def evaluate_call(self, name, args, criterion):
        self.call_asks.append((name, args, criterion))
        return self._next_verdict()

    def _next_verdict(self):
        from pipecat.evals.judge import JudgeVerdict

        v = self._verdicts.pop(0)
        return JudgeVerdict(verdict=v, reason=f"({v})", raw_response="")


class TestBotSpeaking(unittest.IsolatedAsyncioTestCase):
    """The stream follows the bot's own report of whether it is speaking."""

    async def test_the_bots_speaking_frames_become_events_and_a_wait(self):
        stream = _stream()
        self.assertFalse(stream.bot_speaking)
        self.assertTrue(await stream.wait_bot_quiet(0.01))

        self.assertEqual(
            stream.rtvi_message_to_event(_bot_message("bot-started-speaking")),
            {"type": "bot_started_speaking"},
        )
        self.assertTrue(stream.bot_speaking)
        self.assertFalse(await stream.wait_bot_quiet(0.05))

        self.assertEqual(
            stream.rtvi_message_to_event(_bot_message("bot-stopped-speaking")),
            {"type": "bot_stopped_speaking"},
        )
        self.assertFalse(stream.bot_speaking)
        self.assertTrue(await stream.wait_bot_quiet(0.01))

    async def test_an_interruption_counts_as_the_bot_going_quiet(self):
        stream = _stream()
        stream.rtvi_message_to_event(_bot_message("bot-started-speaking"))
        stream.rtvi_message_to_event(_bot_message("bot-interrupted"))
        self.assertFalse(stream.bot_speaking)


class _SendsClient:
    """A client that notes when each user turn went out, and sends nothing anywhere."""

    has_user_tts = False

    def __init__(self):
        self.sent_at: list[float] = []

    async def send_text(self, text: str):
        self.sent_at.append(time.monotonic())


def _driver(
    stream: EvalEventStream,
    turns: list[EvalScriptTurn],
    *,
    client=None,
    progress: list | None = None,
) -> EvalScriptDriver:
    """A driver playing ``turns`` over ``stream``, sending through ``client``."""

    async def on_progress(p):
        if progress is not None:
            progress.append(p)

    return EvalScriptDriver(
        scenario=EvalScriptScenario(name="t", turns=turns),
        default_timeout_ms=5000,
        client=client,
        stream=stream,
        judge=None,
        trace=EvalTrace(),
        progress=on_progress,
    )


class TestSendWaitsForTheBot(unittest.IsolatedAsyncioTestCase):
    """A turn is not sent over a speaking bot."""

    async def _send_delay(self, stream: EvalEventStream) -> float:
        """How long after the run began the driver sent its one turn."""
        client = _SendsClient()
        driver = _driver(stream, [EvalScriptTurn(user="hi")], client=client)
        started = time.monotonic()
        await driver.run()
        return client.sent_at[0] - started

    async def _observe_after_reply(self, stream: EvalEventStream, finish) -> None:
        """Run an observing turn after a first one while ``finish`` ends the bot's previous reply."""
        driver = _driver(stream, [EvalScriptTurn(user=None), EvalScriptTurn(user=None)])
        task = asyncio.create_task(finish())
        await driver.run()
        await task

    async def test_the_send_waits_until_the_bot_stops_speaking(self):
        stream = _stream()
        stream.rtvi_message_to_event(_bot_message("bot-started-speaking"))

        async def stop_soon():
            await asyncio.sleep(0.15)
            stream.rtvi_message_to_event(_bot_message("bot-stopped-speaking"))

        task = asyncio.create_task(stop_soon())
        delay = await self._send_delay(stream)
        await task
        self.assertGreaterEqual(delay, 0.15)

    async def test_the_send_waits_until_the_bot_speech_is_transcribed(self):
        stream = _stream(bot_audio=True)
        # The bot is quiet, but the last segment of what it said is still with the STT.
        stream.bot_segment_ended()

        async def transcribe_soon():
            await asyncio.sleep(0.15)
            stream.bot_segment_transcribed()

        task = asyncio.create_task(transcribe_soon())
        delay = await self._send_delay(stream)
        await task
        self.assertGreaterEqual(delay, 0.15)

    async def test_an_observing_turn_lets_the_previous_reply_end_first(self):
        # The bot is still speaking turn 1's reply when turn 2, which only
        # listens for the bot's next move, begins: the rest of that reply,
        # however late its transcription lands, is not turn 2's response.
        stream = _stream(bot_audio=True)
        stream.rtvi_message_to_event(_bot_message("bot-started-speaking"))
        await stream.append({"type": "response", "text": "Spring in Japan is gorgeous."})

        async def finish_reply():
            await asyncio.sleep(0.1)
            stream.rtvi_message_to_event(_bot_message("bot-stopped-speaking"))

        await self._observe_after_reply(stream, finish_reply)
        # The queued tail is gone, and one transcribed after the wait is stale.
        with self.assertRaises(TimeoutError):
            await stream.next_event("response", time.monotonic() + 0.05)
        await stream.bot_turn_stopped("Do you have cities in mind?")
        with self.assertRaises(TimeoutError):
            await stream.next_event("response", time.monotonic() + 0.05)

    async def test_an_observing_turn_takes_the_bots_next_speech_without_its_llm(self):
        # Once the previous reply is over, what the bot says next is the
        # observing turn's, even when its LLM did not produce it.
        stream = _stream(bot_audio=True)
        stream.rtvi_message_to_event(_bot_message("bot-started-speaking"))

        async def finish_reply():
            await asyncio.sleep(0.1)
            stream.rtvi_message_to_event(_bot_message("bot-stopped-speaking"))

        await self._observe_after_reply(stream, finish_reply)
        stream.rtvi_message_to_event(_bot_message("bot-started-speaking"))
        await stream.bot_turn_stopped("Are you still there?")
        event = await stream.next_event("response", time.monotonic() + 0.05)
        self.assertEqual(event["text"], "Are you still there?")

    async def test_an_observing_turn_lets_the_previous_reply_finish_transcribing(self):
        # The bot has finished turn 1's reply when turn 2, which only listens
        # for the bot's next move, begins, but the reply's last sentence is
        # still being transcribed: it is not turn 2's response.
        stream = _stream(bot_audio=True)
        stream.bot_turn_started()
        stream.bot_segment_ended()

        async def transcribe_soon():
            await asyncio.sleep(0.1)
            stream.bot_segment_transcribed()
            await stream.bot_turn_stopped("Spring in Japan is gorgeous.")

        await self._observe_after_reply(stream, transcribe_soon)
        with self.assertRaises(TimeoutError):
            await stream.next_event("response", time.monotonic() + 0.05)

    async def test_a_quiet_bot_holds_nothing_up(self):
        self.assertLess(await self._send_delay(_stream()), 0.05)


class TestJudgeNoIsProvisional(unittest.IsolatedAsyncioTestCase):
    """A judge's "no" fails the reply only once the reply is over."""

    def setUp(self):
        self.exp = EvalExpectation(event="response", eval="gives the weather")

    async def _match(self, s: ExpectationMatcher, budget_ms: int = 5000):
        return await s.match(self.exp, time.monotonic(), budget_ms, 0, 0)

    async def test_a_no_while_the_bot_speaks_waits_for_the_rest(self):
        judge = _FakeJudge(["no", "yes"])
        s, stream = _matcher(judge, bot_audio=True)
        stream.rtvi_message_to_event(_bot_message("bot-started-speaking"))
        await stream.append({"type": "response", "text": "Sure. Why don't skeletons fight?"})

        async def rest():
            await asyncio.sleep(0.1)
            await stream.append({"type": "response", "text": "The weather is 75 degrees."})

        task = asyncio.create_task(rest())
        self.assertIsNone(await self._match(s))
        await task
        self.assertEqual(judge.calls, ["gives the weather"] * 2)

    async def test_a_no_after_the_bot_stopped_waits_out_the_transcription(self):
        judge = _FakeJudge(["no", "yes"])
        s, stream = _matcher(judge, bot_audio=True)
        await stream.append({"type": "response", "text": "Transferring you now."})

        async def late_sentence():
            await asyncio.sleep(0.1)
            await stream.append({"type": "response", "text": "The boots cost $299."})

        task = asyncio.create_task(late_sentence())
        self.assertIsNone(await self._match(s))
        await task

    async def test_a_no_on_a_finished_reply_fails(self):
        from pipecat.evals import matcher as matcher_module

        judge = _FakeJudge(["no"])
        s, stream = _matcher(judge, bot_audio=True)
        await stream.append({"type": "response", "text": "I like turtles."})
        with patch.object(matcher_module, "JUDGE_NO_GRACE_S", 0.1):
            failure = await self._match(s)
        assert failure is not None
        self.assertEqual(failure.kind, "judge_no")

    async def test_a_failed_judge_call_is_no_verdict_at_once(self):
        # A provider out of credits, say: nothing was decided about the reply.
        judge = _FakeJudge(["none"])
        s, stream = _matcher(judge, bot_audio=True)
        await stream.append({"type": "response", "text": "I like turtles."})
        failure = await self._match(s)
        assert failure is not None
        self.assertEqual(failure.kind, "judge_no_verdict")
        self.assertIn("judge said none: (none)", failure.reason)

    async def test_a_failed_judge_call_on_a_single_event_is_no_verdict(self):
        judge = _FakeJudge(["none"])
        s, stream = _matcher(judge)
        await stream.append({"type": "user_transcription", "text": "hello"})
        exp = EvalExpectation(event="user_transcription", eval="says hello")
        failure = await s.match(exp, time.monotonic(), 1000, 0, 0)
        assert failure is not None
        self.assertEqual(failure.kind, "judge_no_verdict")
        self.assertIn("judge said none — (none)", failure.reason)


class TestBotTurnStrategies(unittest.IsolatedAsyncioTestCase):
    """A persona's LLM also judges whether the bot finished; a scripted run's turns are smart turn's."""

    async def _strategies(self, persona: EvalPersona | None):
        """The turn strategies the client cuts the bot's transcribed speech into turns with."""
        client = _client(bot_audio=True, bot_stt=_TwoSpeakerSTT(), persona=persona)
        with _bot_turn_aggregators() as built:
            await _sent_by(client)
        [aggregator] = built
        return aggregator.built_with.user_turn_strategies

    async def test_a_simulation_waits_for_the_persona_to_judge_the_bot_done(self):
        # Smart turn hears a finished turn at the end of each sentence the bot's
        # TTS speaks; the turn ends once the persona's LLM marks it complete.
        persona = EvalPersona("A caller.", "A goal.", _ScriptedPersonaLLM({}))
        self.assertIsInstance(await self._strategies(persona), FilterIncompleteUserTurnStrategies)

    async def test_a_scripted_run_keeps_the_default_strategies(self):
        self.assertIsNone(await self._strategies(None))


class TestClosingBotTurn(unittest.IsolatedAsyncioTestCase):
    """The bot's turn after the persona hangs up ends once the bot stopped speaking."""

    async def test_the_closing_turn_ends_when_the_bot_stopped_speaking(self):
        turns = await self._closing_turns(
            _bot_report("bot-started-speaking"),
            VADUserStartedSpeakingFrame(),
            TranscriptionFrame(text="Goodbye!", user_id="bot", timestamp="t"),
            VADUserStoppedSpeakingFrame(),
            _bot_report("bot-stopped-speaking"),
        )
        # The completion gate ended the turn, not the stop timeout or the EndFrame.
        self.assertEqual(len(turns), 1)
        self.assertIsInstance(turns[0][0], LLMTurnCompletionUserTurnStopStrategy)

    async def test_a_pause_between_sentences_does_not_end_the_closing_turn(self):
        turns = await self._closing_turns(
            _bot_report("bot-started-speaking"),
            VADUserStartedSpeakingFrame(),
            TranscriptionFrame(text="Your table for two is booked.", user_id="bot", timestamp="t"),
            VADUserStoppedSpeakingFrame(),
            # Past the speech timeout, with the bot still speaking.
            0.3,
            VADUserStartedSpeakingFrame(),
            TranscriptionFrame(text="See you Friday at seven.", user_id="bot", timestamp="t"),
            VADUserStoppedSpeakingFrame(),
            0.3,
            _bot_report("bot-stopped-speaking"),
        )
        self.assertEqual(len(turns), 1)
        strategy, text = turns[0]
        self.assertIsInstance(strategy, LLMTurnCompletionUserTurnStopStrategy)
        self.assertEqual(text, "Your table for two is booked. See you Friday at seven.")

    async def _closing_turns(self, *steps: Frame | float) -> list:
        """The strategy and text of each turn the aggregator ends after the persona hung up.

        Args:
            *steps: Frames from the bot's side, or seconds to let pass between them.
        """
        # A speech timeout stands in for smart turn, hearing an end at every sentence.
        strategies = FilterIncompleteUserTurnStrategies(
            stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=0.1)]
        )
        turns = []
        async with _running_client(
            _stream(bot_audio=True),
            bot_stt=_BotSTT(),
            persona=True,
            user_turn_strategies=strategies,
        ) as bot:
            await bot.client.hang_up()

            @bot.aggregator.event_handler("on_user_turn_stopped")
            async def _on_user_turn_stopped(_aggregator, strategy, message):
                turns.append((strategy, message.content))

            for step in steps:
                if isinstance(step, Frame):
                    await bot.bot_sends(step)
                else:
                    await asyncio.sleep(step)
            # Well short of the controller's 5 s stop timeout.
            await _until(lambda: len(turns) > 0, timeout=2.0)
        return turns


class TestBotTurn(unittest.IsolatedAsyncioTestCase):
    """The bot's finished spoken turn is the reply only once its LLM has answered the input."""

    async def _responses(self, s: EvalEventStream) -> list[str]:
        """The responses an expectation can match, in order."""
        out = []
        while True:
            try:
                event = await s.next_event("response", time.monotonic() + 0.01)
            except TimeoutError:
                return out
            out.append(event["text"])

    async def test_turn_after_input_and_llm_restart_is_the_reply(self):
        s = _stream(bot_audio=True)
        s.input_sent()
        s.rtvi_message_to_event(_bot_message("bot-llm-started"))  # the bot's new response
        await s.bot_turn_stopped("Tokyo.")
        self.assertEqual(await self._responses(s), ["Tokyo."])

    async def test_turn_before_llm_restart_is_dropped(self):
        s = _stream(bot_audio=True)
        s.input_sent()
        await s.bot_turn_stopped("straggler")
        self.assertEqual(await self._responses(s), [])

    async def test_bot_first_turn_needs_no_input(self):
        s = _stream(bot_audio=True)
        await s.bot_turn_stopped("Hello there!")
        self.assertEqual(await self._responses(s), ["Hello there!"])

    async def test_empty_turn_is_not_a_response(self):
        s = _stream(bot_audio=True)
        await s.bot_turn_stopped("")
        self.assertEqual(await self._responses(s), [])

    def _bot(self, s: EvalEventStream, *msg_types: str) -> None:
        for msg_type in msg_types:
            s.rtvi_message_to_event(_bot_message(msg_type))

    async def test_a_send_that_cuts_into_a_reply_drops_its_tail(self):
        # The rest of the reply the send talked over is not the reply to it,
        # however late its turn ends.
        s = _stream(bot_audio=True)
        self._bot(s, "bot-llm-started", "bot-started-speaking")
        s.bot_turn_started()
        s.input_sent()
        self._bot(s, "user-started-speaking", "bot-interrupted", "bot-stopped-speaking")
        await s.bot_turn_stopped("We're open Monday to Friday, nine to")
        self._bot(s, "bot-llm-started", "bot-started-speaking")
        s.bot_turn_started()
        await s.bot_turn_stopped("On weekends we're open ten to four.")
        self.assertEqual(await self._responses(s), ["On weekends we're open ten to four."])

    async def test_a_reply_the_bot_cuts_short_itself_is_matched_from_its_next_response(self):
        # The bot's turn detection starts a user turn while nobody speaks, and
        # the bot starts its reply over: the scripted turn's reply is the new one.
        s = _stream(bot_audio=True)
        s.input_sent()
        self._bot(s, "bot-llm-started", "bot-started-speaking")
        s.bot_turn_started()
        self._bot(s, "user-started-speaking", "bot-interrupted", "bot-stopped-speaking")
        await s.bot_turn_stopped("Yes, on Fridays we're open a bit later, from")
        self._bot(s, "user-stopped-speaking", "bot-llm-started", "bot-started-speaking")
        s.bot_turn_started()
        await s.bot_turn_stopped("Sorry, I missed that. On Fridays we're open until eleven.")
        self.assertEqual(
            await self._responses(s),
            ["Sorry, I missed that. On Fridays we're open until eleven."],
        )


class TestInterruptionKeepsTheUsersTurn(unittest.IsolatedAsyncioTestCase):
    """The bot's reports of the user's turn starting survive the interruption sent right behind them."""

    async def _expect(self, messages: list[str], event: str) -> dict:
        """Feed the bot's messages as the sink does, back to back, to a turn waiting for ``event``."""
        s = _stream(bot_audio=True)
        s.input_sent()
        waiting = asyncio.create_task(s.next_event(event, time.monotonic() + 1))
        await asyncio.sleep(0)
        for msg_type in messages:
            message = {"label": RTVI.MESSAGE_LABEL, "type": msg_type}
            reported = s.rtvi_message_to_event(message)
            if reported is not None:
                await s.append(reported)
        return await waiting

    async def test_user_started_speaking_survives_the_interruption_behind_it(self):
        matched = await self._expect(
            ["user-started-speaking", "bot-interrupted"], "user_started_speaking"
        )
        self.assertEqual(matched["type"], "user_started_speaking")

    async def test_vad_user_started_speaking_survives_both_reports_behind_it(self):
        matched = await self._expect(
            ["vad-user-started-speaking", "user-started-speaking", "bot-interrupted"],
            "vad_user_started_speaking",
        )
        self.assertEqual(matched["type"], "vad_user_started_speaking")

    async def test_bot_interrupted_still_matches(self):
        matched = await self._expect(
            ["user-started-speaking", "bot-interrupted"], "bot_interrupted"
        )
        self.assertEqual(matched["type"], "bot_interrupted")

    async def test_a_send_still_drops_the_turn_befores_reports(self):
        # Left queued, they would match the next turn's expectation.
        s = _stream(bot_audio=True)
        for kind in ("vad_user_started_speaking", "user_started_speaking", "bot_interrupted"):
            await s.append({"type": kind})
        s.drop_pending_bot_output("before send")
        with self.assertRaises(TimeoutError):
            await s.next_any(time.monotonic() + 0.05)


class TestInterruptingSendDropsOpenBotTurn(unittest.IsolatedAsyncioTestCase):
    """A send over a speaking bot drops what its open turn holds of the bot's earlier speech."""

    async def _resets(self, text: str, *, bot_speaking: bool) -> int:
        """How often saying ``text`` resets the bot's turn."""
        stream = _stream(bot_audio=True)
        client = _client(bot_audio=True, stream=stream, bot_stt=_TwoSpeakerSTT())
        if bot_speaking:
            stream.rtvi_message_to_event(_bot_message("bot-started-speaking"))
        with _bot_turn_aggregators() as built:
            await _sent_by(client, lambda: client.say(text))
        return built[0].resets

    async def test_a_send_over_a_speaking_bot_resets_its_turn(self):
        self.assertEqual(
            await self._resets("Actually, tell me a joke instead.", bot_speaking=True), 1
        )

    async def test_a_send_to_a_quiet_bot_leaves_its_turn_alone(self):
        self.assertEqual(
            await self._resets("What is the capital of Germany?", bot_speaking=False), 0
        )


class TestBotSpeechGate(unittest.IsolatedAsyncioTestCase):
    """After a send that talked over the bot, its speech from before its reply is dropped by the time its audio began."""

    async def _transcripts(self, bot: _RunningClient, stt: _BotSTT, last: str) -> list[str]:
        """Let the STT transcribe, and return what reached the bot's turns once ``last`` has."""
        stt.released.set()
        await _until(lambda: last in [t.text for t in bot.aggregator.transcripts])
        return [t.text for t in bot.aggregator.transcripts]

    async def test_a_segment_from_before_an_interrupting_send_is_dropped_however_late_it_lands(
        self,
    ):
        stream = _stream(bot_audio=True)
        stale, fresh = "He had seen sunken,", "Why don't scientists trust atoms?"
        stt = _BotSTT([_transcript(stale)], [_transcript(fresh)], released=False)
        async with _running_client(stream, bot_stt=stt) as bot:
            await bot.bot_speaks()
            # The send talks over the bot.
            stream.rtvi_message_to_event(_bot_message("bot-started-speaking"))
            stream.input_sent()
            stream.rtvi_message_to_event(_bot_message("bot-stopped-speaking"))
            stream.rtvi_message_to_event(_bot_message("bot-started-speaking"))  # the reply
            await bot.bot_speaks()
            self.assertEqual(await self._transcripts(bot, stt, fresh), [fresh])

    async def test_a_segment_the_bot_began_after_the_send_but_before_its_reply_is_dropped(self):
        # The bot goes on speaking until it notices the user talking over it.
        stream = _stream(bot_audio=True)
        stale, fresh = "She swam past", "Why don't oysters donate to charity?"
        stt = _BotSTT([_transcript(stale)], [_transcript(fresh)], released=False)
        async with _running_client(stream, bot_stt=stt) as bot:
            stream.rtvi_message_to_event(_bot_message("bot-started-speaking"))
            stream.input_sent()
            await bot.bot_speaks()
            stream.rtvi_message_to_event(_bot_message("bot-stopped-speaking"))
            stream.rtvi_message_to_event(_bot_message("bot-started-speaking"))  # the reply
            await bot.bot_speaks()
            self.assertEqual(await self._transcripts(bot, stt, fresh), [fresh])

    async def test_a_segment_is_timed_from_when_it_began_not_when_it_ended(self):
        # The segment ends after the bot's reply began, but began before the send.
        stream = _stream(bot_audio=True)
        stale, fresh = "Do you like", "Here's one."
        stt = _BotSTT([_transcript(stale)], [_transcript(fresh)], released=False)
        async with _running_client(stream, bot_stt=stt) as bot:
            await bot.bot_sends(_bot_audio())
            await bot.vad_hears_start()
            # A segment still being heard is speech not yet accounted for.
            self.assertFalse(await stream.wait_bot_transcribed(0.01))
            stream.rtvi_message_to_event(_bot_message("bot-started-speaking"))
            stream.input_sent()
            stream.rtvi_message_to_event(_bot_message("bot-stopped-speaking"))
            stream.rtvi_message_to_event(_bot_message("bot-started-speaking"))  # the reply
            await bot.vad_hears_stop()
            # The ended segment awaits transcription, so the bot's speech is not
            # yet fully accounted for.
            self.assertFalse(await stream.wait_bot_transcribed(0.01))
            await bot.bot_speaks()
            self.assertEqual(await self._transcripts(bot, stt, fresh), [fresh])

    async def test_a_segment_from_before_an_observing_turn_is_dropped(self):
        # The previous reply's last segment is transcribed after the observing
        # turn began; what the bot says once it speaks again gets through.
        stream = _stream(bot_audio=True)
        stale, fresh = "Do you have cities in mind?", "Are you still there?"
        stt = _BotSTT([_transcript(stale)], [_transcript(fresh)], released=False)
        async with _running_client(stream, bot_stt=stt) as bot:
            await bot.bot_speaks()
            stream.observing_boundary()
            stream.rtvi_message_to_event(_bot_message("bot-started-speaking"))  # a presence check
            await bot.bot_speaks()
            self.assertEqual(await self._transcripts(bot, stt, fresh), [fresh])

    async def test_an_ordinary_send_drops_nothing(self):
        # The bot was quiet at the send, which waited for its speech to be
        # transcribed; a transcript of earlier audio arriving anyway is kept.
        stream = _stream(bot_audio=True)
        stt = _BotSTT([_transcript("earlier audio")], released=False)
        async with _running_client(stream, bot_stt=stt) as bot:
            await bot.bot_speaks()
            stream.input_sent()
            self.assertEqual(await self._transcripts(bot, stt, "earlier audio"), ["earlier audio"])

    async def test_a_plain_transcript_passes(self):
        stream = _stream(bot_audio=True)
        stt = _BotSTT()
        async with _running_client(stream, bot_stt=stt) as bot:
            stream.rtvi_message_to_event(_bot_message("bot-started-speaking"))
            stream.input_sent()
            await bot.bot_sends(_transcript("untagged"))
            self.assertEqual(await self._transcripts(bot, stt, "untagged"), ["untagged"])


class TestTagBotSegments(unittest.IsolatedAsyncioTestCase):
    """Each transcription run takes the start of the segment it transcribes, yield or not."""

    async def test_runs_pair_with_starts_in_order_even_when_one_yields_nothing(self):
        # Two segments from before an interrupting send, the second with no
        # words, then the reply: only the reply's transcript is kept.
        stream = _stream(bot_audio=True)
        stt = _BotSTT([_transcript("first")], [], [_transcript("third")], released=False)
        async with _running_client(stream, bot_stt=stt) as bot:
            await bot.bot_speaks()
            await bot.bot_speaks()
            stream.rtvi_message_to_event(_bot_message("bot-started-speaking"))
            stream.input_sent()
            stream.rtvi_message_to_event(_bot_message("bot-stopped-speaking"))
            stream.rtvi_message_to_event(_bot_message("bot-started-speaking"))  # the reply
            await bot.bot_speaks()
            stt.released.set()
            await _until(lambda: [t.text for t in bot.aggregator.transcripts] == ["third"])
            # Every run, the empty one included, ends by closing its segment.
            await _until(lambda: "awaiting transcription" not in stream.bot_speech_outstanding)

    async def test_the_sink_reports_a_closed_segment_as_transcribed(self):
        stream = _stream(bot_audio=True)
        async with _running_client(stream, bot_stt=_BotSTT([])) as bot:
            # A segment with no words, heard by the aggregator's VAD: no turn opens.
            await bot.bot_sends(_bot_audio())
            await bot.vad_hears_start()
            await bot.vad_hears_stop()
            self.assertTrue(await stream.wait_bot_transcribed(2.0))
            await bot.settle()
            # What closes the segment stops at the sink.
            self.assertEqual([f for f in bot.reached_bot if isinstance(f, DataFrame)], [])


class _StreamingSTT(STTService):
    async def run_stt(self, audio: bytes):
        yield None


def _streaming_stt_factory(config: dict) -> STTService:
    """A ``judge.transcription`` factory that returns a streaming STT."""
    return _StreamingSTT()


class _TwoSpeakerSTT(SegmentedSTTService):
    """A segmented STT whose every segment holds two diarized speaker runs."""

    async def run_stt(self, audio: bytes):
        yield TranscriptionFrame("Hi there.", "", "", speaker=TranscriptionSpeaker("0", 1))
        yield TranscriptionFrame("Hello.", "", "", speaker=TranscriptionSpeaker("1", 2))


class TestBotSTTMustBeSegmented(unittest.TestCase):
    """The bot's speech is transcribed by a segmented STT or not at all."""

    def _client(self, bot_stt):
        return EvalClient("ws://localhost:0", stream=_stream(), trace=EvalTrace(), bot_stt=bot_stt)

    def test_a_streaming_stt_is_refused_by_name(self):
        with self.assertRaisesRegex(ValueError, "_StreamingSTT is not one"):
            self._client(_StreamingSTT())

    def test_a_segmented_stt_or_none_is_accepted(self):
        self._client(_TwoSpeakerSTT())
        self._client(None)

    def test_a_transcription_factory_returning_a_streaming_stt_is_refused(self):
        scenario = EvalScriptScenario(
            name="t",
            turns=[EvalScriptTurn(user="hi", expect=[EvalExpectation(event="response")])],
            bot_audio=True,
            transcriber={"factory": f"{__name__}._streaming_stt_factory"},
        )
        with self.assertRaisesRegex(ValueError, "_StreamingSTT is not one"):
            EvalSession.from_scenario(scenario, "ws://localhost:0")

    def test_a_session_given_a_streaming_stt_is_refused_before_it_runs(self):
        scenario = EvalScriptScenario(name="t", turns=[], bot_audio=True)
        with self.assertRaises(ValueError):
            EvalSession.from_scenario(scenario, "ws://localhost:0", bot_stt=_StreamingSTT())


class TestTagBotSegmentsKeepsSpeakers(unittest.IsolatedAsyncioTestCase):
    """A tagged segment's speaker runs keep their speakers, so only the last is finalized."""

    async def _transcribe(self, *frames: TranscriptionFrame) -> list[TranscriptionFrame]:
        """What reaches the bot's turns of one segment the STT transcribes as ``frames``."""
        stt = _BotSTT(list(frames))
        async with _running_client(_stream(bot_audio=True), bot_stt=stt) as bot:
            await bot.bot_speaks()
            await _until(lambda: len(bot.aggregator.transcripts) == len(frames))
            return bot.aggregator.transcripts

    async def test_two_speaker_runs_keep_their_speakers_and_only_the_last_is_finalized(self):
        runs = await self._transcribe(
            _transcript("Hi there.", speaker=TranscriptionSpeaker("0", 1)),
            _transcript("Hello.", speaker=TranscriptionSpeaker("1", 2)),
        )
        self.assertEqual(
            [(f.text, f.speaker.label if f.speaker else None, f.finalized) for f in runs],
            [("Hi there.", "0", False), ("Hello.", "1", True)],
        )

    async def test_a_tagged_transcript_keeps_every_field_it_was_built_with(self):
        original = TranscriptionFrame(
            "Hi there.",
            "bot",
            "2026-11-14T00:00:00Z",
            Language.EN,
            result={"raw": True},
            finalized=True,
            speaker=TranscriptionSpeaker("0", 1),
            perception=[PerceptionSignal("tone", labels=[("calm", 0.9)])],
        )

        [tagged] = await self._transcribe(original)

        self.assertIsNot(tagged, original)
        for f in dataclasses.fields(TranscriptionFrame):
            if f.init:
                with self.subTest(field=f.name):
                    self.assertEqual(getattr(tagged, f.name), getattr(original, f.name))


class TestBotTranscribed(unittest.IsolatedAsyncioTestCase):
    """The bot's speech is accounted for once nothing awaits transcription and no turn is open."""

    async def test_segments_and_turns_hold_the_wait(self):
        s = _stream(bot_audio=True)
        self.assertTrue(await s.wait_bot_transcribed(0.01))
        # A segment the VAD still hears is speech not yet accounted for.
        s.bot_segment_started()
        self.assertFalse(await s.wait_bot_transcribed(0.01))
        s.bot_segment_ended()
        self.assertFalse(await s.wait_bot_transcribed(0.01))
        s.bot_turn_started()
        s.bot_segment_transcribed()
        # The transcript is in, but the turn it feeds is still open.
        self.assertFalse(await s.wait_bot_transcribed(0.01))
        await s.bot_turn_stopped("Hello there!")
        self.assertTrue(await s.wait_bot_transcribed(0.01))


class TestBotEnded(unittest.IsolatedAsyncioTestCase):
    """Once the bot ends the call, a wait for its next event fails at once, after anything still on its way."""

    async def test_a_wait_fails_at_once_once_the_bot_ended_the_call(self):
        s = _stream()
        s.rtvi_message_to_event(_bot_message("bot-started-speaking"))
        s.bot_ended()
        await s.append({"type": "bot_ended"})
        self.assertFalse(s.bot_speaking)
        started = time.monotonic()
        with self.assertRaises(EvalBotEndedError):
            await s.next_event("llm_response", time.monotonic() + 5)
        self.assertLess(time.monotonic() - started, 1)

    async def test_an_event_queued_before_the_bot_ended_still_matches(self):
        s = _stream()
        await s.append({"type": "llm_response", "text": "Goodbye!"})
        s.bot_ended()
        await s.append({"type": "bot_ended"})
        event = await s.next_event("llm_response", time.monotonic() + 5)
        self.assertEqual(event["text"], "Goodbye!")

    async def test_a_transcript_landing_after_the_bot_ended_still_matches(self):
        s = _stream(bot_audio=True)
        s.bot_turn_started()
        s.bot_ended()
        wait = asyncio.create_task(s.next_event("response", time.monotonic() + 5))
        await asyncio.sleep(0.05)
        self.assertFalse(wait.done())
        await s.bot_turn_stopped("Goodbye!")
        self.assertEqual((await wait)["text"], "Goodbye!")

    async def test_dropping_the_queued_bot_ended_event_keeps_the_call_ended(self):
        s = _stream()
        s.bot_ended()
        await s.append({"type": "bot_ended"})
        s.drop_pending_bot_output("before send")
        with self.assertRaises(EvalBotEndedError):
            await s.next_event("llm_response", time.monotonic() + 5)

    async def test_an_empty_reply_then_the_bot_ending_fails_at_once(self):
        m, stream = _matcher()
        await stream.append({"type": "llm_response", "text": ""})
        stream.bot_ended()
        expectation = EvalExpectation(event="llm_response", text_contains="Berlin")
        with self.assertRaises(EvalBotEndedError):
            await m.match(expectation, time.monotonic(), 5000, 0, 0)

    async def test_the_driver_fails_the_turn_as_the_bot_ended_it(self):
        progress = []
        stream = _stream()
        turn = EvalScriptTurn(user="hi", expect=[EvalExpectation(event="llm_response")])
        driver = _driver(stream, [turn], client=_SendsClient(), progress=progress)
        stream.bot_ended()

        failures = await driver.run()

        self.assertEqual([f.kind for f in failures], ["bot_ended"])
        self.assertIn("the bot ended the call", failures[0].reason)
        self.assertFalse(driver.turns[0].expectations[0].passed)
        self.assertEqual(progress[-1].status, "failed")

    async def test_a_send_after_wait_fails_at_once_once_the_bot_ended_the_call(self):
        progress = []
        stream = _stream()
        send_after = EvalSendAfter(event="bot_started_speaking", delay_ms=0)
        turn = EvalScriptTurn(user="hi", send_after=send_after)
        driver = _driver(stream, [turn], client=_SendsClient(), progress=progress)
        stream.bot_ended()

        started = time.monotonic()
        [failure] = await driver.run()

        self.assertLess(time.monotonic() - started, 1)
        self.assertEqual(failure.kind, "bot_ended")
        self.assertIn("the bot ended the call", failure.reason)
        self.assertEqual(progress[-1].status, "failed")


class _RepliesClient:
    """A client whose bot answers each line sent with the events listed for it."""

    has_user_tts = False

    def __init__(self, stream: EvalEventStream, replies: dict[str, list[dict]]):
        self._stream = stream
        self._replies = replies

    async def send_text(self, text: str):
        for event in self._replies.get(text, []):
            # As the client reports its own pipeline's errors.
            if event["type"] == HARNESS_ERROR_EVENT:
                self._stream.harness_failed(event["text"])
            await self._stream.append(event)


class TestHarnessError(unittest.IsolatedAsyncioTestCase):
    """A failure in the harness's own pipeline fails the run as an error, not the bot."""

    @staticmethod
    def _driver(turns: list[EvalScriptTurn], replies: dict[str, list[dict]]) -> EvalScriptDriver:
        async def on_progress(_):
            pass

        stream = _stream()
        return EvalScriptDriver(
            scenario=EvalScriptScenario(name="t", turns=turns),
            default_timeout_ms=5000,
            client=_RepliesClient(stream, replies),  # type: ignore[arg-type]
            stream=stream,
            judge=None,
            trace=EvalTrace(),
            progress=on_progress,
        )

    async def test_a_harness_error_fails_the_turn_at_once_as_an_error(self):
        turn = EvalScriptTurn(
            user="hi", expect=[EvalExpectation(event="llm_response", within_ms=5000)]
        )
        error = {"type": HARNESS_ERROR_EVENT, "text": "TTS failed"}
        driver = self._driver([turn], {"hi": [error]})

        started = time.monotonic()
        failures = await driver.run()

        self.assertLess(time.monotonic() - started, 1)
        self.assertEqual([(f.kind, f.reason) for f in failures], [("error", "TTS failed")])

    async def test_dropping_the_queued_harness_error_keeps_the_run_failed(self):
        # A send drops the bot's queued output, a queued harness_error with it.
        s = _stream()
        s.harness_failed("STT failed")
        await s.append({"type": HARNESS_ERROR_EVENT, "text": "STT failed"})
        s.drop_pending_bot_output("before send")
        with self.assertRaises(EvalHarnessError):
            await s.next_event("llm_response", time.monotonic() + 5)

    async def test_a_send_after_wait_fails_at_once_as_an_error(self):
        send_after = EvalSendAfter(event="bot_started_speaking", delay_ms=0)
        stream = _stream()
        turn = EvalScriptTurn(user="hi", send_after=send_after)
        driver = _driver(stream, [turn], client=_RepliesClient(stream, {}))
        stream.harness_failed("TTS failed")

        started = time.monotonic()
        [failure] = await driver.run()

        self.assertLess(time.monotonic() - started, 1)
        self.assertEqual((failure.kind, failure.reason), ("error", "TTS failed"))


class TestMatchAbsent(unittest.IsolatedAsyncioTestCase):
    """An ``absent: true`` expectation passes on a quiet window, fails on arrival."""

    async def test_absent_passes_when_no_event_arrives(self):
        import time

        s, _ = _matcher()
        expectation = EvalExpectation(event="llm_response", absent=True)
        failure = await s.match(expectation, time.monotonic(), 100, 0, 0)
        self.assertIsNone(failure)
        self.assertIn("no 'llm_response'", s.last_match_text)

    async def test_absent_passes_when_the_bot_ends_the_call(self):
        s, stream = _matcher()
        stream.bot_ended()
        expectation = EvalExpectation(event="llm_response", absent=True)
        failure = await s.match(expectation, time.monotonic(), 5000, 0, 0)
        self.assertIsNone(failure)
        self.assertIn("before the bot ended the call", s.last_match_text)

    async def test_absent_fails_when_event_arrives(self):
        import time

        s, stream = _matcher()
        await stream.append({"type": "llm_response", "text": "I repeat myself"})
        expectation = EvalExpectation(event="llm_response", absent=True)
        failure = await s.match(expectation, time.monotonic(), 100, 3, 2)
        self.assertIsNotNone(failure)
        self.assertEqual(failure.turn_index, 3)
        self.assertEqual(failure.expectation_index, 2)
        self.assertIn("I repeat myself", failure.reason)

    async def test_absent_ignores_the_rest_of_the_matched_reply(self):
        import time

        stream = _stream()
        s = ExpectationMatcher(stream=stream, judge=None, trace=EvalTrace())
        # The bot began one reply, and the previous expectation matched its
        # first segment; a later segment of the same reply is not a new response.
        await stream.append({"type": "bot_started_speaking"})
        await stream.append({"type": "response", "text": "first sentence"})
        self.assertIsNone(
            await s.match(EvalExpectation(event="response"), time.monotonic(), 100, 0, 0)
        )
        await stream.append({"type": "response", "text": "second sentence"})
        expectation = EvalExpectation(event="response", absent=True)
        failure = await s.match(expectation, time.monotonic(), 100, 0, 1)
        self.assertIsNone(failure)

    async def test_absent_fails_on_a_reply_begun_after_the_match(self):
        import time

        stream = _stream()
        s = ExpectationMatcher(stream=stream, judge=None, trace=EvalTrace())
        await stream.append({"type": "response", "text": "first sentence"})
        self.assertIsNone(
            await s.match(EvalExpectation(event="response"), time.monotonic(), 100, 0, 0)
        )
        await stream.append({"type": "bot_started_speaking"})
        await stream.append({"type": "response", "text": "I repeat myself"})
        expectation = EvalExpectation(event="response", absent=True)
        failure = await s.match(expectation, time.monotonic(), 100, 0, 1)
        self.assertIsNotNone(failure)
        self.assertIn("I repeat myself", failure.reason)

    async def test_absent_ignores_other_event_types(self):
        import time

        s, stream = _matcher()
        # Unrelated events in the window must not trip the absence check.
        await stream.append({"type": "user_stopped_speaking"})
        await stream.append({"type": "tts_response", "text": "spoken"})
        expectation = EvalExpectation(event="llm_response", absent=True)
        failure = await s.match(expectation, time.monotonic(), 100, 0, 0)
        self.assertIsNone(failure)


def _call(name: str, args: dict | None = None, stopped: bool = False) -> dict:
    return {
        "type": "function_call_stopped" if stopped else "function_call",
        "name": name,
        "args": args,
    }


class TestFunctionCallEval(unittest.IsolatedAsyncioTestCase):
    """``eval:`` on a function call puts each matched call to the judge."""

    CRITERION = "the suggestion is about tracing, for Jennifer Smith"
    ARGS = {"title": "OpenTelemetry tracing", "speaker": "Jennifer Smith"}

    def _exp(self, *names: str, event: str = "function_call") -> EvalExpectation:
        calls = [EvalFunctionCall(name=n) for n in names] or None
        return EvalExpectation(event=event, calls=calls, eval=self.CRITERION)

    async def _match(self, s: ExpectationMatcher, exp: EvalExpectation, budget_ms: int = 1000):
        return await s.match(exp, time.monotonic(), budget_ms, 0, 0)

    async def test_yes_passes_and_the_ask_carries_the_args(self):
        judge = _FakeJudge(["yes"])
        s, stream = _matcher(judge)
        await stream.append(_call("submit_session_suggestion", self.ARGS))
        self.assertIsNone(await self._match(s, self._exp("submit_session_suggestion")))
        self.assertEqual(
            judge.call_asks, [("submit_session_suggestion", self.ARGS, self.CRITERION)]
        )
        self.assertEqual(s.last_match_text, "submit_session_suggestion")

    async def test_no_fails_with_the_judges_reason(self):
        judge = _FakeJudge(["no"])
        s, stream = _matcher(judge)
        await stream.append(_call("submit_session_suggestion", self.ARGS))
        failure = await self._match(s, self._exp("submit_session_suggestion"))
        assert failure is not None
        self.assertEqual(failure.kind, "judge_no")
        self.assertIn("judge said no — (no)", failure.reason)
        self.assertIn("submit_session_suggestion(", failure.reason)

    async def test_continue_counts_as_no(self):
        judge = _FakeJudge(["continue"])
        s, stream = _matcher(judge)
        await stream.append(_call("submit_session_suggestion", self.ARGS))
        failure = await self._match(s, self._exp("submit_session_suggestion"))
        assert failure is not None
        self.assertEqual(failure.kind, "judge_no")
        self.assertIn("judge said continue", failure.reason)

    async def test_a_failed_judge_call_is_no_verdict(self):
        judge = _FakeJudge(["none"])
        s, stream = _matcher(judge)
        await stream.append(_call("submit_session_suggestion", self.ARGS))
        failure = await self._match(s, self._exp("submit_session_suggestion"))
        assert failure is not None
        self.assertEqual(failure.kind, "judge_no_verdict")
        self.assertIn("judge said none — (none)", failure.reason)

    async def test_every_listed_call_is_judged(self):
        judge = _FakeJudge(["yes", "no"])
        s, stream = _matcher(judge)
        await stream.append(_call("lookup", {"q": "a"}))
        await stream.append(_call("submit", {"q": "b"}))
        failure = await self._match(s, self._exp("lookup", "submit"))
        assert failure is not None
        self.assertEqual(failure.kind, "judge_no")
        self.assertEqual([ask[0] for ask in judge.call_asks], ["lookup", "submit"])

    async def test_verbatim_args_are_checked_before_the_judge(self):
        judge = _FakeJudge([])  # would IndexError if the judge were asked
        s, stream = _matcher(judge)
        await stream.append(_call("submit", {"speaker": "someone else"}))
        exp = EvalExpectation(
            event="function_call",
            calls=[EvalFunctionCall(name="submit", args={"speaker": "Jennifer Smith"})],
            eval=self.CRITERION,
        )
        failure = await self._match(s, exp, budget_ms=200)
        assert failure is not None
        self.assertEqual(failure.kind, "function_args_mismatch")
        self.assertEqual(judge.call_asks, [])

    async def test_no_judge_fails_before_matching(self):
        s, stream = _matcher(judge=None)
        await stream.append(_call("submit", self.ARGS))
        failure = await self._match(s, self._exp("submit"))
        assert failure is not None
        self.assertEqual(failure.kind, "no_judge")


class TestEvaluateAggregate(unittest.IsolatedAsyncioTestCase):
    """The pass/fail/continue decision over accumulated response text."""

    async def _match(
        self, exp: EvalExpectation, *texts: str, judge=None, budget_ms: int = 100
    ) -> tuple[EvalAssertionFailure | None, ExpectationMatcher]:
        """Match ``exp`` against the bot's reply arriving as ``texts``."""
        stream = _stream()
        for text in texts:
            await stream.append({"type": "llm_response", "text": text})
        matcher = ExpectationMatcher(stream=stream, judge=judge, trace=EvalTrace())
        return await matcher.match(exp, time.monotonic(), budget_ms, 0, 0), matcher

    async def test_text_contains_present_passes(self):
        exp = EvalExpectation(event="llm_response", text_contains="Paris")
        failure, matcher = await self._match(exp, "The capital is Paris.")
        self.assertIsNone(failure)
        self.assertEqual(matcher.last_match_text, "The capital is Paris.")

    async def test_text_contains_absent_continues(self):
        # A reply without the text waits for more, and the rest completes it.
        exp = EvalExpectation(event="llm_response", text_contains="Paris")
        failure, _ = await self._match(exp, "Let me check on that.", "It's Paris.")
        self.assertIsNone(failure)
        failure, _ = await self._match(exp, "Let me check on that.")
        assert failure is not None
        self.assertEqual(failure.kind, "text_mismatch")

    async def test_text_excludes_fails_the_reply_as_soon_as_it_appears(self):
        exp = EvalExpectation(event="llm_response", text_contains="Germany", text_excludes="●")
        failure, _ = await self._match(exp, "Berlin.●", "The capital of Germany.")
        assert failure is not None
        self.assertEqual(failure.kind, "text_present")
        self.assertIn("'Berlin.●'", failure.reason)

    async def test_text_matches_checks_the_accumulated_reply(self):
        exp = EvalExpectation(event="llm_response", text_contains="Germany", text_matches=[r"^●"])
        for first, kind in (("● Berlin.", None), ("Berlin. ●", "text_unmatched")):
            failure, _ = await self._match(exp, first, "The capital of Germany.")
            self.assertEqual(failure.kind if failure else None, kind)

    async def test_eval_yes_passes(self):
        exp = EvalExpectation(event="llm_response", eval="describes the weather")
        failure, matcher = await self._match(exp, "It's 75 and sunny.", judge=_FakeJudge(["yes"]))
        self.assertIsNone(failure)
        self.assertEqual(matcher.last_match_text, "It's 75 and sunny.")

    async def test_eval_no_fails(self):
        exp = EvalExpectation(event="llm_response", eval="describes the weather")
        with patch.object(matcher_module, "JUDGE_NO_GRACE_S", 0.05):
            failure, _ = await self._match(exp, "I like turtles.", judge=_FakeJudge(["no"]))
        assert failure is not None
        self.assertEqual(failure.kind, "judge_no")
        self.assertIn("judge said no", failure.reason)

    async def test_eval_continue_waits_for_more(self):
        judge = _FakeJudge(["continue", "yes"])
        exp = EvalExpectation(event="llm_response", eval="describes the weather")
        failure, matcher = await self._match(
            exp, "Let me check on that.", "It's 75 and sunny.", judge=judge
        )
        self.assertIsNone(failure)
        self.assertEqual(judge.calls, ["describes the weather"] * 2)
        self.assertEqual(matcher.last_match_text, "Let me check on that. It's 75 and sunny.")

    async def test_eval_empty_aggregate_skips_judge(self):
        judge = _FakeJudge(["yes"])
        exp = EvalExpectation(event="llm_response", eval="describes the weather")
        failure, matcher = await self._match(exp, "   ", "It's 75 and sunny.", judge=judge)
        self.assertIsNone(failure)
        self.assertEqual(judge.calls, ["describes the weather"])
        self.assertIn("It's 75 and sunny.", matcher.last_match_text)


class TestRequiredReportLevel(unittest.TestCase):
    """The minimal function-call report level the harness asks the bot for."""

    def _level(self, *expects) -> str | None:
        scenario = EvalScriptScenario(
            name="t", bot_audio=False, turns=[EvalScriptTurn(user="x", expect=list(expects))]
        )
        return scenario.required_report_level()

    def test_none_without_function_call(self):
        self.assertIsNone(self._level(EvalExpectation(event="llm_response")))

    def test_none_for_bare_function_call(self):
        # Just asserting the call happened needs no name/args, so no elevation.
        self.assertIsNone(self._level(EvalExpectation(event="function_call")))

    def test_name_when_only_name_asserted(self):
        self.assertEqual(
            self._level(
                EvalExpectation(event="function_call", calls=[EvalFunctionCall(name="get_weather")])
            ),
            "name",
        )

    def test_full_when_args_asserted(self):
        self.assertEqual(
            self._level(
                EvalExpectation(
                    event="function_call",
                    calls=[EvalFunctionCall(name="get_weather", args={"city": "P"})],
                )
            ),
            "full",
        )

    def test_full_when_a_call_is_judged(self):
        # The judge reads the call's arguments, so names alone are not enough.
        self.assertEqual(
            self._level(
                EvalExpectation(
                    event="function_call",
                    calls=[EvalFunctionCall(name="submit")],
                    eval="submitted for the right person",
                )
            ),
            "full",
        )

    def test_a_judged_reply_after_a_call_does_not_need_args(self):
        # A reply is judged on the spoken conversation only, so the call
        # needs no more than a name to be matched.
        self.assertEqual(
            self._level(
                EvalExpectation(event="function_call", calls=[EvalFunctionCall(name="submit")]),
                EvalExpectation(event="llm_response", eval="confirms what it submitted"),
            ),
            "name",
        )


class TestFunctionCallReportLevelParam(unittest.TestCase):
    """A run can ask for more function-call detail than its expectations need."""

    def _asked(self, level: str | None, *expects: EvalExpectation) -> str | None:
        scenario = EvalScriptScenario(
            name="t", turns=[EvalScriptTurn(user="x", expect=list(expects))]
        )
        # The fake bot never answers, so a short timeout ends the turn soon.
        params = EvalSessionParams(default_timeout_ms=50, function_call_report_level=level)
        _, server = asyncio.run(
            _run_against_fake_bot(lambda url: EvalScriptSession(scenario, url, params=params))
        )
        return _configured(server).get("function_call_report_level", {}).get("*")

    def test_nothing_asked_by_default(self):
        self.assertIsNone(self._asked(None, EvalExpectation(event="llm_response")))

    def test_the_run_asks_without_a_function_call_expectation(self):
        for level in ("name", "full"):
            self.assertEqual(self._asked(level, EvalExpectation(event="llm_response")), level)

    def test_the_more_detailed_of_the_run_and_the_expectations_wins(self):
        named = EvalExpectation(event="function_call", calls=[EvalFunctionCall(name="f")])
        with_args = EvalExpectation(
            event="function_call", calls=[EvalFunctionCall(name="f", args={"a": 1})]
        )
        self.assertEqual(self._asked("full", named), "full")
        self.assertEqual(self._asked("name", with_args), "full")
        self.assertEqual(self._asked(None, named), "name")

    def test_an_unknown_level_is_rejected(self):
        for level in ("none", "arguments"):
            with self.assertRaises(ValueError):
                EvalSessionParams(function_call_report_level=level)


class TestNeedsVadEvents(unittest.TestCase):
    """The harness enables raw VAD events only when a scenario references them."""

    def _needs(self, turn: EvalScriptTurn) -> bool:
        scenario = EvalScriptScenario(name="t", turns=[turn])
        return scenario.needs_vad_events()

    def test_false_without_vad_events(self):
        self.assertFalse(
            self._needs(EvalScriptTurn(user="x", expect=[EvalExpectation(event="response")]))
        )

    def test_true_when_expected(self):
        self.assertTrue(
            self._needs(
                EvalScriptTurn(
                    user="x", expect=[EvalExpectation(event="vad_user_started_speaking")]
                )
            )
        )

    def test_true_when_used_as_send_after_anchor(self):
        self.assertTrue(
            self._needs(
                EvalScriptTurn(
                    user="x",
                    expect=[EvalExpectation(event="response")],
                    send_after=EvalSendAfter(event="vad_user_stopped_speaking", delay_ms=2000),
                )
            )
        )


class TestNeedsMarkerEvents(unittest.TestCase):
    """The harness asks for the LLM's markers only when a scenario asserts on one."""

    def _needs(self, *expects) -> bool:
        scenario = EvalScriptScenario(
            name="t", turns=[EvalScriptTurn(user="x", expect=list(expects))]
        )
        return scenario.needs_marker_events()

    def test_false_without_marker_expectation(self):
        self.assertFalse(self._needs(EvalExpectation(event="response")))

    def test_true_when_expected(self):
        self.assertTrue(self._needs(EvalExpectation(event="llm_marker", marker="complete")))


class TestNeedsBotImages(unittest.TestCase):
    """The harness asks for the bot's images only when a scenario expects one."""

    def _needs(self, *expects) -> bool:
        scenario = EvalScriptScenario(
            name="t", turns=[EvalScriptTurn(user=None, expect=list(expects))]
        )
        return scenario.needs_bot_images()

    def test_false_without_image_expectation(self):
        self.assertFalse(self._needs(EvalExpectation(event="response")))

    def test_true_when_expected(self):
        self.assertTrue(self._needs(EvalExpectation(event="image")))


def _configured(server: "_FakeRTVIServer") -> dict:
    """What the harness asked the fake bot to report, empty when it asked nothing."""
    for message in server.received:
        data = message.get("data") or {}
        if message.get("type") == "client-message" and data.get("t") == EVAL_CONFIGURE_MESSAGE_TYPE:
            return data["d"]
    return {}


async def _run_against_fake_bot(build) -> tuple[EvalScriptResult, "_FakeRTVIServer"]:
    """Run the session ``build`` makes for a fake bot's URL; return its result and the bot."""
    server = _FakeRTVIServer(_free_port())
    await server.start()
    try:
        result = await build(server.url).run()
    finally:
        await server.stop()
    return result, server


class TestConnectURL(unittest.IsolatedAsyncioTestCase):
    """The harness signals skip-TTS via the connect URL in text mode."""

    async def _path(self, scenario: EvalScriptScenario, query: str = "") -> str:
        """The path and query the session connected to the bot with."""
        _, server = await _run_against_fake_bot(
            lambda url: EvalScriptSession(scenario, url + query)
        )
        return server.paths[0]

    async def _bare_path(self, bot_audio: bool, query: str = "") -> str:
        return await self._path(EvalScriptScenario(name="t", turns=[], bot_audio=bot_audio), query)

    async def test_text_mode_adds_skip_tts(self):
        self.assertEqual(await self._bare_path(bot_audio=False), "/?skip_tts=true")

    async def test_audio_mode_is_plain(self):
        self.assertEqual(await self._bare_path(bot_audio=True), "/")

    async def test_appends_to_existing_query(self):
        self.assertEqual(
            await self._bare_path(bot_audio=False, query="/?x=1"), "/?x=1&skip_tts=true"
        )

    async def test_response_adds_capture_audio(self):
        scenario = EvalScriptScenario(
            name="t",
            bot_audio=True,
            turns=[EvalScriptTurn(user="x", expect=[EvalExpectation(event="response", eval="ok")])],
        )
        path = await self._path(scenario)
        self.assertIn("capture_bot_audio=true", path)
        self.assertNotIn("skip_tts", path)  # audio mode, so no skip

    async def test_image_expectation_adds_capture_images(self):
        scenario = EvalScriptScenario(
            name="t",
            turns=[
                EvalScriptTurn(user=None, expect=[EvalExpectation(event="image", within_ms=100)])
            ],
        )
        self.assertIn("capture_bot_images=true", await self._path(scenario))

    async def test_skip_tts_flag_in_text_mode(self):
        # Text-mode scenarios silence the bot (skip_tts before any greeting);
        # audio-mode scenarios let it speak.
        self.assertIn("skip_tts=true", await self._bare_path(bot_audio=False))
        self.assertNotIn("skip_tts", await self._bare_path(bot_audio=True))


class TestResponseTranscriptionSkip(unittest.IsolatedAsyncioTestCase):
    async def test_skipped_without_audio_mode(self):
        # The `response` transcription needs the bot's audio; without audio mode,
        # skip (don't run a guaranteed failure).
        scenario = EvalScriptScenario(
            name="t",
            bot_audio=False,
            turns=[EvalScriptTurn(user="x", expect=[EvalExpectation(event="response", eval="ok")])],
        )
        result = await EvalScriptSession(scenario, "ws://localhost:0").run()
        self.assertIsNotNone(result.skipped)
        self.assertFalse(result.passed)
        self.assertIn("response", result.skipped)
        self.assertEqual([t.status for t in result.turns], ["not_run"])

    async def test_a_skipped_run_closes_its_judge(self):
        scenario = EvalScriptScenario(
            name="t",
            bot_audio=False,
            turns=[EvalScriptTurn(user="x", expect=[EvalExpectation(event="response", eval="ok")])],
        )
        judge = _FakeJudge([])
        result = await EvalScriptSession(scenario, "ws://localhost:0", judge=judge).run()
        self.assertIsNotNone(result.skipped)
        self.assertTrue(judge.closed)


def _match_event(event: dict, exp: EvalExpectation) -> EvalAssertionFailure | None:
    """Match ``exp`` against the bot sending only ``event``, within 100 ms."""

    async def match():
        stream = _stream()
        await stream.append(event)
        matcher = ExpectationMatcher(stream=stream, judge=None, trace=EvalTrace())
        return await matcher.match(exp, time.monotonic(), 100, 0, 0)

    return asyncio.run(match())


class TestTextContainsResolution(unittest.TestCase):
    """text_contains resolves against whichever event carries the text."""

    def _check(self, event: dict, exp: EvalExpectation):
        return _match_event(event, exp)

    def test_on_one_event_text(self):
        exp = EvalExpectation(event="llm_response", text_contains="Paris")
        self.assertIsNone(self._check({"type": "llm_response", "text": "It's Paris."}, exp))
        self.assertIsNotNone(self._check({"type": "llm_response", "text": "London."}, exp))

    def test_on_user_transcription_ignores_spacing(self):
        exp = EvalExpectation(event="user_transcription", text_contains="the capital of")
        ok = {"type": "user_transcription", "transcript": " What  is the  capital  of Germany?"}
        self.assertIsNone(self._check(ok, exp))

    def test_on_user_transcription_transcript(self):
        exp = EvalExpectation(event="user_transcription", text_contains="hello")
        ok = {"type": "user_transcription", "transcript": "hello world"}
        self.assertIsNone(self._check(ok, exp))
        failure = self._check({"type": "user_transcription", "transcript": "bye"}, exp)
        self.assertIsNotNone(failure)
        self.assertIn("does not contain", failure.reason)

    def test_text_excludes(self):
        exp = EvalExpectation(event="llm_response", text_excludes="●")
        self.assertIsNone(self._check({"type": "llm_response", "text": "Berlin."}, exp))
        failure = self._check({"type": "llm_response", "text": "Berlin.● The capital."}, exp)
        self.assertEqual(failure.kind, "text_present")
        self.assertIn("contains '●'", failure.reason)
        # Spacing is ignored, as for text_contains.
        exp = EvalExpectation(event="llm_response", text_excludes="not sure")
        self.assertIsNotNone(self._check({"type": "llm_response", "text": "I'm not  sure."}, exp))

    def test_text_matches(self):
        exp = EvalExpectation(
            event="llm_response", text_matches=[r"^\[\[voice:[^\]]*\]\]", r"\]\]\s*\S"]
        )
        ok = {"type": "llm_response", "text": "[[voice: emotion=warm]] Sure thing."}
        self.assertIsNone(self._check(ok, exp))
        failure = self._check({"type": "llm_response", "text": "Sure. [[voice: x]]"}, exp)
        self.assertEqual(failure.kind, "text_unmatched")
        self.assertIn("does not match '^", failure.reason)
        # Each pattern must match; the failure names the first that did not.
        failure = self._check({"type": "llm_response", "text": "[[voice: emotion=warm]]"}, exp)
        self.assertEqual(failure.kind, "text_unmatched")
        self.assertIn(repr(r"\]\]\s*\S"), failure.reason)


class TestMarkerCheck(unittest.TestCase):
    """``marker:`` matches the kind the bot stamped on the marker, not its text."""

    def _check(self, kind: str | None, exp: EvalExpectation):
        event = {"type": "llm_marker", "text": "?", "kind": kind}
        return _match_event(event, exp)

    def test_exact_kind(self):
        exp = EvalExpectation(event="llm_marker", marker="complete")
        self.assertIsNone(self._check("complete", exp))
        failure = self._check("short", exp)
        self.assertIsNotNone(failure)
        self.assertEqual(failure.kind, "marker_mismatch")

    def test_incomplete_accepts_short_or_long(self):
        exp = EvalExpectation(event="llm_marker", marker="incomplete")
        self.assertIsNone(self._check("short", exp))
        self.assertIsNone(self._check("long", exp))
        self.assertIsNotNone(self._check("complete", exp))

    def test_marker_of_no_kind_fails(self):
        exp = EvalExpectation(event="llm_marker", marker="complete")
        failure = self._check(None, exp)
        self.assertIsNotNone(failure)
        self.assertIn("no known kind", failure.reason)


class TestMarkerFormatChecks(unittest.TestCase):
    """Checks on how the raw LLM text was laid out around its markers."""

    def _check(self, raw: str, **fields):
        event = {
            "type": "llm_marker",
            "text": "●",
            "kind": "complete",
            "raw": raw,
            "markers": ["●", "◐", "○"],
        }
        return _match_event(event, EvalExpectation(event="llm_marker", **fields))

    def test_no_format_fields_means_no_check(self):
        self.assertIsNone(self._check("Hi ● there ○"))

    def test_marker_first(self):
        self.assertIsNone(self._check("● Hi", marker_first=True))
        self.assertIsNone(self._check("  ● Hi", marker_first=True))
        failure = self._check("Hi ●", marker_first=True)
        self.assertEqual(failure.kind, "marker_format")
        self.assertIn("does not start", failure.reason)
        self.assertIsNone(self._check("Hi ●", marker_first=False))
        self.assertIsNotNone(self._check("● Hi", marker_first=False))
        # No marker at all cannot be marker-first.
        self.assertIsNotNone(self._check("Hi", marker_first=True))

    def test_marker_count(self):
        self.assertIsNone(self._check("● Hi", markers=1))
        self.assertIsNone(self._check("Hi", markers=0))
        self.assertIsNone(self._check("● Hi ◐ ○", markers=3))
        failure = self._check("● Hi ●", markers=1)
        self.assertEqual(failure.kind, "marker_format")
        self.assertIn("holds 2 marker(s)", failure.reason)

    def test_text_after(self):
        self.assertIsNone(self._check("● Hi", text_after=True))
        self.assertIsNone(self._check("●", text_after=False))
        self.assertIsNone(self._check("● ", text_after=False))
        self.assertIsNotNone(self._check("● Hi", text_after=False))
        self.assertIsNotNone(self._check("●", text_after=True))
        # No marker means nothing follows one.
        self.assertIsNotNone(self._check("Hi", text_after=True))


def _bot_response(*texts: str) -> list:
    """One of the bot's LLM responses, as the raw reports the serializer keeps them as."""
    return [
        _bot_report("bot-llm-started"),
        *[_bot_report("bot-llm-text", {"text": t}) for t in texts],
        _bot_report("bot-llm-stopped"),
    ]


def _persona_response(*texts: str, skip_tts: bool = False) -> list:
    """The frames of one LLM response, as the persona's LLM emits them."""
    frames = [LLMFullResponseStartFrame(), *[LLMTextFrame(text=t) for t in texts]]
    frames.append(LLMFullResponseEndFrame())
    for frame in frames:
        frame.skip_tts = skip_tts
    return frames


class TestBotFrameSink(unittest.IsolatedAsyncioTestCase):
    """The sink is the boundary between the bot's side of the pipeline and the user's."""

    async def test_frames_that_are_not_the_bots_messages_make_no_events(self):
        # The STT's transcriptions build the bot's turn in the aggregator, and the
        # aggregator's own VAD, speaking and interruption frames, computed from the
        # bot's audio, are internal plumbing: none of them is a scenario event.
        stream = _stream(bot_audio=True)
        async with _running_client(stream, bot_stt=_BotSTT()) as bot:
            await bot.aggregator_pushes(
                TranscriptionFrame(text="Paris", user_id="bot", timestamp="t"),
                VADUserStartedSpeakingFrame(),
                VADUserStoppedSpeakingFrame(),
                UserStartedSpeakingFrame(),
                UserStoppedSpeakingFrame(),
                InterruptionFrame(),
            )
            self.assertEqual(stream.events_seen, [])

    async def test_the_bots_frames_stop_at_the_sink(self):
        async with _running_client(_stream()) as bot:
            await bot.bot_sends(
                *_bot_response("Hello"),
                _bot_report("bot-tts-text", {"text": "Hello"}),
                _bot_report("bot-started-speaking"),
                _bot_report(
                    "llm-function-call-in-progress", {"function_name": "f", "tool_call_id": "c"}
                ),
                InputTransportMessageFrame(message={"label": RTVI.MESSAGE_LABEL, "type": "x"}),
            )
            self.assertEqual(bot.reached_bot, [])

    async def test_a_scripted_run_swallows_the_computed_interruption(self):
        async with _running_client(_stream(bot_audio=True), bot_stt=_BotSTT()) as bot:
            await bot.aggregator_pushes(InterruptionFrame(), LLMContextFrame(LLMContext()))
            self.assertEqual(bot.reached_bot, [])  # no persona: nothing to interrupt or run

    async def test_a_persona_is_interrupted_and_runs_per_context_frame(self):
        async with _running_client(_stream(bot_audio=True), bot_stt=_BotSTT(), persona=True) as bot:
            assert bot.persona is not None
            interruption = InterruptionFrame()
            run = LLMContextFrame(bot.persona.context)
            await bot.aggregator_pushes(interruption, run)
            self.assertEqual(bot.reached_persona, [interruption, run])

    async def test_handing_the_persona_a_turn_notes_the_reply_it_owes(self):
        stream = _stream(bot_audio=True)
        async with _running_client(stream, bot_stt=_BotSTT(), persona=True) as bot:
            assert bot.persona is not None
            await bot.aggregator_pushes(LLMContextFrame(bot.persona.context))
            self.assertIsNotNone(stream.persona_asked_at)

    async def test_hang_up_silences_the_persona(self):
        async with _running_client(_stream(), persona=True) as bot:
            assert bot.persona is not None
            await bot.client.hang_up()
            await bot.bot_sends(*_bot_response("Anything else?"))
            self.assertEqual(bot.reached_persona, [])
            self.assertEqual(bot.persona.context.get_messages(), [])

    async def test_hang_up_stops_handing_the_persona_the_bots_turns(self):
        async with _running_client(_stream(bot_audio=True), bot_stt=_BotSTT(), persona=True) as bot:
            assert bot.persona is not None
            await bot.client.hang_up()
            await bot.aggregator_pushes(LLMContextFrame(bot.persona.context))
            self.assertEqual(bot.reached_persona, [])

    async def test_text_feed_hands_the_bots_response_to_the_persona(self):
        async with _running_client(_stream(), persona=True) as bot:
            assert bot.persona is not None
            context = bot.persona.context
            await bot.bot_sends(*_bot_response("Hello ", "there"))
            self.assertEqual(context.get_messages(), [{"role": "user", "content": "Hello there"}])
            self.assertEqual(len(bot.reached_persona), 1)
            self.assertIsInstance(bot.reached_persona[0], LLMContextFrame)
            self.assertIs(bot.reached_persona[0].context, context)

    async def test_text_feed_waits_for_the_bots_function_call(self):
        async with _running_client(_stream(), persona=True) as bot:
            assert bot.persona is not None
            context = bot.persona.context
            await bot.bot_sends(
                _bot_report("bot-llm-started"),
                _bot_report("bot-llm-text", {"text": "Let me check."}),
                _bot_report(
                    "llm-function-call-in-progress", {"function_name": "f", "tool_call_id": "c"}
                ),
                _bot_report("bot-llm-stopped"),
            )
            self.assertEqual(context.get_messages(), [])  # held: the call is still running
            await bot.bot_sends(
                _bot_report(
                    "llm-function-call-stopped", {"function_name": "f", "tool_call_id": "c"}
                ),
                *_bot_response("It's sunny."),
            )
            self.assertEqual(
                context.get_messages(), [{"role": "user", "content": "Let me check. It's sunny."}]
            )
            self.assertEqual(len(bot.reached_persona), 1)

    async def test_upstream_frames_are_not_the_bots(self):
        # The persona's own function call travels upstream through the sink; it
        # is neither an event nor held back.
        stream = _stream()
        async with _running_client(stream, persona=True) as bot:
            call = FunctionCallInProgressFrame(
                function_name="end_call", tool_call_id="c", arguments={}
            )
            await bot.persona_says(call, direction=FrameDirection.UPSTREAM)
            self.assertEqual(bot.reached_bot_side, [call])
            self.assertEqual(stream.events_seen, [])

    async def test_text_feed_ignores_an_empty_response(self):
        async with _running_client(_stream(), persona=True) as bot:
            assert bot.persona is not None
            await bot.bot_sends(*_bot_response())
            self.assertEqual(bot.persona.context.get_messages(), [])
            self.assertEqual(bot.reached_persona, [])


def _untimed(events: list[dict]) -> list[dict]:
    """The events without the arrival time the stream stamps on them."""
    return [{k: v for k, v in e.items() if k != "at"} for e in events]


class TestPersonaTurnRelay(unittest.IsolatedAsyncioTestCase):
    """The persona's text-mode responses become one send-text each; its spoken ones are only traced."""

    async def test_skip_tts_response_is_sent_as_one_text_turn(self):
        stream = _stream()
        async with _running_client(stream, persona=True) as bot:
            frames = _persona_response("Hi ", "there.", skip_tts=True)
            await bot.persona_says(*frames)
            messages = [
                f for f in bot.reached_bot if isinstance(f, OutputTransportMessageUrgentFrame)
            ]
            self.assertEqual(
                [m.message for m in messages],
                [
                    {
                        "label": RTVI.MESSAGE_LABEL,
                        "type": "send-text",
                        "id": "1",
                        "data": {
                            "content": "Hi there.",
                            "options": {"run_immediately": True, "audio_response": False},
                        },
                    }
                ],
            )
            # The response's own frames go on, for the assistant aggregator.
            self.assertEqual([f for f in bot.reached_bot if f in frames], frames)
            self.assertTrue(any("'Hi there.' (persona, text)" in line for line in bot.trace.lines))
            self.assertEqual(
                _untimed(stream.events_seen), [{"type": "persona_turn", "text": "Hi there."}]
            )

    async def test_spoken_response_is_only_traced(self):
        stream = _stream()
        async with _running_client(stream, persona=True, user_audio=True) as bot:
            # In audio mode the TTS speaks the text and forwards the end frame after it.
            await bot.persona_says(
                LLMFullResponseStartFrame(),
                LLMTextFrame(text="Hi"),
                TTSTextFrame(text="Hi", text_type=TextType.SENTENCE),
                LLMFullResponseEndFrame(),
            )
            self.assertFalse(
                any(isinstance(f, OutputTransportMessageUrgentFrame) for f in bot.reached_bot)
            )
            self.assertTrue(any("'Hi' (persona, audio)" in line for line in bot.trace.lines))
            self.assertEqual(_untimed(stream.events_seen), [{"type": "persona_turn", "text": "Hi"}])

    async def test_a_response_without_words_is_not_a_turn(self):
        # An end_call-only response, or one cut off before any word went out.
        stream = _stream()
        async with _running_client(stream, persona=True) as bot:
            await bot.persona_says(LLMFullResponseStartFrame(), LLMFullResponseEndFrame())
            await bot.persona_says(
                LLMFullResponseStartFrame(), InterruptionFrame(), LLMFullResponseEndFrame()
            )
            self.assertEqual(stream.events_seen, [])

    async def test_a_finished_or_cut_off_response_is_no_longer_owed(self):
        stream = _stream()
        async with _running_client(stream, persona=True) as bot:
            stream.persona_asked()
            await bot.persona_says(*_persona_response("Hi.", skip_tts=True))
            self.assertIsNone(stream.persona_asked_at)
            stream.persona_asked()
            await bot.persona_says(LLMFullResponseStartFrame(), InterruptionFrame())
            self.assertIsNone(stream.persona_asked_at)

    async def test_an_end_call_made_while_the_response_is_spoken_follows_its_turn(self):
        # In audio mode the persona calls end_call before the TTS has spoken
        # the response it came with.
        stream = _stream()
        async with _running_client(stream, persona=True, user_audio=True) as bot:
            await bot.persona_says(LLMFullResponseStartFrame())
            await bot.client.report_end_call({"type": "end_call", "text": "done"})
            self.assertEqual(stream.events_seen, [])
            await bot.persona_says(
                TTSTextFrame(text="Goodbye!", text_type=TextType.SENTENCE),
                LLMFullResponseEndFrame(),
            )
            self.assertEqual(
                _untimed(stream.events_seen),
                [
                    {"type": "persona_turn", "text": "Goodbye!"},
                    {"type": "end_call", "text": "done"},
                ],
            )

    async def test_an_end_call_with_no_response_going_out_is_appended_at_once(self):
        stream = _stream()
        async with _running_client(stream, persona=True) as bot:
            # The response already went out.
            await bot.persona_says(LLMFullResponseStartFrame(), LLMFullResponseEndFrame())
            await bot.client.report_end_call({"type": "end_call", "text": "first"})
            # The bot's speech cut the response off.
            await bot.persona_says(LLMFullResponseStartFrame())
            await bot.client.report_end_call({"type": "end_call", "text": "second"})
            await bot.persona_says(InterruptionFrame())
            self.assertEqual([e["text"] for e in stream.events_seen], ["first", "second"])

    async def test_a_response_interrupted_before_a_word_went_out_is_not_a_turn(self):
        stream = _stream()
        async with _running_client(stream, persona=True, user_audio=True) as bot:
            await bot.persona_says(
                LLMFullResponseStartFrame(), LLMTextFrame(text="Could you"), InterruptionFrame()
            )
            self.assertEqual(stream.events_seen, [])

    async def test_an_interrupted_response_is_a_turn_of_the_words_that_went_out(self):
        stream = _stream()
        async with _running_client(stream, persona=True, user_audio=True) as bot:
            await bot.persona_says(LLMFullResponseStartFrame())
            await bot.client.report_end_call({"type": "end_call", "text": "done"})
            await bot.persona_says(
                TTSTextFrame(text="No thanks,", text_type=TextType.SENTENCE), InterruptionFrame()
            )
            self.assertEqual(
                _untimed(stream.events_seen),
                [
                    {"type": "persona_turn", "text": "No thanks,"},
                    {"type": "end_call", "text": "done"},
                ],
            )


class TestCutOffPersona(unittest.IsolatedAsyncioTestCase):
    """The end of a simulation cancels a reply the persona's LLM still owes, and nothing else."""

    async def _cut_off(self, *, owed: bool) -> list:
        """What cutting off the persona sends the bot's way."""
        stream = _stream()
        persona = EvalPersona("A caller.", "A goal.", _ScriptedPersonaLLM({}))
        client = _client(stream=stream, persona=persona)
        if owed:
            stream.persona_asked()
        return await _sent_by(client, client.cut_off_persona)

    async def test_a_reply_still_owed_is_interrupted(self):
        frames = await self._cut_off(owed=True)
        self.assertEqual([type(f) for f in frames], [InterruptionFrame])

    async def test_no_reply_owed_pushes_nothing(self):
        self.assertEqual(await self._cut_off(owed=False), [])


class TestAudioSender(unittest.IsolatedAsyncioTestCase):
    """User audio is spoken by pushing a TTSSpeakFrame into the pipeline at the sink."""

    async def test_send_user_audio_injects_tts_speak_frame(self):
        s = _client(bot_audio=True)
        injected = await _sent_by(s, lambda: s.say("hello world"))

        self.assertEqual(len(injected), 1)
        self.assertIsInstance(injected[0], TTSSpeakFrame)
        self.assertEqual(injected[0].text, "hello world")


class TestAudioFileSender(unittest.IsolatedAsyncioTestCase):
    """A turn's ``audio:`` file is played to the bot instead of being synthesized."""

    @staticmethod
    def _write_tone(path, sample_rate=16000, seconds=2.0, channels=1):
        import numpy as np
        import soundfile as sf

        t = np.linspace(0, seconds, int(sample_rate * seconds), endpoint=False)
        tone = (0.3 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
        data = tone if channels == 1 else np.column_stack([tone] * channels)
        sf.write(str(path), data, sample_rate)
        return tone

    async def test_file_is_spoken_as_one_tts_utterance_at_its_own_rate(self):
        d = Path(tempfile.mkdtemp())
        tone = self._write_tone(d / "hi.wav", sample_rate=16000, seconds=2.0)

        s = _client(bot_audio=True)
        injected = await _sent_by(s, lambda: s.play(str(d / "hi.wav")))

        # Bracketed like the user TTS's output, so the output transport flushes
        # the utterance's final partial chunk on the stop frame.
        self.assertEqual(
            [type(f) for f in injected], [TTSStartedFrame, TTSAudioRawFrame, TTSStoppedFrame]
        )
        self.assertEqual(injected[1].sample_rate, 16000)
        self.assertEqual(injected[1].num_channels, 1)
        self.assertEqual(injected[1].audio, tone.tobytes())

    async def test_pauses_are_silence_between_the_spoken_parts(self):
        class _Voice(CachingTTSService):
            def __init__(self):
                super().__init__(_FailingTTS(), cache_key="voice", use_cache=False)

            @property
            def sample_rate(self) -> int:
                return 16000

            async def synthesize(self, text):
                return b"\x01\x00" * len(text)

        s = _client(bot_audio=True, user_tts=_Voice())
        injected = await _sent_by(s, lambda: s.say_with_pauses(["Hi", 250, "there"]))

        # Spoken as one utterance, the 250 ms pause as 4000 silent samples.
        self.assertEqual(
            [type(f) for f in injected], [TTSStartedFrame, TTSAudioRawFrame, TTSStoppedFrame]
        )
        silence = b"\x00\x00" * 4000
        self.assertEqual(injected[1].audio, b"\x01\x00" * 2 + silence + b"\x01\x00" * 5)
        self.assertEqual(injected[1].sample_rate, 16000)

    async def test_non_native_rate_is_preserved(self):
        # The frame carries the file's rate (the output transport resamples it),
        # so a recording need not match the bot.
        d = Path(tempfile.mkdtemp())
        self._write_tone(d / "hi.wav", sample_rate=44100, seconds=0.5)

        s = _client(bot_audio=True)
        injected = await _sent_by(s, lambda: s.play(str(d / "hi.wav")))

        self.assertEqual(len(injected), 3)
        self.assertEqual(injected[1].sample_rate, 44100)

    async def test_stereo_is_downmixed_to_mono(self):
        d = Path(tempfile.mkdtemp())
        tone = self._write_tone(d / "s.wav", sample_rate=16000, seconds=0.5, channels=2)

        pcm, rate = await load_user_audio(str(d / "s.wav"))
        self.assertEqual(rate, 16000)
        self.assertEqual(pcm, tone.tobytes())

    async def test_unreadable_file_reports_the_path(self):
        d = Path(tempfile.mkdtemp())
        (d / "x.txt").write_text("not audio", encoding="utf-8")
        with self.assertRaises(ValueError) as cm:
            await load_user_audio(str(d / "x.txt"))
        self.assertIn("x.txt", str(cm.exception))


class TestDTMFSender(unittest.IsolatedAsyncioTestCase):
    """A dtmf turn sends one RTVI ``dtmf`` message with all keys."""

    async def test_send_user_dtmf_single_message_with_all_keys(self):
        s = _client()
        sent: list[RTVI.Message] = []

        async def fake_send(message):
            sent.append(message)

        s.send = fake_send
        await s.send_dtmf("12#")

        self.assertEqual(len(sent), 1)
        self.assertEqual(sent[0].type, "dtmf")
        self.assertEqual(sent[0].data["buttons"], ["1", "2", "#"])

    async def test_send_user_dtmf_single_key(self):
        s = _client()
        sent: list[RTVI.Message] = []

        async def fake_send(message):
            sent.append(message)

        s.send = fake_send
        await s.send_dtmf("1")

        self.assertEqual(len(sent), 1)
        self.assertEqual(sent[0].type, "dtmf")
        self.assertEqual(sent[0].data["buttons"], ["1"])


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("localhost", 0))
        return s.getsockname()[1]


class _FakeRTVIServer:
    """A minimal RTVI WebSocket server with scripted replies.

    Auto-replies ``bot-ready`` to ``client-ready``. For each ``send-text``, it
    sends the list of RTVI server messages registered for that content string.
    Records every message it receives for assertions.
    """

    def __init__(self, port: int):
        self.port = port
        self.received: list[dict] = []
        # The path of each connection, its query string with it.
        self.paths: list[str] = []
        self.script: dict[str, list[str]] = {}
        # Sent right after bot-ready, like a bot that greets on connect.
        self.greeting: list[str] = []
        # After replying to this send-text content, close the connection, like a
        # bot that ends the call.
        self.close_after: str | None = None
        # What the bot sends when its client answers a function call, given the answer.
        self.on_call_result: Callable[[dict], list[str]] | None = None
        self._server: websockets.WebSocketServer | None = None

    def on_text(self, content: str, *messages: str):
        self.script[content] = list(messages)

    async def _handler(self, ws):
        self.paths.append(ws.request.path)
        speaking = False
        async for raw in ws:
            msg = json.loads(raw)
            self.received.append(msg)
            match msg.get("type"):
                case "client-ready":
                    await ws.send(_rtvi("bot-ready", {"version": RTVI.PROTOCOL_VERSION}))
                    for out in self.greeting:
                        await ws.send(out)
                case "send-text":
                    for out in self.script.get(msg["data"]["content"], []):
                        await ws.send(out)
                    if msg["data"]["content"] == self.close_after:
                        await ws.close()
                        return
                case "llm-function-call-result":
                    for out in self.on_call_result(msg) if self.on_call_result else []:
                        await ws.send(out)
                case "raw-audio":
                    # The harness streams the user's side continuously (silence
                    # around each utterance). A real bot transcribes the audio and
                    # answers once the user stops speaking; the fake one answers the
                    # single scripted reply on the first silent frame after speech.
                    if any(base64.b64decode(msg["data"]["base64Audio"])):
                        speaking = True
                    elif speaking:
                        speaking = False
                        for out in next(iter(self.script.values()), []):
                            await ws.send(out)

    async def start(self):
        self._server = await websockets.serve(self._handler, "localhost", self.port)

    async def stop(self):
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()

    @property
    def url(self) -> str:
        return f"ws://localhost:{self.port}"


@contextmanager
def _capture_deadlines() -> Iterator[list[float]]:
    """Record the deadline every expectation matched in the block is matched against.

    A deadline is ``anchor + within_ms``, so expectations anchored together
    produce one identical float rather than a float per expectation.
    """
    deadlines: list[float] = []
    match = ExpectationMatcher.match

    async def capture(matcher, expectation, anchor, budget_ms, turn_idx, exp_idx):
        deadlines.append(anchor + budget_ms / 1000.0)
        return await match(matcher, expectation, anchor, budget_ms, turn_idx, exp_idx)

    with patch.object(ExpectationMatcher, "match", capture):
        yield deadlines


class _FailingTTS(TTSService):
    """A user voice whose synthesis fails, reporting it as a service does."""

    def __init__(self):
        super().__init__(sample_rate=16000)

    def can_generate_metrics(self) -> bool:
        return False

    async def run_tts(self, text: str, context_id: str):
        yield ErrorFrame(error=f"{self} error: synthesis failed")


class _VoiceThatConnects(CachingTTSService):
    """A user voice that connects to its provider as it starts, as websocket TTSs do."""

    def __init__(self, provider_url: str, failure: Exception | None = None):
        super().__init__(_FailingTTS(), cache_key="unused", use_cache=False)
        self._provider_url = provider_url
        self._failure = failure

    async def start(self, frame):
        await super().start(frame)
        try:
            if self._failure is not None:
                raise self._failure
            async with websockets.connect(self._provider_url):
                pass
        except Exception as e:
            await self.push_error(f"{self} connection failed: {e}", exception=e)


class TestEvalsHarnessIntegration(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.server = _FakeRTVIServer(_free_port())
        await self.server.start()

    async def asyncTearDown(self):
        await self.server.stop()

    async def test_one_event_pass(self):
        self.server.on_text(
            "what is the capital of France?",
            _rtvi("bot-llm-started"),
            _rtvi("bot-llm-text", {"text": "Paris"}),
            _rtvi("bot-llm-stopped"),
        )
        scenario = EvalScriptScenario(
            name="capital",
            bot_audio=False,
            turns=[
                EvalScriptTurn(
                    user="what is the capital of France?",
                    expect=[
                        EvalExpectation(event="llm_started", within_ms=2000),
                        EvalExpectation(
                            event="llm_response", within_ms=2000, text_contains="Paris"
                        ),
                    ],
                )
            ],
        )
        result = await EvalScriptSession.from_scenario(scenario, self.server.url).run()
        self.assertTrue(result.passed, f"failures: {[str(f) for f in result.failures]}")

    async def test_a_user_voice_that_fails_is_the_runs_error(self):
        scenario = EvalScriptScenario(
            name="voice",
            bot_audio=False,
            user_audio=True,
            turns=[
                EvalScriptTurn(
                    user="a table for two",
                    expect=[EvalExpectation(event="llm_response", within_ms=5000)],
                )
            ],
        )
        user_tts = CachingTTSService(_FailingTTS(), cache_key="failing", use_cache=False)

        result = await EvalScriptSession.from_scenario(
            scenario, self.server.url, user_tts=user_tts
        ).run()

        self.assertEqual([f.kind for f in result.failures], ["error"])
        self.assertIn("synthesis failed", result.failures[0].reason)

    async def test_a_user_voice_that_fails_on_a_turn_expecting_nothing_is_the_runs_error(self):
        # Nothing waits on the turn, so the failure only surfaces as the run ends.
        scenario = EvalScriptScenario(
            name="voice", bot_audio=False, user_audio=True, turns=[EvalScriptTurn(user="hi")]
        )
        user_tts = CachingTTSService(_FailingTTS(), cache_key="failing", use_cache=False)

        result = await EvalScriptSession.from_scenario(
            scenario, self.server.url, user_tts=user_tts
        ).run()

        self.assertFalse(result.passed)
        self.assertEqual([f.kind for f in result.failures], ["error"])
        self.assertIn("synthesis failed", result.failures[0].reason)
        self.assertEqual(result.turns[0].status, "failed")

    async def test_one_event_aggregates_past_filler(self):
        # First bot response is filler; the answer arrives in a second segment.
        # text_contains aggregates across both and matches.
        self.server.on_text(
            "weather?",
            _rtvi("bot-llm-started"),
            _rtvi("bot-llm-text", {"text": "Let me check on that. "}),
            _rtvi("bot-llm-stopped"),
            _rtvi("bot-llm-started"),
            _rtvi("bot-llm-text", {"text": "It is sunny in Paris."}),
            _rtvi("bot-llm-stopped"),
        )
        scenario = EvalScriptScenario(
            name="filler",
            bot_audio=False,
            turns=[
                EvalScriptTurn(
                    user="weather?",
                    expect=[
                        EvalExpectation(event="llm_response", within_ms=2000, text_contains="Paris")
                    ],
                )
            ],
        )
        result = await EvalScriptSession.from_scenario(scenario, self.server.url).run()
        self.assertTrue(result.passed, f"failures: {[str(f) for f in result.failures]}")

    async def test_user_transcription_aggregates_pieces(self):
        # An STT that finalizes an utterance in pieces emits one user-input
        # per piece; text_contains accumulates the finals (skipping interims), so a
        # phrase spanning pieces matches however each piece is spaced.
        self.server.on_text(
            "what is the capital of Germany?",
            _rtvi(
                "user-input", {"text": " What is", "input_type": "transcription", "final": False}
            ),
            _rtvi("user-input", {"text": " What", "input_type": "transcription", "final": True}),
            _rtvi(
                "user-input",
                {"text": " is the capital", "input_type": "transcription", "final": True},
            ),
            _rtvi("user-input", {"text": " of", "input_type": "transcription", "final": True}),
            _rtvi(
                "user-input", {"text": " Germany?", "input_type": "transcription", "final": True}
            ),
            _rtvi("bot-llm-started"),
            _rtvi("bot-llm-text", {"text": "Berlin."}),
            _rtvi("bot-llm-stopped"),
        )
        scenario = EvalScriptScenario(
            name="pieces",
            turns=[
                EvalScriptTurn(
                    user="what is the capital of Germany?",
                    expect=[
                        EvalExpectation(
                            event="user_transcription",
                            within_ms=2000,
                            text_contains="capital of Germany",
                        ),
                        EvalExpectation(
                            event="llm_response", within_ms=2000, text_contains="Berlin"
                        ),
                    ],
                )
            ],
        )
        result = await EvalScriptSession.from_scenario(scenario, self.server.url).run()
        self.assertTrue(result.passed, f"failures: {[str(f) for f in result.failures]}")

    async def test_function_call_pass(self):
        self.server.on_text(
            "weather in Paris?",
            _rtvi(
                "llm-function-call-in-progress",
                {
                    "function_name": "get_weather",
                    "arguments": {"city": "Paris"},
                    "tool_call_id": "1",
                },
            ),
        )
        scenario = EvalScriptScenario(
            name="tool",
            turns=[
                EvalScriptTurn(
                    user="weather in Paris?",
                    expect=[
                        EvalExpectation(
                            event="function_call",
                            within_ms=2000,
                            calls=[EvalFunctionCall(name="get_weather", args={"city": "Paris"})],
                        ),
                    ],
                )
            ],
        )
        result = await EvalScriptSession.from_scenario(scenario, self.server.url).run()
        self.assertTrue(result.passed, f"failures: {[str(f) for f in result.failures]}")

    def _cancel_scenario(self, expected_id: str) -> EvalScriptScenario:
        """One turn asserting a cancel call named a particular id."""
        return EvalScriptScenario(
            name="cancel",
            turns=[
                EvalScriptTurn(
                    user="never mind that one",
                    expect=[
                        EvalExpectation(
                            event="function_call",
                            within_ms=2000,
                            calls=[
                                EvalFunctionCall(
                                    name="cancel_write_report",
                                    args={"tool_call_id": expected_id},
                                )
                            ],
                        ),
                    ],
                ),
            ],
        )

    async def test_corrected_call_satisfies_the_turn(self):
        # A model that mistypes an id, is refused, and repeats the call with the
        # right one has made the call the turn asks for.
        self.server.on_text(
            "never mind that one",
            _rtvi(
                "llm-function-call-in-progress",
                {
                    "function_name": "cancel_write_report",
                    "arguments": {"tool_call_id": "cull_turtles"},
                    "tool_call_id": "call_cancel_1",
                },
            ),
            _rtvi(
                "llm-function-call-in-progress",
                {
                    "function_name": "cancel_write_report",
                    "arguments": {"tool_call_id": "call_turtles"},
                    "tool_call_id": "call_cancel_2",
                },
            ),
        )
        result = await EvalScriptSession.from_scenario(
            self._cancel_scenario("call_turtles"), self.server.url
        ).run()
        self.assertTrue(result.passed, f"failures: {[str(f) for f in result.failures]}")

    async def test_wrong_args_reports_what_the_bot_sent(self):
        # No call carried the expected id, so the failure names the ones that did
        # arrive rather than claiming the call was never made.
        self.server.on_text(
            "never mind that one",
            _rtvi(
                "llm-function-call-in-progress",
                {
                    "function_name": "cancel_write_report",
                    "arguments": {"tool_call_id": "call_volcanoes"},
                    "tool_call_id": "call_cancel",
                },
            ),
        )
        result = await EvalScriptSession.from_scenario(
            self._cancel_scenario("call_turtles"), self.server.url
        ).run()
        self.assertFalse(result.passed)
        self.assertEqual(result.failures[0].kind, "function_args_mismatch")
        self.assertIn("call_volcanoes", str(result.failures[0]))

    def _stopped_scenario(self, cancelled: bool) -> EvalScriptScenario:
        """One turn asserting a call stopped, and how it ended."""
        return EvalScriptScenario(
            name="stopped",
            turns=[
                EvalScriptTurn(
                    user="never mind that one",
                    expect=[
                        EvalExpectation(
                            event="function_call_stopped",
                            within_ms=2000,
                            calls=[
                                EvalFunctionCall(
                                    name="write_report",
                                    args={"tool_call_id": "call_turtles", "cancelled": cancelled},
                                )
                            ],
                        ),
                    ],
                ),
            ],
        )

    async def _run_stopped(self, reported_cancelled: bool, expect_cancelled: bool):
        self.server.on_text(
            "never mind that one",
            _rtvi(
                "llm-function-call-stopped",
                {
                    "function_name": "write_report",
                    "tool_call_id": "call_turtles",
                    "cancelled": reported_cancelled,
                },
            ),
        )
        return await EvalScriptSession.from_scenario(
            self._stopped_scenario(expect_cancelled), self.server.url
        ).run()

    async def test_cancelled_call_matches(self):
        result = await self._run_stopped(reported_cancelled=True, expect_cancelled=True)
        self.assertTrue(result.passed, f"failures: {[str(f) for f in result.failures]}")

    async def test_call_that_ran_to_completion_is_not_a_cancellation(self):
        # The distinction the event exists for: work that finished on its own
        # stops too, and a scenario asserting cancellation must not accept it.
        result = await self._run_stopped(reported_cancelled=False, expect_cancelled=True)
        self.assertFalse(result.passed)
        self.assertEqual(result.failures[0].kind, "function_args_mismatch")

    async def _run_stopped_with_result(self, reported: dict, expected: dict):
        self.server.on_text(
            "what time is it?",
            _rtvi(
                "llm-function-call-stopped",
                {
                    "function_name": "get_local_time",
                    "tool_call_id": "call_time",
                    "cancelled": False,
                    "result": reported,
                },
            ),
        )
        scenario = EvalScriptScenario(
            name="stopped_result",
            turns=[
                EvalScriptTurn(
                    user="what time is it?",
                    expect=[
                        EvalExpectation(
                            event="function_call_stopped",
                            within_ms=1500,
                            calls=[
                                EvalFunctionCall(
                                    name="get_local_time",
                                    args={"cancelled": False, "result": expected},
                                )
                            ],
                        ),
                    ],
                )
            ],
        )
        return await EvalScriptSession.from_scenario(scenario, self.server.url).run()

    async def test_a_stopped_calls_result_matches(self):
        result = await self._run_stopped_with_result(
            reported={"time": "4:17 PM", "timezone": "Europe/Lisbon"},
            expected={"time": "4:17 PM", "timezone": "Europe/Lisbon"},
        )
        self.assertTrue(result.passed, f"failures: {[str(f) for f in result.failures]}")

    async def test_a_stopped_calls_different_result_fails(self):
        result = await self._run_stopped_with_result(
            reported={"time": "9:00 AM", "timezone": "Europe/Lisbon"},
            expected={"time": "4:17 PM", "timezone": "Europe/Lisbon"},
        )
        self.assertFalse(result.passed)
        self.assertEqual(result.failures[0].kind, "function_args_mismatch")

    async def test_started_and_stopped_events_do_not_claim_each_other(self):
        # Both carry a name and a tool_call_id, so an expectation for one must
        # not be satisfied by the other.
        self.server.on_text(
            "report on sea turtles",
            _rtvi(
                "llm-function-call-in-progress",
                {
                    "function_name": "write_report",
                    "arguments": {"topic": "sea turtles"},
                    "tool_call_id": "call_turtles",
                },
            ),
        )
        scenario = EvalScriptScenario(
            name="no_crosstalk",
            turns=[
                EvalScriptTurn(
                    user="report on sea turtles",
                    expect=[
                        EvalExpectation(
                            event="function_call_stopped",
                            within_ms=1500,
                            calls=[EvalFunctionCall(name="write_report")],
                        ),
                    ],
                )
            ],
        )
        result = await EvalScriptSession.from_scenario(scenario, self.server.url).run()
        self.assertFalse(result.passed)
        self.assertEqual(result.failures[0].kind, "missing_function_call")

    async def test_cancelled_call_stops_after_the_cancel_tool_starts(self):
        # The bot reports the cancel tool running, then the call it cancelled
        # stopping, back to back. The events keep that order, so a scenario can
        # expect the cancel tool first and the cancelled call after it.
        self.server.on_text(
            "never mind that one",
            _rtvi(
                "llm-function-call-in-progress",
                {
                    "function_name": "cancel_write_report",
                    "arguments": {"tool_call_id": "call_turtles"},
                    "tool_call_id": "call_cancel",
                },
            ),
            _rtvi(
                "llm-function-call-stopped",
                {
                    "function_name": "write_report",
                    "tool_call_id": "call_turtles",
                    "cancelled": True,
                },
            ),
        )
        scenario = EvalScriptScenario(
            name="cancel_then_stopped",
            turns=[
                EvalScriptTurn(
                    user="never mind that one",
                    expect=[
                        EvalExpectation(
                            event="function_call",
                            within_ms=2000,
                            calls=[EvalFunctionCall(name="cancel_write_report")],
                        ),
                        EvalExpectation(
                            event="function_call_stopped",
                            within_ms=2000,
                            calls=[EvalFunctionCall(name="write_report", args={"cancelled": True})],
                        ),
                    ],
                )
            ],
        )
        result = await EvalScriptSession.from_scenario(scenario, self.server.url).run()
        self.assertTrue(result.passed, f"failures: {[str(f) for f in result.failures]}")

    async def test_text_mismatch_fails_clearly(self):
        self.server.on_text(
            "hi",
            _rtvi("bot-llm-started"),
            _rtvi("bot-llm-text", {"text": "Paris"}),
            _rtvi("bot-llm-stopped"),
        )
        scenario = EvalScriptScenario(
            name="mismatch",
            bot_audio=False,
            turns=[
                EvalScriptTurn(
                    user="hi",
                    expect=[
                        EvalExpectation(
                            event="llm_response", within_ms=2000, text_contains="London"
                        )
                    ],
                )
            ],
        )
        result = await EvalScriptSession.from_scenario(scenario, self.server.url).run()
        self.assertFalse(result.passed)
        self.assertEqual(len(result.failures), 1)
        self.assertIn("does not contain", result.failures[0].reason)

    def _two_turn_first_fails(self, *, stop_on_failure: bool) -> EvalScriptScenario:
        """A scenario whose first turn fails on content and whose second passes."""
        self.server.on_text(
            "first",
            _rtvi("bot-llm-started"),
            _rtvi("bot-llm-text", {"text": "Paris"}),
            _rtvi("bot-llm-stopped"),
        )
        self.server.on_text(
            "second",
            _rtvi("bot-llm-started"),
            _rtvi("bot-llm-text", {"text": "Berlin"}),
            _rtvi("bot-llm-stopped"),
        )
        return EvalScriptScenario(
            name="stop",
            bot_audio=False,
            stop_on_failure=stop_on_failure,
            turns=[
                EvalScriptTurn(
                    user="first",
                    expect=[
                        EvalExpectation(event="llm_response", within_ms=300, text_contains="London")
                    ],
                ),
                EvalScriptTurn(
                    user="second",
                    expect=[
                        EvalExpectation(
                            event="llm_response", within_ms=2000, text_contains="Berlin"
                        )
                    ],
                ),
            ],
        )

    def _sent_texts(self) -> list[str]:
        return [m["data"]["content"] for m in self.server.received if m.get("type") == "send-text"]

    async def test_failed_turn_stops_scenario_by_default(self):
        scenario = self._two_turn_first_fails(stop_on_failure=True)
        result = await EvalScriptSession.from_scenario(scenario, self.server.url).run()
        self.assertFalse(result.passed)
        # Only turn 0 is reported, and turn 1 is never sent.
        self.assertEqual([f.turn_index for f in result.failures], [0])
        self.assertEqual(self._sent_texts(), ["first"])
        # The turn the run stopped short of is not_run, not a pass.
        self.assertEqual([t.status for t in result.turns], ["failed", "not_run"])

    async def test_stop_on_failure_false_drives_remaining_turns(self):
        scenario = self._two_turn_first_fails(stop_on_failure=False)
        result = await EvalScriptSession.from_scenario(scenario, self.server.url).run()
        # The run still fails, but every turn was driven and the passing turn
        # after the failure adds no failure of its own.
        self.assertFalse(result.passed)
        self.assertEqual([f.turn_index for f in result.failures], [0])
        self.assertEqual(self._sent_texts(), ["first", "second"])
        self.assertEqual([t.status for t in result.turns], ["failed", "passed"])

    async def test_turn_results_carry_their_own_failures(self):
        scenario = self._two_turn_first_fails(stop_on_failure=False)
        result = await EvalScriptSession.from_scenario(scenario, self.server.url).run()
        failed, passed = result.turns
        self.assertEqual([f.kind for f in failed.failures], ["text_mismatch"])
        self.assertEqual(passed.failures, [])
        # Every turn's failures, in order, are the flat list on the result.
        self.assertEqual([f for t in result.turns for f in t.failures], result.failures)

    async def test_turn_results_record_what_each_expectation_matched(self):
        self.server.on_text(
            "hello",
            _rtvi("bot-llm-started"),
            _rtvi("bot-llm-text", {"text": "Hi there"}),
            _rtvi("bot-llm-marker", {"text": "◐", "kind": "short", "raw": "◐ Hi there"}),
            _rtvi("bot-llm-stopped"),
        )
        scenario = EvalScriptScenario(
            name="matched",
            bot_audio=False,
            turns=[
                EvalScriptTurn(
                    user="hello",
                    expect=[
                        EvalExpectation(event="llm_marker", marker="incomplete", within_ms=300),
                        EvalExpectation(event="llm_response", within_ms=300),
                    ],
                )
            ],
        )
        result = await EvalScriptSession.from_scenario(scenario, self.server.url).run()
        self.assertTrue(result.passed, result.failures)
        # The marker the LLM produced is kept, so `incomplete` can be told apart.
        self.assertEqual(
            [
                (e.expectation_index, e.event_name, e.passed, e.matched)
                for e in result.turns[0].expectations
            ],
            [(0, "llm_marker", True, "◐"), (1, "llm_response", True, "Hi there")],
        )

    async def test_turn_results_record_failed_expectations_too(self):
        scenario = self._two_turn_first_fails(stop_on_failure=False)
        result = await EvalScriptSession.from_scenario(scenario, self.server.url).run()
        failed, passed = result.turns
        self.assertEqual(
            [(e.event_name, e.passed, e.matched) for e in failed.expectations],
            [("llm_response", False, "")],
        )
        self.assertEqual(
            [(e.event_name, e.passed, e.matched) for e in passed.expectations],
            [("llm_response", True, "Berlin")],
        )

    async def test_turn_results_stop_recording_at_a_timeout(self):
        scenario = EvalScriptScenario(
            name="never",
            bot_audio=False,
            turns=[
                EvalScriptTurn(
                    user="hi",
                    expect=[
                        EvalExpectation(event="llm_response", within_ms=200),
                        EvalExpectation(event="tts_response", within_ms=200),
                    ],
                )
            ],
        )
        result = await EvalScriptSession.from_scenario(scenario, self.server.url).run()
        self.assertEqual(
            [(e.event_name, e.passed) for e in result.turns[0].expectations],
            [("llm_response", False)],
        )

    async def test_turn_results_are_timed(self):
        scenario = self._two_turn_first_fails(stop_on_failure=False)
        result = await EvalScriptSession.from_scenario(scenario, self.server.url).run()
        # A driven turn is timed; one that never ran has no duration to report.
        self.assertGreater(result.turns[0].duration_ms, 0)
        self.assertGreater(result.turns[1].duration_ms, 0)

        stopping = await EvalScriptSession.from_scenario(
            self._two_turn_first_fails(stop_on_failure=True), self.server.url
        ).run()
        self.assertEqual(stopping.turns[1].duration_ms, 0)

    async def test_missing_event_times_out(self):
        scenario = EvalScriptScenario(
            name="never",
            turns=[
                EvalScriptTurn(
                    user="hi", expect=[EvalExpectation(event="llm_response", within_ms=200)]
                )
            ],
        )
        result = await EvalScriptSession.from_scenario(scenario, self.server.url).run()
        self.assertFalse(result.passed)
        self.assertEqual(len(result.failures), 1)
        self.assertIn("arrived within", result.failures[0].reason)
        self.assertIn("200ms", result.failures[0].reason)

    async def test_subsequent_assertions_skipped_after_timeout(self):
        scenario = EvalScriptScenario(
            name="cascading",
            turns=[
                EvalScriptTurn(
                    user="hi",
                    expect=[
                        EvalExpectation(event="llm_started", within_ms=100),
                        EvalExpectation(event="llm_response", within_ms=100),
                        EvalExpectation(event="function_call", within_ms=100),
                    ],
                )
            ],
        )
        result = await EvalScriptSession.from_scenario(scenario, self.server.url).run()
        self.assertFalse(result.passed)
        self.assertEqual(len(result.failures), 1, "only the first failed expectation should report")

    async def test_turn_shares_one_deadline_across_expectations(self):
        # A turn that expects a function call AND a response but gets neither must
        # fail within a single within_ms budget. The function_call timeout returns a
        # failure (not a raise) so the loop continues to the response; both share the
        # anchor, so the turn spends one budget, not budget-per-expectation.
        scenario = EvalScriptScenario(
            name="shared_deadline",
            turns=[
                EvalScriptTurn(
                    user="weather?",  # no scripted reply -> nothing arrives
                    expect=[
                        EvalExpectation(
                            event="function_call",
                            within_ms=400,
                            calls=[EvalFunctionCall(name="get_weather")],
                        ),
                        EvalExpectation(event="llm_response", within_ms=400),
                    ],
                )
            ],
        )
        with _capture_deadlines() as deadlines:
            result = await EvalScriptSession.from_scenario(scenario, self.server.url).run()
        self.assertFalse(result.passed)
        # Both expectations wait against one 400ms deadline, not 400ms each.
        self.assertEqual(len(deadlines), 2)
        self.assertEqual(len(set(deadlines)), 1)

    async def test_send_after_delays_run(self):
        self.server.on_text("first", _rtvi("bot-llm-started"), _rtvi("bot-llm-stopped"))
        self.server.on_text(
            "second",
            _rtvi("bot-llm-started"),
            _rtvi("bot-llm-text", {"text": "ok"}),
            _rtvi("bot-llm-stopped"),
        )
        scenario = EvalScriptScenario(
            name="send_after",
            bot_audio=False,
            turns=[
                EvalScriptTurn(
                    user="first", expect=[EvalExpectation(event="llm_started", within_ms=2000)]
                ),
                EvalScriptTurn(
                    user="second",
                    expect=[EvalExpectation(event="llm_response", within_ms=2000)],
                    send_after=EvalSendAfter(event="llm_started", delay_ms=200),
                ),
            ],
        )
        result = await EvalScriptSession.from_scenario(scenario, self.server.url).run()
        self.assertTrue(result.passed, f"failures: {[str(f) for f in result.failures]}")
        self.assertGreaterEqual(result.duration_ms, 200)

    async def test_connect_failure_reported_cleanly(self):
        scenario = EvalScriptScenario(
            name="no_bot",
            turns=[EvalScriptTurn(user="x", expect=[EvalExpectation(event="llm_started")])],
        )
        result = await EvalScriptSession.from_scenario(
            scenario,
            f"ws://localhost:{_free_port()}",
            params=EvalSessionParams(connect_timeout_s=0.5),
        ).run()
        self.assertFalse(result.passed)
        self.assertEqual(len(result.failures), 1)
        self.assertEqual(result.failures[0].event_name, "<connect>")
        self.assertIn("failed to connect", result.failures[0].reason)
        # A run that never reached the bot scored nothing.
        self.assertEqual([t.status for t in result.turns], ["not_run"])

    async def test_a_run_that_never_reaches_the_bot_closes_its_judge(self):
        scenario = EvalScriptScenario(
            name="no_bot",
            turns=[
                EvalScriptTurn(user="x", expect=[EvalExpectation(event="llm_response", eval="ok")])
            ],
        )
        judge = _FakeJudge([])
        result = await EvalScriptSession.from_scenario(
            scenario,
            f"ws://localhost:{_free_port()}",
            params=EvalSessionParams(connect_timeout_s=0.5),
            judge=judge,
        ).run()
        self.assertEqual(result.failures[0].event_name, "<connect>")
        self.assertTrue(judge.closed)

    async def test_unexpected_error_surfaced_not_swallowed(self):
        # An unexpected error mid-run (here a judge raising) must be reported as a
        # structured failure with its traceback, not propagate out raw and get
        # swallowed as a bare "error:" with no eval.log.
        class _BoomJudge:
            async def close(self):
                pass

            def add_user_message(self, text):
                raise RuntimeError("judge boom")

            def add_assistant_message(self, text):
                pass

            async def evaluate(self, criterion, *, allow_continue=None):
                raise AssertionError("unreachable")

        scenario = EvalScriptScenario(
            name="boom",
            turns=[EvalScriptTurn(user="hi", expect=[EvalExpectation(event="llm_started")])],
        )
        result = await EvalScriptSession.from_scenario(
            scenario, self.server.url, judge=_BoomJudge()
        ).run()
        self.assertFalse(result.passed)
        self.assertEqual(len(result.failures), 1)
        self.assertEqual(result.failures[0].event_name, "<error>")
        self.assertIn("RuntimeError: judge boom", result.failures[0].reason)
        # The full traceback is preserved in the debug trace (saved to <bot>.eval.log).
        self.assertTrue(any("judge boom" in line for line in result.debug_log))
        self.assertTrue(any("Traceback" in line for line in result.debug_log))
        # The raise came from inside the turn, so it is scored as that turn's failure.
        self.assertEqual([t.status for t in result.turns], ["failed"])
        self.assertEqual(result.turns[0].failures, [result.failures[0]])

    async def test_audio_turn_sends_the_file_not_synthesized_text(self):
        import numpy as np
        import soundfile as sf

        d = Path(tempfile.mkdtemp())
        sr = 16000
        t = np.linspace(0, 0.5, sr // 2, endpoint=False)
        tone = (0.3 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
        sf.write(str(d / "hi.wav"), tone, sr)

        self.server.on_text(
            "hello there",
            _rtvi("bot-llm-started"),
            _rtvi("bot-llm-text", {"text": "Hi!"}),
            _rtvi("bot-llm-stopped"),
        )
        scenario = EvalScriptScenario(
            name="audio-turn",
            bot_audio=False,
            user_audio=True,
            turns=[
                EvalScriptTurn(
                    user="hello there",
                    audio=str(d / "hi.wav"),
                    expect=[EvalExpectation(event="llm_started", within_ms=2000)],
                )
            ],
        )

        # No user_tts= override: the file is played, so nothing has to synthesize it.
        result = await EvalScriptSession.from_scenario(scenario, self.server.url).run()

        self.assertTrue(result.passed, f"failures: {[str(f) for f in result.failures]}")
        audio_msgs = [m for m in self.server.received if m.get("type") == "raw-audio"]
        self.assertTrue(audio_msgs, "the turn's audio file never reached the bot")
        self.assertEqual(
            [m for m in self.server.received if m.get("type") == "send-text"],
            [],
            "an audio turn must not also be sent as text",
        )
        # The user's side is streamed continuously, with silence before and after
        # the turn, so the recording is one contiguous run inside that stream.
        got = b"".join(base64.b64decode(m["data"]["base64Audio"]) for m in audio_msgs)
        self.assertIn(tone.tobytes(), got)
        self.assertTrue(all(m["data"]["sampleRate"] == sr for m in audio_msgs))

    async def test_context_sends_eval_context_message(self):
        self.server.on_text("hi", _rtvi("bot-llm-started"), _rtvi("bot-llm-stopped"))
        scenario = EvalScriptScenario(
            name="context",
            turns=[
                EvalScriptTurn(
                    user="hi", expect=[EvalExpectation(event="llm_started", within_ms=2000)]
                )
            ],
            context=[{"role": "system", "content": "be terse"}],
        )
        result = await EvalScriptSession.from_scenario(scenario, self.server.url).run()
        self.assertTrue(result.passed, f"failures: {[str(f) for f in result.failures]}")
        context_messages = [
            m
            for m in self.server.received
            if m.get("type") == "client-message" and m["data"].get("t") == "eval-context"
        ]
        self.assertEqual(len(context_messages), 1)
        self.assertEqual(
            context_messages[0]["data"]["d"]["messages"],
            [{"role": "system", "content": "be terse"}],
        )

    async def test_no_eval_context_message_when_empty(self):
        self.server.on_text("hi", _rtvi("bot-llm-started"), _rtvi("bot-llm-stopped"))
        scenario = EvalScriptScenario(
            name="nocontext",
            turns=[
                EvalScriptTurn(
                    user="hi", expect=[EvalExpectation(event="llm_started", within_ms=2000)]
                )
            ],
        )
        await EvalScriptSession.from_scenario(scenario, self.server.url).run()
        context_messages = [
            m
            for m in self.server.received
            if m.get("type") == "client-message" and m["data"].get("t") == "eval-context"
        ]
        self.assertEqual(context_messages, [])


def _client_call(tool_call_id: str, name: str, arguments: dict) -> str:
    """The bot sending a client function call to its client."""
    return _rtvi(
        "llm-function-call-in-progress",
        {"tool_call_id": tool_call_id, "function_name": name, "arguments": arguments},
    )


def _reply(text: str) -> list[str]:
    """A bot reply, as its LLM's messages."""
    return [
        _rtvi("bot-llm-started"),
        _rtvi("bot-llm-text", {"text": text}),
        _rtvi("bot-llm-stopped"),
    ]


class TestClientFunctions(unittest.IsolatedAsyncioTestCase):
    """The harness answers the bot's calls to the scenario's client functions, as a client would."""

    async def asyncSetUp(self):
        self.server = _FakeRTVIServer(_free_port())
        await self.server.start()
        # The bot reads the time its client answered with back to the user.
        self.server.on_call_result = lambda msg: _reply(f"It's {msg['data']['result']['time']}.")

    async def asyncTearDown(self):
        await self.server.stop()

    def _results_sent(self) -> list[dict]:
        return [m["data"] for m in self.server.received if m["type"] == "llm-function-call-result"]

    def _scenario(self, *, within_ms: int = 2000, **kwargs) -> EvalScriptScenario:
        return EvalScriptScenario(
            name="client_functions",
            turns=[
                EvalScriptTurn(
                    user="What time is it?",
                    expect=[
                        EvalExpectation(event="function_call", within_ms=within_ms),
                        EvalExpectation(
                            event="llm_response", within_ms=within_ms, text_contains="4:17"
                        ),
                    ],
                )
            ],
            **kwargs,
        )

    async def test_a_listed_function_is_answered_with_its_result(self):
        self.server.on_text(
            "What time is it?", _client_call("call_1", "get_local_time", {"city": "Lisbon"})
        )
        scenario = self._scenario(
            client_functions={"get_local_time": EvalClientFunction(result={"time": "4:17"})}
        )

        result = await EvalScriptSession.from_scenario(scenario, self.server.url).run()

        self.assertTrue(result.passed, f"failures: {[str(f) for f in result.failures]}")
        self.assertEqual(
            self._results_sent(),
            [
                {
                    "function_name": "get_local_time",
                    "tool_call_id": "call_1",
                    "arguments": {"city": "Lisbon"},
                    "result": {"time": "4:17"},
                }
            ],
        )
        answers = [e for e in result.events_seen if e["type"] == "client_function_result"]
        self.assertEqual(
            [{k: v for k, v in e.items() if k != "at"} for e in answers],
            [
                {
                    "type": "client_function_result",
                    "name": "get_local_time",
                    "tool_call_id": "call_1",
                    "result": {"time": "4:17"},
                }
            ],
        )

    async def test_a_function_the_scenario_does_not_list_goes_unanswered(self):
        self.server.on_text("What time is it?", _client_call("call_1", "get_local_time", {}))
        scenario = self._scenario(
            within_ms=500,
            client_functions={"get_weather": EvalClientFunction(result={"sky": "clear"})},
        )

        result = await EvalScriptSession.from_scenario(scenario, self.server.url).run()

        self.assertFalse(result.passed)
        self.assertEqual(self._results_sent(), [])

    async def test_the_answer_waits_out_the_functions_delay(self):
        self.server.on_text("What time is it?", _client_call("call_1", "get_local_time", {}))
        scenario = self._scenario(
            client_functions={
                "get_local_time": EvalClientFunction(result={"time": "4:17"}, delay_ms=300)
            }
        )

        result = await EvalScriptSession.from_scenario(scenario, self.server.url).run()

        self.assertTrue(result.passed, f"failures: {[str(f) for f in result.failures]}")
        at = {e["type"]: e["at"] for e in result.events_seen}
        self.assertGreaterEqual(at["client_function_result"] - at["function_call"], 0.3)

    async def test_a_string_result_is_sent_as_is(self):
        self.server.on_call_result = lambda msg: _reply(msg["data"]["result"])
        self.server.on_text("What time is it?", _client_call("call_1", "get_local_time", {}))
        scenario = self._scenario(
            client_functions={"get_local_time": EvalClientFunction(result="It is 4:17.")}
        )

        result = await EvalScriptSession.from_scenario(scenario, self.server.url).run()

        self.assertTrue(result.passed, f"failures: {[str(f) for f in result.failures]}")
        self.assertEqual([r["result"] for r in self._results_sent()], ["It is 4:17."])


class TestBotUnavailableBeforeReady(unittest.IsolatedAsyncioTestCase):
    """A bot that refuses the run, or never answers, before ``bot-ready``."""

    async def _run(self, handler, process_request=None, bot_ready_timeout_s=5.0, user_tts=None):
        """Run a one-turn scenario against ``handler``; return the result and how long it took."""
        scenario = EvalScriptScenario(
            name="refused",
            user_audio=user_tts is not None,
            turns=[EvalScriptTurn(user="x", expect=[EvalExpectation(event="llm_started")])],
        )
        port = _free_port()
        async with websockets.serve(handler, "localhost", port, process_request=process_request):
            started = time.monotonic()
            result = await EvalScriptSession.from_scenario(
                scenario,
                f"ws://localhost:{port}",
                params=EvalSessionParams(bot_ready_timeout_s=bot_ready_timeout_s),
                user_tts=user_tts,
            ).run()
            return result, time.monotonic() - started

    async def test_a_close_before_bot_ready_fails_at_once_with_its_code(self):
        async def close_at_capacity(ws):
            await ws.close(1011, "Concurrency limit reached")

        result, elapsed = await self._run(close_at_capacity)
        self.assertLess(elapsed, 2)
        self.assertEqual(len(result.failures), 1)
        failure = result.failures[0]
        self.assertEqual(failure.kind, "closed_before_ready")
        self.assertEqual(failure.event_name, "<bot-ready>")
        self.assertIn("1011 Concurrency limit reached", failure.reason)
        self.assertEqual([t.status for t in result.turns], ["not_run"])

    async def test_a_refused_connection_fails_at_once(self):
        async def never_reached(ws):
            pass

        def forbid(connection, request):
            return connection.respond(HTTPStatus.FORBIDDEN, "forbidden\n")

        result, elapsed = await self._run(never_reached, process_request=forbid)
        self.assertLess(elapsed, 2)
        self.assertEqual(len(result.failures), 1)
        failure = result.failures[0]
        self.assertEqual(failure.kind, "connect_failed")
        self.assertEqual(failure.event_name, "<connect>")
        self.assertIn("HTTP 403", failure.reason)

    async def test_a_bot_that_accepts_but_never_says_ready_still_times_out(self):
        async def silent(ws):
            await ws.wait_closed()

        result, _elapsed = await self._run(silent, bot_ready_timeout_s=0.5)
        self.assertEqual(result.failures[0].kind, "handshake_timeout")

    async def test_a_harness_service_failing_before_bot_ready_is_the_harness_error_at_once(self):
        # The bot never says ready, so only the voice's failure can end the run early.
        async def silent(ws):
            await ws.wait_closed()

        def out_of_credits(connection, request):
            return connection.respond(HTTPStatus.PAYMENT_REQUIRED, "insufficient credits\n")

        async with websockets.serve(silent, "127.0.0.1", 0, process_request=out_of_credits) as p:
            provider = f"ws://127.0.0.1:{p.sockets[0].getsockname()[1]}"
            # A provider's refusal is a connection error too, but not the bot's.
            for failure, named in ((None, "HTTP 402"), (RuntimeError("bad voice"), "bad voice")):
                with self.subTest(named=named):
                    voice = _VoiceThatConnects(provider, failure)
                    result, elapsed = await self._run(
                        silent, bot_ready_timeout_s=30.0, user_tts=voice
                    )
                    self.assertLess(elapsed, 2)
                    self.assertEqual(len(result.failures), 1)
                    failure = result.failures[0]
                    self.assertEqual(failure.kind, "error")
                    self.assertEqual(failure.event_name, "<harness>")
                    self.assertIn(named, failure.reason)

    async def test_only_a_connection_error_from_the_bot_connection_is_connect_failed(self):
        # A bug in the harness's own transport code is the harness's error, not the bot's.
        from pipecat.evals.client_transport import EvalClientInputTransport

        async def silent(ws):
            await ws.wait_closed()

        cases = (
            (OSError("connection reset"), "connect_failed", "<connect>"),
            (ValueError("bad frame"), "error", "<harness>"),
        )
        for exception, kind, event_name in cases:
            with self.subTest(exception=exception):
                start = EvalClientInputTransport.start

                async def failing_start(transport, frame, exception=exception, start=start):
                    await start(transport, frame)
                    await transport.push_error(f"{transport}: {exception}", exception=exception)

                with patch.object(EvalClientInputTransport, "start", failing_start):
                    result, elapsed = await self._run(silent, bot_ready_timeout_s=30.0)
                self.assertLess(elapsed, 2)
                self.assertEqual(
                    [(f.kind, f.event_name) for f in result.failures], [(kind, event_name)]
                )
                self.assertIn(str(exception), result.failures[0].reason)

    async def test_the_first_startup_failure_is_the_one_reported(self):
        # The voice fails as the run starts; the bot closes before bot-ready after.
        async def close_after_a_moment(ws):
            await ws.recv()  # client-ready
            await asyncio.sleep(0.3)
            await ws.close(1011, "Concurrency limit reached")

        voice = _VoiceThatConnects("ws://unused", RuntimeError("bad voice"))
        result, _elapsed = await self._run(close_after_a_moment, user_tts=voice)

        self.assertEqual(
            [(f.kind, f.event_name) for f in result.failures], [("error", "<harness>")]
        )
        self.assertIn("bad voice", result.failures[0].reason)


class TestProgressEvent(unittest.IsolatedAsyncioTestCase):
    """``on_progress`` handlers see every turn and expectation, in order."""

    def _scenario(self) -> EvalScriptScenario:
        return EvalScriptScenario(
            name="progress",
            turns=[
                EvalScriptTurn(
                    user="hi",
                    expect=[
                        EvalExpectation(event="llm_started", within_ms=2000),
                        EvalExpectation(event="llm_response", within_ms=2000),
                    ],
                )
            ],
        )

    async def asyncSetUp(self):
        self.server = _FakeRTVIServer(_free_port())
        await self.server.start()
        self.server.on_text(
            "hi",
            _rtvi("bot-llm-started"),
            _rtvi("bot-llm-text", {"text": "hello"}),
            _rtvi("bot-llm-stopped"),
        )

    async def asyncTearDown(self):
        await self.server.stop()

    async def test_event_handler_receives_records(self):
        session = EvalScriptSession.from_scenario(self._scenario(), self.server.url)
        seen = []

        @session.event_handler("on_progress")
        async def on_progress(source, progress):
            seen.append((source, progress))

        await session.run()

        self.assertTrue(all(source is session for source, _ in seen))
        self.assertEqual(
            [(p.event_name, p.status) for _, p in seen],
            [("hi", "turn"), ("llm_started", "matched"), ("llm_response", "matched")],
        )

    async def test_records_are_delivered_before_run_returns(self):
        """Handlers dispatch as tasks, so run() waits them out before it returns."""
        session = EvalScriptSession.from_scenario(self._scenario(), self.server.url)
        finished = []

        @session.event_handler("on_progress")
        async def on_progress(source, progress):
            await asyncio.sleep(0.01)
            finished.append(progress.event_name)

        await session.run()

        self.assertEqual(finished, ["hi", "llm_started", "llm_response"])

    async def test_callback_is_deprecated_and_still_called(self):
        seen = []
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            session = EvalScriptSession.from_scenario(
                self._scenario(), self.server.url, on_progress=seen.append
            )
        self.assertEqual(len(caught), 1)
        self.assertIs(caught[0].category, DeprecationWarning)

        await session.run()

        # The callback takes only the record, not the session an event handler gets.
        self.assertEqual(
            [(p.event_name, p.status) for p in seen],
            [("hi", "turn"), ("llm_started", "matched"), ("llm_response", "matched")],
        )


class TestSessionTeardown(unittest.IsolatedAsyncioTestCase):
    async def test_stop_ends_the_bots_session(self):
        scenario = EvalScriptScenario(name="t", turns=[])
        _, server = await _run_against_fake_bot(lambda url: EvalScriptSession(scenario, url))

        cancels = [
            m
            for m in server.received
            if m.get("type") == "client-message" and m["data"]["t"] == EVAL_CANCEL_MESSAGE_TYPE
        ]
        self.assertEqual(len(cancels), 1)


class TestDeprecatedTeardownParams(unittest.TestCase):
    def test_asking_for_a_deprecated_field_warns(self):
        for field in ("stop_bot", "trigger_disconnect"):
            with self.subTest(field=field):
                with self.assertWarns(DeprecationWarning) as cm:
                    EvalSessionParams(**{field: True})
                    lineno = inspect.currentframe().f_lineno - 1
                self.assertIn(f"`EvalSessionParams.{field}`", str(cm.warning))
                self.assertEqual((cm.filename, cm.lineno), (__file__, lineno))

    def test_defaults_and_a_round_trip_do_not_warn(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            params = EvalSessionParams()
            EvalSessionParams.model_validate(params.model_dump())
        self.assertEqual(caught, [])


if __name__ == "__main__":
    unittest.main()


# ---------------------------------------------------------------------------
# A simulation end to end: the persona LLM in the pipeline talks to the fake bot.
# ---------------------------------------------------------------------------

from pipecat.evals.judge import JudgeVerdict, RunVerdicts  # noqa: E402
from pipecat.evals.scenario import EvalSimulationMetric, EvalSimulationScenario  # noqa: E402
from pipecat.evals.session import EvalSession, EvalSessionParams  # noqa: E402
from pipecat.evals.simulation_session import EvalSimulationSession  # noqa: E402
from pipecat.frames.frames import FunctionCallFromLLM  # noqa: E402


class _ScriptedPersonaLLM(LLMService):
    """A persona LLM that answers the bot's last message from a script.

    A script entry is the persona's reply text, or ``("end_call", arguments)``
    to call the tool the way a real model would.
    """

    def __init__(self, script: dict):
        super().__init__(settings=LLMSettings(model="scripted"))
        self._script = script
        self.seen: list[str] = []

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if not isinstance(frame, LLMContextFrame):
            await self.push_frame(frame, direction)
            return
        last = [
            m
            for m in frame.context.get_messages()
            if isinstance(m, dict) and m.get("role") == "user"
        ][-1]["content"]
        self.seen.append(last)
        reply = self._script[last]
        if isinstance(reply, tuple):
            _, arguments = reply
            await self.run_function_calls(
                [
                    FunctionCallFromLLM(
                        function_name="end_call",
                        tool_call_id="c1",
                        arguments=arguments,
                        context=frame.context,
                    )
                ]
            )
            return
        await self.push_frame(LLMFullResponseStartFrame())
        await self.push_frame(LLMTextFrame(text=reply))
        await self.push_frame(LLMFullResponseEndFrame())


class _YesJudge:
    def __init__(self):
        self.transcript: list[dict] = []
        self.criteria: list[str] = []
        self.run_criteria: dict[str, str] = {}

    async def close(self):
        pass

    def add_user_message(self, text):
        self.transcript.append({"role": "user", "content": text})

    def add_assistant_message(self, text):
        self.transcript.append({"role": "assistant", "content": text})

    def add_tool_call(self, text):
        self.transcript.append({"role": "tool", "content": text})

    async def evaluate_run(self, criteria, success):
        self.criteria.append(success)
        self.run_criteria = dict(criteria)
        turns = sum(1 for e in self.transcript if e["role"] == "assistant")
        yes = JudgeVerdict(verdict="yes", reason="", raw_response="")
        return RunVerdicts(goal=yes, turns={name: [yes] * turns for name in criteria})


class TestSimulationIntegration(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.server = _FakeRTVIServer(_free_port())
        await self.server.start()

    async def asyncTearDown(self):
        await self.server.stop()

    async def test_the_harness_answers_the_bots_client_calls_for_the_persona(self):
        self.server.greeting = _reply("Hello! How can I help?")
        self.server.on_text("What time is it here?", _client_call("call_1", "get_local_time", {}))
        # The bot settles the call with the client's answer, then reads it out.
        self.server.on_call_result = lambda msg: [
            _rtvi("llm-function-call-stopped", {"tool_call_id": "call_1", "cancelled": False}),
            *_reply(f"It's {msg['data']['result']['time']}."),
        ]
        persona = _ScriptedPersonaLLM(
            {
                "Hello! How can I help?": "What time is it here?",
                "It's 4:17.": ("end_call", {"success": True, "reason": "I got the time"}),
            }
        )
        simulation = EvalSimulationScenario(
            name="time",
            persona="A traveler.",
            goal="Find out the local time.",
            simulator={"service": "scripted"},
            success="the bot said it is 4:17",
            client_functions={"get_local_time": EvalClientFunction(result={"time": "4:17"})},
            max_turns=5,
            max_duration_s=10.0,
        )

        result = await EvalSimulationSession(
            simulation, self.server.url, persona_llm=persona, judge=_YesJudge()
        ).run()

        self.assertIsNone(result.error, result.debug_log)
        self.assertEqual(result.ended_by, "end_call")
        self.assertEqual(persona.seen, ["Hello! How can I help?", "It's 4:17."])
        answers = [
            m["data"] for m in self.server.received if m["type"] == "llm-function-call-result"
        ]
        self.assertEqual([a["result"] for a in answers], [{"time": "4:17"}])

    async def test_text_simulation_runs_to_end_call(self):
        self.server.greeting = [
            _rtvi("bot-llm-started"),
            _rtvi("bot-llm-text", {"text": "Hello! How can I help?"}),
            _rtvi("bot-llm-stopped"),
        ]
        self.server.on_text(
            "What is the capital of Germany?",
            _rtvi("bot-llm-started"),
            _rtvi("bot-llm-text", {"text": "The capital of Germany is Berlin."}),
            _rtvi("bot-llm-stopped"),
        )
        persona = _ScriptedPersonaLLM(
            {
                "Hello! How can I help?": "What is the capital of Germany?",
                "The capital of Germany is Berlin.": (
                    "end_call",
                    {"success": True, "reason": "I learned it"},
                ),
            }
        )
        simulation = EvalSimulationScenario(
            name="capital",
            persona="A curious traveler.",
            goal="Learn the capital of Germany.",
            simulator={"service": "scripted"},
            success="the bot named Berlin",
            metrics=[EvalSimulationMetric("politeness", "stayed polite")],
            max_turns=5,
            max_duration_s=10.0,
        )
        judge = _YesJudge()

        result = await EvalSimulationSession(
            simulation, self.server.url, persona_llm=persona, judge=judge
        ).run()

        self.assertIsNone(result.error, result.debug_log)
        self.assertIsNone(result.failure_kind)
        self.assertTrue(result.succeeded)
        self.assertEqual(result.ended_by, "end_call")
        self.assertEqual(result.end_call, {"success": True, "reason": "I learned it"})
        self.assertEqual(result.turns, 1)  # the question; end_call is not a turn
        # The persona's question went to the bot as one text turn, not spoken.
        sent = [m for m in self.server.received if m.get("type") == "send-text"]
        self.assertEqual([m["data"]["content"] for m in sent], ["What is the capital of Germany?"])
        self.assertFalse(sent[0]["data"]["options"]["audio_response"])
        # The judge saw the whole conversation, persona as the user.
        self.assertEqual(
            result.messages,
            [
                {"role": "assistant", "content": "Hello! How can I help?"},
                {"role": "user", "content": "What is the capital of Germany?"},
                {"role": "assistant", "content": "The capital of Germany is Berlin."},
            ],
        )
        self.assertEqual(judge.criteria, ["the bot named Berlin"])
        self.assertEqual(judge.run_criteria, {"politeness": "stayed polite"})
        # Two bot turns, the greeting and the answer, reached the judge.
        self.assertEqual(sum(1 for e in judge.transcript if e["role"] == "assistant"), 2)

    async def test_a_simulation_keeps_the_kind_of_the_failure_that_ended_it(self):
        def forbid(connection, request):
            return connection.respond(HTTPStatus.FORBIDDEN, "forbidden\n")

        simulation = EvalSimulationScenario(
            name="refused",
            persona="A caller.",
            goal="Book a table.",
            simulator={"service": "scripted"},
            success="the bot booked a table",
            max_turns=1,
            max_duration_s=5.0,
        )
        async with websockets.serve(lambda ws: None, "localhost", 0, process_request=forbid) as bot:
            result = await EvalSimulationSession(
                simulation,
                f"ws://localhost:{bot.sockets[0].getsockname()[1]}",
                persona_llm=_ScriptedPersonaLLM({}),
                judge=_YesJudge(),
            ).run()

        self.assertIn("HTTP 403", result.error or "")
        self.assertEqual(result.failure_kind, "connect_failed")

    async def test_a_harness_error_while_judging_fails_the_run(self):
        # The conversation is over; a service in the harness's pipeline fails
        # as the judge decides.
        class _FailingWhileJudging(_YesJudge):
            def __init__(self, failing: FrameProcessor):
                super().__init__()
                self.failing = failing

            async def evaluate_run(self, criteria, success):
                await self.failing.push_error("the caller voice failed")
                return await super().evaluate_run(criteria, success)

        self.server.greeting = [
            _rtvi("bot-llm-started"),
            _rtvi("bot-llm-text", {"text": "Hello!"}),
            _rtvi("bot-llm-stopped"),
        ]
        persona = _ScriptedPersonaLLM({"Hello!": ("end_call", {"success": True, "reason": "ok"})})
        simulation = EvalSimulationScenario(
            name="greeting",
            persona="A caller.",
            goal="Be greeted.",
            simulator={"service": "scripted"},
            success="the bot greeted the caller",
            max_turns=3,
            max_duration_s=10.0,
        )
        judge = _FailingWhileJudging(persona)
        session = EvalSimulationSession(
            simulation, self.server.url, persona_llm=persona, judge=judge
        )

        result = await session.run()

        self.assertFalse(result.succeeded)
        self.assertEqual(result.error, "the caller voice failed")
        self.assertEqual(result.failure_kind, "error")

    async def test_the_bot_hanging_up_ends_the_run(self):
        self.server.greeting = [
            _rtvi("bot-llm-started"),
            _rtvi("bot-llm-text", {"text": "How many in your party?"}),
            _rtvi("bot-llm-stopped"),
        ]
        self.server.on_text(
            "Two, please.",
            _rtvi("bot-llm-started"),
            _rtvi("bot-llm-text", {"text": "Booked. Goodbye!"}),
            _rtvi("bot-llm-stopped"),
        )
        self.server.close_after = "Two, please."
        persona = _ScriptedPersonaLLM(
            {"How many in your party?": "Two, please.", "Booked. Goodbye!": "Thanks!"}
        )
        simulation = EvalSimulationScenario(
            name="table",
            persona="A diner.",
            goal="Book a table for two.",
            simulator={"service": "scripted"},
            success="a table was booked",
            max_turns=5,
            max_duration_s=10.0,
        )

        result = await EvalSimulationSession(
            simulation, self.server.url, persona_llm=persona, judge=_YesJudge()
        ).run()

        self.assertIsNone(result.error, result.debug_log)
        self.assertEqual(result.ended_by, "bot")
        self.assertTrue(result.succeeded)


class TestAudioSupportCheck(unittest.IsolatedAsyncioTestCase):
    """An audio run checks the audio the bot's ``bot-ready`` reports its transport carries."""

    CALLER_AUDIO_OFF = {"audio_in": False, "audio_out": True}
    BOT_AUDIO_OFF = {"audio_in": True, "audio_out": False}
    BOTH_OFF = {"audio_in": False, "audio_out": False}
    BOTH_ON = {"audio_in": True, "audio_out": True}

    @staticmethod
    def _bot(capabilities: dict | None):
        """A bot that reports ``capabilities`` in ``bot-ready``, then greets."""

        async def bot(ws):
            async for raw in ws:
                if json.loads(raw).get("type") == "client-ready":
                    data = {"version": RTVI.PROTOCOL_VERSION}
                    if capabilities is not None:
                        data["capabilities"] = capabilities
                    await ws.send(_rtvi("bot-ready", data))
                    await ws.send(_rtvi("bot-llm-started"))
                    await ws.send(_rtvi("bot-llm-text", {"text": "Welcome!"}))
                    await ws.send(_rtvi("bot-llm-stopped"))

        return bot

    @staticmethod
    def _params(check: str | None) -> EvalSessionParams:
        if check is None:
            return EvalSessionParams()
        return EvalSessionParams(audio_support_check=check)

    @staticmethod
    def _voice() -> CachingTTSService:
        # The caller never speaks; the voice only makes the run send caller audio.
        return CachingTTSService(_FailingTTS(), cache_key="unused", use_cache=False)

    async def _run(
        self,
        capabilities: dict | None,
        *,
        user_audio: bool = True,
        bot_audio: bool = False,
        check: str | None = "when_advertised",
    ):
        """Run a scenario that expects the bot's greeting; return the result and how long it took."""
        scenario = EvalScriptScenario(
            name="greeting",
            bot_audio=bot_audio,
            user_audio=user_audio,
            turns=[
                EvalScriptTurn(
                    user=None, expect=[EvalExpectation(event="llm_response", within_ms=2000)]
                )
            ],
        )
        return await self._run_scenario(
            scenario, capabilities, check=check, user_tts=self._voice() if user_audio else None
        )

    async def _run_scenario(
        self,
        scenario: EvalScriptScenario,
        capabilities: dict | None,
        *,
        check: str | None = "when_advertised",
        user_tts: CachingTTSService | None = None,
    ):
        """Run ``scenario`` against a bot reporting ``capabilities``; return its result and time."""
        port = _free_port()
        async with websockets.serve(self._bot(capabilities), "localhost", port):
            started = time.monotonic()
            result = await EvalScriptSession.from_scenario(
                scenario, f"ws://localhost:{port}", params=self._params(check), user_tts=user_tts
            ).run()
            return result, time.monotonic() - started

    async def test_a_transport_off_for_audio_the_run_uses_is_refused_at_once(self):
        cases = [
            # (user_audio, bot_audio, what the bot reports, the settings the refusal names)
            (True, False, self.CALLER_AUDIO_OFF, ["audio_in_enabled"]),
            (False, True, self.BOTH_OFF, ["audio_out_enabled"]),
            (True, True, self.BOTH_OFF, ["audio_in_enabled", "audio_out_enabled"]),
        ]
        for user_audio, bot_audio, capabilities, named in cases:
            with self.subTest(user_audio=user_audio, bot_audio=bot_audio):
                result, elapsed = await self._run(
                    capabilities, user_audio=user_audio, bot_audio=bot_audio
                )

                self.assertLess(elapsed, 2)
                self.assertEqual([f.kind for f in result.failures], ["audio_unsupported"])
                failure = result.failures[0]
                self.assertEqual(failure.event_name, "<bot-ready>")
                for setting in ("audio_in_enabled", "audio_out_enabled"):
                    if setting in named:
                        self.assertIn(setting, failure.reason)
                    else:
                        self.assertNotIn(setting, failure.reason)
                self.assertEqual([t.status for t in result.turns], ["not_run"])

    async def test_a_run_goes_ahead_when_the_audio_it_uses_is_on_or_unreported(self):
        cases = [
            # (user_audio, bot_audio, what the bot reports)
            (True, False, self.BOTH_ON),
            (True, True, self.BOTH_ON),
            # Bots on Pipecat before 1.13 send bot-ready without capabilities.
            (True, True, None),
            # A direction the run doesn't use is off.
            (False, True, self.CALLER_AUDIO_OFF),
            (True, False, self.BOT_AUDIO_OFF),
            (False, False, self.BOTH_OFF),
        ]
        for user_audio, bot_audio, capabilities in cases:
            with self.subTest(user_audio=user_audio, bot_audio=bot_audio, reports=capabilities):
                result, _ = await self._run(
                    capabilities, user_audio=user_audio, bot_audio=bot_audio
                )

                self.assertTrue(result.passed, [str(f) for f in result.failures])

    async def test_a_turn_that_plays_a_file_sends_the_callers_audio(self):
        # The harness streams user audio only when audio output is enabled, so
        # a turn that plays a file must enable it even though the scenario
        # names no TTS; text turns do not.
        cases = [
            (EvalScriptTurn(user="hi", audio="hi.wav", expect=[]), ["audio_unsupported"]),
            (EvalScriptTurn(user="hi", expect=[]), []),
        ]
        for turn, failures in cases:
            with self.subTest(audio=turn.audio):
                scenario = EvalScriptScenario(
                    name="t", bot_audio=True, user_audio=turn.audio is not None, turns=[turn]
                )
                result, _ = await self._run_scenario(scenario, self.CALLER_AUDIO_OFF)

                self.assertEqual([f.kind for f in result.failures], failures)

    async def test_the_check_is_off_by_default(self):
        result, _ = await self._run(self.CALLER_AUDIO_OFF, check=None)

        self.assertTrue(result.passed, [str(f) for f in result.failures])

    async def test_a_refused_simulation_is_an_error_the_persona_never_answers(self):
        # The bot greets right after bot-ready, while the refused run is torn down.
        persona = _ScriptedPersonaLLM({"Welcome!": "A table for two, please."})
        simulation = EvalSimulationScenario(
            name="table",
            persona="A diner.",
            goal="Book a table for two.",
            simulator={"service": "scripted"},
            success="a table was booked",
            max_turns=5,
            max_duration_s=10.0,
        )
        port = _free_port()
        async with websockets.serve(self._bot(self.CALLER_AUDIO_OFF), "localhost", port):
            result = await EvalSimulationSession(
                simulation,
                f"ws://localhost:{port}",
                params=self._params("when_advertised"),
                persona_llm=persona,
                judge=_YesJudge(),
                user_tts=self._voice(),
            ).run()

        self.assertFalse(result.succeeded)
        self.assertIn("audio_in_enabled", result.error or "")
        self.assertEqual(result.failure_kind, "audio_unsupported")
        self.assertEqual(persona.seen, [])


class TestSessionFromScenario(unittest.TestCase):
    """``EvalSession.from_scenario`` builds the session of the scenario's kind."""

    def _script(self) -> EvalScriptScenario:
        return EvalScriptScenario(
            name="capital",
            bot_audio=False,
            turns=[EvalScriptTurn(user="hi", expect=[EvalExpectation(event="llm_started")])],
        )

    def _simulation(self) -> EvalSimulationScenario:
        return EvalSimulationScenario(
            name="capital",
            persona="A curious traveler.",
            goal="Learn the capital of Germany.",
            simulator={"service": "scripted"},
            success="the bot named Berlin",
            bot_audio=False,
        )

    def test_script_scenario_gets_a_script_session(self):
        session = EvalSession.from_scenario(self._script(), "ws://localhost:0")
        self.assertIsInstance(session, EvalScriptSession)

    def test_simulation_gets_a_simulation_session(self):
        session = EvalSession.from_scenario(
            self._simulation(),
            "ws://localhost:0",
            persona_llm=_ScriptedPersonaLLM({}),
            judge=_YesJudge(),
        )
        self.assertIsInstance(session, EvalSimulationSession)

    def test_params_reach_the_driver_and_the_client(self):
        with self.assertWarns(DeprecationWarning):
            params = EvalSessionParams(default_timeout_ms=300, trigger_disconnect=True)
        result, server = asyncio.run(
            _run_against_fake_bot(
                lambda url: EvalSession.from_scenario(self._script(), url, params=params)
            )
        )
        # The bot never answers, so the turn fails once the default timeout is up.
        self.assertIn("within 300ms", result.failures[0].reason)
        self.assertIn("trigger_disconnect=true", server.paths[0])

    def test_deprecated_knobs_fold_into_params(self):
        # A knob passed by its old name wins over the params field of the same
        # name, and the others keep the params object's values.
        params = EvalSessionParams(default_timeout_ms=5000, function_call_report_level="full")
        for build in (EvalSession.from_scenario, EvalScriptSession.from_scenario):
            with self.subTest(build=build.__qualname__):
                caught = []

                def knobs(url, build=build, caught=caught):
                    with warnings.catch_warnings(record=True) as warned:
                        warnings.simplefilter("always")
                        session = build(
                            self._script(), url, params=params, stop_bot=True, default_timeout_ms=50
                        )
                    caught.extend(warned)
                    return session

                result, server = asyncio.run(_run_against_fake_bot(knobs))
                self.assertEqual([w.category for w in caught], [DeprecationWarning])
                self.assertIn("(default_timeout_ms=..., stop_bot=...)", str(caught[0].message))
                # The bot never answers, so the turn fails once the default timeout is up.
                self.assertIn("within 50ms", result.failures[0].reason)
                self.assertEqual(_configured(server)["function_call_report_level"], {"*": "full"})

    def test_deprecated_progress_callback_reaches_a_script_session(self):
        seen = []
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            session = EvalSession.from_scenario(
                self._script(), "ws://localhost:0", on_progress=seen.append
            )
        self.assertEqual([w.category for w in caught], [DeprecationWarning])
        self.assertIsInstance(session, EvalScriptSession)
        with self.assertRaises(ValueError):
            EvalSession.from_scenario(
                self._simulation(),
                "ws://localhost:0",
                persona_llm=_ScriptedPersonaLLM({}),
                judge=_YesJudge(),
                on_progress=seen.append,
            )

    def test_persona_llm_is_rejected_for_a_script(self):
        with self.assertRaises(ValueError):
            EvalSession.from_scenario(
                self._script(), "ws://localhost:0", persona_llm=_ScriptedPersonaLLM({})
            )

    def test_other_objects_are_rejected(self):
        with self.assertRaises(TypeError):
            EvalSession.from_scenario({"name": "x"}, "ws://localhost:0")  # type: ignore[arg-type]


def _metrics(**kinds) -> dict:
    return {"type": "metrics", "data": kinds}


class TestMetricsEvent(unittest.IsolatedAsyncioTestCase):
    """The bot's metrics reach the harness as sent, kept apart from its other events."""

    def test_a_metrics_message_becomes_an_event_with_its_data(self):
        data = {"ttfb": [{"processor": "DeepgramSTTService#0", "value": 0.31}]}
        message = _bot_message("metrics", data)
        self.assertEqual(
            _stream().rtvi_message_to_event(message), {"type": "metrics", "data": data}
        )

    async def test_metrics_are_recorded_apart_from_the_events_seen(self):
        s = _stream()
        await s.append({"type": "llm_started"})
        await s.append(_metrics(ttfb=[{"processor": "LLM#0", "value": 0.2}]))
        self.assertEqual([e["type"] for e in s.events_seen], ["llm_started"])
        self.assertEqual([e["type"] for e in s.metrics], ["metrics"])
        self.assertIn("at", s.metrics[0])

    async def test_the_result_carries_every_report_with_its_time(self):
        async def on_progress(_):
            pass

        stream = _stream()
        driver = EvalScriptDriver(
            scenario=EvalScriptScenario(name="t", turns=[]),
            default_timeout_ms=5000,
            client=None,  # type: ignore[arg-type]
            stream=stream,
            judge=None,
            trace=EvalTrace(),
            progress=on_progress,
        )
        data = {"ttfb": [{"processor": "STT#0", "value": 0.3}]}
        await stream.append({"type": "metrics", "data": data, "at": 1.5})
        result = driver.result(failures=[], duration_ms=0, events_seen=[], debug_log=[])
        self.assertEqual(result.bot_metrics, [{"at": 1.5, "data": data}])

    async def test_an_expectation_takes_the_report_holding_its_metric(self):
        m, stream = _matcher()
        await stream.append(_metrics(processing=[{"processor": "STT#0", "value": 0.01}]))
        await stream.append(_metrics(ttfb=[{"processor": "LLM#0", "value": 0.4}]))
        await stream.append(
            _metrics(
                ttfb=[{"processor": "DeepgramSTTService#0", "value": 0.31}],
                processing=[{"processor": "DeepgramSTTService#0", "value": 0.02}],
            )
        )
        expectation = EvalExpectation(event="metrics", metric="ttfb", processor="STT")
        failure = await m.match(expectation, time.monotonic(), 1000, 0, 0)
        self.assertIsNone(failure)
        self.assertEqual(
            json.loads(m.last_match_text),
            {"ttfb": [{"processor": "DeepgramSTTService#0", "value": 0.31}]},
        )

    async def test_the_zero_reported_at_start_is_not_a_measurement(self):
        m, stream = _matcher()
        await stream.append(_metrics(ttfb=[{"processor": "STT#0", "value": 0.0}]))
        expectation = EvalExpectation(event="metrics", metric="ttfb")
        with self.assertRaises(TimeoutError):
            await m.match(expectation, time.monotonic(), 50, 0, 0)

    async def test_a_bare_expectation_takes_any_report(self):
        m, stream = _matcher()
        await stream.append(_metrics(tokens=[{"prompt_tokens": 12, "completion_tokens": 3}]))
        failure = await m.match(EvalExpectation(event="metrics"), time.monotonic(), 1000, 0, 0)
        self.assertIsNone(failure)

    async def test_a_report_from_earlier_in_the_turn_is_found_from_turn_start(self):
        m, stream = _matcher()
        m.reset_turn()
        await stream.append(_metrics(ttfb=[{"processor": "STT#0", "value": 0.3}]))
        await stream.append({"type": "user_transcription", "transcript": "hello"})
        first = EvalExpectation(event="user_transcription")
        self.assertIsNone(await m.match(first, time.monotonic(), 1000, 0, 0))
        looking_back = EvalExpectation(event="metrics", metric="ttfb", check_from="turn_start")
        self.assertIsNone(await m.match(looking_back, time.monotonic(), 1000, 0, 1))


class TestFlowNodeEvent(unittest.IsolatedAsyncioTestCase):
    """The bot's flow entering a node is an event named by the node."""

    @staticmethod
    def _message(data) -> dict:
        return _bot_message("flow-node-entered", data)

    def test_a_node_entered_becomes_an_event_with_its_data_and_the_node_as_text(self):
        data = {"node": "verify.ask", "previous_node": "start", "parent": "verify"}
        self.assertEqual(
            _stream().rtvi_message_to_event(self._message(data)),
            {"type": "flow_node", "data": data, "text": "verify.ask"},
        )

    async def test_an_expectation_matches_the_node(self):
        m, stream = _matcher()
        await stream.append(stream.rtvi_message_to_event(self._message({"node": "verify.ask"})))
        expectation = EvalExpectation(event="flow_node", text_matches=["^verify[.]"])
        self.assertIsNone(await m.match(expectation, time.monotonic(), 1000, 0, 0))
        self.assertEqual(m.last_match_text, "verify.ask")


class TestServerMessageEvent(unittest.IsolatedAsyncioTestCase):
    """A message of the bot's own making is an event a scenario can read."""

    @staticmethod
    def _message(data) -> dict:
        return _bot_message("server-message", data)

    def test_a_server_message_becomes_an_event_with_its_data_and_its_text(self):
        data = {"done": True, "transcript": "héllo"}
        self.assertEqual(
            _stream().rtvi_message_to_event(self._message(data)),
            {
                "type": "server_message",
                "data": data,
                "text": '{"done": true, "transcript": "héllo"}',
            },
        )

    def test_string_data_is_its_own_text(self):
        event = _stream().rtvi_message_to_event(self._message("finished"))
        self.assertEqual((event["data"], event["text"]), ("finished", "finished"))

    async def test_an_expectation_reads_the_data_and_records_it(self):
        m, stream = _matcher()
        data = {"kind": "result", "ttfb": 0.31}
        await stream.append(stream.rtvi_message_to_event(self._message(data)))
        expectation = EvalExpectation(event="server_message", text_contains='"kind": "result"')
        self.assertIsNone(await m.match(expectation, time.monotonic(), 1000, 0, 0))
        self.assertEqual(json.loads(m.last_match_text), data)

    async def test_a_content_check_judges_the_next_message(self):
        # As for any event: the next one of the type is the one checked.
        m, stream = _matcher()
        await stream.append(stream.rtvi_message_to_event(self._message({"kind": "progress"})))
        expectation = EvalExpectation(event="server_message", text_contains='"kind": "result"')
        failure = await m.match(expectation, time.monotonic(), 1000, 0, 0)
        self.assertIsNotNone(failure)
        self.assertEqual(failure.kind, "text_mismatch")


class TestBotImageEvent(unittest.TestCase):
    """An image the bot reports becomes an ``image`` event."""

    def test_bot_image_becomes_image(self):
        message = {
            "label": RTVI.MESSAGE_LABEL,
            "type": "eval-bot-image",
            "data": {"width": 64, "height": 32, "format": "RGB"},
        }
        self.assertEqual(
            _stream().rtvi_message_to_event(message),
            {"type": "image", "width": 64, "height": 32, "format": "RGB"},
        )


class TestCheckFrom(unittest.IsolatedAsyncioTestCase):
    """Expectations match in order unless one says ``check_from: turn_start``."""

    async def _append(self, stream: EvalEventStream, *events: dict) -> None:
        for event in events:
            await stream.append(event)

    async def _match(self, m: ExpectationMatcher, exp_idx: int, **fields) -> str | None:
        """Match one expectation; ``None`` on success, else the failure's reason."""
        failure = await m.match(
            EvalExpectation(**fields), time.monotonic(), 500, turn_idx=0, exp_idx=exp_idx
        )
        return None if failure is None else failure.reason

    async def test_an_ordered_expectation_passes_over_an_earlier_reply(self):
        """The default: a reply that came before the call is not the reply after it."""
        m, stream = _matcher()
        await self._append(
            stream,
            {"type": "llm_response", "text": "Why did the duck cross?"},
            {"type": "function_call", "name": "delegate", "args": {}},
            {"type": "llm_response", "text": "I'll let you know."},
        )
        self.assertIsNone(
            await self._match(
                m, 0, event="function_call", calls=[EvalFunctionCall(name="delegate")]
            )
        )
        reason = await self._match(m, 1, event="llm_response", text_contains="duck")
        self.assertIn("duck", reason or "")

    async def test_a_flagged_expectation_claims_the_earlier_reply(self):
        m, stream = _matcher()
        await self._append(
            stream,
            {"type": "llm_response", "text": "Why did the duck cross?"},
            {"type": "function_call", "name": "delegate", "args": {}},
            {"type": "llm_response", "text": "I'll let you know."},
        )
        self.assertIsNone(
            await self._match(
                m, 0, event="function_call", calls=[EvalFunctionCall(name="delegate")]
            )
        )
        self.assertIsNone(
            await self._match(
                m, 1, event="llm_response", text_contains="duck", check_from="turn_start"
            )
        )
        self.assertIn("duck", m.last_match_text)

    async def test_the_expectations_after_a_flagged_one_are_still_ordered_after_it(self):
        """The handoff shape: call and first reply in either order, second reply after both."""
        m, stream = _matcher()
        await self._append(
            stream,
            {"type": "llm_response", "text": "Transferring you now."},
            {"type": "function_call", "name": "transfer_to_agent", "args": {}},
            {"type": "llm_response", "text": "The Rocket Boots do 500 mph."},
        )
        self.assertIsNone(
            await self._match(
                m, 0, event="function_call", calls=[EvalFunctionCall(name="transfer_to_agent")]
            )
        )
        self.assertIsNone(
            await self._match(
                m,
                1,
                event="llm_response",
                text_contains="Transferring",
                check_from="turn_start",
            )
        )
        self.assertIsNone(await self._match(m, 2, event="llm_response", text_contains="Boots"))
        # Nothing new after the second reply.
        self.assertIsNone(await self._match(m, 3, event="llm_response", absent=True, within_ms=100))

    async def test_a_flagged_call_is_found_from_before_the_reply_it_follows(self):
        """A backend's call lands while the turn waits on the reply listed before it."""
        m, stream = _matcher()
        await self._append(
            stream,
            {"type": "function_call", "name": "delegate", "args": {}},
            {
                "type": "function_call_stopped",
                "name": "run_integration_tests",
                "args": {"tool_call_id": "t1", "cancelled": True},
            },
            {"type": "llm_response", "text": "Okay, I've stopped the tests."},
        )
        self.assertIsNone(
            await self._match(
                m, 0, event="function_call", calls=[EvalFunctionCall(name="delegate")]
            )
        )
        self.assertIsNone(await self._match(m, 1, event="llm_response", text_contains="stopped"))
        self.assertIsNone(
            await self._match(
                m,
                2,
                event="function_call_stopped",
                calls=[EvalFunctionCall(name="run_integration_tests", args={"cancelled": True})],
                check_from="turn_start",
            )
        )

    async def test_a_flagged_expectation_looks_back_no_further_than_its_turn(self):
        m, stream = _matcher()
        await self._append(stream, {"type": "function_call", "name": "check_ci_status", "args": {}})
        await stream.next_event("function_call", time.monotonic() + 1)  # the previous turn's
        m.reset_turn()
        reason = await self._match(
            m,
            0,
            event="function_call",
            calls=[EvalFunctionCall(name="check_ci_status")],
            check_from="turn_start",
        )
        self.assertIn("'check_ci_status' not seen", reason or "")

    async def test_a_call_claimed_by_one_expectation_is_not_matched_again(self):
        m, stream = _matcher()
        await self._append(stream, {"type": "function_call", "name": "delegate", "args": {}})
        self.assertIsNone(
            await self._match(
                m, 0, event="function_call", calls=[EvalFunctionCall(name="delegate")]
            )
        )
        reason = await self._match(
            m,
            1,
            event="function_call",
            calls=[EvalFunctionCall(name="delegate")],
            check_from="turn_start",
        )
        self.assertIn("'delegate' not seen", reason or "")


class TestScriptConversationCapture(unittest.IsolatedAsyncioTestCase):
    """A scripted run can export its conversation in the simulation conversation format."""

    @staticmethod
    def _driver(
        turns: list[EvalScriptTurn],
        replies: dict[str, list[dict]],
        *,
        bot_audio: bool = False,
        timeout_ms: int = 5000,
    ) -> EvalScriptDriver:
        async def on_progress(_):
            pass

        stream = _stream(bot_audio=bot_audio)
        return EvalScriptDriver(
            scenario=EvalScriptScenario(name="t", turns=turns, bot_audio=bot_audio),
            default_timeout_ms=timeout_ms,
            client=_RepliesClient(stream, replies),  # type: ignore[arg-type]
            stream=stream,
            judge=None,
            trace=EvalTrace(),
            progress=on_progress,
            capture_conversation=True,
        )

    @staticmethod
    def _result(driver: EvalScriptDriver, failures: list):
        return driver.result(
            failures=failures,
            duration_ms=1,
            events_seen=driver._stream.events_seen,
            debug_log=[],
        )

    async def test_capture_includes_user_reply_and_function_arguments(self):
        turn = EvalScriptTurn(
            user="Book a table for four.",
            expect=[EvalExpectation(event="function_call", within_ms=1000)],
        )
        replies = {
            "Book a table for four.": [
                {"type": "function_call", "name": "book_table", "args": {"party_size": 4}},
                {
                    "type": "function_call_stopped",
                    "name": "book_table",
                    "args": {"tool_call_id": "call-1", "cancelled": False},
                },
                {"type": "llm_response", "text": "Your table for four is booked."},
            ]
        }
        driver = self._driver([turn], replies)

        failures = await driver.run()
        result = self._result(driver, failures)

        self.assertEqual(failures, [])
        self.assertEqual(
            result.conversation,
            [
                {"role": "user", "content": "Book a table for four."},
                {
                    "role": "tool_call",
                    "name": "book_table",
                    "arguments": {"party_size": 4},
                    "cancelled": False,
                },
                {"role": "assistant", "content": "Your table for four is booked."},
            ],
        )

    async def test_capture_keeps_the_greeting_before_the_first_user_turn(self):
        turn = EvalScriptTurn(user="Hello", expect=[])
        driver = self._driver(
            [turn], {"Hello": [{"type": "llm_response", "text": "What can I do for you?"}]}
        )
        await driver._stream.append({"type": "llm_response", "text": "Hi, how can I help?"})

        failures = await driver.run()
        result = self._result(driver, failures)

        self.assertEqual(
            result.conversation,
            [
                {"role": "assistant", "content": "Hi, how can I help?"},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "What can I do for you?"},
            ],
        )

    async def test_audio_capture_uses_the_bot_transcription(self):
        turn = EvalScriptTurn(user="Hello", expect=[])
        driver = self._driver(
            [turn],
            {"Hello": [{"type": "response", "text": "Hi there."}]},
            bot_audio=True,
        )

        failures = await driver.run()
        result = self._result(driver, failures)

        self.assertEqual(
            result.conversation,
            [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there."},
            ],
        )

    async def test_capture_waits_for_a_final_reply_that_arrives_after_the_turn(self):
        class DelayedRepliesClient:
            has_user_tts = False

            def __init__(self, stream: EvalEventStream):
                self._stream = stream

            async def send_text(self, text: str):
                async def reply_later():
                    await asyncio.sleep(0.05)
                    await self._stream.append({"type": "llm_response", "text": "Done."})

                asyncio.create_task(reply_later())

        async def on_progress(_):
            pass

        turn = EvalScriptTurn(user="Finish", expect=[])
        stream = _stream()
        driver = EvalScriptDriver(
            scenario=EvalScriptScenario(name="t", turns=[turn]),
            default_timeout_ms=1000,
            client=DelayedRepliesClient(stream),  # type: ignore[arg-type]
            stream=stream,
            judge=None,
            trace=EvalTrace(),
            progress=on_progress,
            capture_conversation=True,
        )

        failures = await driver.run()
        result = self._result(driver, failures)

        self.assertEqual(
            result.conversation,
            [
                {"role": "user", "content": "Finish"},
                {"role": "assistant", "content": "Done."},
            ],
        )

    async def test_capture_is_empty_when_the_final_reply_never_arrives(self):
        turn = EvalScriptTurn(user="Hello", expect=[])
        driver = self._driver([turn], {}, timeout_ms=30)

        started = time.monotonic()
        failures = await driver.run()
        result = self._result(driver, failures)

        self.assertLess(time.monotonic() - started, 1)
        self.assertEqual(result.conversation, [])

    async def test_cancelled_function_call_is_marked_cancelled(self):
        turn = EvalScriptTurn(user="Stop that", expect=[])
        driver = self._driver(
            [turn],
            {
                "Stop that": [
                    {"type": "function_call", "name": "transfer_call", "args": {"to": "support"}},
                    {
                        "type": "function_call_stopped",
                        "name": "transfer_call",
                        "args": {"tool_call_id": "call-1", "cancelled": True},
                    },
                    {"type": "llm_response", "text": "I stopped the transfer."},
                ]
            },
        )

        failures = await driver.run()
        result = self._result(driver, failures)

        self.assertTrue(result.conversation[1]["cancelled"])


class TestScriptConversationCaptureConfig(unittest.TestCase):
    """Capture asks the bot for arguments-level function-call reports."""

    def test_capture_raises_the_report_level_to_arguments(self):
        scenario = EvalScriptScenario(name="t", turns=[EvalScriptTurn(user="hi")])
        session = EvalScriptSession(
            scenario,
            "ws://localhost:7860/ws",
            params=EvalSessionParams(capture_conversation=True),
        )

        self.assertEqual(session._client._params.report_level, "arguments")

    def test_capture_preserves_an_explicit_full_report_level(self):
        scenario = EvalScriptScenario(name="t", turns=[EvalScriptTurn(user="hi")])
        session = EvalScriptSession(
            scenario,
            "ws://localhost:7860/ws",
            params=EvalSessionParams(capture_conversation=True, function_call_report_level="full"),
        )

        self.assertEqual(session._client._params.report_level, "full")

    def test_a_scenario_requiring_full_reports_keeps_full(self):
        turn = EvalScriptTurn(
            user="hi",
            expect=[
                EvalExpectation(
                    event="function_call",
                    calls=[EvalFunctionCall(name="book", args={"party_size": 4})],
                )
            ],
        )
        scenario = EvalScriptScenario(name="t", turns=[turn])
        session = EvalScriptSession(
            scenario,
            "ws://localhost:7860/ws",
            params=EvalSessionParams(capture_conversation=True),
        )

        self.assertEqual(session._client._params.report_level, "full")
