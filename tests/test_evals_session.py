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
from collections import deque
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import websockets

import pipecat.processors.frameworks.rtvi.models as RTVI
from pipecat.evals.audio import load_user_audio
from pipecat.evals.client import (
    HARNESS_ERROR_EVENT,
    EvalClient,
    _BotFrameSink,
    _BotSegmentTranscribedFrame,
    _BotSegmentTranscriptionFrame,
    _BotSpeechGate,
    _PersonaTurnRelay,
    _tag_bot_segments,
)
from pipecat.evals.events import EvalBotEndedError, EvalEventStream, EvalHarnessError
from pipecat.evals.matcher import ExpectationMatcher
from pipecat.evals.persona import EvalPersona
from pipecat.evals.results import EvalTrace
from pipecat.evals.scenario import (
    EvalExpectation,
    EvalFunctionCall,
    EvalScriptScenario,
    EvalScriptTurn,
    EvalSendAfter,
)
from pipecat.evals.script_driver import EvalScriptDriver
from pipecat.evals.script_session import EvalScriptSession
from pipecat.evals.tts import CachingTTSService
from pipecat.expressive.perception import PerceptionSignal
from pipecat.frames.frames import (
    ErrorFrame,
    FunctionCallInProgressFrame,
    InputTransportMessageFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    OutputTransportMessageUrgentFrame,
    TextType,
    TranscriptionFrame,
    TranscriptionSpeaker,
    TTSSpeakFrame,
    TTSTextFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMUserAggregator,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.ai_service import AIService
from pipecat.services.stt_service import SegmentedSTTService, STTService
from pipecat.services.tts_service import TTSService
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transcriptions.language import Language
from pipecat.turns.user_stop import (
    LLMTurnCompletionUserTurnStopStrategy,
    SpeechTimeoutUserTurnStopStrategy,
)
from pipecat.turns.user_turn_strategies import FilterIncompleteUserTurnStrategies
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup


def _rtvi(msg_type: str, data: dict | None = None) -> str:
    return json.dumps({"label": RTVI.MESSAGE_LABEL, "type": msg_type, "data": data})


def _session(bot_audio: bool = False) -> EvalScriptSession:
    return EvalScriptSession(
        EvalScriptScenario(name="t", turns=[], bot_audio=bot_audio), "ws://localhost:0"
    )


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


def _matcher(judge=None, bot_audio: bool = False) -> ExpectationMatcher:
    return ExpectationMatcher(stream=_stream(bot_audio), judge=judge, trace=EvalTrace())


def _client(
    scenario: EvalScriptScenario | None = None,
    bot_audio: bool = False,
    bot_url: str = "ws://localhost:0",
) -> EvalClient:
    scenario = scenario or EvalScriptScenario(name="t", turns=[], bot_audio=bot_audio)
    return EvalScriptSession(scenario, bot_url)._client


def _capture_injected(client: EvalClient) -> list:
    """Stand in for the client's sink, collecting the user-turn frames it is handed."""
    injected: list = []

    class _FakeSink:
        async def inject(self, frame):
            injected.append(frame)

    client._sink = _FakeSink()
    return injected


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
        s._text_buffer = ["greeting"]
        s._queue.put_nowait({"type": "user_transcription", "transcript": "hi"})
        msg = _bot_message("user-started-speaking")
        self.assertEqual(s.rtvi_message_to_event(msg), {"type": "user_started_speaking"})
        self.assertEqual(s._text_buffer, [])
        self.assertIsNone(
            s.rtvi_message_to_event(_bot_message("bot-llm-text", {"text": " and welcome"}))
        )
        self.assertIsNone(s.rtvi_message_to_event(_bot_message("bot-llm-stopped")))
        self.assertEqual(s._queue.get_nowait(), {"type": "user_transcription", "transcript": "hi"})
        self.assertTrue(s._queue.empty())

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
    """Returns queued verdicts without calling a real LLM.

    Each verdict is a string, or a ``(verdict, confidence)`` pair.
    """

    def __init__(self, verdicts: list[str | tuple[str, float]]):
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
        v, confidence = v if isinstance(v, tuple) else (v, None)
        return JudgeVerdict(verdict=v, reason=f"({v})", raw_response="", confidence=confidence)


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
        stream._interrupted()
        self.assertFalse(stream.bot_speaking)


class TestSendWaitsForTheBot(unittest.IsolatedAsyncioTestCase):
    """A turn is not sent over a speaking bot."""

    async def test_the_send_waits_until_the_bot_stops_speaking(self):
        session = _session()
        driver, stream = session._driver, session._stream
        stream.rtvi_message_to_event(_bot_message("bot-started-speaking"))

        async def stop_soon():
            await asyncio.sleep(0.15)
            stream.rtvi_message_to_event(_bot_message("bot-stopped-speaking"))

        task = asyncio.create_task(stop_soon())
        started = asyncio.get_running_loop().time()
        await driver._await_bot_quiet()
        await task
        self.assertGreaterEqual(asyncio.get_running_loop().time() - started, 0.15)

    async def test_the_send_waits_until_the_bot_speech_is_transcribed(self):
        session = _session(bot_audio=True)
        driver, stream = session._driver, session._stream
        # The bot is quiet, but the last segment of what it said is still with the STT.
        stream.bot_segment_ended()

        async def transcribe_soon():
            await asyncio.sleep(0.15)
            stream.bot_segment_transcribed()

        task = asyncio.create_task(transcribe_soon())
        started = asyncio.get_running_loop().time()
        await driver._await_bot_quiet()
        await task
        self.assertGreaterEqual(asyncio.get_running_loop().time() - started, 0.15)

    async def test_an_observing_turn_lets_the_previous_reply_end_first(self):
        # The bot is still speaking turn 1's reply when turn 2, which only
        # listens for the bot's next move, begins: the rest of that reply,
        # however late its transcription lands, is not turn 2's response.
        session = _session(bot_audio=True)
        driver, stream = session._driver, session._stream
        stream.rtvi_message_to_event(_bot_message("bot-started-speaking"))
        await stream.append({"type": "response", "text": "Spring in Japan is gorgeous."})

        async def finish_reply():
            await asyncio.sleep(0.1)
            stream.rtvi_message_to_event(_bot_message("bot-stopped-speaking"))

        task = asyncio.create_task(finish_reply())
        await driver._await_previous_reply()
        await task
        # The queued tail is gone, and one transcribed after the wait is stale.
        with self.assertRaises(TimeoutError):
            await stream.next_event("response", time.monotonic() + 0.05)
        await stream.bot_turn_stopped("Do you have cities in mind?")
        with self.assertRaises(TimeoutError):
            await stream.next_event("response", time.monotonic() + 0.05)

    async def test_an_observing_turn_takes_the_bots_next_speech_without_its_llm(self):
        # Once the previous reply is over, what the bot says next is the
        # observing turn's, even when its LLM did not produce it.
        session = _session(bot_audio=True)
        driver, stream = session._driver, session._stream
        stream.rtvi_message_to_event(_bot_message("bot-started-speaking"))

        async def finish_reply():
            await asyncio.sleep(0.1)
            stream.rtvi_message_to_event(_bot_message("bot-stopped-speaking"))

        task = asyncio.create_task(finish_reply())
        await driver._await_previous_reply()
        await task
        stream.rtvi_message_to_event(_bot_message("bot-started-speaking"))
        await stream.bot_turn_stopped("Are you still there?")
        event = await stream.next_event("response", time.monotonic() + 0.05)
        self.assertEqual(event["text"], "Are you still there?")

    async def test_an_observing_turn_lets_the_previous_reply_finish_transcribing(self):
        # The bot has finished turn 1's reply when turn 2, which only listens
        # for the bot's next move, begins, but the reply's last sentence is
        # still being transcribed: it is not turn 2's response.
        session = _session(bot_audio=True)
        driver, stream = session._driver, session._stream
        stream.bot_turn_started()
        stream.bot_segment_ended()

        async def transcribe_soon():
            await asyncio.sleep(0.1)
            stream.bot_segment_transcribed()
            await stream.bot_turn_stopped("Spring in Japan is gorgeous.")

        task = asyncio.create_task(transcribe_soon())
        await driver._await_previous_reply()
        await task
        with self.assertRaises(TimeoutError):
            await stream.next_event("response", time.monotonic() + 0.05)

    async def test_a_quiet_bot_holds_nothing_up(self):
        session = _session()
        started = asyncio.get_running_loop().time()
        await session._driver._await_bot_quiet()
        self.assertLess(asyncio.get_running_loop().time() - started, 0.05)


class TestJudgeNoIsProvisional(unittest.IsolatedAsyncioTestCase):
    """A judge's "no" fails the reply only once the reply is over."""

    def setUp(self):
        self.exp = EvalExpectation(event="response", eval="gives the weather")

    async def _match(self, s: ExpectationMatcher, budget_ms: int = 5000):
        return await s.match(self.exp, time.monotonic(), budget_ms, 0, 0)

    async def test_a_no_while_the_bot_speaks_waits_for_the_rest(self):
        judge = _FakeJudge(["no", "yes"])
        s = _matcher(judge, bot_audio=True)
        s._stream.rtvi_message_to_event(_bot_message("bot-started-speaking"))
        await s._stream.append({"type": "response", "text": "Sure. Why don't skeletons fight?"})

        async def rest():
            await asyncio.sleep(0.1)
            await s._stream.append({"type": "response", "text": "The weather is 75 degrees."})

        task = asyncio.create_task(rest())
        self.assertIsNone(await self._match(s))
        await task
        self.assertEqual(judge.calls, ["gives the weather"] * 2)

    async def test_a_no_after_the_bot_stopped_waits_out_the_transcription(self):
        judge = _FakeJudge(["no", "yes"])
        s = _matcher(judge, bot_audio=True)
        await s._stream.append({"type": "response", "text": "Transferring you now."})

        async def late_sentence():
            await asyncio.sleep(0.1)
            await s._stream.append({"type": "response", "text": "The boots cost $299."})

        task = asyncio.create_task(late_sentence())
        self.assertIsNone(await self._match(s))
        await task

    async def test_a_no_on_a_finished_reply_fails(self):
        from pipecat.evals import matcher as matcher_module

        judge = _FakeJudge(["no"])
        s = _matcher(judge, bot_audio=True)
        await s._stream.append({"type": "response", "text": "I like turtles."})
        with patch.object(matcher_module, "JUDGE_NO_GRACE_S", 0.1):
            failure = await self._match(s)
        assert failure is not None
        self.assertEqual(failure.kind, "judge_no")

    async def test_a_failed_judge_call_is_no_verdict_at_once(self):
        # A provider out of credits, say: nothing was decided about the reply.
        judge = _FakeJudge(["none"])
        s = _matcher(judge, bot_audio=True)
        await s._stream.append({"type": "response", "text": "I like turtles."})
        failure = await self._match(s)
        assert failure is not None
        self.assertEqual(failure.kind, "judge_no_verdict")
        self.assertIn("judge said none: (none)", failure.reason)

    async def test_a_failed_judge_call_on_a_single_event_is_no_verdict(self):
        judge = _FakeJudge(["none"])
        s = _matcher(judge)
        await s._stream.append({"type": "user_transcription", "text": "hello"})
        exp = EvalExpectation(event="user_transcription", eval="says hello")
        failure = await s.match(exp, time.monotonic(), 1000, 0, 0)
        assert failure is not None
        self.assertEqual(failure.kind, "judge_no_verdict")
        self.assertIn("judge said none — (none)", failure.reason)


class TestBotTurnStrategies(unittest.TestCase):
    """A persona's LLM also judges whether the bot finished; a scripted run's turns are smart turn's."""

    def test_a_simulation_waits_for_the_persona_to_judge_the_bot_done(self):
        # Smart turn hears a finished turn at the end of each sentence the bot's
        # TTS speaks; the turn ends once the persona's LLM marks it complete.
        aggregator = _client(bot_audio=True)._bot_turn_aggregator(LLMContext(), persona=True)
        self.assertIsInstance(
            aggregator._params.user_turn_strategies, FilterIncompleteUserTurnStrategies
        )

    def test_a_scripted_run_keeps_the_default_strategies(self):
        aggregator = _client(bot_audio=True)._bot_turn_aggregator(LLMContext(), persona=False)
        self.assertIsNone(aggregator._params.user_turn_strategies)


class TestClosingBotTurn(unittest.IsolatedAsyncioTestCase):
    """The bot's turn after the persona hangs up ends once the bot stopped speaking."""

    async def test_the_closing_turn_ends_when_the_bot_stopped_speaking(self):
        turns = await self._closing_turns(
            [
                _bot_report("bot-started-speaking"),
                VADUserStartedSpeakingFrame(),
                TranscriptionFrame(text="Goodbye!", user_id="bot", timestamp="t"),
                VADUserStoppedSpeakingFrame(),
                _bot_report("bot-stopped-speaking"),
            ]
        )
        # The completion gate ended the turn, not the stop timeout or the EndFrame.
        self.assertEqual(len(turns), 1)
        self.assertIsInstance(turns[0][0], LLMTurnCompletionUserTurnStopStrategy)

    async def test_a_pause_between_sentences_does_not_end_the_closing_turn(self):
        turns = await self._closing_turns(
            [
                _bot_report("bot-started-speaking"),
                VADUserStartedSpeakingFrame(),
                TranscriptionFrame(
                    text="Your table for two is booked.", user_id="bot", timestamp="t"
                ),
                VADUserStoppedSpeakingFrame(),
                # Past the speech timeout, with the bot still speaking.
                SleepFrame(sleep=0.3),
                VADUserStartedSpeakingFrame(),
                TranscriptionFrame(text="See you Friday at seven.", user_id="bot", timestamp="t"),
                VADUserStoppedSpeakingFrame(),
                SleepFrame(sleep=0.3),
                _bot_report("bot-stopped-speaking"),
            ]
        )
        self.assertEqual(len(turns), 1)
        strategy, text = turns[0]
        self.assertIsInstance(strategy, LLMTurnCompletionUserTurnStopStrategy)
        self.assertEqual(text, "Your table for two is booked. See you Friday at seven.")

    async def _closing_turns(self, frames_to_send: list) -> list:
        """The strategy and text of each turn the aggregator ends after the persona hung up."""
        persona = _persona()
        persona.hang_up()
        # A speech timeout stands in for smart turn, hearing an end at every sentence.
        strategies = FilterIncompleteUserTurnStrategies(
            stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=0.1)]
        )
        aggregator = LLMUserAggregator(
            persona.context, params=LLMUserAggregatorParams(user_turn_strategies=strategies)
        )
        turns = []

        @aggregator.event_handler("on_user_turn_stopped")
        async def _on_user_turn_stopped(_aggregator, strategy, message):
            turns.append((strategy, message.content))

        sink = _BotFrameSink(_stream(bot_audio=True), persona=persona)
        await run_test(
            Pipeline([aggregator, sink]),
            # Well short of the controller's 5 s stop timeout.
            frames_to_send=[*frames_to_send, SleepFrame(sleep=1.0)],
        )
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
        s = _session(bot_audio=True)._stream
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
        s = _session(bot_audio=True)._stream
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
            s._queue.put_nowait({"type": kind})
        s.drop_pending_bot_output("before send")
        self.assertTrue(s._queue.empty())


class TestInterruptingSendDropsOpenBotTurn(unittest.IsolatedAsyncioTestCase):
    """A send over a speaking bot drops what its open turn holds of the bot's earlier speech."""

    class _Turns:
        def __init__(self):
            self.resets = 0

        async def reset(self):
            self.resets += 1

    async def test_a_send_over_a_speaking_bot_resets_its_turn(self):
        client = _client(bot_audio=True)
        _capture_injected(client)
        turns = self._Turns()
        client._bot_turns = turns  # type: ignore[assignment]
        client._stream.rtvi_message_to_event(_bot_message("bot-started-speaking"))

        await client.say("Actually, tell me a joke instead.")

        self.assertEqual(turns.resets, 1)

    async def test_a_send_to_a_quiet_bot_leaves_its_turn_alone(self):
        client = _client(bot_audio=True)
        _capture_injected(client)
        turns = self._Turns()
        client._bot_turns = turns  # type: ignore[assignment]

        await client.say("What is the capital of Germany?")

        self.assertEqual(turns.resets, 0)


class TestBotSpeechGate(unittest.IsolatedAsyncioTestCase):
    """After a send that talked over the bot, its speech from before its reply is dropped by the time its audio began."""

    async def _run(self, gate, frames, direction=FrameDirection.DOWNSTREAM):
        return await run_test(gate, frames_to_send=frames, frames_to_send_direction=direction)

    async def test_a_segment_from_before_an_interrupting_send_is_dropped_however_late_it_lands(
        self,
    ):
        stream = _stream(bot_audio=True)
        gate = _BotSpeechGate(stream, EvalTrace(), deque())
        before = time.monotonic()
        stream.rtvi_message_to_event(
            _bot_message("bot-started-speaking")
        )  # the send talks over the bot
        stream.input_sent()
        stream.rtvi_message_to_event(_bot_message("bot-stopped-speaking"))
        stream.rtvi_message_to_event(_bot_message("bot-started-speaking"))  # the reply
        after = time.monotonic()
        stale = _BotSegmentTranscriptionFrame(
            text="He had seen sunken,", user_id="", timestamp="", segment_started_at=before
        )
        fresh = _BotSegmentTranscriptionFrame(
            text="Why don't scientists trust atoms?",
            user_id="",
            timestamp="",
            segment_started_at=after,
        )
        down, _ = await self._run(gate, [stale, fresh])
        self.assertEqual([f.text for f in down if isinstance(f, TranscriptionFrame)], [fresh.text])

    async def test_a_segment_the_bot_began_after_the_send_but_before_its_reply_is_dropped(self):
        # The bot goes on speaking until it notices the user talking over it.
        stream = _stream(bot_audio=True)
        gate = _BotSpeechGate(stream, EvalTrace(), deque())
        stream.rtvi_message_to_event(_bot_message("bot-started-speaking"))
        stream.input_sent()
        still_speaking = time.monotonic()
        stream.rtvi_message_to_event(_bot_message("bot-stopped-speaking"))
        stream.rtvi_message_to_event(_bot_message("bot-started-speaking"))  # the reply
        reply = time.monotonic()
        stale = _BotSegmentTranscriptionFrame(
            text="She swam past", user_id="", timestamp="", segment_started_at=still_speaking
        )
        fresh = _BotSegmentTranscriptionFrame(
            text="Why don't oysters donate to charity?",
            user_id="",
            timestamp="",
            segment_started_at=reply,
        )
        down, _ = await self._run(gate, [stale, fresh])
        self.assertEqual([f.text for f in down if isinstance(f, TranscriptionFrame)], [fresh.text])

    async def test_a_segment_from_before_an_observing_turn_is_dropped(self):
        # The previous reply's last segment is transcribed after the observing
        # turn began; what the bot says once it speaks again gets through.
        stream = _stream(bot_audio=True)
        gate = _BotSpeechGate(stream, EvalTrace(), deque())
        before = time.monotonic()
        stream.observing_boundary()
        stream.rtvi_message_to_event(_bot_message("bot-started-speaking"))  # a presence check
        after = time.monotonic()
        stale = _BotSegmentTranscriptionFrame(
            text="Do you have cities in mind?", user_id="", timestamp="", segment_started_at=before
        )
        fresh = _BotSegmentTranscriptionFrame(
            text="Are you still there?", user_id="", timestamp="", segment_started_at=after
        )
        down, _ = await self._run(gate, [stale, fresh])
        self.assertEqual([f.text for f in down if isinstance(f, TranscriptionFrame)], [fresh.text])

    async def test_an_ordinary_send_drops_nothing(self):
        # The bot was quiet at the send, which waited for its speech to be
        # transcribed; a transcript of earlier audio arriving anyway is kept.
        stream = _stream(bot_audio=True)
        gate = _BotSpeechGate(stream, EvalTrace(), deque())
        before = time.monotonic()
        stream.input_sent()
        old = _BotSegmentTranscriptionFrame(
            text="earlier audio", user_id="", timestamp="", segment_started_at=before
        )
        down, _ = await self._run(gate, [old])
        self.assertEqual(
            [f.text for f in down if isinstance(f, TranscriptionFrame)], ["earlier audio"]
        )

    async def test_a_plain_transcript_passes(self):
        stream = _stream(bot_audio=True)
        stream.rtvi_message_to_event(_bot_message("bot-started-speaking"))
        stream.input_sent()
        gate = _BotSpeechGate(stream, EvalTrace(), deque())
        plain = TranscriptionFrame(text="untagged", user_id="", timestamp="")
        down, _ = await self._run(gate, [plain])
        self.assertEqual([f.text for f in down if isinstance(f, TranscriptionFrame)], ["untagged"])

    async def test_the_gate_records_when_each_segment_began_as_it_ends(self):
        starts: deque[float] = deque()
        stream = _stream(bot_audio=True)
        gate = _BotSpeechGate(stream, EvalTrace(), starts)
        t0 = time.monotonic()
        await self._run(
            gate,
            [VADUserStartedSpeakingFrame(), VADUserStoppedSpeakingFrame()],
            direction=FrameDirection.UPSTREAM,
        )
        self.assertEqual(len(starts), 1)
        self.assertGreaterEqual(starts[0], t0)
        # The ended segment awaits transcription, so the bot's speech is not
        # yet fully accounted for.
        self.assertFalse(await stream.wait_bot_transcribed(0.01))


class TestTagBotSegments(unittest.IsolatedAsyncioTestCase):
    """Each transcription run takes the start of the segment it transcribes, yield or not."""

    async def test_runs_pair_with_starts_in_order_even_when_one_yields_nothing(self):
        class _Segmented:
            async def run_stt(self, audio):
                if audio == b"silence":
                    return
                yield TranscriptionFrame(text=audio.decode(), user_id="", timestamp="")

        stt = _Segmented()
        starts = deque([1.0, 2.0, 3.0])
        _tag_bot_segments(stt, starts)  # type: ignore[arg-type]

        async def collect(audio):
            return [f async for f in stt.run_stt(audio)]

        first = await collect(b"first")
        none = await collect(b"silence")
        third = await collect(b"third")
        self.assertEqual((first[0].text, first[0].segment_started_at), ("first", 1.0))
        self.assertEqual((third[0].text, third[0].segment_started_at), ("third", 3.0))
        self.assertEqual(len(starts), 0)
        # Every run, the empty one included, ends by closing its segment.
        for frames in (first, none, third):
            self.assertIsInstance(frames[-1], _BotSegmentTranscribedFrame)

    async def test_the_sink_reports_a_closed_segment_as_transcribed(self):
        stream = _stream(bot_audio=True)
        stream.bot_segment_ended()
        sink = _BotFrameSink(stream)
        down, _ = await run_test(sink, frames_to_send=[_BotSegmentTranscribedFrame()])
        self.assertTrue(await stream.wait_bot_transcribed(0.01))
        self.assertFalse(any(isinstance(f, _BotSegmentTranscribedFrame) for f in down))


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

    async def test_two_speaker_runs_keep_their_speakers_and_only_the_last_is_finalized(self):
        stt = _TwoSpeakerSTT()
        _tag_bot_segments(stt, deque([1.0]))
        pushed: list = []

        async def record(_self, frame, direction=None):
            pushed.append(frame)

        with patch.object(AIService, "push_frame", record):
            await stt._push_segment_frames(b"audio")

        runs = [f for f in pushed if isinstance(f, TranscriptionFrame)]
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

        class _OneFrameSTT(SegmentedSTTService):
            async def run_stt(self, audio: bytes):
                yield original

        stt = _OneFrameSTT()
        _tag_bot_segments(stt, deque([1.0]))
        tagged = [f async for f in stt.run_stt(b"audio")][0]

        self.assertIsInstance(tagged, _BotSegmentTranscriptionFrame)
        self.assertEqual(tagged.segment_started_at, 1.0)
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
        m = _matcher()
        await m._stream.append({"type": "llm_response", "text": ""})
        m._stream.bot_ended()
        expectation = EvalExpectation(event="llm_response", text_contains="Berlin")
        with self.assertRaises(EvalBotEndedError):
            await m.match(expectation, time.monotonic(), 5000, 0, 0)

    @staticmethod
    def _driver(stream: EvalEventStream, turn: EvalScriptTurn, progress: list) -> EvalScriptDriver:
        async def on_progress(p):
            progress.append(p)

        return EvalScriptDriver(
            scenario=EvalScriptScenario(name="t", turns=[turn]),
            default_timeout_ms=5000,
            client=None,
            stream=stream,
            judge=None,
            trace=EvalTrace(),
            progress=on_progress,
        )

    async def test_the_driver_fails_the_turn_as_the_bot_ended_it(self):
        progress = []
        stream = _stream()
        turn = EvalScriptTurn(user="hi", expect=[EvalExpectation(event="llm_response")])
        driver = self._driver(stream, turn, progress)
        stream.bot_ended()

        failures = await driver._match_expectations(turn, 0)

        self.assertEqual([f.kind for f in failures], ["bot_ended"])
        self.assertIn("the bot ended the call", failures[0].reason)
        self.assertFalse(driver.turns[0].expectations[0].passed)
        self.assertEqual(progress[-1].status, "failed")

    async def test_a_send_after_wait_fails_at_once_once_the_bot_ended_the_call(self):
        progress = []
        stream = _stream()
        send_after = EvalSendAfter(event="bot_started_speaking", delay_ms=0)
        driver = self._driver(stream, EvalScriptTurn(user="hi", send_after=send_after), progress)
        stream.bot_ended()

        started = time.monotonic()
        failure = await driver._await_send_after(send_after, 0)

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
        driver = self._driver([EvalScriptTurn(user="hi", send_after=send_after)], {})
        driver._stream.harness_failed("TTS failed")

        started = time.monotonic()
        failure = await driver._await_send_after(send_after, 0)

        self.assertLess(time.monotonic() - started, 1)
        self.assertEqual((failure.kind, failure.reason), ("error", "TTS failed"))


class TestMatchAbsent(unittest.IsolatedAsyncioTestCase):
    """An ``absent: true`` expectation passes on a quiet window, fails on arrival."""

    async def test_absent_passes_when_no_event_arrives(self):
        import time

        s = _matcher()
        expectation = EvalExpectation(event="llm_response", absent=True)
        failure = await s.match(expectation, time.monotonic(), 100, 0, 0)
        self.assertIsNone(failure)
        self.assertIn("no 'llm_response'", s.last_match_text)

    async def test_absent_passes_when_the_bot_ends_the_call(self):
        s = _matcher()
        s._stream.bot_ended()
        expectation = EvalExpectation(event="llm_response", absent=True)
        failure = await s.match(expectation, time.monotonic(), 5000, 0, 0)
        self.assertIsNone(failure)
        self.assertIn("before the bot ended the call", s.last_match_text)

    async def test_absent_fails_when_event_arrives(self):
        import time

        s = _matcher()
        s._stream._queue.put_nowait({"type": "llm_response", "text": "I repeat myself"})
        expectation = EvalExpectation(event="llm_response", absent=True)
        failure = await s.match(expectation, time.monotonic(), 100, 3, 2)
        self.assertIsNotNone(failure)
        self.assertEqual(failure.turn_index, 3)
        self.assertEqual(failure.expectation_index, 2)
        self.assertIn("I repeat myself", failure.reason)

    async def test_absent_ignores_the_rest_of_the_matched_reply(self):
        import time

        s = _matcher()
        # The bot began one reply, and the previous expectation matched its
        # first segment; a later segment of the same reply is not a new response.
        await s._stream.append({"type": "bot_started_speaking"})
        s.last_match_text = "first sentence"
        s._last_match_at = time.monotonic()
        s._stream._queue.put_nowait({"type": "response", "text": "second sentence"})
        expectation = EvalExpectation(event="response", absent=True)
        failure = await s.match(expectation, time.monotonic(), 100, 0, 1)
        self.assertIsNone(failure)

    async def test_absent_fails_on_a_reply_begun_after_the_match(self):
        import time

        s = _matcher()
        s._last_match_at = time.monotonic()
        await s._stream.append({"type": "bot_started_speaking"})
        s._stream._queue.put_nowait({"type": "response", "text": "I repeat myself"})
        expectation = EvalExpectation(event="response", absent=True)
        failure = await s.match(expectation, time.monotonic(), 100, 0, 1)
        self.assertIsNotNone(failure)
        self.assertIn("I repeat myself", failure.reason)

    async def test_absent_ignores_other_event_types(self):
        import time

        s = _matcher()
        # Unrelated events in the window must not trip the absence check.
        s._stream._queue.put_nowait({"type": "user_stopped_speaking"})
        s._stream._queue.put_nowait({"type": "tts_response", "text": "spoken"})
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
        s = _matcher(judge)
        await s._stream.append(_call("submit_session_suggestion", self.ARGS))
        self.assertIsNone(await self._match(s, self._exp("submit_session_suggestion")))
        self.assertEqual(
            judge.call_asks, [("submit_session_suggestion", self.ARGS, self.CRITERION)]
        )
        self.assertEqual(s.last_match_text, "submit_session_suggestion")

    async def test_no_fails_with_the_judges_reason(self):
        judge = _FakeJudge(["no"])
        s = _matcher(judge)
        await s._stream.append(_call("submit_session_suggestion", self.ARGS))
        failure = await self._match(s, self._exp("submit_session_suggestion"))
        assert failure is not None
        self.assertEqual(failure.kind, "judge_no")
        self.assertIn("judge said no — (no)", failure.reason)
        self.assertIn("submit_session_suggestion(", failure.reason)

    async def test_continue_counts_as_no(self):
        judge = _FakeJudge(["continue"])
        s = _matcher(judge)
        await s._stream.append(_call("submit_session_suggestion", self.ARGS))
        failure = await self._match(s, self._exp("submit_session_suggestion"))
        assert failure is not None
        self.assertEqual(failure.kind, "judge_no")
        self.assertIn("judge said continue", failure.reason)

    async def test_a_failed_judge_call_is_no_verdict(self):
        judge = _FakeJudge(["none"])
        s = _matcher(judge)
        await s._stream.append(_call("submit_session_suggestion", self.ARGS))
        failure = await self._match(s, self._exp("submit_session_suggestion"))
        assert failure is not None
        self.assertEqual(failure.kind, "judge_no_verdict")
        self.assertIn("judge said none — (none)", failure.reason)

    async def test_every_listed_call_is_judged(self):
        judge = _FakeJudge(["yes", "no"])
        s = _matcher(judge)
        await s._stream.append(_call("lookup", {"q": "a"}))
        await s._stream.append(_call("submit", {"q": "b"}))
        failure = await self._match(s, self._exp("lookup", "submit"))
        assert failure is not None
        self.assertEqual(failure.kind, "judge_no")
        self.assertEqual([ask[0] for ask in judge.call_asks], ["lookup", "submit"])

    async def test_verbatim_args_are_checked_before_the_judge(self):
        judge = _FakeJudge([])  # would IndexError if the judge were asked
        s = _matcher(judge)
        await s._stream.append(_call("submit", {"speaker": "someone else"}))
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
        s = _matcher(judge=None)
        await s._stream.append(_call("submit", self.ARGS))
        failure = await self._match(s, self._exp("submit"))
        assert failure is not None
        self.assertEqual(failure.kind, "no_judge")


class TestEvaluateAggregate(unittest.IsolatedAsyncioTestCase):
    """The pass/fail/continue decision over accumulated response text."""

    async def test_text_contains_present_passes(self):
        s = _matcher(bot_audio=False)
        exp = EvalExpectation(event="llm_response", text_contains="Paris")
        self.assertEqual(
            await s._evaluate_aggregate("The capital is Paris.", exp), ("pass", "", None)
        )

    async def test_text_contains_absent_continues(self):
        s = _matcher()
        exp = EvalExpectation(event="llm_response", text_contains="Paris")
        status, _, _ = await s._evaluate_aggregate("Let me check on that.", exp)
        self.assertEqual(status, "continue")

    async def test_text_excludes_fails_the_reply_as_soon_as_it_appears(self):
        import time

        s = _matcher(bot_audio=False)
        s._stream._queue.put_nowait({"type": "llm_response", "text": "Berlin.●"})
        s._stream._queue.put_nowait({"type": "llm_response", "text": "The capital of Germany."})
        exp = EvalExpectation(event="llm_response", text_contains="Germany", text_excludes="●")
        failure = await s.match(exp, time.monotonic(), 100, 0, 0)
        self.assertEqual(failure.kind, "text_present")
        self.assertIn("'Berlin.●'", failure.reason)

    async def test_text_matches_checks_the_accumulated_reply(self):
        import time

        exp = EvalExpectation(event="llm_response", text_contains="Germany", text_matches=[r"^●"])
        for first, kind in (("● Berlin.", None), ("Berlin. ●", "text_unmatched")):
            s = _matcher(bot_audio=False)
            s._stream._queue.put_nowait({"type": "llm_response", "text": first})
            s._stream._queue.put_nowait({"type": "llm_response", "text": "The capital of Germany."})
            failure = await s.match(exp, time.monotonic(), 100, 0, 0)
            self.assertEqual(failure.kind if failure else None, kind)

    async def test_eval_yes_passes(self):
        s = _matcher()
        s._judge = _FakeJudge([("yes", 0.52)])
        exp = EvalExpectation(event="llm_response", eval="describes the weather")
        status, reason, confidence = await s._evaluate_aggregate("It's 75 and sunny.", exp)
        self.assertEqual(status, "pass")
        self.assertIn("judge said yes", reason)
        self.assertEqual(confidence, 0.52)

    async def test_eval_no_fails(self):
        s = _matcher()
        s._judge = _FakeJudge([("no", 0.99)])
        exp = EvalExpectation(event="llm_response", eval="describes the weather")
        status, reason, confidence = await s._evaluate_aggregate("I like turtles.", exp)
        self.assertEqual(status, "fail")
        self.assertIn("judge said no", reason)
        self.assertEqual(confidence, 0.99)

    async def test_eval_continue_waits_for_more(self):
        s = _matcher()
        s._judge = _FakeJudge(["continue"])
        exp = EvalExpectation(event="llm_response", eval="describes the weather")
        status, _, _ = await s._evaluate_aggregate("Let me check on that.", exp)
        self.assertEqual(status, "continue")

    async def test_eval_empty_aggregate_skips_judge(self):
        s = _matcher()
        judge = _FakeJudge([])  # would IndexError if the judge were called
        s._judge = judge
        exp = EvalExpectation(event="llm_response", eval="describes the weather")
        status, _, confidence = await s._evaluate_aggregate("   ", exp)
        self.assertEqual(status, "continue")
        self.assertIsNone(confidence)
        self.assertEqual(judge.calls, [])


class TestJudgeConfidence(unittest.IsolatedAsyncioTestCase):
    """The judge's confidence in its verdict reaches the match result, pass or fail."""

    CRITERION = "gives the weather"

    async def _match(self, s: ExpectationMatcher, exp: EvalExpectation, budget_ms: int = 1000):
        return await s.match(exp, time.monotonic(), budget_ms, 0, 0)

    async def test_a_pass_records_the_confidence(self):
        s = _matcher(_FakeJudge([("yes", 0.52)]))
        await s._stream.append({"type": "response", "text": "It's 75 and sunny."})
        exp = EvalExpectation(event="response", eval=self.CRITERION)
        self.assertIsNone(await self._match(s, exp))
        self.assertEqual(s.last_match_confidence, 0.52)

    async def test_a_failure_carries_the_confidence(self):
        from pipecat.evals import matcher as matcher_module

        s = _matcher(_FakeJudge([("no", 0.99)]), bot_audio=True)
        await s._stream.append({"type": "response", "text": "I like turtles."})
        exp = EvalExpectation(event="response", eval=self.CRITERION)
        with patch.object(matcher_module, "JUDGE_NO_GRACE_S", 0.1):
            failure = await self._match(s, exp)
        assert failure is not None
        self.assertEqual(failure.kind, "judge_no")
        self.assertEqual(failure.confidence, 0.99)

    async def test_a_single_event_records_the_confidence(self):
        exp = EvalExpectation(event="user_transcription", eval="says hello")
        for verdict, kind in (("yes", None), ("no", "judge_no")):
            s = _matcher(_FakeJudge([(verdict, 0.8)]))
            await s._stream.append({"type": "user_transcription", "text": "hello"})
            failure = await self._match(s, exp)
            self.assertEqual(failure.kind if failure else None, kind)
            self.assertEqual(s.last_match_confidence, 0.8)
            if failure:
                self.assertEqual(failure.confidence, 0.8)

    async def test_a_reply_never_satisfied_carries_the_last_continues_confidence(self):
        s = _matcher(_FakeJudge([("continue", 0.7)]))
        await s._stream.append({"type": "response", "text": "Let me check on that."})
        exp = EvalExpectation(event="response", eval=self.CRITERION)
        failure = await self._match(s, exp, budget_ms=200)
        assert failure is not None
        self.assertEqual(failure.kind, "judge_continue")
        self.assertEqual(failure.confidence, 0.7)

    async def test_an_unjudged_expectation_has_none(self):
        s = _matcher(_FakeJudge([("yes", 0.9)]))
        await s._stream.append({"type": "response", "text": "It's 75 and sunny."})
        self.assertIsNone(await self._match(s, EvalExpectation(event="response", eval="x")))
        await s._stream.append({"type": "response", "text": "Anything else?"})
        self.assertIsNone(await self._match(s, EvalExpectation(event="response")))
        self.assertIsNone(s.last_match_confidence)

    async def test_a_failed_judge_call_has_none(self):
        # What the judge said of the reply so far doesn't stand in for the failed call.
        s = _matcher(_FakeJudge([("continue", 0.7), "none"]))
        await s._stream.append({"type": "response", "text": "Let me check on that."})
        await s._stream.append({"type": "response", "text": "It's 75 and sunny."})
        failure = await self._match(s, EvalExpectation(event="response", eval=self.CRITERION))
        assert failure is not None
        self.assertEqual(failure.kind, "judge_no_verdict")
        self.assertIsNone(failure.confidence)
        self.assertIsNone(s.last_match_confidence)

    async def test_a_text_check_that_fails_a_judged_reply_keeps_the_confidence(self):
        s = _matcher(_FakeJudge([("yes", 0.9)]))
        await s._stream.append({"type": "response", "text": "It's 75 and sunny."})
        exp = EvalExpectation(event="response", eval=self.CRITERION, text_matches=["^●"])
        failure = await self._match(s, exp)
        assert failure is not None
        self.assertEqual(failure.kind, "text_unmatched")
        self.assertEqual(failure.confidence, 0.9)

    async def test_a_text_check_that_fails_before_the_judge_is_asked_has_none(self):
        s = _matcher(_FakeJudge([]))  # would IndexError if the judge were asked
        await s._stream.append({"type": "user_transcription", "text": "hello"})
        exp = EvalExpectation(
            event="user_transcription", eval="says hello", text_matches=["^goodbye"]
        )
        failure = await self._match(s, exp)
        assert failure is not None
        self.assertEqual(failure.kind, "text_unmatched")
        self.assertIsNone(failure.confidence)

    async def _match_two_calls(self, verdicts: list[str | tuple[str, float]]):
        s = _matcher(_FakeJudge(verdicts))
        await s._stream.append(_call("first", {}))
        await s._stream.append(_call("second", {}))
        exp = EvalExpectation(
            event="function_call",
            calls=[EvalFunctionCall(name="first"), EvalFunctionCall(name="second")],
            eval="the calls make sense",
        )
        return s, await self._match(s, exp)

    async def test_passed_function_calls_record_the_lowest_confidence(self):
        for confidences in ((0.9, 0.6), (0.6, 0.9)):
            s, failure = await self._match_two_calls([("yes", c) for c in confidences])
            self.assertIsNone(failure)
            self.assertEqual(s.last_match_confidence, 0.6)

    async def test_a_rejected_function_call_carries_its_own_confidence(self):
        _, failure = await self._match_two_calls([("yes", 0.6), ("no", 0.99)])
        assert failure is not None
        self.assertEqual(failure.kind, "judge_no")
        self.assertEqual(failure.confidence, 0.99)

    async def test_a_failed_judge_call_on_a_function_call_has_none(self):
        _, failure = await self._match_two_calls([("yes", 0.6), "none"])
        assert failure is not None
        self.assertEqual(failure.kind, "judge_no_verdict")
        self.assertIsNone(failure.confidence)

    async def test_the_driver_copies_it_into_passes_and_failures(self):
        async def on_progress(_):
            pass

        judged = {"eval": self.CRITERION}
        turn = EvalScriptTurn(
            user="hi",
            expect=[
                EvalExpectation(event="llm_response", **judged),
                EvalExpectation(event="user_transcription", **judged),
                EvalExpectation(event="llm_started"),
                EvalExpectation(event="response", **judged),
            ],
        )
        stream = _stream()
        driver = EvalScriptDriver(
            scenario=EvalScriptScenario(name="t", turns=[turn]),
            default_timeout_ms=5000,
            client=None,  # type: ignore[arg-type]
            stream=stream,
            judge=_FakeJudge([("yes", 0.52), ("no", 0.99), ("continue", 0.7)]),  # type: ignore[arg-type]
            trace=EvalTrace(),
            progress=on_progress,
        )
        await stream.append({"type": "llm_response", "text": "It's 75 and sunny."})
        await stream.append({"type": "user_transcription", "text": "hello"})
        await stream.append({"type": "llm_started"})
        await stream.append({"type": "response", "text": "Let me check on that."})
        # The bot leaves with its last reply judged "continue".
        stream.bot_ended()

        failures = await driver._match_expectations(turn, 0)

        self.assertEqual(
            [(e.passed, e.confidence) for e in driver.turns[0].expectations],
            [(True, 0.52), (False, 0.99), (True, None), (False, 0.7)],
        )
        self.assertEqual(
            [(f.kind, f.confidence) for f in failures], [("judge_no", 0.99), ("bot_ended", 0.7)]
        )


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
        params = (
            EvalSessionParams()
            if level is None
            else EvalSessionParams(function_call_report_level=level)
        )
        session = EvalScriptSession(scenario, "ws://localhost:0", params=params)
        return session._client._params.report_level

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


class TestConnectURL(unittest.TestCase):
    """The harness signals skip-TTS via the connect URL in text mode."""

    def _url(self, bot_audio: bool, base: str = "ws://localhost:7860") -> str:
        scenario = EvalScriptScenario(name="t", turns=[], bot_audio=bot_audio)
        return _client(scenario, bot_url=base)._connect_url()

    def test_text_mode_adds_skip_tts(self):
        self.assertEqual(self._url(bot_audio=False), "ws://localhost:7860?skip_tts=true")

    def test_audio_mode_is_plain(self):
        self.assertEqual(self._url(bot_audio=True), "ws://localhost:7860")

    def test_appends_to_existing_query(self):
        self.assertEqual(
            self._url(bot_audio=False, base="ws://localhost:7860?x=1"),
            "ws://localhost:7860?x=1&skip_tts=true",
        )

    def test_response_adds_capture_audio(self):
        scenario = EvalScriptScenario(
            name="t",
            bot_audio=True,
            turns=[EvalScriptTurn(user="x", expect=[EvalExpectation(event="response", eval="ok")])],
        )
        url = _client(scenario, bot_url="ws://localhost:7860")._connect_url()
        self.assertIn("capture_bot_audio=true", url)
        self.assertNotIn("skip_tts", url)  # audio mode, so no skip

    def test_image_expectation_adds_capture_images(self):
        scenario = EvalScriptScenario(
            name="t", turns=[EvalScriptTurn(user=None, expect=[EvalExpectation(event="image")])]
        )
        url = _client(scenario, bot_url="ws://localhost:7860")._connect_url()
        self.assertIn("capture_bot_images=true", url)

    def test_skip_tts_flag_in_text_mode(self):
        # Text-mode scenarios silence the bot (skip_tts before any greeting);
        # audio-mode scenarios let it speak.
        text = EvalScriptScenario(name="t", turns=[], bot_audio=False)
        self.assertIn("skip_tts=true", _client(text, bot_url="ws://localhost:7860")._connect_url())
        audio = EvalScriptScenario(name="t", turns=[], bot_audio=True)
        self.assertNotIn("skip_tts", _client(audio, bot_url="ws://localhost:7860")._connect_url())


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


class TestTextContainsResolution(unittest.TestCase):
    """text_contains resolves against whichever event carries the text."""

    def _check(self, event: dict, exp: EvalExpectation):
        return _matcher()._check_payload(event, exp, 0, 0)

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
        return _matcher()._check_payload(event, exp, 0, 0)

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
        return _matcher()._check_payload(event, EvalExpectation(event="llm_marker", **fields), 0, 0)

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


class _Collector(FrameProcessor):
    """Records what the processor before it pushes, without a running pipeline."""

    def __init__(self):
        super().__init__()
        self.frames: list = []

    async def queue_frame(self, frame, direction=FrameDirection.DOWNSTREAM, callback=None):
        self.frames.append(frame)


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


def _persona() -> EvalPersona:
    """A persona whose LLM is a stub: the sink tests only need its context and its hearing."""
    return EvalPersona("A caller.", "A goal.", SimpleNamespace(register_function=lambda *a: None))  # type: ignore[arg-type]


class TestBotFrameSink(unittest.IsolatedAsyncioTestCase):
    """The sink is the boundary between the bot's side of the pipeline and the user's."""

    async def _sink(self, **kwargs) -> tuple[_BotFrameSink, _Collector]:
        sink = _BotFrameSink(_stream(bot_audio=True), **kwargs)
        await sink.setup(frame_processor_setup(TaskManager()))
        self.addAsyncCleanup(sink.cleanup)
        nxt = _Collector()
        sink.link(nxt)
        return sink, nxt

    @staticmethod
    def _events(sink: _BotFrameSink) -> list[str]:
        return [e["type"] for e in sink._stream.events_seen]

    async def _push(self, sink, *frames):
        for frame in frames:
            await sink.process_frame(frame, FrameDirection.DOWNSTREAM)

    async def test_frames_that_are_not_the_bots_messages_make_no_events(self):
        # The STT's transcriptions build the bot's turn in the aggregator, and the
        # aggregator's own VAD, speaking and interruption frames, computed from the
        # bot's audio, are internal plumbing: none of them is a scenario event.
        sink, _ = await self._sink()
        await self._push(
            sink,
            TranscriptionFrame(text="Paris", user_id="bot", timestamp="t"),
            VADUserStartedSpeakingFrame(),
            VADUserStoppedSpeakingFrame(),
            UserStartedSpeakingFrame(),
            UserStoppedSpeakingFrame(),
            InterruptionFrame(),
        )
        self.assertEqual(sink._stream.events_seen, [])

    async def test_inject_pushes_downstream(self):
        sink, nxt = await self._sink()
        frame = TTSSpeakFrame("hello")
        await sink.inject(frame)
        self.assertEqual(nxt.frames, [frame])

    async def test_the_bots_frames_stop_at_the_sink(self):
        sink, nxt = await self._sink()
        await self._push(
            sink,
            *_bot_response("Hello"),
            _bot_report("bot-tts-text", {"text": "Hello"}),
            _bot_report("bot-started-speaking"),
            _bot_report(
                "llm-function-call-in-progress", {"function_name": "f", "tool_call_id": "c"}
            ),
            InputTransportMessageFrame(message={"label": RTVI.MESSAGE_LABEL, "type": "x"}),
        )
        self.assertEqual(nxt.frames, [])

    async def test_a_scripted_run_swallows_the_computed_interruption(self):
        sink, nxt = await self._sink()
        await self._push(sink, InterruptionFrame(), LLMContextFrame(LLMContext()))
        self.assertEqual(nxt.frames, [])  # no persona: nothing to interrupt or run

    async def test_a_persona_is_interrupted_and_runs_per_context_frame(self):
        persona = _persona()
        context = persona.context
        sink, nxt = await self._sink(persona=persona)
        interruption = InterruptionFrame()
        run = LLMContextFrame(context)
        await self._push(sink, interruption, run)
        self.assertEqual(nxt.frames, [interruption, run])

    async def test_handing_the_persona_a_turn_notes_the_reply_it_owes(self):
        persona = _persona()
        sink, _ = await self._sink(persona=persona)
        await self._push(sink, LLMContextFrame(persona.context))
        self.assertIsNotNone(sink._stream.persona_asked_at)

    async def test_hang_up_silences_the_persona(self):
        persona = _persona()
        context = persona.context
        sink, nxt = await self._sink(persona=persona, persona_hears=True)
        persona.hang_up()
        await self._push(sink, LLMContextFrame(context), *_bot_response("Anything else?"))
        self.assertEqual(nxt.frames, [])
        self.assertEqual(context.get_messages(), [])

    async def test_text_feed_hands_the_bots_response_to_the_persona(self):
        persona = _persona()
        context = persona.context
        sink, nxt = await self._sink(persona=persona, persona_hears=True)
        await self._push(sink, *_bot_response("Hello ", "there"))
        self.assertEqual(context.get_messages(), [{"role": "user", "content": "Hello there"}])
        self.assertEqual(len(nxt.frames), 1)
        self.assertIsInstance(nxt.frames[0], LLMContextFrame)
        self.assertIs(nxt.frames[0].context, context)

    async def test_text_feed_waits_for_the_bots_function_call(self):
        persona = _persona()
        context = persona.context
        sink, nxt = await self._sink(persona=persona, persona_hears=True)
        await self._push(
            sink,
            _bot_report("bot-llm-started"),
            _bot_report("bot-llm-text", {"text": "Let me check."}),
            _bot_report(
                "llm-function-call-in-progress", {"function_name": "f", "tool_call_id": "c"}
            ),
            _bot_report("bot-llm-stopped"),
        )
        self.assertEqual(context.get_messages(), [])  # held: the call is still running
        await self._push(
            sink,
            _bot_report("llm-function-call-stopped", {"function_name": "f", "tool_call_id": "c"}),
            *_bot_response("It's sunny."),
        )
        self.assertEqual(
            context.get_messages(), [{"role": "user", "content": "Let me check. It's sunny."}]
        )
        self.assertEqual(len(nxt.frames), 1)

    async def test_upstream_frames_are_not_the_bots(self):
        # The persona's own function call travels upstream through the sink; it
        # is neither an event nor held back.
        sink, _ = await self._sink()
        prev = _Collector()
        prev.link(sink)
        call = FunctionCallInProgressFrame(function_name="end_call", tool_call_id="c", arguments={})
        await sink.process_frame(call, FrameDirection.UPSTREAM)
        self.assertEqual(prev.frames, [call])
        self.assertEqual(sink._stream.events_seen, [])

    async def test_text_feed_ignores_an_empty_response(self):
        persona = _persona()
        context = persona.context
        sink, nxt = await self._sink(persona=persona, persona_hears=True)
        await self._push(sink, *_bot_response())
        self.assertEqual(context.get_messages(), [])
        self.assertEqual(nxt.frames, [])


def _untimed(events: list[dict]) -> list[dict]:
    """The events without the arrival time the stream stamps on them."""
    return [{k: v for k, v in e.items() if k != "at"} for e in events]


class TestPersonaTurnRelay(unittest.IsolatedAsyncioTestCase):
    """The persona's text-mode responses become one send-text each."""

    async def _relay(self) -> tuple[_PersonaTurnRelay, _Collector, EvalTrace]:
        trace = EvalTrace()
        stream = _stream(bot_audio=True)
        relay = _PersonaTurnRelay(lambda text: {"type": "send-text", "text": text}, trace, stream)
        await relay.setup(frame_processor_setup(TaskManager()))
        self.addAsyncCleanup(relay.cleanup)
        nxt = _Collector()
        relay.link(nxt)
        return relay, nxt, trace

    async def test_skip_tts_response_is_sent_as_one_text_turn(self):
        relay, nxt, trace = await self._relay()
        frames = _persona_response("Hi ", "there.", skip_tts=True)
        for frame in frames:
            await relay.process_frame(frame, FrameDirection.DOWNSTREAM)
        messages = [f for f in nxt.frames if isinstance(f, OutputTransportMessageUrgentFrame)]
        self.assertEqual(
            [m.message for m in messages], [{"type": "send-text", "text": "Hi there."}]
        )
        # The response's own frames go on, for the assistant aggregator.
        self.assertEqual([f for f in nxt.frames if f in frames], frames)
        self.assertTrue(any("'Hi there.' (persona, text)" in line for line in trace.lines))
        self.assertEqual(
            _untimed(relay._stream.events_seen), [{"type": "persona_turn", "text": "Hi there."}]
        )

    async def test_spoken_response_is_only_traced(self):
        relay, nxt, trace = await self._relay()
        # In audio mode the TTS speaks the text and forwards the end frame after it.
        for frame in (
            LLMFullResponseStartFrame(),
            LLMTextFrame(text="Hi"),
            TTSTextFrame(text="Hi", text_type=TextType.SENTENCE),
            LLMFullResponseEndFrame(),
        ):
            await relay.process_frame(frame, FrameDirection.DOWNSTREAM)
        self.assertFalse(any(isinstance(f, OutputTransportMessageUrgentFrame) for f in nxt.frames))
        self.assertTrue(any("'Hi' (persona, audio)" in line for line in trace.lines))
        self.assertEqual(
            _untimed(relay._stream.events_seen), [{"type": "persona_turn", "text": "Hi"}]
        )

    async def test_a_response_without_words_is_not_a_turn(self):
        # An end_call-only response, or one cut off before any word went out.
        relay, _, _ = await self._relay()
        for frame in (LLMFullResponseStartFrame(), LLMFullResponseEndFrame()):
            await relay.process_frame(frame, FrameDirection.DOWNSTREAM)
        for frame in (
            LLMFullResponseStartFrame(),
            InterruptionFrame(),
            LLMFullResponseEndFrame(),
        ):
            await relay.process_frame(frame, FrameDirection.DOWNSTREAM)
        self.assertEqual(relay._stream.events_seen, [])

    async def test_a_finished_or_cut_off_response_is_no_longer_owed(self):
        relay, _, _ = await self._relay()
        relay._stream.persona_asked()
        for frame in _persona_response("Hi.", skip_tts=True):
            await relay.process_frame(frame, FrameDirection.DOWNSTREAM)
        self.assertIsNone(relay._stream.persona_asked_at)
        relay._stream.persona_asked()
        for frame in (LLMFullResponseStartFrame(), InterruptionFrame()):
            await relay.process_frame(frame, FrameDirection.DOWNSTREAM)
        self.assertIsNone(relay._stream.persona_asked_at)

    async def test_an_end_call_made_while_the_response_is_spoken_follows_its_turn(self):
        # In audio mode the persona calls end_call before the TTS has spoken
        # the response it came with.
        relay, _, _ = await self._relay()
        await relay.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
        await relay.end_call({"type": "end_call", "text": "done"})
        self.assertEqual(relay._stream.events_seen, [])
        for frame in (
            TTSTextFrame(text="Goodbye!", text_type=TextType.SENTENCE),
            LLMFullResponseEndFrame(),
        ):
            await relay.process_frame(frame, FrameDirection.DOWNSTREAM)
        self.assertEqual(
            _untimed(relay._stream.events_seen),
            [
                {"type": "persona_turn", "text": "Goodbye!"},
                {"type": "end_call", "text": "done"},
            ],
        )

    async def test_an_end_call_with_no_response_going_out_is_appended_at_once(self):
        relay, _, _ = await self._relay()
        # The response already went out.
        for frame in (LLMFullResponseStartFrame(), LLMFullResponseEndFrame()):
            await relay.process_frame(frame, FrameDirection.DOWNSTREAM)
        await relay.end_call({"type": "end_call", "text": "first"})
        # The bot's speech cut the response off.
        await relay.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
        await relay.end_call({"type": "end_call", "text": "second"})
        await relay.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        self.assertEqual(
            [e["text"] for e in relay._stream.events_seen],
            ["first", "second"],
        )

    async def test_a_response_interrupted_before_a_word_went_out_is_not_a_turn(self):
        relay, _, _ = await self._relay()
        for frame in (
            LLMFullResponseStartFrame(),
            LLMTextFrame(text="Could you"),
            InterruptionFrame(),
        ):
            await relay.process_frame(frame, FrameDirection.DOWNSTREAM)
        self.assertEqual(relay._stream.events_seen, [])

    async def test_an_interrupted_response_is_a_turn_of_the_words_that_went_out(self):
        relay, _, _ = await self._relay()
        await relay.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
        await relay.end_call({"type": "end_call", "text": "done"})
        for frame in (
            TTSTextFrame(text="No thanks,", text_type=TextType.SENTENCE),
            InterruptionFrame(),
        ):
            await relay.process_frame(frame, FrameDirection.DOWNSTREAM)
        self.assertEqual(
            _untimed(relay._stream.events_seen),
            [
                {"type": "persona_turn", "text": "No thanks,"},
                {"type": "end_call", "text": "done"},
            ],
        )


class TestCutOffPersona(unittest.IsolatedAsyncioTestCase):
    """The end of a simulation cancels a reply the persona's LLM still owes, and nothing else."""

    async def _cut_off(self, *, owed: bool) -> list:
        """What cutting off the persona pushes past the sink."""
        stream = _stream()
        client = EvalClient("ws://localhost:0", stream=stream, trace=EvalTrace())
        sink = _BotFrameSink(stream, persona=_persona())
        await sink.setup(frame_processor_setup(TaskManager()))
        self.addAsyncCleanup(sink.cleanup)
        nxt = _Collector()
        sink.link(nxt)
        client._sink = sink
        if owed:
            stream.persona_asked()
        await client.cut_off_persona()
        return nxt.frames

    async def test_a_reply_still_owed_is_interrupted(self):
        frames = await self._cut_off(owed=True)
        self.assertEqual([type(f) for f in frames], [InterruptionFrame])

    async def test_no_reply_owed_pushes_nothing(self):
        self.assertEqual(await self._cut_off(owed=False), [])


class TestAudioSender(unittest.IsolatedAsyncioTestCase):
    """User audio is spoken by pushing a TTSSpeakFrame into the pipeline at the sink."""

    async def test_send_user_audio_injects_tts_speak_frame(self):
        s = _client(bot_audio=True)
        injected = _capture_injected(s)
        await s.say("hello world")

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
        from pipecat.frames.frames import TTSAudioRawFrame, TTSStartedFrame, TTSStoppedFrame

        d = Path(tempfile.mkdtemp())
        tone = self._write_tone(d / "hi.wav", sample_rate=16000, seconds=2.0)

        s = _client(bot_audio=True)
        injected = _capture_injected(s)
        await s.play(str(d / "hi.wav"))

        # Bracketed like the user TTS's output, so the output transport flushes
        # the utterance's final partial chunk on the stop frame.
        self.assertEqual(
            [type(f) for f in injected], [TTSStartedFrame, TTSAudioRawFrame, TTSStoppedFrame]
        )
        self.assertEqual(injected[1].sample_rate, 16000)
        self.assertEqual(injected[1].num_channels, 1)
        self.assertEqual(injected[1].audio, tone.tobytes())

    async def test_pauses_are_silence_between_the_spoken_parts(self):
        from pipecat.frames.frames import TTSAudioRawFrame, TTSStartedFrame, TTSStoppedFrame

        class _Voice:
            sample_rate = 16000

            async def synthesize(self, text):
                return b"\x01\x00" * len(text)

        s = _client(bot_audio=True)
        s._user_tts = _Voice()
        injected = _capture_injected(s)
        await s.say_with_pauses(["Hi", 250, "there"])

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
        injected = _capture_injected(s)
        await s.play(str(d / "hi.wav"))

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


class TestAudioFileEnablesUserAudio(unittest.TestCase):
    def test_audio_turn_enables_user_audio_output(self):
        # The harness streams user audio only when audio output is enabled, so
        # a turn that plays a file must enable it even though the scenario
        # names no TTS.
        scenario = EvalScriptScenario(
            name="t",
            bot_audio=True,
            user_audio=True,
            turns=[EvalScriptTurn(user="hi", audio="hi.wav", expect=[])],
        )
        self.assertTrue(_client(scenario).sends_user_audio)

    def test_text_turns_do_not(self):
        scenario = EvalScriptScenario(
            name="t", bot_audio=True, turns=[EvalScriptTurn(user="hi", expect=[])]
        )
        self.assertFalse(_client(scenario).sends_user_audio)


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
        self.script: dict[str, list[str]] = {}
        # Sent right after bot-ready, like a bot that greets on connect.
        self.greeting: list[str] = []
        # After replying to this send-text content, close the connection, like a
        # bot that ends the call.
        self.close_after: str | None = None
        self._server: websockets.WebSocketServer | None = None

    def on_text(self, content: str, *messages: str):
        self.script[content] = list(messages)

    async def _handler(self, ws):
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


def _capture_deadlines(session: EvalScriptSession) -> list[float]:
    """Record the deadline every expectation in a run is matched against.

    A deadline is ``anchor + within_ms``, so expectations anchored together
    produce one identical float rather than a float per expectation.
    """
    deadlines: list[float] = []
    match = session._driver._matcher.match

    async def capture(expectation, anchor, budget_ms, turn_idx, exp_idx):
        deadlines.append(anchor + budget_ms / 1000.0)
        return await match(expectation, anchor, budget_ms, turn_idx, exp_idx)

    session._driver._matcher.match = capture
    return deadlines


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
        session = EvalScriptSession.from_scenario(scenario, self.server.url)
        deadlines = _capture_deadlines(session)
        result = await session.run()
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

        async with websockets.serve(silent, "localhost", 0, process_request=out_of_credits) as p:
            provider = f"ws://localhost:{p.sockets[0].getsockname()[1]}"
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
        client = _client()
        client._send_cancel = AsyncMock()

        await client.stop()

        client._send_cancel.assert_awaited_once()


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
from pipecat.services.llm_service import LLMService  # noqa: E402
from pipecat.services.settings import LLMSettings  # noqa: E402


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
        # The conversation is over; the caller's voice fails as the judge decides.
        class _FailingWhileJudging(_YesJudge):
            stream = None

            async def evaluate_run(self, criteria, success):
                self.stream.harness_failed("the caller voice failed")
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
        judge = _FailingWhileJudging()
        session = EvalSimulationSession(
            simulation, self.server.url, persona_llm=persona, judge=judge
        )
        judge.stream = session._stream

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
        port = _free_port()
        async with websockets.serve(self._bot(capabilities), "localhost", port):
            started = time.monotonic()
            result = await EvalScriptSession.from_scenario(
                scenario,
                f"ws://localhost:{port}",
                params=self._params(check),
                user_tts=self._voice() if user_audio else None,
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
            params = EvalSessionParams(default_timeout_ms=1234, trigger_disconnect=True)
        session = EvalSession.from_scenario(self._script(), "ws://localhost:0", params=params)
        self.assertEqual(session._driver._default_timeout_ms, 1234)
        self.assertIn("trigger_disconnect=true", session._client._connect_url())

    def test_deprecated_knobs_fold_into_params(self):
        # A knob passed by its old name wins over the params field of the same
        # name, and the others keep the params object's values.
        for build in (EvalSession.from_scenario, EvalScriptSession.from_scenario):
            with self.subTest(build=build.__qualname__):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    session = build(
                        self._script(),
                        "ws://localhost:0",
                        params=EvalSessionParams(stop_bot=False, use_cache=False),
                        stop_bot=True,
                        default_timeout_ms=1234,
                    )
                self.assertEqual([w.category for w in caught], [DeprecationWarning])
                self.assertIn("(default_timeout_ms=..., stop_bot=...)", str(caught[0].message))
                self.assertTrue(session._params.stop_bot)
                self.assertEqual(session._params.default_timeout_ms, 1234)
                self.assertFalse(session._params.use_cache)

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
        m = _matcher()
        await m._stream.append(_metrics(processing=[{"processor": "STT#0", "value": 0.01}]))
        await m._stream.append(_metrics(ttfb=[{"processor": "LLM#0", "value": 0.4}]))
        await m._stream.append(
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
        m = _matcher()
        await m._stream.append(_metrics(ttfb=[{"processor": "STT#0", "value": 0.0}]))
        expectation = EvalExpectation(event="metrics", metric="ttfb")
        with self.assertRaises(TimeoutError):
            await m.match(expectation, time.monotonic(), 50, 0, 0)

    async def test_a_bare_expectation_takes_any_report(self):
        m = _matcher()
        await m._stream.append(_metrics(tokens=[{"prompt_tokens": 12, "completion_tokens": 3}]))
        failure = await m.match(EvalExpectation(event="metrics"), time.monotonic(), 1000, 0, 0)
        self.assertIsNone(failure)

    async def test_a_report_from_earlier_in_the_turn_is_found_from_turn_start(self):
        m = _matcher()
        m.reset_turn()
        await m._stream.append(_metrics(ttfb=[{"processor": "STT#0", "value": 0.3}]))
        await m._stream.append({"type": "user_transcription", "transcript": "hello"})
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
        m = _matcher()
        await m._stream.append(
            m._stream.rtvi_message_to_event(self._message({"node": "verify.ask"}))
        )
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
        m = _matcher()
        data = {"kind": "result", "ttfb": 0.31}
        await m._stream.append(m._stream.rtvi_message_to_event(self._message(data)))
        expectation = EvalExpectation(event="server_message", text_contains='"kind": "result"')
        self.assertIsNone(await m.match(expectation, time.monotonic(), 1000, 0, 0))
        self.assertEqual(json.loads(m.last_match_text), data)

    async def test_a_content_check_judges_the_next_message(self):
        # As for any event: the next one of the type is the one checked.
        m = _matcher()
        await m._stream.append(m._stream.rtvi_message_to_event(self._message({"kind": "progress"})))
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

    def _queue(self, m: ExpectationMatcher, *events: dict) -> None:
        for event in events:
            m._stream._queue.put_nowait(event)

    async def _match(self, m: ExpectationMatcher, exp_idx: int, **fields) -> str | None:
        """Match one expectation; ``None`` on success, else the failure's reason."""
        failure = await m.match(
            EvalExpectation(**fields), time.monotonic(), 500, turn_idx=0, exp_idx=exp_idx
        )
        return None if failure is None else failure.reason

    async def test_an_ordered_expectation_passes_over_an_earlier_reply(self):
        """The default: a reply that came before the call is not the reply after it."""
        m = _matcher()
        self._queue(
            m,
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
        m = _matcher()
        self._queue(
            m,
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
        m = _matcher()
        self._queue(
            m,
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
        m = _matcher()
        self._queue(
            m,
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
        m = _matcher()
        self._queue(m, {"type": "function_call", "name": "check_ci_status", "args": {}})
        await m._stream.next_event("function_call", time.monotonic() + 1)  # the previous turn's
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
        m = _matcher()
        self._queue(m, {"type": "function_call", "name": "delegate", "args": {}})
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
