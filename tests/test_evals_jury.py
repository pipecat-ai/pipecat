#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A transcription jury: several STTs ("ears") transcribe the bot, and any passing ear passes."""

import time
import unittest
from collections import deque
from pathlib import Path
from unittest.mock import patch

from pipecat.evals.client import (
    _BotSegmentTranscribedFrame,
    _BotSegmentTranscriptionFrame,
    _BotSpeechGate,
    _JuryEar,
    _tag_bot_segments,
)
from pipecat.evals.events import EvalEventStream
from pipecat.evals.judge import JudgeVerdict
from pipecat.evals.matcher import ExpectationMatcher
from pipecat.evals.results import EvalEarVerdict, EvalScriptTurnProgress, EvalTrace
from pipecat.evals.scenario import EvalExpectation, EvalScriptScenario, EvalScriptTurn
from pipecat.evals.scenario_config import (
    _parse_judge_block,
    describe_config,
    ear_labels,
    transcription_ears,
)
from pipecat.evals.script_session import EvalScriptSession
from pipecat.frames.frames import TranscriptionFrame
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.tests.utils import run_test

_EARS = [
    {"service": "moonshine", "model": "small-streaming"},
    {"service": "deepgram", "model": "nova-3"},
]


def _stream() -> EvalEventStream:
    return EvalEventStream(bot_audio=True, trace=EvalTrace())


class TestJuryConfig(unittest.TestCase):
    """``judge.transcription`` takes one service block or a list of them."""

    def test_a_mapping_is_one_ear(self):
        _, transcriber, _ = _parse_judge_block(
            {"modality": "audio", "transcription": _EARS[0]}, Path("s.yaml")
        )
        self.assertEqual(transcriber, _EARS[0])
        self.assertEqual(transcription_ears(transcriber), [_EARS[0]])

    def test_a_list_is_a_jury(self):
        _, transcriber, _ = _parse_judge_block(
            {"modality": "audio", "transcription": _EARS}, Path("s.yaml")
        )
        self.assertEqual(transcription_ears(transcriber), _EARS)

    def test_an_empty_list_or_a_non_mapping_entry_is_an_error(self):
        for bad in ([], [_EARS[0], "deepgram"]):
            with self.assertRaises(ValueError):
                _parse_judge_block({"modality": "audio", "transcription": bad}, Path("s.yaml"))

    def test_no_transcriber_is_no_ears(self):
        self.assertEqual(transcription_ears(None), [])

    def test_ears_are_labeled_by_service(self):
        self.assertEqual(ear_labels(_EARS), ["moonshine", "deepgram"])

    def test_two_ears_of_one_service_are_labeled_by_model(self):
        ears = [{"service": "moonshine", "model": "small-streaming"}, {"service": "moonshine"}]
        self.assertEqual(ear_labels(ears), ["moonshine/small-streaming", "moonshine"])
        self.assertEqual(
            ear_labels([_EARS[0], _EARS[0]]),
            [
                "moonshine/small-streaming",
                "moonshine#2",
            ],
        )

    def test_a_factory_ear_is_labeled_by_its_factory(self):
        self.assertEqual(ear_labels([{"factory": "mod.make_stt"}]), ["mod.make_stt"])

    def test_the_summary_names_every_ear(self):
        scenario = EvalScriptScenario(name="t", turns=[], bot_audio=True, transcriber=_EARS)
        summary = describe_config(scenario, color=False)
        self.assertIn("moonshine/small-streaming + deepgram/nova-3", summary)


class TestJuryEar(unittest.IsolatedAsyncioTestCase):
    """An extra ear transcribes each segment out of band, and the primary collects its text."""

    async def test_an_extra_ear_yields_nothing_and_reports_its_text(self):
        class _Ear:
            async def run_stt(self, audio):
                yield TranscriptionFrame(text="Berlin.", user_id="", timestamp="")

        ear = _JuryEar("deepgram", _Ear())  # type: ignore[arg-type]
        frames = [f async for f in ear.stt.run_stt(b"x")]
        self.assertEqual(frames, [])
        self.assertEqual(await ear.heard(1, timeout=1), "Berlin.")

    async def test_a_late_result_for_an_earlier_segment_is_skipped(self):
        class _Ear:
            async def run_stt(self, audio):
                yield TranscriptionFrame(text=audio.decode(), user_id="", timestamp="")

        ear = _JuryEar("deepgram", _Ear())  # type: ignore[arg-type]
        for audio in (b"one", b"two"):
            _ = [f async for f in ear.stt.run_stt(audio)]
        self.assertEqual(await ear.heard(2, timeout=1), "two")

    async def test_an_ear_that_never_answers_hears_nothing(self):
        class _Ear:
            async def run_stt(self, audio):
                yield TranscriptionFrame(text="x", user_id="", timestamp="")

        ear = _JuryEar("deepgram", _Ear())  # type: ignore[arg-type]
        self.assertEqual(await ear.heard(1, timeout=0.01), "")

    async def test_the_primary_carries_each_ears_text_for_its_segment(self):
        class _Primary:
            async def run_stt(self, audio):
                if audio != b"silence":
                    yield TranscriptionFrame(text="Erlen.", user_id="", timestamp="")

        class _Ear:
            async def run_stt(self, audio):
                yield TranscriptionFrame(text="Berlin.", user_id="", timestamp="")

        ear = _JuryEar("deepgram", _Ear())  # type: ignore[arg-type]
        primary = _Primary()
        _tag_bot_segments(primary, deque([1.0, 2.0]), jury=[ear])  # type: ignore[arg-type]

        for audio in (b"speech", b"silence"):
            _ = [f async for f in ear.stt.run_stt(audio)]
        spoken = [f async for f in primary.run_stt(b"speech")]
        self.assertEqual(spoken[0].jury, {"deepgram": "Berlin."})
        self.assertIsNone(spoken[-1].jury)
        # A segment the primary heard nothing in carries the ears' text on its close.
        silent = [f async for f in primary.run_stt(b"silence")]
        self.assertIsInstance(silent[-1], _BotSegmentTranscribedFrame)
        self.assertEqual(silent[-1].jury, {"deepgram": "Berlin."})


class TestJuryStream(unittest.IsolatedAsyncioTestCase):
    """A spoken turn's ``response`` carries every ear's transcript of it."""

    async def test_a_response_carries_each_ears_turn(self):
        stream = _stream()
        stream.configure_jury(["moonshine", "deepgram"])
        stream.jury_heard({"deepgram": "The capital"})
        stream.jury_heard({"deepgram": "is Berlin."})
        await stream.bot_turn_stopped("The capital is Erlen.")
        event = await stream.next_any(time.monotonic() + 1)
        self.assertEqual(
            event["ears"],
            {"moonshine": "The capital is Erlen.", "deepgram": "The capital is Berlin."},
        )
        # The next turn starts clean.
        await stream.bot_turn_stopped("Next.")
        event = await stream.next_any(time.monotonic() + 1)
        self.assertEqual(event["ears"], {"moonshine": "Next.", "deepgram": ""})

    async def test_a_single_ear_response_has_no_ears(self):
        stream = _stream()
        await stream.bot_turn_stopped("Hello.")
        event = await stream.next_any(time.monotonic() + 1)
        self.assertNotIn("ears", event)

    async def test_the_gate_records_ears_only_for_the_reply(self):
        stream = _stream()
        stream.configure_jury(["moonshine", "deepgram"])
        gate = _BotSpeechGate(stream, EvalTrace(), deque())
        before = time.monotonic()
        stream.rtvi_message_to_event(
            {"label": "rtvi-ai", "type": "bot-started-speaking"}
        )  # the send talks over the bot
        stream.input_sent()
        stream.rtvi_message_to_event({"label": "rtvi-ai", "type": "bot-stopped-speaking"})
        stream.rtvi_message_to_event({"label": "rtvi-ai", "type": "bot-started-speaking"})
        after = time.monotonic()
        stale = _BotSegmentTranscriptionFrame(
            text="old", user_id="", timestamp="", segment_started_at=before
        )
        stale.jury = {"deepgram": "old"}
        fresh = _BotSegmentTranscriptionFrame(
            text="new", user_id="", timestamp="", segment_started_at=after
        )
        fresh.jury = {"deepgram": "fresh"}
        await run_test(gate, frames_to_send=[stale, fresh])
        stream._awaiting_reply = False
        await stream.bot_turn_stopped("new")
        event = await stream.next_any(time.monotonic() + 1)
        self.assertEqual(event["ears"]["deepgram"], "fresh")


class _JuryJudge:
    """Judges each reply text by a fixed table."""

    def __init__(self, verdicts: dict[str, str]):
        self._verdicts = verdicts
        self.asked: list[str] = []

    def add_user_message(self, text):
        pass

    def add_assistant_message(self, text):
        pass

    async def evaluate(self, criterion, *, allow_continue=None):
        raise AssertionError("a jury judges each ear with evaluate_reply")

    async def evaluate_reply(self, criterion, reply, *, replaces, allow_continue=None):
        self.asked.append(reply)
        v = self._verdicts[reply]
        return JudgeVerdict(verdict=v, reason=f"({v})", raw_response="")


class TestJuryVerdict(unittest.IsolatedAsyncioTestCase):
    """The judge evaluates each ear's transcript, and any passing ear passes."""

    def setUp(self):
        self.exp = EvalExpectation(event="response", eval="names Berlin")

    async def _match(self, verdicts: dict[str, str], ears: dict[str, str]):
        from pipecat.evals import matcher as matcher_module

        judge = _JuryJudge(verdicts)
        matcher = ExpectationMatcher(stream=_stream(), judge=judge, trace=EvalTrace())  # type: ignore[arg-type]
        await matcher._stream.append({"type": "response", "text": ears["moonshine"], "ears": ears})
        with patch.object(matcher_module, "JUDGE_NO_GRACE_S", 0.05):
            failure = await matcher.match(self.exp, time.monotonic(), 2000, 0, 0)
        return matcher, judge, failure

    async def test_one_passing_ear_passes(self):
        matcher, judge, failure = await self._match(
            {"Erlen.": "no", "Berlin.": "yes"}, {"moonshine": "Erlen.", "deepgram": "Berlin."}
        )
        self.assertIsNone(failure)
        self.assertEqual(judge.asked, ["Erlen.", "Berlin."])
        self.assertEqual(matcher.last_match_text, "Berlin.")
        self.assertEqual(
            matcher.last_ear_verdicts,
            [
                EvalEarVerdict("moonshine", "Erlen.", False, "judge said no: (no)"),
                EvalEarVerdict("deepgram", "Berlin.", True, "judge said yes: (yes)"),
            ],
        )

    async def test_the_first_passing_ear_is_recorded(self):
        matcher, _, failure = await self._match(
            {"Berlin.": "yes", "Berlin!": "yes"}, {"moonshine": "Berlin.", "deepgram": "Berlin!"}
        )
        self.assertIsNone(failure)
        self.assertEqual(matcher.last_match_text, "Berlin.")

    async def test_every_ear_failing_fails(self):
        matcher, _, failure = await self._match(
            {"Erlen.": "no", "Bern.": "no"}, {"moonshine": "Erlen.", "deepgram": "Bern."}
        )
        assert failure is not None
        self.assertEqual(failure.kind, "judge_no")
        self.assertEqual(failure.said, "Erlen.")
        self.assertEqual([v.passed for v in matcher.last_ear_verdicts], [False, False])

    async def test_a_failed_judge_call_on_every_ear_is_no_verdict(self):
        _, _, failure = await self._match(
            {"Erlen.": "none", "Bern.": "no"}, {"moonshine": "Erlen.", "deepgram": "Bern."}
        )
        assert failure is not None
        self.assertEqual(failure.kind, "judge_no_verdict")


class TestJudgeEvaluateReply(unittest.IsolatedAsyncioTestCase):
    """``evaluate_reply`` judges another transcript of the latest reply, leaving the conversation as it was."""

    async def test_it_swaps_the_reply_in_and_back(self):
        from tests.test_evals_judge import _choice, _judge

        judge, classifier = _judge([{"verdict": _choice("yes")}])
        judge.add_user_message("What's the capital of Germany?")
        judge.add_assistant_message("The capital")
        judge.add_assistant_message("is Erlen.")
        before = list(judge._transcript)
        verdict = await judge.evaluate_reply("names Berlin", "The capital is Berlin.", replaces=2)
        self.assertEqual(verdict.verdict, "yes")
        self.assertEqual(
            classifier.asked[-1]["state"]["latest_bot_reply"], "The capital is Berlin."
        )
        self.assertEqual(judge._transcript, before)


class _FakeSegmentedSTT(SegmentedSTTService):
    async def run_stt(self, audio: bytes):
        yield TranscriptionFrame(text="x", user_id="", timestamp="")


class TestJurySession(unittest.TestCase):
    """A scenario with a list of ears builds one STT per ear, all in the client's pipeline."""

    def _scenario(self, transcriber) -> EvalScriptScenario:
        return EvalScriptScenario(
            name="t",
            turns=[EvalScriptTurn(user="hi", expect=[EvalExpectation(event="response")])],
            bot_audio=True,
            transcriber=transcriber,
        )

    def test_a_list_builds_a_jury(self):
        with patch(
            "pipecat.evals.script_session.stt_service_from_config",
            side_effect=lambda cfg: _FakeSegmentedSTT(),
        ) as build:
            session = EvalScriptSession.from_scenario(self._scenario(_EARS), "ws://localhost:0")
        self.assertEqual(build.call_count, 2)
        client = session._client
        self.assertEqual(list(client._bot_jury), ["moonshine", "deepgram"])
        self.assertIs(client._bot_stt, client._bot_jury["moonshine"])

    def test_the_other_ears_sit_upstream_of_the_first(self):
        from types import SimpleNamespace

        from pipecat.processors.frame_processor import FrameProcessor

        with patch(
            "pipecat.evals.script_session.stt_service_from_config",
            side_effect=lambda cfg: _FakeSegmentedSTT(),
        ):
            session = EvalScriptSession.from_scenario(self._scenario(_EARS), "ws://localhost:0")
        client = session._client
        source, sink = FrameProcessor(), FrameProcessor()
        transport = SimpleNamespace(input=lambda: source, output=lambda: sink)
        processors = client._processors(transport)  # type: ignore[arg-type]
        moonshine, deepgram = client._bot_jury.values()
        self.assertEqual(processors[:3], [source, deepgram, moonshine])
        self.assertIsInstance(processors[3], _BotSpeechGate)

    def test_a_mapping_builds_one_ear(self):
        with patch(
            "pipecat.evals.script_session.stt_service_from_config",
            side_effect=lambda cfg: _FakeSegmentedSTT(),
        ) as build:
            session = EvalScriptSession.from_scenario(self._scenario(_EARS[0]), "ws://localhost:0")
        self.assertEqual(build.call_count, 1)
        self.assertIsNone(session._client._bot_jury)


class TestJuryDisplay(unittest.TestCase):
    """Verbose output prints one line per ear, its transcript quoted ahead of its verdict."""

    def test_one_line_per_ear(self):
        import contextlib
        import io

        from pipecat.cli.commands import eval as eval_cmd

        record = EvalScriptTurnProgress(
            0,
            0,
            "response",
            "matched",
            "The capital of Germany is Berlin.",
            ears=[
                EvalEarVerdict(
                    "moonshine", "The capital of Germany is Erlen.", False, "judge said no: x"
                ),
                EvalEarVerdict(
                    "deepgram", "The capital of Germany is Berlin.", True, "judge said yes: y"
                ),
            ],
        )
        out = io.StringIO()
        with (
            patch.object(eval_cmd, "_terminal_width", return_value=200),
            contextlib.redirect_stdout(out),
        ):
            eval_cmd._print_progress(None, record)  # type: ignore[arg-type]
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), 3)
        self.assertIn(
            '✗ moonshine: "The capital of Germany is Erlen." — judge said no: x', lines[1]
        )
        self.assertIn(
            '✓ deepgram: "The capital of Germany is Berlin." — judge said yes: y', lines[2]
        )


class TestJuryTextChecks(unittest.IsolatedAsyncioTestCase):
    """Plain text checks read every ear's transcript: one satisfying ear satisfies the check."""

    async def _match(self, exp: EvalExpectation, ears: dict[str, str]):
        matcher = ExpectationMatcher(stream=_stream(), judge=None, trace=EvalTrace())
        await matcher._stream.append({"type": "response", "text": ears["moonshine"], "ears": ears})
        failure = await matcher.match(exp, time.monotonic(), 2000, 0, 0)
        return matcher, failure

    async def test_text_contains_passes_on_any_ear(self):
        matcher, failure = await self._match(
            EvalExpectation(event="response", text_contains="Berlin"),
            {"moonshine": "The capital is Erlen.", "deepgram": "The capital is Berlin."},
        )
        self.assertIsNone(failure)
        self.assertEqual(matcher.last_match_text, "The capital is Berlin.")

    async def test_text_excludes_passes_when_one_ear_lacks_it(self):
        _, failure = await self._match(
            EvalExpectation(event="response", text_contains="capital", text_excludes="Erlen"),
            {"moonshine": "The capital is Erlen.", "deepgram": "The capital is Berlin."},
        )
        self.assertIsNone(failure)

    async def test_text_excludes_fails_when_every_ear_holds_it(self):
        _, failure = await self._match(
            EvalExpectation(event="response", text_contains="capital", text_excludes="capital"),
            {"moonshine": "The capital is Erlen.", "deepgram": "The capital is Berlin."},
        )
        assert failure is not None
        self.assertEqual(failure.kind, "text_present")
        self.assertIn("The capital is Erlen.", failure.reason)

    async def test_text_matches_passes_on_any_ear(self):
        _, failure = await self._match(
            EvalExpectation(event="response", text_contains="capital", text_matches=[r"Berlin\.$"]),
            {"moonshine": "The capital is Erlen.", "deepgram": "The capital is Berlin."},
        )
        self.assertIsNone(failure)

    async def test_text_matches_fails_when_no_ear_matches(self):
        _, failure = await self._match(
            EvalExpectation(event="response", text_contains="capital", text_matches=[r"Bern"]),
            {"moonshine": "The capital is Erlen.", "deepgram": "The capital is Berlin."},
        )
        assert failure is not None
        self.assertEqual(failure.kind, "text_unmatched")
        self.assertIn("'Bern'", failure.reason)

    async def test_single_event_checks_read_every_ear(self):
        matcher = ExpectationMatcher(stream=_stream(), judge=None, trace=EvalTrace())
        await matcher._stream.append(
            {
                "type": "response",
                "text": "The capital is Erlen.",
                "ears": {
                    "moonshine": "The capital is Erlen.",
                    "deepgram": "The capital is Berlin.",
                },
            }
        )
        failure = await matcher.match(
            EvalExpectation(event="response", text_excludes="Erlen"), time.monotonic(), 2000, 0, 0
        )
        self.assertIsNone(failure)

    async def test_a_single_ear_response_is_unchanged(self):
        matcher = ExpectationMatcher(stream=_stream(), judge=None, trace=EvalTrace())
        await matcher._stream.append({"type": "response", "text": "The capital is Berlin."})
        failure = await matcher.match(
            EvalExpectation(event="response", text_contains="Berlin"), time.monotonic(), 2000, 0, 0
        )
        self.assertIsNone(failure)
        self.assertEqual(matcher.last_match_text, "The capital is Berlin.")


class TestJuryTrace(unittest.IsolatedAsyncioTestCase):
    """The eval trace records each ear's verdict under the judged reply's ``eval:`` line."""

    async def test_one_trace_line_per_ear(self):
        trace = EvalTrace()
        judge = _JuryJudge({"Erlen.": "no", "Berlin.": "yes"})
        matcher = ExpectationMatcher(stream=_stream(), judge=judge, trace=trace)  # type: ignore[arg-type]
        await matcher._stream.append(
            {
                "type": "response",
                "text": "Erlen.",
                "ears": {"moonshine": "Erlen.", "deepgram": "Berlin."},
            }
        )
        failure = await matcher.match(
            EvalExpectation(event="response", eval="names Berlin"), time.monotonic(), 2000, 0, 0
        )
        self.assertIsNone(failure)
        ear_lines = [line for line in trace.lines if "ear: " in line]
        self.assertEqual(len(ear_lines), 2)
        self.assertIn("ear: ✗ moonshine (said='Erlen.') judge said no: (no)", ear_lines[0])
        self.assertIn("ear: ✓ deepgram (said='Berlin.') judge said yes: (yes)", ear_lines[1])


class TestNoFunctionCallsMessage(unittest.IsolatedAsyncioTestCase):
    """A call expectation that times out with no calls at all says so, naming the tool."""

    def _matcher(self) -> ExpectationMatcher:
        return ExpectationMatcher(stream=_stream(), judge=None, trace=EvalTrace())

    async def test_zero_calls_names_the_missing_tool(self):
        from pipecat.evals.script import EvalFunctionCall

        matcher = self._matcher()
        failure = await matcher.match(
            EvalExpectation(
                event="function_call", calls=[EvalFunctionCall(name="get_current_weather")]
            ),
            time.monotonic(),
            50,
            0,
            0,
        )
        assert failure is not None
        self.assertEqual(failure.kind, "missing_function_call")
        self.assertEqual(
            failure.reason,
            "the bot made no function calls - does it have a 'get_current_weather' tool call?",
        )

    async def test_a_wrong_named_call_keeps_the_specific_message(self):
        from pipecat.evals.script import EvalFunctionCall

        matcher = self._matcher()
        await matcher._stream.append({"type": "function_call", "name": "other_tool", "args": {}})
        failure = await matcher.match(
            EvalExpectation(
                event="function_call", calls=[EvalFunctionCall(name="get_current_weather")]
            ),
            time.monotonic(),
            50,
            0,
            0,
        )
        assert failure is not None
        self.assertIn("'get_current_weather' not seen", failure.reason)

    async def test_a_bare_call_expectation_keeps_the_generic_message(self):
        from pipecat.evals.script import EvalFunctionCall

        matcher = self._matcher()
        failure = await matcher.match(
            EvalExpectation(event="function_call", calls=[EvalFunctionCall(name=None)]),
            time.monotonic(),
            50,
            0,
            0,
        )
        assert failure is not None
        self.assertIn("'any function' not seen", failure.reason)
