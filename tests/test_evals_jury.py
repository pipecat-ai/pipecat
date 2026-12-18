#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A transcription jury: several STTs ("ears") transcribe the bot, and any passing ear passes."""

import asyncio
import dataclasses
import os
import tempfile
import time
import unittest
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import patch

import yaml
from typer.testing import CliRunner

from pipecat.cli.commands.eval import eval_app
from pipecat.evals.client import EvalClient, EvalClientParams
from pipecat.evals.events import EvalEventStream
from pipecat.evals.judge import JudgeVerdict
from pipecat.evals.matcher import ExpectationMatcher
from pipecat.evals.results import (
    EvalEarVerdict,
    EvalScriptResult,
    EvalScriptTurnProgress,
    EvalScriptTurnResult,
    EvalTrace,
)
from pipecat.evals.scenario import (
    EvalExpectation,
    EvalScenarioFile,
    EvalScriptScenario,
    EvalScriptTurn,
)
from pipecat.evals.scenario_config import describe_config, ear_labels, transcription_ears
from pipecat.evals.script_session import EvalScriptSession
from pipecat.frames.frames import (
    DataFrame,
    Frame,
    InputAudioRawFrame,
    StartFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.transports.base_transport import BaseTransport

_EARS = [
    {"service": "moonshine", "model": "small-streaming"},
    {"service": "deepgram", "model": "nova-3"},
]


def _stream() -> EvalEventStream:
    return EvalEventStream(bot_audio=True, trace=EvalTrace())


def _bot_message(msg_type: str) -> dict:
    """One of the bot's RTVI messages."""
    return {"label": "rtvi-ai", "type": msg_type}


def _load_transcriber(transcription) -> dict | list[dict] | None:
    """The transcriber of a scripted scenario whose ``judge.transcription:`` is ``transcription``."""
    scenario = {
        "name": "s",
        "judge": {"modality": "audio", "transcription": transcription},
        "turns": [{"user": "hi", "expect": [{"event": "response"}]}],
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "s.yaml"
        path.write_text(yaml.safe_dump({"name": "s", "scenarios": [scenario]}))
        [loaded] = EvalScenarioFile.load(path).scenarios
    assert isinstance(loaded, EvalScriptScenario)
    return loaded.transcriber


class TestJuryConfig(unittest.TestCase):
    """``judge.transcription`` takes one service block or a list of them."""

    def test_a_mapping_is_one_ear(self):
        transcriber = _load_transcriber(_EARS[0])
        self.assertEqual(transcriber, _EARS[0])
        self.assertEqual(transcription_ears(transcriber), [_EARS[0]])

    def test_a_list_is_a_jury(self):
        self.assertEqual(transcription_ears(_load_transcriber(_EARS)), _EARS)

    def test_an_empty_list_or_a_non_mapping_entry_is_an_error(self):
        for bad in ([], [_EARS[0], "deepgram"]):
            with self.subTest(transcription=bad), self.assertRaises(ValueError):
                _load_transcriber(bad)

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
    """Stands in for the client's connection to the bot."""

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


class _Ear(SegmentedSTTService):
    """Transcribes each segment of the bot's speech as the script says, once released.

    Each script entry is one segment's transcript, an empty string for a
    segment it hears no words in. It reports no transcription latency, so a
    turn's speech timeout is the strategy's own.
    """

    def __init__(self, *script: str, released: bool = True):
        super().__init__(ttfs_p99_latency=0.0)
        self.script = list(script)
        self.released = asyncio.Event()
        if released:
            self.released.set()

    async def run_stt(self, audio: bytes):
        await self.released.wait()
        text = self.script.pop(0)
        if text:
            yield TranscriptionFrame(text=text, user_id="bot", timestamp="t")


class _RunningJury:
    """An eval client with a transcription jury, running against a stand-in bot connection."""

    def __init__(self, connection: _FakeBotConnection):
        self.connection = connection

    async def bot_speaks(self) -> None:
        """One segment of the bot's speech: its audio, then the VAD hearing it start and stop."""
        audio = InputAudioRawFrame(audio=b"\x01\x00" * 160, sample_rate=16000, num_channels=1)
        for frame in (audio, VADUserStartedSpeakingFrame(), VADUserStoppedSpeakingFrame()):
            await self.connection.input().push_frame(frame)
            await self.settle()

    async def settle(self) -> None:
        """Wait until the frames pushed so far have gone through the pipeline."""
        settled = _Settled()
        await self.connection.input().push_frame(settled)
        await _until(lambda: any(f is settled for f in self.connection.output().frames))


@asynccontextmanager
async def _running_jury(
    stream: EvalEventStream, jury: dict[str, SegmentedSTTService]
) -> AsyncIterator[_RunningJury]:
    """Run an eval client judged by ``jury`` against a stand-in bot, stopping it on the way out."""
    client = EvalClient(
        "ws://localhost:0",
        params=EvalClientParams(bot_audio=True),
        stream=stream,
        trace=EvalTrace(),
        bot_jury=dict(jury),
    )
    connection = _FakeBotConnection()
    with patch("pipecat.evals.client.EvalClientTransport", lambda *a, **kw: connection):
        await client.start()
    try:
        await _until(lambda: any(isinstance(f, StartFrame) for f in connection.output().frames))
        running = _RunningJury(connection)
        await running.settle()
        yield running
    finally:
        await client.stop()
    if stream.harness_error is not None:
        raise AssertionError(f"the client's pipeline failed: {stream.harness_error}")


async def _response(stream: EvalEventStream) -> dict:
    """The bot's next spoken ``response``."""
    return await stream.next_event("response", time.monotonic() + 5)


class TestJuryEars(unittest.IsolatedAsyncioTestCase):
    """Every ear hears the bot; the first ear's transcripts make its turns, and carry the others' along."""

    async def test_a_response_carries_every_ears_transcript_of_it(self):
        stream = _stream()
        jury = {"moonshine": _Ear("Erlen."), "deepgram": _Ear("Berlin.")}
        async with _running_jury(stream, jury) as bot:
            await bot.bot_speaks()
            event = await _response(stream)
        # Only the first ear's transcript makes the turn's text.
        self.assertEqual(event["text"], "Erlen.")
        self.assertEqual(event["ears"], {"moonshine": "Erlen.", "deepgram": "Berlin."})

    async def test_each_ear_is_paired_segment_by_segment(self):
        # The bot's VAD ends a turn with every segment here.
        stream = _stream()
        jury = {
            "moonshine": _Ear("The capital", "is Erlen.", "Next."),
            "deepgram": _Ear("The capitol", "is Berlin.", ""),
        }
        ears = []
        async with _running_jury(stream, jury) as bot:
            for _ in range(3):
                await bot.bot_speaks()
                ears.append((await _response(stream))["ears"])
        self.assertEqual(
            ears,
            [
                {"moonshine": "The capital", "deepgram": "The capitol"},
                {"moonshine": "is Erlen.", "deepgram": "is Berlin."},
                {"moonshine": "Next.", "deepgram": ""},
            ],
        )

    async def test_a_segment_the_first_ear_heard_nothing_in_keeps_the_other_ears_text(self):
        stream = _stream()
        jury = {"moonshine": _Ear("", "Erlen."), "deepgram": _Ear("Berlin.", "")}
        responses = []
        async with _running_jury(stream, jury) as bot:
            await bot.bot_speaks()
            await bot.bot_speaks()
            while not responses or responses[-1]["text"] != "Erlen.":
                responses.append(await _response(stream))
        # Whichever turn it lands in, the other ear's text of the silent segment is kept.
        self.assertEqual(" ".join(r["ears"]["deepgram"] for r in responses).strip(), "Berlin.")

    async def test_ears_are_recorded_only_for_the_reply_to_an_interrupting_send(self):
        stream = _stream()
        primary = _Ear("old", "new", released=False)
        jury = {"moonshine": primary, "deepgram": _Ear("old", "fresh")}
        async with _running_jury(stream, jury) as bot:
            await bot.bot_speaks()
            # The send talks over the bot.
            stream.rtvi_message_to_event(_bot_message("bot-started-speaking"))
            stream.input_sent()
            stream.rtvi_message_to_event(_bot_message("bot-stopped-speaking"))
            stream.rtvi_message_to_event(_bot_message("bot-llm-started"))  # the reply
            stream.rtvi_message_to_event(_bot_message("bot-started-speaking"))
            await bot.bot_speaks()
            primary.released.set()
            event = await _response(stream)
        self.assertEqual(event["text"], "new")
        self.assertEqual(event["ears"], {"moonshine": "new", "deepgram": "fresh"})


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


class _JuryJudge:
    """Judges each reply text by a fixed table."""

    def __init__(self, verdicts: dict[str, str]):
        self.verdicts = verdicts
        self.asked: list[str] = []

    def add_user_message(self, text):
        pass

    def add_assistant_message(self, text):
        pass

    async def evaluate(self, criterion, *, allow_continue=None):
        raise AssertionError("a jury judges each ear with evaluate_reply")

    async def evaluate_reply(self, criterion, reply, *, replaces, allow_continue=None):
        self.asked.append(reply)
        v = self.verdicts[reply]
        return JudgeVerdict(verdict=v, reason=f"({v})", raw_response="")


class TestJuryVerdict(unittest.IsolatedAsyncioTestCase):
    """The judge evaluates each ear's transcript, and any passing ear passes."""

    def setUp(self):
        self.exp = EvalExpectation(event="response", eval="names Berlin")

    async def _match(self, verdicts: dict[str, str], ears: dict[str, str]):
        from pipecat.evals import matcher as matcher_module

        judge = _JuryJudge(verdicts)
        stream = _stream()
        matcher = ExpectationMatcher(stream=stream, judge=judge, trace=EvalTrace())  # type: ignore[arg-type]
        await stream.append({"type": "response", "text": ears["moonshine"], "ears": ears})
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

        judge, classifier = _judge([{"verdict": _choice("yes")}, {"verdict": _choice("no")}])
        judge.add_user_message("What's the capital of Germany?")
        judge.add_assistant_message("The capital")
        judge.add_assistant_message("is Erlen.")
        verdict = await judge.evaluate_reply("names Berlin", "The capital is Berlin.", replaces=2)
        self.assertEqual(verdict.verdict, "yes")
        swapped = classifier.asked[-1]["state"]
        self.assertEqual(swapped["latest_bot_reply"], "The capital is Berlin.")
        # The recorded reply is the one judged next.
        verdict = await judge.evaluate("names Berlin")
        self.assertEqual(verdict.verdict, "no")
        recorded = classifier.asked[-1]["state"]
        self.assertEqual(recorded["conversation"], swapped["conversation"])
        self.assertNotIn("Berlin", recorded["latest_bot_reply"])
        self.assertIn("Erlen.", recorded["latest_bot_reply"])


class _FakeSegmentedSTT(SegmentedSTTService):
    async def run_stt(self, audio: bytes):
        yield TranscriptionFrame(text="x", user_id="", timestamp="")


class TestJurySession(unittest.TestCase):
    """A scenario with a list of ears builds one STT per ear, and hands the client the jury."""

    def _scenario(self, transcriber) -> EvalScriptScenario:
        return EvalScriptScenario(
            name="t",
            turns=[EvalScriptTurn(user="hi", expect=[EvalExpectation(event="response")])],
            bot_audio=True,
            transcriber=transcriber,
        )

    def _client_built_for(self, transcriber) -> tuple[dict, list[SegmentedSTTService]]:
        """The keyword arguments the session's client was built with, and the STTs it built."""
        built: list[SegmentedSTTService] = []

        def build(cfg):
            built.append(_FakeSegmentedSTT())
            return built[-1]

        with (
            patch("pipecat.evals.script_session.stt_service_from_config", side_effect=build),
            patch("pipecat.evals.script_session.EvalClient", wraps=EvalClient) as client,
        ):
            EvalScriptSession.from_scenario(self._scenario(transcriber), "ws://localhost:0")
        return client.call_args.kwargs, built

    def test_a_list_builds_a_jury(self):
        kwargs, built = self._client_built_for(_EARS)
        self.assertEqual(len(built), 2)
        self.assertEqual(kwargs["bot_jury"], {"moonshine": built[0], "deepgram": built[1]})

    def test_a_mapping_builds_one_ear(self):
        kwargs, built = self._client_built_for(_EARS[0])
        self.assertEqual(len(built), 1)
        self.assertIsNone(kwargs["bot_jury"])
        self.assertIs(kwargs["bot_stt"], built[0])


class TestJuryDisplay(unittest.TestCase):
    """Verbose output prints one line per ear, its transcript quoted ahead of its verdict."""

    def test_one_line_per_ear(self):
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

        class _Session:
            """Stands in for the session ``pipecat eval run`` builds, reporting ``record``."""

            def __init__(self):
                self.handlers = []

            @classmethod
            def from_scenario(cls, scenario, bot_url, **kwargs):
                return cls()

            def add_event_handler(self, name, handler):
                self.handlers.append(handler)

            async def run(self):
                for handler in self.handlers:
                    handler(self, record)
                turns = [EvalScriptTurnResult(turn_index=0, status="passed")]
                return EvalScriptResult(scenario_name="s", passed=True, turns=turns)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"COLUMNS": "200"}),
            patch("pipecat.cli.commands.eval.EvalSession", _Session),
        ):
            scenario = Path(tmp) / "s.yaml"
            scenario.write_text("name: s\nscenarios: [{name: s, turns: []}]\n")
            args = ["run", str(scenario), "--bot-url", "ws://bot", "--logs-dir", tmp, "-v"]
            cli = CliRunner().invoke(eval_app, args)
        lines = cli.output.splitlines()
        [matched] = [i for i, line in enumerate(lines) if "✓ response" in line]
        self.assertIn(
            '✗ moonshine: "The capital of Germany is Erlen." — judge said no: x', lines[matched + 1]
        )
        self.assertIn(
            '✓ deepgram: "The capital of Germany is Berlin." — judge said yes: y',
            lines[matched + 2],
        )


class TestJuryTextChecks(unittest.IsolatedAsyncioTestCase):
    """Plain text checks read every ear's transcript: one satisfying ear satisfies the check."""

    async def _match(self, exp: EvalExpectation, ears: dict[str, str]):
        stream = _stream()
        matcher = ExpectationMatcher(stream=stream, judge=None, trace=EvalTrace())
        await stream.append({"type": "response", "text": ears["moonshine"], "ears": ears})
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
        stream = _stream()
        matcher = ExpectationMatcher(stream=stream, judge=None, trace=EvalTrace())
        await stream.append(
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
        stream = _stream()
        matcher = ExpectationMatcher(stream=stream, judge=None, trace=EvalTrace())
        await stream.append({"type": "response", "text": "The capital is Berlin."})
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
        stream = _stream()
        matcher = ExpectationMatcher(stream=stream, judge=judge, trace=trace)  # type: ignore[arg-type]
        await stream.append(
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

    def _matcher(self) -> tuple[ExpectationMatcher, EvalEventStream]:
        stream = _stream()
        return ExpectationMatcher(stream=stream, judge=None, trace=EvalTrace()), stream

    async def test_zero_calls_names_the_missing_tool(self):
        from pipecat.evals.script import EvalFunctionCall

        matcher, _ = self._matcher()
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

        matcher, stream = self._matcher()
        await stream.append({"type": "function_call", "name": "other_tool", "args": {}})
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

        matcher, _ = self._matcher()
        failure = await matcher.match(
            EvalExpectation(event="function_call", calls=[EvalFunctionCall(name=None)]),
            time.monotonic(),
            50,
            0,
            0,
        )
        assert failure is not None
        self.assertIn("'any function' not seen", failure.reason)
