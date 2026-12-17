#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The simulation driver: lets the persona hold the conversation, then judges the whole of it."""

import math
import time
from collections.abc import Awaitable, Callable

from pipecat.evals.base_driver import BaseEvalDriver
from pipecat.evals.client import (
    BOT_ENDED_EVENT,
    HARNESS_ERROR_EVENT,
    PERSONA_TURN_EVENT,
    EvalClient,
)
from pipecat.evals.conversation import EvalConversation
from pipecat.evals.events import EvalEventStream
from pipecat.evals.judge import EvalJudge
from pipecat.evals.persona import EvalPersona
from pipecat.evals.results import (
    EvalAssertionFailure,
    EvalProgress,
    EvalSimulationMetricScore,
    EvalSimulationProgress,
    EvalSimulationResult,
    EvalTrace,
)
from pipecat.evals.script import EvalFunctionCall
from pipecat.evals.simulation import EvalSimulationMetric, EvalSimulationScenario
from pipecat.evals.simulation_judge import EvalSimulationJudge
from pipecat.frames.frames import FunctionCallResultProperties
from pipecat.services.llm_service import FunctionCallParams
from pipecat.utils.deprecation import deprecated
from pipecat.utils.text.word_count import count_spoken_words

# The event that reports the persona's end_call, once the reply that made the
# call has gone out to the bot.
END_CALL_EVENT = "end_call"
# How long the run waits, after the persona hangs up on its own last line, for
# the bot's reply to it. The wait runs only while neither side is speaking, by
# the bot's reports, and starts over when one stops: the persona's last line
# plays out after the call is made, and the bot's reply can be long. A flow
# makes its final tool calls in that turn, and a caller who hangs up
# mid-sentence is not what the simulation tests.
CLOSING_REPLY_WAIT_S = 15.0
# How long the run waits, after the bot hangs up, for what it said last to close
# into a turn. The harness hears the bot stop only in the silence that follows,
# and smart turn may wait out its 3 s silence fallback.
BOT_ENDED_WAIT_S = 5.0
# How long the persona's LLM has to finish a reply it was asked for. The wait is
# the harness's, so it doesn't count as silence, and a reply that never comes
# ends the run as the harness's error rather than the bot's.
PERSONA_REPLY_TIMEOUT_S = 60.0


def _call_matches(spec: EvalFunctionCall, call: EvalFunctionCall) -> bool:
    """Whether a call the bot made is the one a ``calls:`` entry describes.

    Same name, and the entry's ``args``, when given, all present in the call's
    arguments with the same values.
    """
    if spec.name != call.name:
        return False
    actual = call.args or {}
    return all(actual.get(key) == value for key, value in (spec.args or {}).items())


def _made_as_listed(spec: EvalFunctionCall, made: list[EvalFunctionCall]) -> bool:
    """Whether the bot made a ``calls:`` entry's call: ``times`` times when it says, else at least once."""
    count = sum(_call_matches(spec, call) for call in made)
    return count > 0 if spec.times is None else count == spec.times


class EvalSimulationDriver(BaseEvalDriver[EvalSimulationResult]):
    """Lets the persona LLM hold the conversation, then judges the whole of it.

    The persona answers the bot on its own inside the client's pipeline. The
    driver reports each line as progress and watches for the end: the
    persona's ``end_call``, the bot hanging up, the turn cap, the time cap, a
    lull neither side breaks, or a failure of the harness's own pipeline. Then
    one judge call over the whole transcript scores every bot turn on every
    criterion and decides the goal.
    """

    def __init__(
        self,
        *,
        simulation: EvalSimulationScenario,
        persona: EvalPersona,
        client: EvalClient,
        stream: EvalEventStream,
        judge: EvalJudge | None,
        trace: EvalTrace,
        progress: Callable[[EvalProgress], Awaitable[None]],
    ):
        """Initialize the driver.

        Args:
            simulation: The simulation being run.
            persona: The simulated caller: its LLM in the pipeline, and its
                context.
            client: The connection to the bot.
            stream: The bot's output as events.
            judge: The judge for the goal and the quality criteria.
            trace: The run's trace.
            progress: Awaited with an :class:`EvalSimulationProgress` for each
                line of the conversation, and once when it ends.
        """
        super().__init__(client=client, stream=stream, judge=judge, trace=trace, progress=progress)
        self._simulation = simulation
        self._persona = persona
        self._turns = 0
        self._ended_by: str | None = None
        # When the run ended, on the stream's clock, for a reply still owed then.
        self._ended_at: float | None = None
        self._duration_s = 0.0
        self._end_call: dict | None = None
        self._succeeded = False
        self._reason = ""
        self._goal_confidence: float | None = None
        self._goal_probabilities: dict[str, float] = {}
        self._metrics: list[EvalSimulationMetricScore] = []
        # The conversation as the events tell it, built as they arrive, and how
        # far into the stream's events the build has read.
        self._bot_said = "response" if simulation.bot_audio else "llm_response"
        self._conversation = EvalConversation()
        self._observed = 0

    async def run(self) -> list[EvalAssertionFailure]:
        """Watch the conversation until it ends, then judge it."""
        self._persona.on_end_call(self._on_end_call)
        simulation = self._simulation
        # The bot's finished response: in audio mode the harness's transcription
        # of what it said, in text mode its LLM text.
        started = time.monotonic()
        deadline = started + simulation.max_duration_s
        # A lull is measured from the stream's last activity, which a token or
        # a spoken sentence refreshes without making an event, so a reply in
        # progress on either side is never silence, only nothing happening is.
        # While the persona's LLM owes a reply, its own timeout applies instead.
        self._stream.touch()
        failures: list[EvalAssertionFailure] = []
        self._trace.log(
            f"persona: listening (up to {simulation.max_turns} turn(s), "
            f"{simulation.max_duration_s:g}s, {simulation.max_silence_s:g}s of silence)"
        )
        # Set when the persona hangs up on its own last line: the run then
        # waits for the bot's reply to it, or this long, before ending.
        closing_ends: float | None = None
        # Whether the bot hears the persona speaking, by its own reports.
        bot_hears_persona = False
        while self._ended_by is None:
            waits = [deadline, self._lull_ends()]
            waits += [closing_ends] if closing_ends is not None else []
            try:
                event = await self._stream.next_any(min(waits))
            except TimeoutError:
                now = time.monotonic()
                if closing_ends is not None:
                    # The persona already hung up; the bot's reply was a courtesy.
                    self._trace.log("persona: no closing reply from the bot; ending the call")
                    self._ended_by = "end_call"
                    break
                if now >= deadline:
                    self._ended_by = "max_duration"
                    break
                if self._lull_ends() > now:
                    continue
                if self._stream.persona_asked_at is not None:
                    self._ended_by = "error"
                    failures.append(
                        self._harness_failure(
                            f"the persona's LLM gave no reply within {PERSONA_REPLY_TIMEOUT_S:g}s"
                        )
                    )
                    break
                self._ended_by = "silence"
                break
            self._observe_new_events()
            if event["type"] == END_CALL_EVENT:
                # The bot still gets its turn if the persona hung up on its own
                # last line.
                if not self._conversation.user_spoke_last:
                    self._ended_by = "end_call"
                else:
                    self._trace.log("persona: hung up; waiting for the bot's closing turn")
                    closing_ends = self._closing_reply_deadline(bot_hears_persona)
            elif event["type"] in ("user_started_speaking", "user_stopped_speaking"):
                bot_hears_persona = event["type"] == "user_started_speaking"
                if closing_ends is not None:
                    closing_ends = self._closing_reply_deadline(bot_hears_persona)
            elif event["type"] in ("bot_started_speaking", "bot_stopped_speaking"):
                if closing_ends is not None:
                    closing_ends = self._closing_reply_deadline(bot_hears_persona)
            elif event["type"] == BOT_ENDED_EVENT:
                self._ended_by = "bot"
            elif event["type"] == HARNESS_ERROR_EVENT:
                self._ended_by = "error"
                failures.append(self._harness_failure(event.get("text", "")))
            elif event["type"] == PERSONA_TURN_EVENT:
                self._turns += 1
                await self._report("user", event.get("text", ""))
                # A persona that hung up on this turn has its end_call event
                # next, which leaves the bot its closing turn.
                if self._turns >= simulation.max_turns and self._end_call is None:
                    self._ended_by = "max_turns"
            elif event["type"] == self._bot_said and event.get("text"):
                await self._report("bot", event["text"])
                # What an interruption cut the bot off in is not its reply.
                if closing_ends is not None and not event.get("stale"):
                    self._ended_by = "end_call"
        self._ended_at = self._stream.elapsed()
        # The persona has said its last word either way: nothing the bot says
        # from here on gets an answer, and a reply still being written never
        # goes out.
        await self._client.hang_up()
        await self._client.cut_off_persona()
        self._duration_s = round(time.monotonic() - started, 3)
        self._trace.log(f"persona: ended by {self._ended_by} after {self._turns} turn(s)")
        if self._ended_by == "bot":
            await self._report_last_words()
        # Whatever the bot said last closes the conversation.
        self._observe_new_events()
        self._conversation.end_bot_turn()
        await self._report("ended", self._ended_by)
        if failures:
            return failures
        return await self._judge_conversation()

    def result(
        self,
        *,
        failures: list[EvalAssertionFailure],
        duration_ms: int,
        events_seen: list[dict],
        debug_log: list[str],
        skipped: str | None = None,
    ) -> EvalSimulationResult:
        """The run's result; a run-level failure makes it an error, not a goal failure."""
        error = skipped or ("; ".join(f.reason for f in failures) if failures else None)
        return EvalSimulationResult(
            simulation_name=self._simulation.name,
            succeeded=self._succeeded and error is None,
            reason=error or self._reason,
            confidence=self._goal_confidence,
            probabilities=self._goal_probabilities,
            error=error,
            metrics=self._metrics,
            messages=self.conversation(),
            conversation=self._conversation.messages,
            turns=self._turns,
            ended_by=self._ended_by or "error",
            end_call=self._end_call,
            duration_ms=duration_ms,
            events_seen=events_seen,
            debug_log=debug_log,
            success=self._simulation.success,
            failure_kind=failures[0].kind if failures else None,
            bot_metrics=self.bot_metrics(),
        )

    def timeline(self) -> list[dict]:
        """The conversation as the events told it, each line with the tool calls made by then.

        A bot turn is everything the bot said between two persona turns, however
        turn detection or a function call split it; a turn in which the bot said
        nothing is not a turn.
        """
        lines: list[dict] = []
        evidence: list[str] = []
        for message in self._conversation.messages:
            if message["role"] == "tool_call":
                evidence.extend(EvalSimulationJudge.call_lines(message))
            else:
                lines.append(
                    {
                        "role": message["role"],
                        "content": message["content"],
                        "evidence": evidence[:],
                    }
                )
        return lines

    @deprecated(
        "`EvalSimulationDriver.transcript` is deprecated since 1.11.0 and will be removed in "
        "2.0.0. No replacement."
    )
    def transcript(self) -> list[dict]:
        """The conversation as the judge sees it: the lines, each tool call in place before the line it preceded.

        .. deprecated:: 1.11.0
            No replacement: the judge keeps the conversation it judges.
            Will be removed in 2.0.0.
        """
        entries: list[dict] = []
        for message in self._conversation.messages:
            if message["role"] == "tool_call":
                entries.extend(
                    {"role": "tool", "content": c} for c in EvalSimulationJudge.call_lines(message)
                )
            else:
                entries.append({"role": message["role"], "content": message["content"]})
        return entries

    def conversation(self) -> list[dict]:
        """The conversation with the persona as ``user`` and the bot as ``assistant``, without the tool calls."""
        return [
            {"role": message["role"], "content": message["content"]}
            for message in self._conversation.messages
            if message["role"] != "tool_call"
        ]

    def tool_calls(self) -> list[str]:
        """The bot's function calls in order, one line each; a cancelled call is listed as cancelled."""
        lines = []
        for message in self._conversation.messages:
            if message["role"] == "tool_call":
                lines.extend(EvalSimulationJudge.call_lines(message))
        return lines

    def _lull_ends(self) -> float:
        """When a lull ends the run: the persona's reply timeout while it owes one, else the silence cap."""
        if self._stream.persona_asked_at is not None:
            return self._stream.persona_asked_at + PERSONA_REPLY_TIMEOUT_S
        return self._stream.last_activity + self._simulation.max_silence_s

    def _closing_reply_deadline(self, bot_hears_persona: bool) -> float:
        """When the closing reply wait runs out: never while either side is speaking."""
        if bot_hears_persona or self._stream.bot_speaking:
            return math.inf
        return time.monotonic() + CLOSING_REPLY_WAIT_S

    async def _report(self, status: str, text: str) -> None:
        """Emit one line of the conversation, or its end, as progress."""
        await self._progress(EvalSimulationProgress(status=status, text=text, turn=self._turns))

    async def _report_last_words(self) -> None:
        """Wait for what the bot said before hanging up to close into a turn, and report it."""
        await self._stream.wait_bot_transcribed(BOT_ENDED_WAIT_S)
        for event in self._stream.events_seen[self._observed :]:
            if event["type"] == self._bot_said and event.get("text"):
                await self._report("bot", event["text"])

    def _harness_failure(self, text: str) -> EvalAssertionFailure:
        """The failure a harness pipeline error becomes: the run's error, scored against the current turn."""
        self._trace.log(f"error: harness pipeline: {text}")
        return EvalAssertionFailure(
            turn_index=self._turns,
            expectation_index=-1,
            event_name="<harness>",
            reason=text,
            kind="error",
        )

    async def _on_end_call(self, params: FunctionCallParams) -> None:
        """The persona's ``end_call``: note its claim and end the conversation."""
        arguments = params.arguments or {}
        self._end_call = {
            "success": bool(arguments.get("success", False)),
            "reason": str(arguments.get("reason", "")),
        }
        # The call is the persona's last word: no follow-up response.
        await params.result_callback(
            {"status": "call ended"}, properties=FunctionCallResultProperties(run_llm=False)
        )
        # The persona answers nothing more. The run hears of the call once the
        # reply that made it has gone out, so that reply's turn comes first.
        await self._client.hang_up()
        await self._client.report_end_call(
            {"type": END_CALL_EVENT, "text": self._end_call["reason"], **self._end_call}
        )

    def _observe_new_events(self) -> None:
        """Read the stream's events not yet read into the conversation."""
        events = self._stream.events_seen
        while self._observed < len(events):
            event = events[self._observed]
            self._observed += 1
            kind = event["type"]
            name = event.get("name") or "?"
            if kind == self._bot_said and event.get("text"):
                self._conversation.add_assistant_message(event["text"])
            elif kind == PERSONA_TURN_EVENT:
                self._conversation.add_user_message(event.get("text") or "")
            elif kind == "function_call":
                self._conversation.add_tool_call(
                    name, event.get("args") or {}, event.get("tool_call_id")
                )
            elif kind == "function_call_stopped" and (event.get("args") or {}).get("cancelled"):
                self._conversation.cancel_tool_call(name, event["args"].get("tool_call_id"))

    async def _judge_conversation(self) -> list[EvalAssertionFailure]:
        """Score the measured metrics, then ask the judge once about the goal and every judged criterion.

        A judge that answers nothing usable about the goal is the run's
        error, not a verdict on the bot.
        """
        measured = {
            metric.name: self._measure(metric)
            for metric in self._simulation.metrics
            if metric.measure is not None
        }
        if self._judge is None:
            self._metrics.extend(measured.values())
            self._reason = "no judge configured"
            return []
        judgement = await EvalSimulationJudge(
            self._simulation, judge=self._judge, trace=self._trace
        ).judge(self._conversation.messages)
        judged = {metric.name: metric for metric in judgement.metrics}
        self._metrics.extend(
            measured.get(metric.name) or judged[metric.name] for metric in self._simulation.metrics
        )
        self._succeeded = judgement.goal.verdict == "yes"
        self._reason = judgement.goal.reason
        self._goal_confidence = judgement.goal.confidence
        self._goal_probabilities = judgement.goal.probabilities
        if judgement.goal.verdict == "none":
            self._trace.log(f"judge: no verdict on the goal: {self._reason}")
            return [
                EvalAssertionFailure(
                    turn_index=self._turns,
                    expectation_index=-1,
                    event_name="<judge>",
                    reason=self._reason,
                    kind="judge_no_verdict",
                )
            ]
        self._trace.log(
            f"judge: goal {'achieved' if self._succeeded else 'not achieved'}: {self._reason}"
        )
        return []

    def _measure(self, metric: EvalSimulationMetric) -> EvalSimulationMetricScore:
        """A measured metric's outcome: its value against its range, or the bot's calls against the list."""
        score: float | None
        if metric.measure == "function_calls":
            value, passed, reason = self._calls_outcome(metric)
            score = 1.0 if passed else 0.0
            failure_kind = None if passed else "function_calls"
        else:
            value, described = self._measurement(metric.measure or "")
            low, high = metric.min_value, metric.max_value
            if low is not None and high is not None:
                bound = f"between {low:g} and {high:g}"
            elif high is not None:
                bound = f"at most {high:g}"
            else:
                bound = f"at least {low:g}"
            reason = f"{described}, {bound}"
            if value is None:
                score, passed, failure_kind = None, False, "error"
            else:
                inside = (low is None or value >= low) and (high is None or value <= high)
                score, passed = (1.0 if inside else 0.0), inside
                failure_kind = None if inside else "out_of_range"
        self._trace.log(
            f"measure: {metric.name} = {'unscored' if score is None else f'{score:.2f}'}"
            f"{'' if passed else ' (failed)'}: {reason}"
        )
        return EvalSimulationMetricScore(
            name=metric.name,
            score=score,
            passed=passed,
            reason=reason,
            value=value,
            failure_kind=failure_kind,
        )

    def _measurement(self, measure: str) -> tuple[float | None, str]:
        """A measure's value for this run, and the phrase that reports it."""
        if measure == "turns":
            return float(self._turns), f"{self._turns} persona turn(s)"
        if measure == "duration":
            return self._duration_s, f"{self._duration_s:.1f} s"
        if measure == "words":
            longest = max(
                (
                    count_spoken_words(line["content"])
                    for line in self.conversation()
                    if line["role"] == "assistant"
                ),
                default=None,
            )
            if longest is None:
                return None, "no reply to measure"
            return float(longest), f"longest reply {longest} words"
        if measure == "latency":
            latencies, unanswered = self._reply_latencies()
            slowest = max(
                latencies + ([unanswered] if unanswered is not None else []), default=None
            )
            if slowest is None:
                return None, "no reply to time"
            start = "the persona stopping" if self._simulation.user_audio else "the persona's send"
            end = "the bot starting to speak" if self._simulation.bot_audio else "the first token"
            reason = f"slowest reply {slowest:.2f} s from {start} to {end}"
            if unanswered is not None and slowest == unanswered:
                reason += f", the last turn unanswered when the run ended by {self._ended_by}"
            return slowest, reason
        raise ValueError(f"unknown measure {measure!r}")

    def _reply_latencies(self) -> tuple[list[float], float | None]:
        """Seconds from each persona turn to the start of the bot's reply, and the wait of one never answered.

        Each end follows its own side's modality. The start is the persona's
        send for text input, and the bot noticing the persona stop for spoken
        input, which the bot reports only for audio and only once its turn
        strategy has decided the persona is done, so the bot's end-of-turn
        wait is left out. The end is the first LLM
        token of a reply that has text, for a text judge, and the bot starting
        to speak, for an audio judge. An LLM response that only calls a
        function has no text, so it is not the reply. The bot's report of its
        first spoken word isn't used as the end: it lags the audio by about
        0.1 s with a TTS that reports word timestamps, and by the whole first
        sentence with an HTTP TTS that doesn't, which sends a sentence's text
        after its audio.

        A turn still unanswered when the run ends by silence or its time limit
        was owed a reply, so the wait up to the end is returned as a lower
        bound on its latency. Under the time limit that bound can be short.
        After an ``end_call``, the turn limit, or the bot leaving, no reply
        was owed, and nothing is returned for it.
        """
        sent = "user_stopped_speaking" if self._simulation.user_audio else PERSONA_TURN_EVENT
        if self._simulation.bot_audio:
            replied, needs_text = "bot_started_speaking", False
        else:
            replied, needs_text = "llm_response", True
        latencies: list[float] = []
        sent_at: float | None = None
        for event in self._stream.events_seen:
            if event["type"] == sent:
                sent_at = event.get("at")
            elif (
                event["type"] == replied
                and sent_at is not None
                and (event.get("text") or not needs_text)
            ):
                first_word = event.get("started_at", event.get("at"))
                if first_word is not None:
                    latencies.append(round(max(0.0, first_word - sent_at), 3))
                sent_at = None
        unanswered = None
        if (
            sent_at is not None
            and self._ended_at is not None
            and self._ended_by in ("silence", "max_duration")
        ):
            unanswered = round(max(0.0, self._ended_at - sent_at), 3)
        return latencies, unanswered

    def _calls_outcome(self, metric: EvalSimulationMetric) -> tuple[float, bool, str]:
        """The ``function_calls`` measure: the count, whether the calls match the list, and a reason naming the calls made against it."""
        made = self._calls_made()
        expected = metric.calls or []
        miscounted = [spec for spec in expected if not _made_as_listed(spec, made)]
        unlisted = [c for c in made if not any(_call_matches(spec, c) for spec in expected)]
        described = ", ".join(c.signature for c in made) or "no calls"
        wanted = ", ".join(spec.signature for spec in expected) or "none"
        return float(len(made)), not miscounted and not unlisted, f"{described}, expected {wanted}"

    def _calls_made(self) -> list[EvalFunctionCall]:
        """The bot's function calls in order, less the ones it cancelled."""
        return [
            EvalFunctionCall(name=message["name"], args=message["arguments"])
            for message in self._conversation.messages
            if message["role"] == "tool_call" and not message["cancelled"]
        ]
