#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Matching a scenario's expectations against the bot's events.

:class:`ExpectationMatcher` waits on the run's
:class:`~pipecat.evals.events.EvalEventStream` for the event an expectation
names and verifies it: a payload check, a judge verdict, the aggregation of a
reply across its segments, the any-order matching of a turn's function calls,
and the inverted ``absent:`` check.
"""

import json
import re
import time

from loguru import logger

from pipecat.evals.events import EvalBotEndedError, EvalEventStream
from pipecat.evals.judge import EvalJudge, JudgeVerdict
from pipecat.evals.results import EvalAssertionFailure, EvalEarVerdict, EvalTrace
from pipecat.evals.script import FUNCTION_CALL_EVENTS, EvalExpectation

# How long a judge's "no" waits for more of the reply once the bot has stopped
# speaking: the transcription of its last sentence lands after the stop.
JUDGE_NO_GRACE_S = 2.0


def _call_matches(event: dict, name: str | None, args: dict | None) -> bool:
    """Whether a call event is the one a ``calls:`` entry names, with the arguments it gives."""
    if name is not None and event.get("name") != name:
        return False
    if args is None:
        return True
    actual = event.get("args") or {}
    return all(actual.get(k) == v for k, v in args.items())


class ExpectationMatcher:
    """Matches one expectation at a time against the event stream.

    Expected events must appear in order, with unmatched events allowed in
    between. A reply with a content check aggregates its segments and
    re-checks on each, so an interim "Let me check" is rolled past rather
    than taken for the answer. A turn's function calls match by name in any
    order.
    """

    def __init__(self, *, stream: EvalEventStream, judge: EvalJudge | None, trace: EvalTrace):
        """Initialize the matcher.

        Args:
            stream: The bot's events, consumed as expectations match.
            judge: The judge for ``eval:`` assertions, or ``None`` when the
                scenario has none.
            trace: The run's trace, for the matcher's progress.
        """
        self._stream = stream
        self._judge = judge
        self._trace = trace
        # Text content of the most recently matched event (the bot's response, or
        # a user transcript), surfaced to verbose progress. Empty for events with
        # no text (llm_started, function_call, speaking events).
        self.last_match_text: str = ""
        # Each jury ear's verdict on the most recently judged reply; empty
        # without a jury.
        self.last_ear_verdicts: list[EvalEarVerdict] = []
        # When the most recent expectation matched, so an absence check can tell
        # a reply that began after it from the rest of the one it matched.
        self._last_match_at: float = 0.0

    def reset_turn(self) -> None:
        """Forget the previous turn's events."""
        self._stream.begin_turn()

    async def match(
        self,
        expectation: EvalExpectation,
        anchor: float,
        budget_ms: int,
        turn_idx: int,
        exp_idx: int,
    ) -> EvalAssertionFailure | None:
        """Wait for the expected event and verify it.

        Stale bot output is not filtered here: the stream drops it on an
        interruption and the driver before each send.

        Args:
            expectation: The expectation to match.
            anchor: Monotonic time the turn's budget is measured from.
            budget_ms: The expectation's latency budget.
            turn_idx: Index of the turn, for the failure record.
            exp_idx: Index of the expectation within the turn, for the record.

        Returns:
            The failure, or ``None`` when the expectation is satisfied.

        Raises:
            TimeoutError: When no matching event arrives at all (so the caller
                can report "no matching event arrived"). A response that arrives
                but never satisfies the content check returns a failure instead.
            EvalBotEndedError: When the bot ends the call before the expectation
                is met. An ``absent:`` expectation is met instead, since the
                event can no longer arrive.
        """
        deadline = anchor + (budget_ms / 1000.0)
        self.last_match_text = ""
        self.last_ear_verdicts = []

        if expectation.absent:
            return await self._match_absent(expectation, deadline, budget_ms, turn_idx, exp_idx)
        # Where in the turn the expectation looks for its event from: only what
        # arrives from here on, or back from the start of the turn.
        since = 0 if expectation.check_from == "turn_start" else self._stream.turn_position
        if expectation.aggregates:
            return await self._match_aggregating(
                expectation, deadline, budget_ms, turn_idx, exp_idx, since
            )
        if expectation.event in FUNCTION_CALL_EVENTS:
            # A call expectation holds the set of calls the turn should make; it
            # completes only when all are found, in any order (a response
            # arriving doesn't short-circuit it).
            return await self._match_function_calls(expectation, deadline, turn_idx, exp_idx, since)
        if expectation.event == "metrics":
            return await self._match_metrics(expectation, deadline, since)
        return await self._match_one(expectation, deadline, turn_idx, exp_idx, since)

    async def _match_one(
        self, expectation: EvalExpectation, deadline: float, turn_idx: int, exp_idx: int, since: int
    ) -> EvalAssertionFailure | None:
        """Match a single event and check its payload and judge assertion."""
        self._trace.log(f"match: waiting for {expectation.event!r}")
        event = await self._stream.next_event(expectation.event, deadline, since=since)
        payload_failure = self._check_payload(event, expectation, turn_idx, exp_idx)
        if payload_failure:
            return payload_failure
        judge_failure = await self._check_judge(event, expectation, turn_idx, exp_idx)
        if judge_failure is None:
            self.last_match_text = self._match_summary(event)
            self._last_match_at = time.monotonic()
        return judge_failure

    async def _match_metrics(
        self, expectation: EvalExpectation, deadline: float, since: int
    ) -> EvalAssertionFailure | None:
        """Match the next metrics report holding the expected kind of metric.

        A report without it is passed over, as an event of another type is: a
        bot sends several per turn, and which one comes first is not the bot's
        behavior.
        """
        self._trace.log(
            f"match: waiting for 'metrics' ({expectation.metric or 'any'}"
            + (f" from {expectation.processor!r})" if expectation.processor else ")")
        )

        def wanted(event: dict) -> dict[str, list]:
            return matching_metrics(event, expectation.metric, expectation.processor)

        event = await self._stream.next_event(
            "metrics", deadline, since=since, accept=lambda event: bool(wanted(event))
        )
        self.last_match_text = json.dumps(wanted(event), separators=(",", ":"))
        self._last_match_at = time.monotonic()
        return None

    async def _match_aggregating(
        self,
        expectation: EvalExpectation,
        deadline: float,
        budget_ms: int,
        turn_idx: int,
        exp_idx: int,
        since: int,
    ) -> EvalAssertionFailure | None:
        """Accumulate reply segments until the content check passes or fails."""
        if expectation.eval is not None and self._judge is None:
            return self._failure(
                expectation,
                turn_idx,
                exp_idx,
                "scenario uses 'eval:' but no judge could be built",
                "no_judge",
            )

        check = "+".join(
            name
            for name, val in (
                ("text_contains", expectation.text_contains),
                ("eval", expectation.eval),
            )
            if val is not None
        )
        self._trace.log(f"match: waiting for {expectation.event!r} ({check})")
        aggregate = ""
        # A jury's transcripts of the reply so far, by ear, and how many of the
        # reply's segments the judge's conversation holds.
        ears: dict[str, str] = {}
        segments = 0
        last_reason = ""
        seen_any = False
        pending: dict | None = None
        while True:
            if pending is not None:
                event, pending = pending, None
            else:
                try:
                    event = await self._stream.next_event(expectation.event, deadline, since=since)
                except TimeoutError:
                    if not seen_any:
                        raise  # no response at all: the caller reports the missing event
                    return self._unsatisfied(expectation, turn_idx, exp_idx, budget_ms, last_reason)

            seen_any = True
            delta = self._event_text(event)
            aggregate += delta
            for ear, text in (event.get("ears") or {}).items():
                ears[ear] = f"{ears[ear]} {text}".strip() if ears.get(ear) else text
            versions = list(ears.values()) if ears else [aggregate]
            excluded = self._text_excluded(versions, expectation, turn_idx, exp_idx)
            if excluded is not None:
                return excluded
            # Feed each segment to the judge as its own assistant message, so it
            # judges the bot's reply in the conversation's context (the cumulative
            # `aggregate` is kept only for text_contains and the match summary).
            if expectation.eval is not None and self._judge is not None:
                self._judge.add_assistant_message(delta)
                segments += 1 if delta.strip() else 0
            status, reason = await self._evaluate_aggregate(
                aggregate, expectation, ears=ears, segments=segments
            )
            self._trace.log(f"eval: {status} (aggregate={aggregate.strip()!r}) {reason}")
            for v in self.last_ear_verdicts:
                mark = "✓" if v.passed else "✗"
                self._trace.log(f"ear: {mark} {v.ear} (said={v.said!r}) {v.reason}")
            if status == "no_verdict":
                return self._failure(
                    expectation,
                    turn_idx,
                    exp_idx,
                    reason,
                    "judge_no_verdict",
                    said=aggregate.strip(),
                )
            if status == "pass":
                # One ear must satisfy text_contains and text_matches together:
                # mixing ears would pass on a reply no single ear heard.
                witnesses = (
                    [t for t in versions if self._text_contains(t, expectation.text_contains)]
                    if expectation.text_contains is not None
                    else versions
                )
                unmatched = self._text_unmatched(witnesses, expectation, turn_idx, exp_idx)
                if unmatched is not None:
                    return unmatched
                self.last_match_text = self._satisfying_text(aggregate, ears, expectation)
                self._last_match_at = time.monotonic()
                return None
            if status == "fail":
                # Only the judge can affirmatively fail an aggregate, and only
                # once the reply is complete: a "no" on a reply still being
                # spoken, or whose last sentence is still being transcribed, is
                # a "continue" that the next segment may turn into a "yes".
                pending = await self._rest_of_reply(expectation.event, deadline, since)
                if pending is None:
                    return self._failure(
                        expectation, turn_idx, exp_idx, reason, "judge_no", said=aggregate.strip()
                    )
                self._trace.log("eval: no, but the reply goes on: judging the rest")
            # "continue": wait for the next segment, separated by a space so
            # sentences don't run together (e.g. "...that. The weather...").
            aggregate += " "
            last_reason = reason

    async def _rest_of_reply(self, event_type: str, deadline: float, since: int) -> dict | None:
        """The next segment of a reply the judge rejected, or ``None`` when the reply is over.

        While the bot is speaking the next segment is awaited within the turn's
        budget; once it has stopped, only for the grace its last sentence's
        transcription needs.
        """
        if self._stream.bot_speaking:
            until = deadline
        else:
            until = min(deadline, time.monotonic() + JUDGE_NO_GRACE_S)
        try:
            return await self._stream.next_event(event_type, until, since=since)
        except (TimeoutError, EvalBotEndedError):
            return None

    def _unsatisfied(
        self,
        expectation: EvalExpectation,
        turn_idx: int,
        exp_idx: int,
        budget_ms: int,
        last_reason: str,
    ) -> EvalAssertionFailure:
        """The failure of a reply that never satisfied its check within the budget.

        With ``eval:`` the judge kept saying ``continue``; without it the only
        way to be unsatisfied is a missing substring.
        """
        self._trace.log(f"eval: timeout, not satisfied: {last_reason}")
        return self._failure(
            expectation,
            turn_idx,
            exp_idx,
            f"not satisfied within {budget_ms}ms: {last_reason}",
            "judge_continue" if expectation.eval is not None else "text_mismatch",
        )

    async def _match_absent(
        self,
        expectation: EvalExpectation,
        deadline: float,
        budget_ms: int,
        turn_idx: int,
        exp_idx: int,
    ) -> EvalAssertionFailure | None:
        """Pass when no event of this type arrives before the deadline; an arriving one fails at once, with its content.

        A reply reaches the stream in segments, one per pause in the bot's
        speech, so a ``response`` that continues the reply an earlier
        expectation matched is not a new one: only a response the bot began
        after that match counts.
        """
        self._trace.log(f"match: expecting NO {expectation.event!r} for {budget_ms}ms")
        while True:
            try:
                event = await self._stream.next_event(expectation.event, deadline)
            except TimeoutError:
                # The quiet window held: absence confirmed.
                self.last_match_text = f"no {expectation.event!r} for {budget_ms}ms"
                return None
            except EvalBotEndedError:
                self.last_match_text = f"no {expectation.event!r} before the bot ended the call"
                return None
            if expectation.event == "response" and not self._reply_began_after_last_match():
                self._trace.log(
                    f"absent: the matched reply goes on, not a new one: "
                    f"{self._match_summary(event)!r}"
                )
                continue
            break
        return self._failure(
            expectation,
            turn_idx,
            exp_idx,
            f"expected no {expectation.event!r} within {budget_ms}ms, "
            f"but one arrived: {self._match_summary(event)}",
            "unexpected_event",
        )

    def _reply_began_after_last_match(self) -> bool:
        """Whether the bot started a reply since the most recent match, by its LLM or its speech."""
        times = self._stream.latest_event_times
        began = max(times.get("llm_started", 0.0), times.get("bot_started_speaking", 0.0))
        return began > self._last_match_at

    async def _match_function_calls(
        self,
        expectation: EvalExpectation,
        deadline: float,
        turn_idx: int,
        exp_idx: int,
        since: int,
    ) -> EvalAssertionFailure | None:
        """Match every call in the expectation, in any order, within the budget; else a failure naming the call that was missing or whose args did not match.

        The calls are looked for from ``since`` on, so they may arrive in any
        order, and a call the LLM corrects and repeats still satisfies it.

        With ``eval:``, each matched call is also put to the judge, and the
        first one it rejects fails the expectation.
        """
        if expectation.eval is not None and self._judge is None:
            return self._failure(
                expectation,
                turn_idx,
                exp_idx,
                "scenario uses 'eval:' but no judge could be built",
                "no_judge",
            )

        matched: list[str] = []
        for spec in expectation.calls or []:
            want = spec.args or None
            self._trace.log(f"match: waiting for {expectation.event!r} ({spec.signature})")
            try:
                event = await self._stream.next_event(
                    expectation.event,
                    deadline,
                    since=since,
                    accept=lambda ev, name=spec.name, args=want: _call_matches(ev, name, args),
                )
            except TimeoutError:
                # A call of the right name with the wrong arguments is a different
                # failure from the call never being made, and the bot's arguments
                # are what the reader needs to see.
                near = [
                    ev.get("args")
                    for ev in self._stream.unclaimed_since(since)
                    if ev.get("type") == expectation.event
                    and (spec.name is None or ev.get("name") == spec.name)
                ]
                if want is not None and near:
                    return self._failure(
                        expectation,
                        turn_idx,
                        exp_idx,
                        f"no {spec.name!r} call had args {want!r} (saw {near!r})",
                        "function_args_mismatch",
                    )
                if spec.name and not any(
                    self._stream.latest_event_times.get(kind) for kind in FUNCTION_CALL_EVENTS
                ):
                    return self._failure(
                        expectation,
                        turn_idx,
                        exp_idx,
                        f"the bot made no function calls - does it have a {spec.name!r} tool call?",
                        "missing_function_call",
                    )
                missing = spec.name or "any function"
                seen = ", ".join(matched) if matched else "none"
                return self._failure(
                    expectation,
                    turn_idx,
                    exp_idx,
                    f"function call {missing!r} not seen (matched: {seen})",
                    "missing_function_call",
                )
            judge_failure = await self._check_call_judge(event, expectation, turn_idx, exp_idx)
            if judge_failure:
                return judge_failure
            matched.append(str(event.get("name")))

        self.last_match_text = ", ".join(matched) or "function call"
        self._last_match_at = time.monotonic()
        return None

    async def _check_call_judge(
        self,
        event: dict,
        expectation: EvalExpectation,
        turn_idx: int,
        exp_idx: int,
    ) -> EvalAssertionFailure | None:
        """Put a matched call to the judge if ``eval:`` was set on the expectation.

        The judge is asked about the call by name and arguments, in the light
        of the spoken conversation so far. A call is not a partial reply, so a
        ``continue`` fails it like a ``no``.
        """
        if expectation.eval is None:
            return None
        # _match_function_calls fails before matching when there is no judge.
        assert self._judge is not None
        name = str(event.get("name") or "?")
        args = event.get("args") or {}
        with logger.contextualize(eval_pipeline="judge"):
            verdict = await self._judge.evaluate_call(name, args, expectation.eval)
        self._trace.log(f"eval: {verdict.verdict} ({self._match_summary(event)}) {verdict.reason}")
        if verdict.passed:
            return None
        return self._failure(
            expectation,
            turn_idx,
            exp_idx,
            f"eval {expectation.eval!r} on {self._match_summary(event)}: "
            f"judge said {verdict.verdict} — {verdict.reason}",
            _judge_failure_kind(verdict),
        )

    async def _evaluate_aggregate(
        self,
        aggregate: str,
        expectation: EvalExpectation,
        *,
        ears: dict[str, str] | None = None,
        segments: int = 0,
    ) -> tuple[str, str]:
        """Check the accumulated reply text: ``pass``, ``fail``, or ``continue`` for more text.

        A missing substring is ``continue``; only the judge can ``fail``, and a
        failed judge call is ``no_verdict``. With a jury's ``ears``, any ear's
        transcript may satisfy ``text_contains``, and the judge evaluates each
        ear's transcript in place of the reply's ``segments``.
        """
        versions = list(ears.values()) if ears else [aggregate]
        if expectation.text_contains is not None and not any(
            self._text_contains(text, expectation.text_contains) for text in versions
        ):
            return ("continue", f"does not contain {expectation.text_contains!r}")

        if expectation.eval is not None and ears:
            return await self._evaluate_jury(ears, expectation, segments)

        if expectation.eval is not None:
            if not aggregate.strip():
                return ("continue", "no response text yet")
            # match() guarantees a judge exists before aggregating eval:.
            assert self._judge is not None
            with logger.contextualize(eval_pipeline="judge"):
                # The reply segments were added to the judge's conversation in the
                # aggregation loop; the judge evaluates that context, not `aggregate`.
                verdict = await self._judge.evaluate(
                    expectation.eval, allow_continue=expectation.allow_continue
                )
            return _aggregate_status(verdict)

        return ("pass", "")

    async def _evaluate_jury(
        self, ears: dict[str, str], expectation: EvalExpectation, segments: int
    ) -> tuple[str, str]:
        """Judge each jury ear's transcript: any ``pass`` passes, else any ``continue`` waits.

        Every ear failing fails; failed judge calls among the rest are ``no_verdict``.
        :attr:`last_ear_verdicts` holds each ear's verdict.
        """
        assert self._judge is not None
        results: list[tuple[str, str]] = []
        for said in ears.values():
            if not said.strip():
                results.append(("fail", "heard nothing"))
                continue
            with logger.contextualize(eval_pipeline="judge"):
                verdict = await self._judge.evaluate_reply(
                    expectation.eval or "",
                    said,
                    replaces=segments,
                    allow_continue=expectation.allow_continue,
                )
            results.append(_aggregate_status(verdict))
        self.last_ear_verdicts = [
            EvalEarVerdict(ear, said, status == "pass", reason)
            for (ear, said), (status, reason) in zip(ears.items(), results)
        ]
        for wanted in ("pass", "continue"):
            found = next((r for r in results if r[0] == wanted), None)
            if found is not None:
                return found
        if all(status == "fail" for status, _ in results):
            return results[0]
        return next(r for r in results if r[0] == "no_verdict")

    def _check_payload(
        self,
        event: dict,
        expectation: EvalExpectation,
        turn_idx: int,
        exp_idx: int,
    ) -> EvalAssertionFailure | None:
        """Apply payload-level checks to a matched event. Returns the first failure or None.

        A text check reads each jury ear's transcript when the event carries
        them: one satisfying ear satisfies the check.
        """
        texts = self._event_texts(event)
        # One ear must satisfy text_contains and text_matches together: mixing
        # ears would pass on a reply no single ear heard.
        witnesses = texts
        if expectation.text_contains is not None:
            witnesses = [t for t in texts if self._text_contains(t, expectation.text_contains)]
            if not witnesses:
                return self._failure(
                    expectation,
                    turn_idx,
                    exp_idx,
                    f"text {texts[0]!r} does not contain {expectation.text_contains!r}",
                    "text_mismatch",
                )
        excluded = self._text_excluded(texts, expectation, turn_idx, exp_idx)
        if excluded is not None:
            return excluded
        unmatched = self._text_unmatched(witnesses, expectation, turn_idx, exp_idx)
        if unmatched is not None:
            return unmatched
        if expectation.marker is not None:
            kind = event.get("kind")
            wanted = (
                ("short", "long") if expectation.marker == "incomplete" else (expectation.marker,)
            )
            if kind not in wanted:
                return self._failure(
                    expectation,
                    turn_idx,
                    exp_idx,
                    f"marker {self._event_text(event)!r} is {kind or 'of no known kind'}, "
                    f"expected {expectation.marker}",
                    "marker_mismatch",
                )
        problem = self._check_marker_format(event, expectation)
        if problem is not None:
            return self._failure(expectation, turn_idx, exp_idx, problem, "marker_format")
        return None

    def _check_marker_format(self, event: dict, expectation: EvalExpectation) -> str | None:
        """What is wrong with the shape of the response's raw text, if anything.

        The checks read the raw text the marker event carries against every
        marker the bot recognizes, so they see what the LLM wrote before the
        bot held any of it back.
        """
        if (
            expectation.marker_first is None
            and expectation.markers is None
            and expectation.text_after is None
        ):
            return None
        raw: str = event.get("raw") or ""
        known: list[str] = event.get("markers") or []
        found = sorted((raw.find(m), m) for m in known if m in raw)
        count = sum(raw.count(m) for m in known)
        first_at, first = found[0] if found else (-1, None)
        excerpt = repr(raw[:80])
        if expectation.markers is not None and count != expectation.markers:
            return f"raw text holds {count} marker(s), expected {expectation.markers}: {excerpt}"
        if expectation.marker_first is not None:
            is_first = first is not None and not raw[:first_at].strip()
            if is_first != expectation.marker_first:
                return (
                    f"raw text {'starts' if is_first else 'does not start'} with a marker, "
                    f"expected it {'to' if expectation.marker_first else 'not to'}: {excerpt}"
                )
        if expectation.text_after is not None:
            if first is None:
                return f"raw text holds no marker to check text after: {excerpt}"
            has_after = bool(raw[first_at + len(first) :].strip())
            if has_after != expectation.text_after:
                return (
                    f"raw text has {'text' if has_after else 'nothing'} after the marker, "
                    f"expected {'text' if expectation.text_after else 'nothing'}: {excerpt}"
                )
        return None

    async def _check_judge(
        self,
        event: dict,
        expectation: EvalExpectation,
        turn_idx: int,
        exp_idx: int,
    ) -> EvalAssertionFailure | None:
        """Run the judge assertion if ``eval:`` was set on this expectation."""
        if expectation.eval is None:
            return None

        if self._judge is None:
            return self._failure(
                expectation,
                turn_idx,
                exp_idx,
                "scenario uses 'eval:' but no judge could be built",
                "no_judge",
            )

        content = event.get("text") or event.get("transcript")
        if not content:
            return self._failure(
                expectation,
                turn_idx,
                exp_idx,
                f"event has no text/transcript to judge: {event!r}",
                "no_content",
            )

        self._judge.add_assistant_message(content)
        verdict = await self._judge.evaluate(
            expectation.eval, allow_continue=expectation.allow_continue
        )
        if not verdict.passed:
            return self._failure(
                expectation,
                turn_idx,
                exp_idx,
                f"eval {expectation.eval!r}: judge said "
                f"{'none' if verdict.verdict == 'none' else 'no'} — {verdict.reason}",
                _judge_failure_kind(verdict),
                said=content,
            )

        return None

    def _failure(
        self,
        expectation: EvalExpectation,
        turn_idx: int,
        exp_idx: int,
        reason: str,
        kind: str,
        *,
        said: str = "",
    ) -> EvalAssertionFailure:
        """Build the failure record for ``expectation``; ``said`` is the reply the judge rejected."""
        return EvalAssertionFailure(turn_idx, exp_idx, expectation.event, reason, kind, said)

    def _match_summary(self, event: dict) -> str:
        """A short label for a matched event: the call signature, or the event's text."""
        if event.get("type") == "function_call":
            args = event.get("args") or {}
            sig = ", ".join(f"{k}={v}" for k, v in args.items())
            return f"{event.get('name') or '?'}({sig})"
        return self._event_text(event)

    def _event_text(self, event: dict) -> str:
        """The text an event carries: reply events use ``text``, ``user_transcription`` ``transcript``."""
        return event.get("text") or event.get("transcript") or ""

    def _event_texts(self, event: dict) -> list[str]:
        """Each jury ear's transcript of the event, or the event's own text alone without one."""
        ears = event.get("ears")
        return list(ears.values()) if ears else [self._event_text(event)]

    def _satisfying_text(
        self, aggregate: str, ears: dict[str, str], expectation: EvalExpectation
    ) -> str:
        """The reply text to record for a passed expectation.

        The first passing jury ear's transcript; without a judge verdict, the
        first ear transcript holding ``text_contains``; else the aggregate.
        """
        passing = next((v for v in self.last_ear_verdicts if v.passed), None)
        if passing is not None:
            return passing.said
        if expectation.text_contains is not None and ears:
            return next(
                (t for t in ears.values() if self._text_contains(t, expectation.text_contains)),
                aggregate,
            )
        return aggregate

    def _text_excluded(
        self, texts: list[str], expectation: EvalExpectation, turn_idx: int, exp_idx: int
    ) -> EvalAssertionFailure | None:
        """The failure for ``text_excludes`` when every text holds it, else ``None``.

        ``texts`` is each jury ear's transcript of the reply, or the reply
        alone: one ear that heard the reply free of the string satisfies the
        check. An ear that heard nothing is no evidence either way.
        """
        heard = [text for text in texts if text.strip()]
        if (
            expectation.text_excludes is None
            or not heard
            or not all(self._text_contains(text, expectation.text_excludes) for text in heard)
        ):
            return None
        return self._failure(
            expectation,
            turn_idx,
            exp_idx,
            f"text {heard[0].strip()!r} contains {expectation.text_excludes!r}",
            "text_present",
        )

    def _text_unmatched(
        self, texts: list[str], expectation: EvalExpectation, turn_idx: int, exp_idx: int
    ) -> EvalAssertionFailure | None:
        """The failure for ``text_matches`` when no text matches every pattern, else ``None``.

        ``texts`` is each jury ear's transcript of the reply, or the reply
        alone: one ear matching all patterns satisfies the check. The failure
        names the first pattern the first text misses.
        """
        if not expectation.text_matches:
            return None
        if any(
            all(re.search(pattern, text) for pattern in expectation.text_matches) for text in texts
        ):
            return None
        missed = next(p for p in expectation.text_matches if not re.search(p, texts[0]))
        return self._failure(
            expectation,
            turn_idx,
            exp_idx,
            f"text {texts[0].strip()[:200]!r} does not match {missed!r}",
            "text_unmatched",
        )

    def _text_contains(self, content: str, needle: str) -> bool:
        """Whether ``needle`` occurs in ``content``, ignoring spacing."""
        return " ".join(needle.split()) in " ".join(content.split())


def matching_metrics(
    event: dict, metric: str | None = None, processor: str | None = None
) -> dict[str, list]:
    """The measurements of a ``metrics`` event that an expectation's filters take, by kind.

    The zero a pipeline reports for every processor as it starts is a
    placeholder, not a measurement, and is left out.

    Args:
        event: The ``metrics`` event.
        metric: The kind of metric to keep, or ``None`` for every kind.
        processor: Text the measuring processor's name must contain, or
            ``None`` for any processor.

    Returns:
        The kept measurements under their kind; empty when none is kept.
    """
    kept: dict[str, list] = {}
    for kind, entries in (event.get("data") or {}).items():
        if metric is not None and kind != metric:
            continue
        for entry in entries if isinstance(entries, list) else []:
            if not isinstance(entry, dict):
                continue
            value = entry.get("value")
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value == 0:
                continue
            if processor is not None and processor not in str(entry.get("processor", "")):
                continue
            kept.setdefault(kind, []).append(entry)
    return kept


def _judge_failure_kind(verdict: JudgeVerdict) -> str:
    """The kind of a check the judge didn't pass: a ``no``, or no verdict when its call failed."""
    return "judge_no_verdict" if verdict.verdict == "none" else "judge_no"


def _aggregate_status(verdict: JudgeVerdict) -> tuple[str, str]:
    """A judged reply's status (``pass``, ``fail``, ``continue``, ``no_verdict``) and reason."""
    if verdict.verdict == "none":
        return ("no_verdict", f"judge said none: {verdict.reason}")
    if verdict.verdict == "no":
        return ("fail", f"judge said no: {verdict.reason}")
    if verdict.verdict == "continue":
        return ("continue", f"judge said continue: {verdict.reason}")
    return ("pass", f"judge said yes: {verdict.reason}")
