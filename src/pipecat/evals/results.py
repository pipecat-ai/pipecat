#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""What an eval run produces.

Per-assertion failures, per-turn outcomes, the run's :class:`EvalScriptResult` (a
scenario) or :class:`EvalSimulationResult` (a simulation), the live progress
records, and the harness's own trace.
"""

import time
from dataclasses import dataclass, field

from pipecat.utils.deprecation import deprecated

# Categories for :attr:`EvalAssertionFailure.kind`, the stable key for grouping
# failures across runs. Each says how an assertion failed, so a repeated suite can
# report "10x timeout on turn 3" without parsing free-text reasons.
FAILURE_KINDS = (
    "timeout",  # no event of the expected type arrived within the budget
    "judge_no",  # the judge rejected the reply, or a function call's `eval:`
    "judge_continue",  # the judge never accepted the reply before the budget ran out
    "no_judge",  # the scenario uses `eval:` but no judge could be built
    "no_content",  # the matched event carried no text to judge
    "text_mismatch",  # `text_contains` not present in the event's text
    "text_present",  # `text_excludes` found in the event's text
    "text_unmatched",  # a `text_matches` pattern did not match the event's text
    "missing_function_call",  # an expected function call never arrived
    "function_args_mismatch",  # the call arrived with unexpected arguments
    "unexpected_event",  # an `absent:` expectation saw the event it forbade
    "send_after_timeout",  # a turn's `send_after` event never fired
    "bot_ended",  # the bot ended the call before a turn's send_after or expectation was met
    "connect_failed",  # never connected to the bot's eval transport
    "closed_before_ready",  # connected, but the bot closed the connection before bot-ready
    "handshake_timeout",  # connected, but the bot never sent bot-ready
    "audio_unsupported",  # bot-ready said the transport is off for audio the run uses
    "judge_no_verdict",  # a judge call failed, so it decided nothing
    "error",  # the harness itself raised (a sub-pipeline, the judge, ...), not the bot
)

# Statuses for :attr:`EvalScriptTurnResult.status`. ``not_run`` is distinct from a pass:
# a run that stops at the first failure leaves its later turns undriven, and
# counting those as passes would inflate any rate computed from the result.
TURN_STATUSES = ("passed", "failed", "not_run")


@dataclass
class EvalAssertionFailure:
    """A single failed assertion within an eval.

    Parameters:
        turn_index: Index of the turn that failed.
        expectation_index: Index of the expectation within the turn, or -1 for a
            turn-level failure (e.g. a ``send_after`` that never fired).
        event_name: The expectation's event name.
        reason: Human-readable explanation of the failure.
        kind: Machine-readable failure category, one of ``FAILURE_KINDS``. Says
            *how* the assertion failed (the judge rejected the reply, no event
            arrived, a function call was missing, ...), not what it means about
            the bot. ``reason`` is free text and differs on every run — often
            judge prose — so grouping failures across many runs keys on this.
        said: The bot's reply the judge rejected; empty for other failures.
    """

    turn_index: int
    expectation_index: int
    event_name: str
    reason: str
    kind: str
    said: str = ""

    def __str__(self) -> str:
        return (
            f"turn {self.turn_index} expectation {self.expectation_index} "
            f"({self.event_name}): {self.reason}"
        )


@dataclass
class EvalExpectationResult:
    """What one expectation of a turn resolved to, pass or fail.

    Parameters:
        expectation_index: Index of the expectation within the turn.
        event_name: The expectation's event name.
        passed: Whether the expectation was satisfied.
        matched: What it matched, in short, when it passed: the marker of an
            ``llm_marker``, a function call's signature, the text of a reply or
            a transcript. Empty for an event that carries no text, and on a
            failure, whose reason is in the turn's failures.
    """

    expectation_index: int
    event_name: str
    passed: bool
    matched: str = ""


@dataclass
class EvalScriptTurnResult:
    """Outcome of one turn within a scenario run.

    A turn's expectations share one deadline and stop at the first to time
    out, so the turn is the unit a run is scored by.

    Parameters:
        turn_index: Index of the turn in the scenario.
        status: One of ``TURN_STATUSES``. ``not_run`` means the run ended before
            reaching this turn — see
            :attr:`~pipecat.evals.script.EvalScriptScenario.stop_on_failure`.
        failures: The turn's failed assertions, in order; empty unless ``status``
            is ``failed``.
        expectations: What each expectation resolved to, in order, up to the
            one that timed out; what a passed run matched is only recorded here.
        duration_ms: Wall-clock time the turn took, in milliseconds; 0 when the
            turn was not run.
    """

    turn_index: int
    status: str = "not_run"
    failures: list[EvalAssertionFailure] = field(default_factory=list)
    expectations: list[EvalExpectationResult] = field(default_factory=list)
    duration_ms: int = 0


@deprecated(
    "`EvalTurnResult` is deprecated since 1.9.0 and will be removed in 2.0.0. "
    "Use `EvalScriptTurnResult` instead."
)
@dataclass
class EvalTurnResult(EvalScriptTurnResult):
    """Deprecated alias for :class:`EvalScriptTurnResult`.

    .. deprecated:: 1.9.0
        Use :class:`EvalScriptTurnResult` instead. Will be removed in 2.0.0.
    """


@dataclass
class EvalScriptResult:
    """Outcome of running a scenario in an :class:`~pipecat.evals.script_session.EvalScriptSession`.

    Parameters:
        scenario_name: Name of the scenario that was run.
        passed: Whether every assertion passed.
        failures: The assertions that failed, in order.
        turns: One :class:`EvalScriptTurnResult` per scenario turn, in order — what a
            per-turn pass rate is computed from, without needing the scenario
            file for a denominator. ``failures`` is these turns' failures
            flattened, plus any that belong to no turn (a failed connect).
        duration_ms: Wall-clock time the run took, in milliseconds.
        events_seen: Every friendly event observed apart from metrics, in
            arrival order, for diagnostics; :mod:`pipecat.evals.events` gives
            each event's keys. A ``function_call`` event holds the call's name
            and arguments when the bot reports them: the scenario's
            expectations, the run's
            :attr:`~pipecat.evals.session.EvalSessionParams.function_call_report_level`
            or the bot's own settings can ask for them.
        debug_log: Timestamped trace of the harness's own decisions (events
            received, audio transcribed, matcher progress), for diagnosing flaky
            runs. Saved per-scenario by the orchestrator alongside the bot log.
        skipped: When set, the scenario was not run (e.g. a ``tts_response``
            assertion without audio mode); the string is the reason. Such a result
            is neither passed nor failed.
        bot_metrics: Every metrics report the bot sent during the run, in
            order: ``at`` (seconds since the run's stream began) and ``data``,
            the report as the bot sent it, its measurements grouped by kind
            (``ttfb``, ``processing``, ``tokens``, ...). Empty for a bot that
            runs without metrics.
        function_calls: Every call the bot reported, in the order it made
            them: ``name``, ``args``, ``tool_call_id``, ``at``, ``cancelled``,
            and ``result``, what the call returned. Arguments and results are
            there only when the bot reports at the ``full`` level, which a
            simulation always asks for and a scripted scenario asks for when
            it asserts on arguments.
        bot_messages: Every message of its own making the bot sent (an
            ``RTVIServerMessageFrame``), in order: ``at`` and ``data``. A bot
            reports state it keeps for the run this way, such as a mock
            backend's records, for a check to read once the run is over.
    """

    scenario_name: str
    passed: bool
    failures: list[EvalAssertionFailure] = field(default_factory=list)
    turns: list[EvalScriptTurnResult] = field(default_factory=list)
    duration_ms: int = 0
    events_seen: list[dict] = field(default_factory=list)
    debug_log: list[str] = field(default_factory=list)
    skipped: str | None = None
    bot_metrics: list[dict] = field(default_factory=list)
    function_calls: list[dict] = field(default_factory=list)
    bot_messages: list[dict] = field(default_factory=list)


@deprecated(
    "`EvalResult` is deprecated since 1.9.0 and will be removed in 2.0.0. "
    "Use `EvalScriptResult` instead."
)
@dataclass
class EvalResult(EvalScriptResult):
    """Deprecated alias for :class:`EvalScriptResult`.

    .. deprecated:: 1.9.0
        Use :class:`EvalScriptResult` instead. Will be removed in 2.0.0.
    """


# How a simulation run came to an end, for :attr:`EvalSimulationResult.ended_by`.
SIMULATION_ENDINGS = (
    "end_call",  # the persona called its end_call tool
    "bot",  # the bot ended the call (it closed the connection)
    "max_turns",  # the persona's turn cap was reached
    "max_duration",  # the run's wall-clock cap was reached
    "silence",  # neither side did anything for ``max_silence_s``
    "error",  # the run did not complete (see ``error``)
)


@dataclass
class EvalSimulationTurnVerdict:
    """The judge's verdict on one bot turn, for a per-turn metric.

    Parameters:
        turn: The bot turn, 1-based, counting the turns in which the bot said
            something; it indexes the ``assistant`` messages of the run's
            conversation.
        passed: Whether the turn satisfied the criterion.
        reason: The explainer's one-sentence reason for the verdict, or the
            classifier's probabilities when nothing explained it.
        verdict: The judge's answer: ``yes``, ``no``, or ``none`` when it gave
            no verdict on the turn, which counts as a no.
        confidence: How sure the judge is of the verdict, from 0 to 1; ``None``
            when it gave none.
        probabilities: The probability of each outcome the classifier was
            offered; empty when it gave no verdict.
    """

    turn: int
    passed: bool
    reason: str
    verdict: str = "no"
    confidence: float | None = None
    probabilities: dict[str, float] = field(default_factory=dict)


@dataclass
class EvalSimulationMetricScore:
    """One quality metric's outcome for a simulation run.

    Parameters:
        name: The metric's name, from the simulation file.
        score: The share of the bot's turns the judge answered yes for, in
            0..1, each turn a yes or a no; ``None`` when there was no turn to
            judge.
        passed: Whether the metric let the run pass: its score reached its
            ``min_score``, or it has none.
        reason: What the score rests on: the turns that fell short and why,
            or that every turn passed.
        min_score: The score the metric needed, or ``None`` when it only
            reports.
        verdicts: The judge's verdict on each bot turn, in order; empty for a
            measured metric.
        value: What a measured metric measured, in its unit; ``None`` for a
            judged one, or when there was nothing to measure.
        failure_kind: How the metric failed, for grouping across runs: ``judge_no``
            when the judge rejected a turn, ``judge_no_verdict`` when it only
            left turns unanswered, ``out_of_range`` for a measure outside its
            bounds, ``function_calls`` for a call list that did not match,
            ``error`` when a required measurement was unavailable; ``None``
            when it passed.
        criterion: The criterion each bot turn was judged on, as the
            simulation worded it; ``None`` for a measured metric.
    """

    name: str
    score: float | None
    passed: bool = True
    reason: str = ""
    min_score: float | None = None
    verdicts: list[EvalSimulationTurnVerdict] = field(default_factory=list)
    value: float | None = None
    failure_kind: str | None = None
    criterion: str | None = None


@dataclass
class EvalSimulationResult:
    """Outcome of one run of a simulation.

    Parameters:
        simulation_name: Name of the simulation that was run.
        succeeded: Whether the judge decided the goal was achieved.
        reason: The judge's justification for ``succeeded``, or the error.
        error: When set, the run did not complete (a failed connect, a harness
            error); ``succeeded`` is then False and the run is neither a goal
            success nor a goal failure.
        failure_kind: What kind of failure ``error`` is, one of
            ``FAILURE_KINDS``: ``connect_failed`` for a bot that couldn't be
            reached, ``error`` for a failed harness service, and so on.
            ``None`` when no failure ended the run (it reached a verdict, or
            was skipped), and in saved results without the field.
        metrics: The quality metrics' outcomes.
        messages: The conversation, with the persona's turns as ``user`` messages
            and the bot's as ``assistant`` (the convention scenarios' judges use);
            the ``assistant`` messages are the bot turns the metrics scored.
        conversation: The conversation as a conversation file holds it, the
            ``messages`` with the bot's function calls in place (see
            :mod:`pipecat.evals.conversation`).
        turns: How many turns the persona took.
        ended_by: How the run ended, one of ``SIMULATION_ENDINGS``.
        end_call: The persona's own ``end_call`` claim (``success``, ``reason``)
            when it made one; advisory, the judge decides ``succeeded``.
        duration_ms: Wall-clock time the run took, in milliseconds.
        events_seen: Every friendly event observed apart from metrics, in
            arrival order, for diagnostics; :mod:`pipecat.evals.events` gives
            each event's keys.
        debug_log: Timestamped trace of the harness's own decisions.
        confidence: How sure the judge is of its goal verdict, from 0 to 1;
            ``None`` when it gave none.
        probabilities: The probability of each answer to the goal question;
            empty when the judge gave none.
        success: The goal the conversation was judged on, the simulation's
            ``success`` as it was worded.
        bot_metrics: Every metrics report the bot sent during the run, in
            order: ``at`` (seconds since the run's stream began) and ``data``,
            the report as the bot sent it. These are the bot's own
            measurements, not the quality ``metrics`` the run was scored on.
        function_calls: Every call the bot reported, in the order it made
            them: ``name``, ``args``, ``tool_call_id``, ``at``, ``cancelled``,
            and ``result``, what the call returned. Arguments and results are
            there only when the bot reports at the ``full`` level, which a
            simulation always asks for and a scripted scenario asks for when
            it asserts on arguments.
        bot_messages: Every message of its own making the bot sent (an
            ``RTVIServerMessageFrame``), in order: ``at`` and ``data``. A bot
            reports state it keeps for the run this way, such as a mock
            backend's records, for a check to read once the run is over.
        persona_seed: The seed the persona's LLM sampled with
            (:func:`~pipecat.evals.simulation.derive_persona_seed`), or
            ``None`` when the run was unseeded.
    """

    simulation_name: str
    succeeded: bool
    reason: str = ""
    error: str | None = None
    metrics: list[EvalSimulationMetricScore] = field(default_factory=list)
    messages: list[dict] = field(default_factory=list)
    conversation: list[dict] = field(default_factory=list)
    turns: int = 0
    ended_by: str = "error"
    end_call: dict | None = None
    duration_ms: int = 0
    events_seen: list[dict] = field(default_factory=list)
    debug_log: list[str] = field(default_factory=list)
    confidence: float | None = None
    probabilities: dict[str, float] = field(default_factory=dict)
    success: str = ""
    failure_kind: str | None = None
    bot_metrics: list[dict] = field(default_factory=list)
    function_calls: list[dict] = field(default_factory=list)
    bot_messages: list[dict] = field(default_factory=list)
    persona_seed: int | None = None

    @property
    def passed(self) -> bool:
        """Whether the run completed, achieved its goal, and no metric fell short."""
        return self.error is None and self.succeeded and all(m.passed for m in self.metrics)

    @property
    def failure(self) -> str | None:
        """Why the run did not pass, or ``None``: the error, the goal, or the first failed metric."""
        if self.error is not None:
            return self.error
        if not self.succeeded:
            return f"goal not met: {self.reason}"
        for metric in self.metrics:
            if metric.passed:
                continue
            if metric.min_score is None:
                return f"{metric.name}: {metric.reason}"
            score = "unscored" if metric.score is None else f"{metric.score:.2f}"
            return f"{metric.name} {score} below {metric.min_score:.2f}: {metric.reason}"
        return None


@dataclass
class EvalEarVerdict:
    """One jury ear's transcript of a judged reply, and the judge's verdict on it.

    Parameters:
        ear: The ear's label, its STT service.
        said: The ear's transcript of the reply.
        passed: Whether the judge passed this transcript.
        reason: The judge's verdict and reason, e.g. ``judge said no: ...``.
    """

    ear: str
    said: str
    passed: bool
    reason: str


@dataclass
class EvalScriptTurnProgress:
    """A real-time progress record emitted while a turn runs (for verbose output).

    Parameters:
        turn_index: The turn being run.
        expectation_index: Index of the expectation, or -1 for turn-level records
            (the turn header, or a ``send_after`` that never fired).
        event_name: The expectation's event (or the user text for a turn header).
        status: ``turn`` (header), ``matched``, ``failed``, or ``timeout``.
        detail: Optional extra text (failure reason, user utterance, ...).
        said: The bot's reply the judge rejected; empty for other records.
        ears: Each jury ear's verdict on a judged reply; empty without a jury.
    """

    turn_index: int
    expectation_index: int
    event_name: str
    status: str
    detail: str = ""
    said: str = ""
    ears: list[EvalEarVerdict] = field(default_factory=list)


@dataclass
class EvalSimulationProgress:
    """A real-time progress record emitted while a simulation runs (for verbose output).

    Parameters:
        status: ``bot`` for a response the bot finished, ``user`` for a turn the
            persona spoke, or ``ended`` once the conversation is over.
        text: What was said; for ``ended``, how the conversation ended
            (:data:`SIMULATION_ENDINGS`).
        turn: The persona's turn count so far.
    """

    status: str
    text: str
    turn: int


# What a session's ``on_progress`` handlers receive: a scripted scenario's
# per-turn records, or a simulation's conversation as it happens.
EvalProgress = EvalScriptTurnProgress | EvalSimulationProgress


@deprecated(
    "`EvalTurnProgress` is deprecated since 1.9.0 and will be removed in 2.0.0. "
    "Use `EvalScriptTurnProgress` instead."
)
@dataclass
class EvalTurnProgress(EvalScriptTurnProgress):
    """Deprecated alias for :class:`EvalScriptTurnProgress`.

    .. deprecated:: 1.9.0
        Use :class:`EvalScriptTurnProgress` instead. Will be removed in 2.0.0.
    """


class EvalTrace:
    """Timestamped, turn-tagged log of the harness's own decisions, kept as the result's ``debug_log``.

    The tag is the turn the harness is processing (``[--]`` before the first).
    An event that lands while a turn waits on ``send_after`` is tagged with
    that turn even though it is the previous turn's output; the ``send:``
    lines mark the boundary.
    """

    def __init__(self):
        """Initialize an empty trace; :meth:`start` anchors its clock."""
        self.lines: list[str] = []
        # Index of the turn being processed; -1 outside any turn.
        self.turn: int = -1
        self._t0: float = 0.0

    def start(self) -> None:
        """Anchor the trace's timestamps at now (the start of the run)."""
        self._t0 = time.monotonic()

    def log(self, msg: str) -> None:
        """Append one line, stamped with the seconds since :meth:`start` and the turn."""
        t = time.monotonic() - self._t0 if self._t0 else 0.0
        tag = f"t{self.turn}" if self.turn >= 0 else "--"
        self.lines.append(f"{t:8.3f}  [{tag:>3}]  {msg}")
