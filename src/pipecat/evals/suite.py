#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Multi-bot eval suite runner.

An :class:`EvalManifest` lists bots to spawn and the scenarios to run
against each, scripted and simulated alike. An :class:`EvalSuite` runs
each bot on its own port with the dev runner and drives it with the harness
in a subprocess, several at a time. ``pipecat eval run <manifest>`` is the
CLI in front of it; the release evals are a manifest plus that command.

Manifest format (YAML)::

    concurrency: 4
    repeat: 1                     # run each (bot, scenario) N times
    runs_dir: test-runs           # logs + recordings go to <runs_dir>/<timestamp>/
    record: false                 # record conversation audio
    cache_dir: null               # optional
    scenarios_dir: scenarios      # resolved relative to this manifest file
    include_dirs: [shared]        # where an !include not beside its file is looked for
    # {python}=interpreter (default sys.executable), {bot}=bot path,
    # {port}=assigned per run by the suite runner
    spawn: "{python} {bot} --port {port}"
    suite:
      - bot: examples/voice/voice-cartesia.py
        scenarios: [simple_math, greeting]
      - bot: examples/voice/voice-openai.py
        scenarios: [simple_math, interruption]
      - bot: examples/voice/voice-groq.py
        concurrency: 2                           # this bot's own cap
        scenarios: [simple_math, interruption]
      - bot: examples/vision/vision-openai.py
        runner_body:
          path: scenarios/vision-cat.yaml        # passed to the bot as --runner-body
        scenarios: [vision_describe]
      - bot: examples/turns/filter-incomplete-turns.py
        name: openai/gpt-4o-mini                 # this entry's label, the bot path by default
        runner_body:
          data: {model: gpt-4o-mini}             # written to a file for the bot
        scenarios: [turn_completion]
      - bot: examples/turns/filter-incomplete-turns.py
        name: groq/llama-3.3-70b
        runner_body:
          data: {model: llama-3.3-70b}
        scenarios: [turn_completion]
      - bot: examples/flows/restaurant_reservation.py
        scenarios: [book_table]                  # a simulation: its file has a persona

A ``scenarios:`` entry names a scenario file, and the file contributes one run
per scenario it holds, scripted or a simulation as each says (see
:class:`~pipecat.evals.scenario.EvalScenarioFile`), named
``<file name>/<scenario name>``. A name resolves under ``scenarios_dir`` with
``.yaml`` added and may carry a folder, as ``scripted/greeting``; a name ending
in ``.yaml`` is a path relative to the manifest instead. A simulation runs as
many times as its ``runs:`` says, and every run must pass.

A ``bot:`` may also be a URL instead of a file: a ``ws(s)://`` endpoint the
harness connects to, or an ``http(s)://`` session-start endpoint (such as a
Pipecat Cloud agent's ``/start`` route, keyed by ``PIPECAT_PUBLIC_KEY``). A URL
bot is not spawned — each run starts its own session against the deployment —
and its ``runner_body:`` is sent as the start request's ``body`` field, so a
deployed bot gets the same body a spawned one would.

An optional ``runner_body:`` supplies runner-args data the bot would normally
receive in a ``/start`` request body (e.g. a vision bot's image path), passed
to it as ``--runner-body``. It holds either ``path:``, a YAML or JSON file
resolved relative to the manifest, or ``data:``, the body itself as a mapping,
which the suite writes to a file among the run's logs. A bot given a file runs
with the file's directory as its working directory, so relative paths inside
the body (like an image) resolve next to the file; a body that holds such
paths belongs in a file for that reason.

.. deprecated:: 1.11.0
    Use ``runner_body: {path: <file>}`` instead of a bare ``runner_body: <file>``.
    Will be removed in 2.0.0.

An entry's ``name:`` is its label: what the display, the ``-p`` filter, the
results records and the artifact file names use. It defaults to the ``bot:``
path, so it is only needed when several entries share a bot, as when sweeping
a model with ``runner_body:``; two entries may not run the same scenario under
the same label.

``concurrency`` is how many runs execute at once. The suite keeps that many
going, taking the next run from the first entry in manifest order that still
has one, so an entry's scenarios finish together and no slot waits while any
entry still has runs. An entry whose provider rate-limits sets its own
``concurrency:``, and never has more than that many runs in flight. Two
entries for the same bot stay separate: each keeps its place in the manifest
order and its own cap.

Manifest-relative paths (``bot``/``bots_dir``, ``scenarios_dir``,
``runs_dir``, ``include_dirs``) resolve relative to the manifest file, so a
manifest is portable; the same values passed as CLI overrides resolve against
the working directory.

``include_dirs`` is the include search path the manifest's scenario files load
with (see :mod:`pipecat.evals.scenario`): an ``!include`` that is not beside
its file is looked for there, in order. It lets scenarios kept in one place,
such as a bot's own repository, include judge and user blocks kept in another.

``repeat`` (or ``--repeat``) runs every (bot, scenario) pair N times, which is how
a flaky behavior gets measured rather than sampled: a bot that passes a scenario
half the time looks identical to a reliable one in a single pass. Attempts run
attempt-major, every entry's first attempt before any entry's second, and carry
an :attr:`EvalRun.attempt` number that joins their artifact filenames, so no
attempt overwrites another's logs.
"""

import asyncio
import contextlib
import json
import os
import shlex
import socket
import sys
import time
import traceback
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import yaml
from loguru import logger

from pipecat.evals.results import (
    EvalAssertionFailure,
    EvalExpectationResult,
    EvalScriptResult,
    EvalScriptTurnResult,
    EvalSimulationMetricScore,
    EvalSimulationResult,
    EvalSimulationTurnVerdict,
)
from pipecat.evals.scenario import EvalKind, EvalScenarioFile
from pipecat.evals.script import EvalScriptScenario
from pipecat.evals.session import EvalSessionParams, _params_with_deprecated_knobs
from pipecat.evals.simulation import EvalRubric, EvalSimulationScenario
from pipecat.utils.base_object import BaseObject
from pipecat.utils.deprecation import warn_deprecated

DEFAULT_BASE_PORT = 7900
DEFAULT_CONCURRENCY = 4
# How long to wait for a freshly spawned bot to start listening (the harness
# retries the connect, so this doubles as readiness waiting).
BOT_CONNECT_TIMEOUT_S = 60.0
# How long to wait for a bot subprocess to exit after it is asked to terminate
# before killing it.
BOT_STOP_TIMEOUT_S = 10.0
# Safety net for a hung harness worker. The harness's own per-expectation timeouts
# bound a healthy run far below this; the cap only catches a worker that wedges, so
# it can't hold a concurrency slot forever.
WORKER_SAFETY_TIMEOUT_S = 600.0
# Default spawn template; {python}/{bot}/{port} are substituted per run.
DEFAULT_SPAWN = "{python} {bot} --port {port}"
# What a scenario file may be named, wherever one is looked for.
SCENARIO_SUFFIXES = (".yaml", ".yml")

# The harness runs three sub-pipelines in-process and tags each one's logs with an
# ``eval_pipeline`` context value via logger.contextualize (see harness.py),
# independent of which TTS/STT/LLM service is used. Anything untagged (RTVI,
# connection, harness internals) falls through to "harness". The label is the
# human heading used for that pipeline's section in the debug log.
PIPELINE_LOG_LABELS = {
    "speech": "user speech logs",
    "transcription": "bot speech transcription logs",
    "judge": "judge logs",
    "persona": "persona LLM logs",
    "harness": "harness logs",
}
PIPELINE_LOG_CATEGORIES = tuple(PIPELINE_LOG_LABELS)


@contextlib.contextmanager
def capture_pipeline_logs(
    logs_dir: Path, prefix: str, *, name: str, enabled: bool
) -> Iterator[None]:
    """Capture the harness's logs for one run into a single ``<prefix>.debug.log``.

    The logs are buffered in memory and written on exit, one section per
    pipeline. The run is tagged with ``prefix`` and the sink filters on it,
    so concurrent runs never mix. Writes nothing unless ``enabled``.

    Args:
        logs_dir: Directory the ``<prefix>.debug.log`` is written to.
        prefix: Filename stem; also the ``eval_run`` id the sink filters on.
        name: Human test name shown in each section heading.
        enabled: When False, do nothing and write no file.
    """
    if not enabled:
        yield
        return

    buffers: dict[str, list[str]] = {cat: [] for cat in PIPELINE_LOG_CATEGORIES}

    def sink(message) -> None:
        cat = message.record["extra"].get("eval_pipeline", "harness")
        buffers.setdefault(cat, []).append(str(message))

    sink_id = logger.add(
        sink, level="DEBUG", filter=lambda r, rid=prefix: r["extra"].get("eval_run") == rid
    )
    try:
        with logger.contextualize(eval_run=prefix):
            yield
    finally:
        logger.remove(sink_id)
        sections = [
            f"===== {PIPELINE_LOG_LABELS[cat]}: {name} =====\n\n{''.join(buffers[cat])}"
            for cat in PIPELINE_LOG_CATEGORIES
            if buffers.get(cat)
        ]
        if sections:
            logs_dir.mkdir(parents=True, exist_ok=True)
            (logs_dir / f"{prefix}.debug.log").write_text("\n".join(sections), encoding="utf-8")


def _append_result(
    results_path: Path,
    run: "EvalRun",
    stem: str,
    logs_dir: Path,
    record_dir: Path | None,
) -> None:
    """Append one JSON line describing a finished run, flushed at once.

    The record carries enough to compute pass rates and group failures by
    kind, plus paths to the artifacts, and ``bot_metrics``, what the bot's
    processors measured during the run. ``events_seen`` is included only for
    runs that did not pass, since that is what a failure is diagnosed from.
    """
    artifacts = {"log": str(logs_dir / f"{stem}.log")}
    for suffix, key in (
        (".eval.log", "eval_log"),
        (".debug.log", "debug_log"),
        (".conversation.json", "conversation"),
    ):
        path = logs_dir / f"{stem}{suffix}"
        if path.exists():
            artifacts[key] = str(path)
    if record_dir is not None and (record_dir / f"{stem}.wav").exists():
        artifacts["recording"] = str(record_dir / f"{stem}.wav")
    if run.kind == EvalKind.SIMULATION:
        record = _simulation_record(run, artifacts)
    else:
        record = _scenario_record(run, artifacts)

    with contextlib.suppress(OSError):
        with results_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")


def _scenario_record(run: "EvalRun", artifacts: dict) -> dict:
    """The results.jsonl record of a scenario run."""
    result = run.result if isinstance(run.result, EvalScriptResult) else None
    record = {
        "bot": run.bot,
        "name": run.label,
        "scenario": run.scenario,
        "kind": run.kind,
        "attempt": run.attempt,
        "passed": bool(result and result.passed and not result.skipped),
        "skipped": result.skipped if result else None,
        "error": run.error,
        "duration_ms": run.duration_ms,
        "failures": [
            {
                "turn_index": f.turn_index,
                "expectation_index": f.expectation_index,
                "event_name": f.event_name,
                "kind": f.kind,
                "reason": f.reason,
            }
            for f in (result.failures if result else [])
        ],
        "turns": [
            {
                "turn_index": t.turn_index,
                "status": t.status,
                "duration_ms": t.duration_ms,
                "expectations": [
                    {
                        "expectation_index": e.expectation_index,
                        "event_name": e.event_name,
                        "passed": e.passed,
                        "matched": e.matched,
                    }
                    for e in t.expectations
                ],
            }
            for t in (result.turns if result else [])
        ],
        "bot_metrics": result.bot_metrics if result else [],
        "function_calls": result.function_calls if result else [],
        "bot_messages": result.bot_messages if result else [],
        "artifacts": artifacts,
    }
    if result is not None and not record["passed"]:
        record["events_seen"] = result.events_seen
    return record


def _simulation_record(run: "EvalRun", artifacts: dict) -> dict:
    """The results.jsonl record of a simulation run: how it ended, what the judge said and on what wording, each metric's score, the conversation, the bot's calls and messages, and for a failed run the bot's events."""
    result = run.result if isinstance(run.result, EvalSimulationResult) else None
    record = {
        "bot": run.bot,
        "name": run.label,
        "scenario": run.scenario,
        "kind": run.kind,
        "attempt": run.attempt,
        "success": result.success if result else "",
        "persona_seed": result.persona_seed if result else None,
        "passed": bool(result and result.passed),
        "succeeded": bool(result and result.succeeded),
        "error": run.error or (result.error if result else None),
        "failure_kind": result.failure_kind if result else None,
        "confidence": result.confidence if result else None,
        "probabilities": result.probabilities if result else {},
        "ended_by": result.ended_by if result else "error",
        "turns": result.turns if result else 0,
        "metrics": [
            {
                "name": m.name,
                "criterion": m.criterion,
                "score": m.score,
                "passed": m.passed,
                "min_score": m.min_score,
                "value": m.value,
                "reason": m.reason,
                "failure_kind": m.failure_kind,
                "verdicts": [
                    {
                        "turn": v.turn,
                        "passed": v.passed,
                        "verdict": v.verdict,
                        "confidence": v.confidence,
                        "probabilities": v.probabilities,
                        "reason": v.reason,
                    }
                    for v in m.verdicts
                ],
            }
            for m in (result.metrics if result else [])
        ],
        "reason": result.reason if result else "",
        "end_call": result.end_call if result else None,
        "duration_ms": run.duration_ms,
        "messages": result.messages if result else [],
        "bot_metrics": result.bot_metrics if result else [],
        "function_calls": result.function_calls if result else [],
        "bot_messages": result.bot_messages if result else [],
        "artifacts": artifacts,
    }
    if result is not None and not record["passed"]:
        record["events_seen"] = result.events_seen
    return record


def _simulation_result_from_dict(data: dict) -> EvalSimulationResult:
    """Rebuild a :class:`EvalSimulationResult` from the JSON a harness worker writes back."""
    return EvalSimulationResult(
        simulation_name=data["simulation_name"],
        succeeded=data["succeeded"],
        reason=data.get("reason", ""),
        confidence=data.get("confidence"),
        probabilities=data.get("probabilities", {}),
        error=data.get("error"),
        failure_kind=data.get("failure_kind"),
        metrics=[
            EvalSimulationMetricScore(
                **{k: v for k, v in m.items() if k != "verdicts"},
                verdicts=[EvalSimulationTurnVerdict(**v) for v in m.get("verdicts", [])],
            )
            for m in data.get("metrics", [])
        ],
        messages=data.get("messages", []),
        conversation=data.get("conversation", []),
        turns=data.get("turns", 0),
        ended_by=data.get("ended_by", "error"),
        end_call=data.get("end_call"),
        duration_ms=data.get("duration_ms", 0),
        events_seen=data.get("events_seen", []),
        debug_log=data.get("debug_log", []),
        success=data.get("success", ""),
        bot_metrics=data.get("bot_metrics", []),
        function_calls=data.get("function_calls", []),
        bot_messages=data.get("bot_messages", []),
        persona_seed=data.get("persona_seed"),
    )


def _result_from_dict(data: dict) -> EvalScriptResult:
    """Rebuild an :class:`EvalScriptResult` from the JSON a harness worker writes back."""
    return EvalScriptResult(
        scenario_name=data["scenario_name"],
        passed=data["passed"],
        failures=[EvalAssertionFailure(**f) for f in data.get("failures", [])],
        turns=[
            EvalScriptTurnResult(
                turn_index=t["turn_index"],
                status=t.get("status", "not_run"),
                failures=[EvalAssertionFailure(**f) for f in t.get("failures", [])],
                expectations=[EvalExpectationResult(**e) for e in t.get("expectations", [])],
                duration_ms=t.get("duration_ms", 0),
            )
            for t in data.get("turns", [])
        ],
        duration_ms=data.get("duration_ms", 0),
        events_seen=data.get("events_seen", []),
        debug_log=data.get("debug_log", []),
        skipped=data.get("skipped"),
        bot_metrics=data.get("bot_metrics", []),
        function_calls=data.get("function_calls", []),
        bot_messages=data.get("bot_messages", []),
    )


def is_manifest_file(path: str | Path) -> bool:
    """Whether a YAML file is a suite manifest rather than a scenario file.

    A manifest is a mapping with a top-level ``suite:`` key. A file that can't
    be read or parsed is not a manifest, so the scenario loader reports it.

    Args:
        path: Path to a YAML file.

    Returns:
        True when the file parses to a mapping with a ``suite`` key.
    """
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return False
    return isinstance(data, dict) and "suite" in data


def _resolve_scenario(name: str, base: Path, default_dir: Path) -> tuple[str, Path]:
    """A manifest entry's display name and file.

    A name with a YAML suffix is a path relative to the manifest; any other
    names a file under ``default_dir``, folder allowed (``scripted/greeting``).
    The display name is the bare stem either way.
    """
    if name.endswith(SCENARIO_SUFFIXES):
        return Path(name).stem, (base / name).resolve()
    return Path(name).name, (default_dir / f"{name}.yaml").resolve()


def _is_bot_url(bot: str) -> bool:
    """Whether a manifest's ``bot:`` is a URL (connected to) rather than a file (spawned)."""
    return bot.startswith(("ws://", "wss://", "http://", "https://"))


@dataclass
class EvalRun:
    """Mutable per-(bot, scenario) state, updated in place so a live display can read it.

    Parameters:
        bot: The manifest's ``bot:`` path (suite) or the bot URL (run).
        name: The manifest entry's ``name:``, or ``None`` when it has none;
            :attr:`label` is what the display, the filters and the results use.
        scenario: Display name (the scenario or simulation, without ``.yaml``).
        scenario_path: Path to the scenario or simulation file.
        kind: ``script`` (played by :class:`~pipecat.evals.script_session.EvalScriptSession`)
            or ``simulation`` (:class:`~pipecat.evals.simulation_session.EvalSimulationSession`).
        attempts: How many times this (bot, scenario) pair runs: the manifest's
            ``repeat``, or a simulation's own ``runs``. Above 1, each attempt's
            artifacts carry its number.
        sweep: Whether the attempts come from a ``repeat`` (a measurement: the
            suite reports a rate and a failure is data) rather than from a
            simulation's ``runs`` (a requirement: every attempt must pass).
        bot_path: The bot to spawn (suite); ``None`` when connecting to ``bot_url``.
        bot_url: Connect here instead of spawning (used by ``pipecat eval run``).
        runner_body_path: Optional ``--runner-body`` file for the bot's runner args.
        runner_body: The bot's runner-args body given inline, written to a
            file for the bot when it is spawned; ``None`` when there is none or
            it comes from ``runner_body_path``.
        concurrency: How many runs of this run's entry may be in flight at
            once, when its manifest entry says; ``None`` is as many as the
            suite runs.
        entry: The position of the run's entry in the manifest's ``suite:``
            list. The suite takes runs in entry order and applies each
            entry's ``concurrency`` to that entry's runs only.
        attempt: 1-based attempt number when the suite repeats (see
            :attr:`EvalManifest.repeat`); always 1 for a single pass.
        status: ``pending``, ``running``, or ``done``.
        stopping: True while the bot is being stopped after the run is done.
            The run still counts as in flight, so the next one waits.
        result: The outcome, once the run is done.
        error: Spawn/connection error message, if the run failed before producing a result.
        started_at: Monotonic start time, for the live elapsed counter.
        duration_ms: Wall-clock time the run took, in milliseconds.
        loaded: The scenario, when the run was built from a loaded file;
            :meth:`load` returns it, or reads the file when it is ``None``.
        include_dirs: The include search path :meth:`load` reads the file with.
    """

    bot: str
    scenario: str
    scenario_path: Path
    name: str | None = None
    loaded: EvalScriptScenario | EvalSimulationScenario | None = None
    bot_path: Path | None = None
    bot_url: str | None = None
    runner_body_path: Path | None = None
    runner_body: dict | None = None
    concurrency: int | None = None
    entry: int = 0
    kind: EvalKind = EvalKind.SCRIPT
    attempts: int = 1
    sweep: bool = False
    attempt: int = 1
    status: str = "pending"
    stopping: bool = False
    result: EvalScriptResult | EvalSimulationResult | None = None
    error: str | None = None
    started_at: float | None = None
    duration_ms: int | None = None
    include_dirs: tuple[Path, ...] = ()

    @property
    def label(self) -> str:
        """The run's label: the entry's ``name``, or its ``bot`` when it has none."""
        return self.name or self.bot

    @property
    def stem(self) -> str:
        """The scenario name as a file name stem: a group entry's ``/`` becomes ``__``."""
        return self.scenario.replace("/", "__")

    def load(self) -> EvalScriptScenario | EvalSimulationScenario:
        """The run's scenario: as loaded when the run was built, else read from its file.

        Raises:
            ValueError: If the file is invalid, or the scenario is a rubric,
                which has nothing to run.
            KeyError: If the file holds no scenario of this name.
            FileNotFoundError: If the file doesn't exist.
        """
        loaded = self.loaded
        if loaded is None:
            found = EvalScenarioFile.load(self.scenario_path, self.include_dirs)[self.scenario]
            if isinstance(found, EvalRubric):
                raise ValueError(f"{self.scenario} is a rubric, which has nothing to run")
            loaded = self.loaded = found
        return loaded


@dataclass(frozen=True)
class _RunnerBody:
    """A manifest entry's ``runner_body:``: a file to pass to the bot, or data to write to one."""

    path: Path | None = None
    data: dict | None = None


@dataclass(frozen=True)
class _ManifestSettings:
    """A manifest's settings once the command line's overrides are applied."""

    bots_dir: Path
    scenarios_dir: Path
    runs_dir: Path | None
    spawn: str
    python: str
    concurrency: int
    repeat: int
    repeat_given: bool
    base_port: int
    record: bool
    cache_dir: str | None
    include_dirs: tuple[Path, ...] = ()


@dataclass
class EvalManifest:
    """A parsed eval-suite manifest.

    Parameters:
        runs: The (bot, scenario) and (bot, simulation) runs to execute.
        spawn: Spawn command template (``{python}``/``{bot}``/``{port}`` substituted).
        python: Interpreter used to spawn each bot.
        concurrency: How many runs to execute at once.
        repeat: How many times to run each (bot, scenario) pair. Attempts run
            attempt-major rather than grouped per bot, so every bot meets the same
            machine conditions in the same stretch of the sweep and a transient
            slowdown shows up as a band across all of them instead of a regression
            in whichever bot happened to be running.
        base_port: First port to assign; each run gets ``base_port + index``, so
            the reserved range widens with ``repeat`` (bots x scenarios x repeat
            ports from ``base_port`` up).
        runs_dir: Base for run output (a ``<name>/`` subdir is added), or ``None``.
        record: Whether to record conversation audio.
        cache_dir: Directory for cached synthesized user audio, or ``None``.
        scenarios_dir: Directory scenario names resolve under; searched by
            scenario discovery too.
    """

    runs: list[EvalRun]
    spawn: str
    python: str
    concurrency: int
    repeat: int
    base_port: int
    runs_dir: Path | None
    record: bool
    cache_dir: str | None
    scenarios_dir: Path = Path("scenarios")

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        bots_dir: str | Path | None = None,
        scenarios_dir: str | Path | None = None,
        runs_dir: str | Path | None = None,
        spawn: str | None = None,
        python: str | None = None,
        concurrency: int | None = None,
        repeat: int | None = None,
        base_port: int | None = None,
        record: bool | None = None,
        cache_dir: str | None = None,
        include_dirs: list[str | Path] | None = None,
    ) -> "EvalManifest":
        """Parse a manifest YAML into an :class:`EvalManifest`.

        A keyword that is not ``None`` overrides the manifest's value, so the
        CLI wins. Manifest paths resolve against the manifest's directory,
        overrides against the working directory.

        Args:
            path: Path to the manifest YAML.
            bots_dir: Override for the manifest's ``bots_dir`` (bot paths are relative to it).
            scenarios_dir: Override for the manifest's ``scenarios_dir``.
            runs_dir: Override for the manifest's ``runs_dir`` (base for run output).
            spawn: Override for the spawn command template.
            python: Override for the interpreter used to spawn bots.
            concurrency: Override for how many runs execute at once.
            repeat: Override for how many times each (bot, scenario) pair runs.
                Set here or in the manifest, it also replaces each simulation's
                own ``runs``, a repeat of 1 included.
            base_port: Override for the first port assigned.
            record: Override for whether to record conversation audio.
            cache_dir: Override for the synthesized-audio cache directory.
            include_dirs: Directories searched before the manifest's own
                ``include_dirs``.

        Returns:
            The parsed :class:`EvalManifest`.
        """
        path = Path(path).resolve()
        base = path.parent
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict) or not isinstance(data.get("suite"), list):
            raise ValueError(
                f"{path}: a manifest needs a top-level 'suite:' list of bots and their "
                "scenarios; a scenario file (with 'name:') runs with `pipecat eval run` directly"
            )
        settings = cls._settings(
            data,
            base,
            path,
            bots_dir=bots_dir,
            scenarios_dir=scenarios_dir,
            runs_dir=runs_dir,
            spawn=spawn,
            python=python,
            concurrency=concurrency,
            repeat=repeat,
            base_port=base_port,
            record=record,
            cache_dir=cache_dir,
            include_dirs=include_dirs,
        )
        return cls(
            runs=cls._runs(data, base, path, settings),
            spawn=settings.spawn,
            python=settings.python,
            concurrency=settings.concurrency,
            repeat=settings.repeat,
            base_port=settings.base_port,
            runs_dir=settings.runs_dir,
            record=settings.record,
            cache_dir=settings.cache_dir,
            scenarios_dir=settings.scenarios_dir,
        )

    @classmethod
    def _settings(
        cls,
        data: dict,
        base: Path,
        path: Path,
        *,
        bots_dir: str | Path | None,
        scenarios_dir: str | Path | None,
        runs_dir: str | Path | None,
        spawn: str | None,
        python: str | None,
        concurrency: int | None,
        repeat: int | None,
        base_port: int | None,
        record: bool | None,
        cache_dir: str | None,
        include_dirs: list[str | Path] | None,
    ) -> "_ManifestSettings":
        """The manifest's settings with the overrides applied: an override wins, and its paths resolve against the working directory rather than the manifest's."""

        def dir_value(override, key: str, default: str) -> Path:
            if override is not None:
                return Path(override).resolve()
            return (base / str(data.get(key, default))).resolve()

        if runs_dir is not None:
            runs_dir_p: Path | None = Path(runs_dir).resolve()
        elif data.get("runs_dir"):
            runs_dir_p = (base / str(data["runs_dir"])).resolve()
        else:
            runs_dir_p = None
        # A repeat set anywhere, the command line or the manifest, decides every
        # run's attempts, a simulation's included, even when it is 1; absent, a
        # simulation runs as many times as its file says.
        repeat_given = repeat is not None or "repeat" in data
        repeat = repeat if repeat is not None else int(data.get("repeat", 1))
        if repeat < 1:
            raise ValueError(f"{path}: 'repeat' must be at least 1")
        return _ManifestSettings(
            bots_dir=dir_value(bots_dir, "bots_dir", "."),
            scenarios_dir=dir_value(scenarios_dir, "scenarios_dir", "scenarios"),
            runs_dir=runs_dir_p,
            spawn=spawn or str(data.get("spawn", DEFAULT_SPAWN)),
            python=python or str(data.get("python") or sys.executable),
            concurrency=(
                concurrency
                if concurrency is not None
                else int(data.get("concurrency", DEFAULT_CONCURRENCY))
            ),
            repeat=repeat,
            repeat_given=repeat_given,
            base_port=(
                base_port
                if base_port is not None
                else int(data.get("base_port", DEFAULT_BASE_PORT))
            ),
            record=record if record is not None else bool(data.get("record", False)),
            cache_dir=cache_dir if cache_dir is not None else data.get("cache_dir"),
            include_dirs=cls._include_dirs(data, base, path, include_dirs),
        )

    @classmethod
    def _include_dirs(
        cls, data: dict, base: Path, path: Path, given: list[str | Path] | None
    ) -> tuple[Path, ...]:
        """The include search path: the given directories, then the manifest's ``include_dirs``."""
        listed = data.get("include_dirs") or []
        if not isinstance(listed, list) or not all(isinstance(d, str) for d in listed):
            raise ValueError(f"{path}: 'include_dirs:' must be a list of directories")
        return (
            *(Path(d).resolve() for d in given or []),
            *((base / d).resolve() for d in listed),
        )

    @classmethod
    def _runs(
        cls, data: dict, base: Path, path: Path, settings: "_ManifestSettings"
    ) -> list[EvalRun]:
        """The runs the ``suite:`` list describes, one per bot, scenario, and attempt.

        The scenario file says which kind it is. A simulation runs as many
        times as its file says unless a repeat makes the suite a measurement; a
        file that fails to load still gets its run, which reports the error.
        Attempts are attempt-major (bot A #1, bot B #1, ..., bot A #2), so a
        sweep runs each attempt across the bots without fast ones waiting on
        slow ones.
        """
        runs: list[EvalRun] = []
        for entry, item in enumerate(data.get("suite", [])):
            bot = str(item["bot"])
            bot_url = bot if _is_bot_url(bot) else None
            bot_path = None if bot_url else (settings.bots_dir / bot).resolve()
            name = item.get("name")
            if name is not None and (not isinstance(name, str) or not name.strip()):
                raise ValueError(f"{path}: bot {bot!r} 'name:' must be a non-empty string")
            body = cls._runner_body(item.get("runner_body"), base, f"{path}: bot {bot!r}")
            concurrency = item.get("concurrency")
            if concurrency is not None and (
                isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency < 1
            ):
                raise ValueError(f"{path}: bot {bot!r} 'concurrency:' must be a positive integer")
            for scenario in item.get("scenarios", []):
                file_name, scenario_path = _resolve_scenario(
                    str(scenario), base, settings.scenarios_dir
                )
                # A file that fails to load still gets a run, under the
                # manifest's name for it, so the failure is reported.
                try:
                    named = [
                        (one.name, one)
                        for one in EvalScenarioFile.load(scenario_path, settings.include_dirs)
                    ]
                except (ValueError, FileNotFoundError):
                    named = [(file_name, None)]
                for run_name, one in named:
                    # A rubric judges a call that already happened; there's nothing to run.
                    if isinstance(one, EvalRubric):
                        continue
                    kind, attempts = EvalKind.SCRIPT, settings.repeat
                    if isinstance(one, EvalSimulationScenario):
                        kind = EvalKind.SIMULATION
                        attempts = settings.repeat if settings.repeat_given else one.runs
                    runs.append(
                        EvalRun(
                            bot=bot,
                            name=name,
                            scenario=run_name,
                            loaded=one,
                            bot_path=bot_path,
                            bot_url=bot_url,
                            scenario_path=scenario_path,
                            runner_body_path=body.path,
                            runner_body=body.data,
                            concurrency=concurrency,
                            entry=entry,
                            kind=kind,
                            attempts=attempts,
                            sweep=settings.repeat > 1,
                            include_dirs=settings.include_dirs,
                        )
                    )
        seen: set[tuple[str, str]] = set()
        for run in runs:
            if (run.label, run.scenario) in seen:
                raise ValueError(
                    f"{path}: {run.label!r} runs {run.scenario!r} twice; give one of the "
                    f"entries a 'name:'"
                )
            seen.add((run.label, run.scenario))
        most = max((run.attempts for run in runs), default=1)
        if most > 1:
            runs = [
                replace(run, attempt=n)
                for n in range(1, most + 1)
                for run in runs
                if n <= run.attempts
            ]
        return runs

    @classmethod
    def _runner_body(cls, spec, base: Path, where: str) -> _RunnerBody:
        """An entry's ``runner_body:`` as the bot gets it: a file to pass, or data the suite writes to one."""
        if spec is None:
            return _RunnerBody()
        if isinstance(spec, str):
            warn_deprecated(
                "`runner_body: <file>` is deprecated since 1.11.0 and will be removed in "
                f"2.0.0. Use `runner_body: {{path: <file>}}` instead. Found in {where}.",
                stacklevel=2,
            )
            spec = {"path": spec}
        if not isinstance(spec, dict) or sorted(spec) not in (["data"], ["path"]):
            raise ValueError(f"{where} 'runner_body:' must hold one of 'path:' or 'data:'")
        if "path" in spec:
            return _RunnerBody(path=(base / str(spec["path"])).resolve())
        if not isinstance(spec["data"], dict):
            raise ValueError(f"{where} 'runner_body:' 'data:' must be a mapping")
        return _RunnerBody(data=spec["data"])


class _RunQueue:
    """The suite's runs, handed out to workers in manifest order.

    Each queue is one entry's runs for one attempt, in the order the entries
    were given. A worker takes the next run from the first queue whose entry
    is under its cap; when every queue with runs left is at its cap, it waits
    for a run to finish.
    """

    def __init__(self, queues: list[tuple[int, int | None, deque[EvalRun]]]):
        """Initialize the queue.

        Args:
            queues: Each entry's runs per attempt, with the entry's position
                and its cap on runs in flight, ``None`` for no cap.
        """
        self._queues = queues
        self._caps = {entry: cap for entry, cap, _ in queues}
        self._in_flight = {entry: 0 for entry, _, _ in queues}
        self._changed = asyncio.Condition()

    async def take(self) -> EvalRun | None:
        """The next run to make, or ``None`` when none is left."""
        async with self._changed:
            while any(queue for _, _, queue in self._queues):
                run = self._pick()
                if run is not None:
                    return run
                await self._changed.wait()
            return None

    async def done(self, run: EvalRun) -> None:
        """Count the run as finished, so its entry may take another."""
        async with self._changed:
            self._in_flight[run.entry] -= 1
            self._changed.notify_all()

    def _pick(self) -> EvalRun | None:
        """The first queued run whose entry is under its cap."""
        for entry, cap, queue in self._queues:
            if queue and (cap is None or self._in_flight[entry] < cap):
                self._in_flight[entry] += 1
                return queue.popleft()
        return None


@dataclass(frozen=True)
class _SuiteRunSetup:
    """What one :meth:`EvalSuite.run` call sets up for every run it makes.

    Parameters:
        ports: The port assigned to each run, keyed by the run's ``id()``.
        logs_dir: Directory for per-run logs.
        record_dir: Directory for per-run conversation recordings, or ``None``.
        results_path: JSONL file to append one record per finished run to, or ``None``.
        debug: Whether each run saves its combined ``<run>.debug.log``.
        params: How each run behaves.
    """

    ports: dict[int, int]
    logs_dir: Path
    record_dir: Path | None
    results_path: Path | None
    debug: bool
    params: EvalSessionParams


@dataclass(frozen=True)
class _RunFiles:
    """Where one run's artifacts go, all named by the run's prefix.

    Parameters:
        prefix: ``<bot>__<scenario>``, with the attempt number when the run repeats.
        log: The bot's output.
        harness_log: The harness worker's output, kept only when it crashed.
        trace: The harness's decision trace, ``<prefix>.eval.log``.
        conversation: A simulation's conversation, ``<prefix>.conversation.json``.
        config: The worker's config, the handoff in.
        result: The worker's result, the handoff out.
        body: The bot's runner-args body, written when the manifest gives it inline.
        record: The conversation recording, or ``None`` when not recording.
    """

    prefix: str
    log: Path
    harness_log: Path
    trace: Path
    conversation: Path
    config: Path
    result: Path
    body: Path
    record: Path | None

    @classmethod
    def for_run(cls, run: "EvalRun", logs_dir: Path, record_dir: Path | None) -> "_RunFiles":
        """The files of ``run`` under ``logs_dir`` and ``record_dir``.

        The bot is part of the prefix because one bot can run several scenarios
        at once, and the run's name joins it when the entry has one of its own,
        so a bot's files list together and each entry's stay apart; the attempt
        number joins it when the suite repeats, so no attempt writes over
        another's artifacts.
        """
        prefix = run.bot.replace("/", "_")
        if run.name is not None:
            prefix += f"__{run.name.replace('/', '_')}"
        prefix += f"__{run.stem}"
        if run.attempts > 1:
            prefix += f"__{run.attempt:03d}"
        return cls(
            prefix=prefix,
            log=logs_dir / f"{prefix}.log",
            harness_log=logs_dir / f"{prefix}.harness.log",
            trace=logs_dir / f"{prefix}.eval.log",
            conversation=logs_dir / f"{prefix}.conversation.json",
            config=logs_dir / f"{prefix}.config.json",
            result=logs_dir / f"{prefix}.result.json",
            body=logs_dir / f"{prefix}.body.json",
            record=(record_dir / f"{prefix}.wav") if record_dir else None,
        )


def spawn_argv(
    spawn_template: str,
    python: str,
    bot_path: Path,
    port: int,
    runner_body_path: Path | None = None,
) -> list[str]:
    """Build the spawn argv, substituting ``{python}``, ``{bot}``, ``{port}`` per token.

    Per-token substitution keeps a path with spaces as one entry.

    Args:
        spawn_template: Command template, e.g. :data:`DEFAULT_SPAWN`.
        python: Interpreter substituted for ``{python}``.
        bot_path: Bot script substituted for ``{bot}``.
        port: Port substituted for ``{port}``.
        runner_body_path: Body file appended as ``--runner-body`` when given.

    Returns:
        The argv list.
    """
    subs = {"python": python, "bot": str(bot_path), "port": str(port)}
    argv = [tok.format(**subs) for tok in shlex.split(spawn_template)]
    if runner_body_path is not None:
        argv += ["--runner-body", str(runner_body_path)]
    return argv


# Keys loaded into the environment for the harness alone (a ``.env.eval``'s judge
# and simulator credentials); :func:`spawn_bot` withholds them from bots.
HARNESS_ONLY_ENV: set[str] = set()


def _port_in_use(port: int) -> bool:
    """Whether something already accepts connections on localhost ``port``."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.2)
        return s.connect_ex(("127.0.0.1", port)) == 0


async def spawn_bot(
    *,
    spawn_template: str,
    python: str,
    bot_path: Path,
    port: int,
    log_path: Path,
    runner_body_path: Path | None = None,
    runner_body: dict | None = None,
    body_path: Path | None = None,
    env: dict[str, str] | None = None,
) -> asyncio.subprocess.Process:
    """Start a bot with its eval transport on ``port``, its output going to ``log_path``.

    A body file's directory is the bot's working directory, so relative paths
    inside the body (an image) resolve next to the file. An inline body is
    written to ``body_path`` first.

    Args:
        spawn_template: Command template, e.g. :data:`DEFAULT_SPAWN`.
        python: Interpreter substituted for ``{python}``.
        bot_path: Bot script to run.
        port: Port the bot listens on.
        log_path: File receiving the bot's stdout and stderr.
        runner_body_path: Body file passed as ``--runner-body``.
        runner_body: Inline body, written to ``body_path`` and passed as ``--runner-body``.
        body_path: Where an inline body is written; required with ``runner_body``.
        env: Variables overlaid on the parent environment for the bot.

    Returns:
        The bot process.

    Raises:
        OSError: ``port`` already has a listener, which would be scored in the
            spawned bot's place.
    """
    if _port_in_use(port):
        raise OSError(
            f"port {port} already has a listener; the harness would score it instead of "
            f"{bot_path.name} — stop it or pick another port"
        )
    cwd = str(runner_body_path.parent) if runner_body_path else None
    if runner_body is not None:
        if body_path is None:
            raise ValueError("body_path is required with runner_body")
        body_path.write_text(json.dumps(runner_body), encoding="utf-8")
        runner_body_path = body_path
    child_env = {k: v for k, v in os.environ.items() if k not in HARNESS_ONLY_ENV}
    if env:
        child_env.update(env)
    with log_path.open("wb") as logf:
        return await asyncio.create_subprocess_exec(
            *spawn_argv(spawn_template, python, bot_path, port, runner_body_path),
            stdout=logf,
            stderr=asyncio.subprocess.STDOUT,
            cwd=cwd,
            env=child_env,
        )


async def stop_bot(proc: asyncio.subprocess.Process, timeout_s: float = BOT_STOP_TIMEOUT_S) -> None:
    """Terminate a bot, and kill it if it outlives ``timeout_s``.

    The bot's session ends with the harness's connection, but the dev runner
    serving it keeps running until told to stop.

    Args:
        proc: Bot process from :func:`spawn_bot`.
        timeout_s: Seconds to wait after terminating before killing.
    """
    if proc.returncode is not None:
        return
    with contextlib.suppress(ProcessLookupError):
        proc.terminate()
    try:
        await asyncio.wait_for(proc.wait(), timeout=timeout_s)
    except TimeoutError:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        await proc.wait()


class EvalSuite(BaseObject):
    """Runs the (bot, scenario) runs of an :class:`EvalManifest`, spawning each bot.

    Each bot gets its eval transport on its own port and is driven by the
    harness in a subprocess, several at a time up to the manifest's
    ``concurrency``. The runs are updated in place as they go, so a live
    display can read their progress.

    Event handlers available:

    - on_update: Called with an :class:`EvalRun` whenever that run changes status.
      Runs are mutated in place, so handlers run synchronously and must return
      promptly; they see the run as the change left it rather than however it has
      moved on since.

    Example::

        manifest = EvalManifest.load("manifest.yaml")
        suite = EvalSuite(manifest)
        suite.filter(pattern="voice")

        @suite.event_handler("on_update")
        async def on_update(suite, run):
            print(run.scenario, run.status)

        await suite.run(Path("logs"))
    """

    def __init__(self, manifest: EvalManifest):
        """Initialize the suite from a parsed manifest.

        Args:
            manifest: The parsed :class:`EvalManifest`; its runs become the suite's
                working set (narrowed by :meth:`filter`, executed by :meth:`run`).
        """
        super().__init__()

        self.manifest = manifest
        self.runs = list(manifest.runs)

        # Synchronous: an EvalRun is mutated in place as it executes, so a handler
        # deferred to a task would read whatever the run has since become. A run
        # that fails before it spawns reaches "done" with no await in between.
        self._register_event_handler("on_update", sync=True)

    def filter(
        self,
        *,
        pattern: str | None = None,
        scenario: str | None = None,
        kind: EvalKind | None = None,
    ) -> list[EvalRun]:
        """Keep only the runs matching a bot substring, a scenario name, and/or a kind.

        Args:
            pattern: Keep only runs whose name or bot path contains this substring.
            scenario: Keep only runs of this scenario: its full
                ``<file>/<scenario>`` name, or either half of it, so a file's
                name selects every scenario it holds.
            kind: Keep only runs of this kind.

        Returns:
            The matching runs, in their original order.
        """
        runs = self.runs
        if pattern:
            runs = [r for r in runs if pattern in r.label or pattern in r.bot]
        if scenario:
            runs = [r for r in runs if scenario in (r.scenario, *r.scenario.split("/"))]
        if kind:
            runs = [r for r in runs if r.kind == kind]
        self.runs = runs
        return runs

    async def run(
        self,
        logs_dir: Path,
        *,
        record_dir: Path | None = None,
        results_path: Path | None = None,
        on_update: Callable[[EvalRun], None] | None = None,
        debug: bool = False,
        params: EvalSessionParams | None = None,
        use_cache: bool | None = None,
        default_timeout_ms: int | None = None,
    ) -> None:
        """Run all of the suite's runs, in place, with the manifest's concurrency.

        Each run gets its own port (``base_port + index``). ``concurrency``
        workers each take the next run and run it until none is left. Runs are
        taken in manifest order, every entry's first attempt before any
        entry's second, so an entry's scenarios finish together and no worker
        waits while any entry still has runs. An entry with a ``concurrency:``
        of its own never has more than that many runs in flight, across its
        attempts; a worker that finds it full takes the next entry's run.

        Args:
            logs_dir: Directory for per-run logs.
            record_dir: Directory for per-run conversation recordings, or ``None``.
            results_path: JSONL file to append one record per finished run, or
                ``None`` to write none. Each line is flushed as its run completes,
                so an interrupted sweep keeps everything already finished.
            on_update: Called whenever a run changes status, for live display.

                .. deprecated:: 1.9.0
                    Use the ``on_update`` event handler instead.
                    Will be removed in 2.0.0.

            debug: When True, save each run's combined ``<run>.debug.log``.
            params: How each run behaves; ``None`` for the defaults. The suite
                sets what it owns on each run's copy: the connect timeout, the
                recording, the manifest's cache directory, and stopping the bot
                it spawned.
            use_cache: The ``params`` field of the same name.

                .. deprecated:: 1.9.0
                    Use ``params`` instead. Will be removed in 2.0.0.

            default_timeout_ms: The ``params`` field of the same name.

                .. deprecated:: 1.9.0
                    Use ``params`` instead. Will be removed in 2.0.0.
        """
        params = _params_with_deprecated_knobs(
            params, "EvalSuite.run", use_cache=use_cache, default_timeout_ms=default_timeout_ms
        )
        logger.remove()  # keep stdout clean for the caller's display
        logs_dir.mkdir(parents=True, exist_ok=True)
        if record_dir:
            record_dir.mkdir(parents=True, exist_ok=True)
        if results_path is not None:
            results_path.parent.mkdir(parents=True, exist_ok=True)
        self._bound_cpu_threads()
        handler = self._add_legacy_update_callback(on_update) if on_update is not None else None
        setup = _SuiteRunSetup(
            ports={id(run): self.manifest.base_port + i for i, run in enumerate(self.runs)},
            logs_dir=logs_dir,
            record_dir=record_dir,
            results_path=results_path,
            debug=debug,
            params=params,
        )
        queue = _RunQueue(self._entry_queues(self.runs))
        workers = min(self.manifest.concurrency, len(self.runs))
        try:
            await asyncio.gather(*(self._run_worker(queue, setup) for _ in range(workers)))
        finally:
            if handler is not None:
                self.remove_event_handler("on_update", handler)

    async def _run_worker(self, queue: "_RunQueue", setup: _SuiteRunSetup) -> None:
        """Take runs from the queue and run them, one after another, until none is left."""
        while (run := await queue.take()) is not None:
            try:
                await self._run_one(run, setup)
            finally:
                await queue.done(run)

    async def _run_one(self, run: EvalRun, setup: _SuiteRunSetup) -> None:
        """Spawn one bot, run its scenario against it, and record the outcome on ``run``."""
        port = setup.ports[id(run)]
        files = _RunFiles.for_run(run, setup.logs_dir, setup.record_dir)
        run.status = "running"
        run.started_at = time.monotonic()
        await self._call_event_handler("on_update", run)
        bot: asyncio.subprocess.Process | None = None
        worker: asyncio.subprocess.Process | None = None
        try:
            run.error = self._missing_file(run)
            if run.error is not None:
                return
            if run.bot_url is None:
                bot = await self._spawn_bot(run, port, files)
            worker = await self._run_harness(
                run, port, files, debug=setup.debug, params=setup.params
            )
        except Exception as e:
            # The worker reports its own failures in its result; this is a
            # problem on the suite's side (spawning, reading the result back).
            run.error = f"error: {type(e).__name__}: {e}"
            with contextlib.suppress(OSError):
                files.trace.write_text(traceback.format_exc(), encoding="utf-8")
        finally:
            await self._finish(
                run,
                files,
                bot,
                worker,
                setup.results_path,
                setup.logs_dir,
                setup.record_dir,
            )

    @staticmethod
    def _entry_queues(runs: list[EvalRun]) -> list[tuple[int, int | None, deque[EvalRun]]]:
        """One queue per entry and attempt, attempt-major then in manifest order, with the entry and its cap.

        A queue keeps its runs in manifest order. An entry's cap is its
        ``concurrency:``, ``None`` when it sets none, and it covers all of its
        attempts.
        """
        queues: dict[tuple[int, int], deque[EvalRun]] = {}
        caps: dict[int, int | None] = {}
        for run in runs:
            queues.setdefault((run.attempt, run.entry), deque()).append(run)
            caps[run.entry] = run.concurrency
        return [
            (entry, caps[entry], queue)
            for (_, entry), queue in sorted(queues.items(), key=lambda item: item[0][0])
        ]

    def _missing_file(self, run: EvalRun) -> str | None:
        """Why the run cannot start, when one of its files is missing."""
        if run.bot_url is None and (run.bot_path is None or not run.bot_path.exists()):
            return f"bot not found: {run.bot_path}"
        if not run.scenario_path.exists():
            return f"{run.kind} not found: {run.scenario_path}"
        if run.runner_body_path is not None and not run.runner_body_path.exists():
            return f"body not found: {run.runner_body_path}"
        return None

    async def _spawn_bot(
        self, run: EvalRun, port: int, files: "_RunFiles"
    ) -> asyncio.subprocess.Process:
        """Start the bot with its eval transport on ``port``, its output going to the bot log."""
        assert run.bot_path is not None
        return await spawn_bot(
            spawn_template=self.manifest.spawn,
            python=self.manifest.python,
            bot_path=run.bot_path,
            port=port,
            log_path=files.log,
            runner_body_path=run.runner_body_path,
            runner_body=run.runner_body,
            body_path=files.body,
        )

    async def _run_harness(
        self,
        run: EvalRun,
        port: int,
        files: "_RunFiles",
        *,
        debug: bool,
        params: EvalSessionParams,
    ) -> asyncio.subprocess.Process:
        """Run the harness worker for this run and read its result back onto ``run``.

        The worker gets its config as a file and writes its result as one; a
        worker that times out or exits without a result leaves ``run.error``.
        """
        update: dict = {
            "connect_timeout_s": BOT_CONNECT_TIMEOUT_S,
            "attempt": run.attempt,
            "record_path": str(files.record) if files.record else None,
            "cache_dir": self.manifest.cache_dir,
        }
        if run.bot_url is not None:
            # A URL bot gets its runner body through the session-start request.
            body = run.runner_body
            if body is None and run.runner_body_path is not None:
                body = yaml.safe_load(run.runner_body_path.read_text(encoding="utf-8"))
            if body:
                update["bot_start_body"] = body
        run_params = params.model_copy(update=update)
        config = {
            "scenario_path": str(run.scenario_path),
            "scenario_name": run.scenario,
            "include_dirs": [str(d) for d in run.include_dirs],
            "bot_url": run.bot_url or f"ws://localhost:{port}/ws",
            "params": run_params.model_dump(),
            "debug": debug,
            "logs_dir": str(files.log.parent),
            "prefix": files.prefix,
            "result_path": str(files.result),
        }
        files.config.write_text(json.dumps(config), encoding="utf-8")
        with contextlib.suppress(OSError):
            files.result.unlink()
        with files.harness_log.open("wb") as logf:
            worker = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "pipecat.evals._session_subprocess",
                str(files.config),
                stdout=logf,
                stderr=asyncio.subprocess.STDOUT,
            )
        try:
            await asyncio.wait_for(worker.wait(), timeout=WORKER_SAFETY_TIMEOUT_S)
        except TimeoutError:
            worker.kill()
            await worker.wait()
            run.error = f"error: harness worker timed out after {WORKER_SAFETY_TIMEOUT_S:.0f}s"
            return worker
        if worker.returncode != 0 or not files.result.exists():
            # The worker crashed before writing a result; its traceback is in the harness log.
            run.error = (
                f"error: harness worker exited {worker.returncode} (see {files.prefix}.harness.log)"
            )
            return worker
        data = json.loads(files.result.read_text(encoding="utf-8"))
        if run.kind == EvalKind.SIMULATION:
            run.result = _simulation_result_from_dict(data)
        else:
            run.result = _result_from_dict(data)
        return worker

    async def _finish(
        self,
        run: EvalRun,
        files: "_RunFiles",
        bot: asyncio.subprocess.Process | None,
        worker: asyncio.subprocess.Process | None,
        results_path: Path | None,
        logs_dir: Path,
        record_dir: Path | None,
    ) -> None:
        """Mark the run done, stop what is still running, and keep only the real artifacts."""
        # The duration is measured the way the live counter ticks, and excludes the teardown.
        if run.started_at is not None:
            run.duration_ms = int((time.monotonic() - run.started_at) * 1000)
        run.status = "done"
        await self._call_event_handler("on_update", run)
        run.stopping = True
        # A cancelled suite (Ctrl+C) may leave the worker running; it must not outlive the suite.
        if worker is not None and worker.returncode is None:
            worker.kill()
            with contextlib.suppress(ProcessLookupError):
                await worker.wait()
        if bot is not None:
            await self._stop_bot(bot)
        run.stopping = False
        # The worker's stdout is only the import banner on success; it is kept
        # when no result came back, since it then holds the traceback.
        if run.result is not None:
            with contextlib.suppress(OSError):
                files.harness_log.unlink()
        for handoff in (files.config, files.result):
            with contextlib.suppress(OSError):
                handoff.unlink()
        if run.result is not None and run.result.debug_log:
            files.trace.write_text("\n".join(run.result.debug_log) + "\n", encoding="utf-8")
        if isinstance(run.result, EvalSimulationResult):
            files.conversation.write_text(
                json.dumps(run.result.conversation, indent=2) + "\n", encoding="utf-8"
            )
        if results_path is not None:
            _append_result(results_path, run, files.prefix, logs_dir, record_dir)

    def _bound_cpu_threads(self) -> None:
        """Cap each model's OpenMP threads to cores / concurrency, so concurrent transcriptions share the cores.

        CTranslate2 (CPU Whisper) honors ``OMP_NUM_THREADS`` and otherwise takes
        every core per model, which oversubscribes the CPU when several runs
        transcribe at once. The ONNX Runtime models do not use OpenMP, so for
        them this is a no-op. An explicit setting in the environment wins.
        """
        cores = os.cpu_count() or 1
        os.environ.setdefault(
            "OMP_NUM_THREADS", str(max(1, cores // max(1, self.manifest.concurrency)))
        )

    def _add_legacy_update_callback(self, on_update: Callable[[EvalRun], None]):
        """Register a bare ``on_update`` callback as an event handler; returns the handler, to remove after the run."""
        warn_deprecated(
            "`on_update` is deprecated since 1.9.0 and will be removed in 2.0.0. "
            "Use the `on_update` event handler instead.",
            stacklevel=3,
        )

        # Event handlers take the suite as their first argument; the callback
        # takes only the run.
        def forward_update(_suite: "EvalSuite", run: EvalRun) -> None:
            on_update(run)

        self.add_event_handler("on_update", forward_update)
        return forward_update

    def _spawn_argv(
        self, bot_path: Path, port: int, runner_body_path: Path | None = None
    ) -> list[str]:
        """The spawn argv for ``bot_path`` on ``port``; see :func:`spawn_argv`."""
        return spawn_argv(
            self.manifest.spawn, self.manifest.python, bot_path, port, runner_body_path
        )

    @staticmethod
    async def _stop_bot(proc: asyncio.subprocess.Process) -> None:
        """Terminate the bot, and kill it if it lingers; see :func:`stop_bot`."""
        await stop_bot(proc)
