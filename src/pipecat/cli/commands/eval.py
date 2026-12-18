#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""``pipecat eval`` typer commands.

Thin CLI wrappers over :mod:`pipecat.evals` — all the load/run logic lives in
that module. Mounted as the ``eval`` subcommand of the ``pipecat`` CLI (see
:mod:`pipecat.cli.main`) and also reachable as ``python -m pipecat.evals``.
"""

import asyncio
import contextlib
import dataclasses
import json
import math
import os
import re
import shutil
import sys
import time
import traceback
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import click
import typer
import yaml
from dotenv import dotenv_values, find_dotenv, load_dotenv
from loguru import logger
from rich.console import Console, ConsoleOptions, Group, RenderResult
from rich.live import Live
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text
from typer.core import TyperGroup

from pipecat.evals import authoring as eval_authoring
from pipecat.evals import services as eval_services
from pipecat.evals import suite as eval_suite
from pipecat.evals.authoring import (
    KINDS,
    DraftError,
    config_blocks,
    conversation_turns,
    draft_scenario_file,
    drafting_llm,
    is_conversation_file,
    load_conversation,
    repro_path,
)
from pipecat.evals.discovery import DiscoveredScenario, discover, discovery_roots, resolve
from pipecat.evals.init import ENV_FILE, JUDGE_CONFIG, write_eval_files
from pipecat.evals.results import (
    EvalProgress,
    EvalScriptResult,
    EvalScriptTurnProgress,
    EvalSimulationProgress,
    EvalSimulationResult,
)
from pipecat.evals.scenario import (
    INCLUDE_PATH_ENV,
    EvalKind,
    EvalRubric,
    EvalScenarioFile,
    EvalScriptScenario,
    EvalSimulationScenario,
    describe_config,
    describe_simulation,
    is_scenario_file,
    jury_search_paths,
    load_jury,
    with_jury,
)
from pipecat.evals.script import FUNCTION_CALL_EVENTS
from pipecat.evals.session import DEFAULT_BOT_READY_TIMEOUT_S, EvalSession, EvalSessionParams
from pipecat.evals.simulation_judge import EvalSimulationJudge
from pipecat.evals.start_url import is_local_url
from pipecat.evals.suite import (
    DEFAULT_BASE_PORT,
    DEFAULT_SPAWN,
    SCENARIO_SUFFIXES,
    EvalManifest,
    EvalRun,
    EvalSuite,
    capture_pipeline_logs,
    is_manifest_file,
    spawn_bot,
    stop_bot,
)
from pipecat.utils.deprecation import warn_deprecated

_console = Console()

# Columns of clearance to keep between a truncated detail and the terminal edge,
# so a long llm_response is visibly cut off rather than butting against the side.
_DETAIL_RIGHT_MARGIN = 12


def _terminal_width() -> int:
    if _console.is_terminal:
        return _console.width
    return shutil.get_terminal_size(fallback=(80, 24)).columns


def _fit_detail(detail: str, used_cols: int) -> str:
    """Collapse detail to a single line and truncate to fit the terminal.

    ``used_cols`` is what the line already spends on indent + badge + event name
    + separator. The result ends well before the terminal edge.
    """
    avail = max(20, _terminal_width() - used_cols - _DETAIL_RIGHT_MARGIN)
    one_line = " ".join(detail.split())
    if len(one_line) > avail:
        one_line = one_line[: avail - 1].rstrip() + "…"
    return one_line


def _format_detail(p: EvalScriptTurnProgress) -> str:
    """Detail text for a resolved expectation.

    Matched prose (the bot's output) is quoted to set it apart from failure
    reasons; a matched ``function_call`` signature and failure reasons are left
    as-is. A failure the judge decided leads with the rejected reply, quoted.
    """
    if p.status == "matched":
        return p.detail if p.event_name == "function_call" else f'"{p.detail}"'
    return _with_said(p.detail, p.said)


def _with_said(reason: str, said: str) -> str:
    """``reason``, led by the quoted reply the judge rejected when there is one."""
    return f'"{said}" — {reason}' if said else reason


# The order `--help` lists the subcommands in: the workflow's, not definition order.
_COMMAND_ORDER = ("init", "run", "judge", "convert", "compare", "list", "suite")


class _OrderedGroup(TyperGroup):
    """A command group whose ``--help`` lists subcommands in :data:`_COMMAND_ORDER`."""

    def list_commands(self, ctx: click.Context) -> list[str]:
        order = {name: i for i, name in enumerate(_COMMAND_ORDER)}
        commands = super().list_commands(ctx)
        return sorted(commands, key=lambda name: (order.get(name, len(order)), name))


eval_app = typer.Typer(
    name="eval",
    help="Run behavioral evals against a Pipecat bot",
    no_args_is_help=True,
    cls=_OrderedGroup,
)


@eval_app.callback()
def _eval_callback() -> None:
    """Prepare the process before any eval subcommand runs.

    Loads the nearest ``.env.eval``, then the nearest ``.env`` (each the first
    found walking up from the working directory): the harness's own services
    (a simulation's persona LLM, a hosted judge) read their credentials from
    the environment, and ``.env.eval`` keeps them apart from the bots' own
    ``.env``, which is loaded too as the fallback. Neither load overrides what
    is already set, so ``.env.eval`` wins over ``.env`` and variables set in
    the shell win over both. Keys only ``.env.eval`` holds are the harness's
    alone: spawned bots do not inherit them (:data:`~pipecat.evals.suite.HARNESS_ONLY_ENV`).

    Puts the working directory on ``sys.path``, so a scenario's ``factory:``
    dotted path (a module kept beside the scenarios) imports under the
    ``pipecat`` console script exactly as under ``python -m pipecat.evals``.

    Turns on Ollama auto-start: building an Ollama judge or persona starts a
    local server that is not running and verifies the model is pulled (see
    :func:`pipecat.evals.services.ensure_ollama`).

    Also anchors the subcommand structure: typer treats ``run`` and ``suite``
    as explicit subcommands rather than collapsing a single command into a
    flat app.
    """
    harness_keys: set[str] = set()
    eval_env = find_dotenv(".env.eval", usecwd=True)
    if eval_env:
        before = set(os.environ)
        load_dotenv(eval_env)
        harness_keys = set(os.environ) - before
    bot_env = find_dotenv(usecwd=True)
    load_dotenv(bot_env)
    if bot_env:
        harness_keys -= set(dotenv_values(bot_env))
    eval_suite.HARNESS_ONLY_ENV.update(harness_keys)
    cwd = os.getcwd()
    if cwd not in sys.path and "" not in sys.path:
        sys.path.insert(0, cwd)
    eval_services.AUTO_START_OLLAMA = True


def _supports_color() -> bool:
    return sys.stdout.isatty()


def _color(text: str, code: str) -> str:
    if not _supports_color():
        return text
    return f"\033[{code}m{text}\033[0m"


def _green(s: str) -> str:
    return _color(s, "32")


def _red(s: str) -> str:
    return _color(s, "31")


def _dim(s: str) -> str:
    return _color(s, "2")


def _bold(s: str) -> str:
    return _color(s, "1")


# The speakers in a simulation's conversation: the bot green, the persona cyan.
_SPEAKER_COLOR = {"bot": "32", "user": "36"}
# How a simulation ended: a party hanging up is green (the persona) or yellow
# (the bot); a cap cutting it short is red.
_ENDING_COLOR = {"end_call": "32", "bot": "33"}


def _print_progress(session: EvalSession, p: EvalProgress) -> None:
    """Print a progress record as it arrives (verbose mode).

    A scripted scenario's per-turn and per-expectation lines, or a
    simulation's conversation as it is spoken and how it ended.
    """
    if isinstance(p, EvalSimulationProgress):
        if p.status == "ended":
            ending = _color(p.text, _ENDING_COLOR.get(p.text, "31"))
            print()
            print(f"      {_dim('ended by')} {ending} {_dim(f'after {p.turn} persona turn(s)')}")
        else:
            print(f"      {_color(p.status + ':', _SPEAKER_COLOR[p.status])} {p.text}")
    elif p.status == "turn":
        label = f'"{p.event_name}"' if p.event_name else "(observe)"
        print(f"      {_dim(f'turn {p.turn_index}')} → {label}")
    else:
        badge = _green("✓") if p.status == "matched" else _red("✗")
        line = f"        {badge} {p.event_name}"
        if p.detail:
            detail = _format_detail(p)
            used = 8 + 2 + len(p.event_name) + 3  # indent + badge + name + " — "
            line += f" {_dim(f'— {_fit_detail(detail, used)}')}"
        print(line)
        for ear in p.ears:
            ear_badge = _green("✓") if ear.passed else _red("✗")
            detail = _with_said(ear.reason, ear.said or "(nothing)")
            used = 10 + 2 + len(ear.ear) + 2  # indent + badge + ear + ": "
            print(f"          {ear_badge} {ear.ear}: {_dim(_fit_detail(detail, used))}")


def _print_simulation_detail(result: EvalSimulationResult) -> None:
    """Print a simulation's verdict detail (verbose mode), under the conversation.

    The judge's reason, each metric's score and reason, and the persona's own
    claim from its ``end_call``. The conversation itself was printed as it
    happened, and the one-line verdict follows.
    """
    if result.error:
        return
    # A blank line sets each section apart, and one more before the verdict line.
    print()
    print(f"    {_bold('judge:')} {result.reason}")
    if result.metrics:
        print()
        print(f"    {_bold('metrics:')}")
        for metric in result.metrics:
            score = (_green if metric.passed else _red)(
                "unscored" if metric.score is None else f"{metric.score:.2f}"
            )
            bound = f" (min {metric.min_score:.2f})" if metric.min_score is not None else ""
            failed = [v for v in metric.verdicts if not v.passed]
            summary = f"{len(metric.verdicts) - len(failed)}/{len(metric.verdicts)} turns"
            print(
                f"      {_color(metric.name + ':', '36')} {score}{_dim(bound)}"
                f"{_dim(' | ' + (summary if metric.verdicts else metric.reason))}"
            )
            bot_turns = [m["content"] for m in result.messages if m["role"] == "assistant"]
            for verdict in failed:
                said = bot_turns[verdict.turn - 1] if verdict.turn <= len(bot_turns) else ""
                print(
                    f"        {_red('✗')} {_dim(f'turn {verdict.turn}:')} "
                    f"{_fit_detail(said, 24)} {_dim('— ' + verdict.reason)}"
                )
    if result.end_call is not None:
        print()
        claim = _green("succeeded") if result.end_call.get("success") else _red("gave up")
        print(f"    {_bold('persona:')} {claim}: {result.end_call.get('reason', '')}")
    print()


def _record_path(record_dir: str | None, scenario_name: str) -> str | None:
    """Per-scenario recording path under ``record_dir``, or None when recording is off."""
    if not record_dir:
        return None
    return str(Path(record_dir) / f"{scenario_name}.wav")


def _expand_scenario_paths(paths: list[Path], include_dirs: Sequence[Path] = ()) -> list[Path]:
    """Expand directory arguments into sorted YAML scenario paths.

    Both YAML suffixes are taken, matching the scenario names a manifest
    resolves. The fragments scenarios ``!include`` (judge, user, and simulator
    blocks, which have no ``name:``) are left out; a file given explicitly is
    always taken.
    """
    expanded: list[Path] = []
    for path in paths:
        if not path.is_dir():
            expanded.append(path)
            continue

        scenario_paths = sorted(
            scenario_path
            for scenario_path in path.iterdir()
            if scenario_path.suffix in SCENARIO_SUFFIXES
            and scenario_path.is_file()
            and is_scenario_file(scenario_path, include_dirs)
        )
        if not scenario_paths:
            raise typer.BadParameter(f"No .yaml or .yml scenario files found in {path}")
        expanded.extend(scenario_paths)
    return expanded


def _build_scenario_runs(
    paths: list[Path], bot_url: str, name: str | None = None, include_dirs: Sequence[Path] = ()
) -> list[EvalRun]:
    """Build an EvalRun per scenario in each file, scripted or a simulation, run against ``bot_url``.

    ``name`` labels every run in place of ``bot_url``. ``include_dirs`` is the
    include search path the files load with (``--include-dir``).

    A file that fails to load becomes an EvalRun already marked done with an
    error, so it shows in the dashboard and the final tally like any other failure.
    """
    runs: list[EvalRun] = []
    include_dirs = tuple(include_dirs)
    for path in paths:
        try:
            file = EvalScenarioFile.load(path, include_dirs)
        except (ValueError, FileNotFoundError) as e:
            run = EvalRun(
                bot=bot_url, name=name, scenario=path.stem, scenario_path=path, bot_url=bot_url
            )
            run.status = "done"
            run.error = f"failed to load: {e}"
            runs.append(run)
            continue
        for loaded in file:
            # A rubric judges a call that already happened; there's nothing to run.
            if isinstance(loaded, EvalRubric):
                continue
            kind = (
                EvalKind.SIMULATION
                if isinstance(loaded, EvalSimulationScenario)
                else EvalKind.SCRIPT
            )
            runs.append(
                EvalRun(
                    bot=bot_url,
                    name=name,
                    scenario=loaded.name,
                    loaded=loaded,
                    scenario_path=path,
                    bot_url=bot_url,
                    kind=kind,
                    include_dirs=include_dirs,
                )
            )
    return runs


def _repeat_runs(runs: list[EvalRun], repeat: int | None) -> list[EvalRun]:
    """Expand runs into ``repeat`` attempts each, attempt-major, as a suite sweep does.

    A simulation runs ``repeat`` times in place of its own ``runs``. A file that
    failed to load stays one failing run. ``None`` returns ``runs`` unchanged.
    """
    if repeat is None:
        return runs
    loaded = [
        # repeat 1 pins a single attempt without becoming a sweep: its failure
        # is a verdict (exit 1), not a rate.
        dataclasses.replace(r, attempts=repeat, sweep=repeat > 1)
        for r in runs
        if r.status != "done"
    ]
    failed = [r for r in runs if r.status == "done"]
    return failed + [
        dataclasses.replace(r, attempt=n) for n in range(1, repeat + 1) for r in loaded
    ]


def _log_stem(run: EvalRun, *, label_files: bool = False) -> str:
    """Run's log and recording stem: scenario stem, plus ``__NNN`` when it repeats.

    ``label_files`` appends ``.<label>``, keeping variants' files apart.
    """
    stem = f"{run.stem}__{run.attempt:03d}" if run.attempts > 1 else run.stem
    return f"{stem}.{run.label}" if label_files else stem


async def _execute_scenario(
    run: EvalRun,
    *,
    record: bool,
    record_dir: str,
    params: EvalSessionParams,
    logs_dir: str,
    debug: bool,
    verbose: bool,
    label_files: bool = False,
) -> None:
    """Run one scenario, scripted or a simulation, against its ``bot_url``.

    Updates ``run`` in place. ``label_files`` adds the run's label to its file
    names (see :func:`_log_stem`).

    The ``eval run`` counterpart to the suite's _run_one: it connects to a fixed
    URL instead of spawning, always writes the decision trace (``<scenario>.eval.log``),
    a simulation's ``<scenario>.conversation.json``, and, under ``--debug``, the
    combined ``<scenario>.debug.log``.
    """
    run.status = "running"
    run.started_at = time.monotonic()
    url = run.bot_url
    assert url is not None  # always set by _build_scenario_runs
    try:
        loaded = run.load()
        stem = _log_stem(run, label_files=label_files)
        record_path = _record_path(record_dir, stem) if record else None
        with capture_pipeline_logs(Path(logs_dir), stem, name=run.scenario, enabled=debug):
            session = EvalSession.from_scenario(
                loaded,
                url,
                params=params.model_copy(
                    update={"record_path": record_path, "attempt": run.attempt}
                ),
            )
            if verbose:
                session.add_event_handler("on_progress", _print_progress)
                if isinstance(loaded, EvalSimulationScenario):
                    print(f"    {_bold('conversation:')}")
            run.result = await session.run()
        Path(logs_dir).mkdir(parents=True, exist_ok=True)
        if run.result.debug_log:
            (Path(logs_dir) / f"{stem}.eval.log").write_text(
                "\n".join(run.result.debug_log) + "\n",
                encoding="utf-8",
            )
        if isinstance(run.result, EvalSimulationResult):
            (Path(logs_dir) / f"{stem}.conversation.json").write_text(
                json.dumps(run.result.conversation, indent=2) + "\n",
                encoding="utf-8",
            )
    except Exception as e:  # noqa: BLE001
        # Errors raised inside the session's run() are caught there and returned
        # as a structured result; this catches the rest (the file's load, building
        # the judge/persona/speech/transcriber). Keep the exception type and stash the full
        # traceback in <scenario>.eval.log, mirroring the suite's behavior.
        run.error = f"error: {type(e).__name__}: {e}"
        with contextlib.suppress(OSError):
            Path(logs_dir).mkdir(parents=True, exist_ok=True)
            (Path(logs_dir) / f"{_log_stem(run, label_files=label_files)}.eval.log").write_text(
                traceback.format_exc(), encoding="utf-8"
            )
    finally:
        if run.started_at is not None:
            run.duration_ms = int((time.monotonic() - run.started_at) * 1000)
        run.status = "done"


async def _run_scenarios_all(
    runs: list[EvalRun],
    *,
    record: bool,
    record_dir: str,
    params: EvalSessionParams,
    logs_dir: str,
    verbose: bool,
    debug: bool,
    started: float,
    label_files: bool = False,
) -> None:
    """Run scenarios sequentially against a fixed bot, with the suite's display.

    A live dashboard in an interactive terminal; ``--verbose`` (per-turn lines, a
    simulation's conversation as it happens, and its verdict detail) or a piped
    stdout fall back to streamed result lines instead.
    """

    async def go(run: EvalRun, verbose: bool) -> None:
        await _execute_scenario(
            run,
            record=record,
            record_dir=record_dir,
            params=params,
            logs_dir=logs_dir,
            debug=debug,
            verbose=verbose,
            label_files=label_files,
        )

    grouped = any(r.attempts > 1 for r in runs)
    if _console.is_terminal and not verbose:
        dashboard = _EvalDashboard(runs, started, grouped=grouped)
        with Live(dashboard, console=_console, refresh_per_second=12.5):
            for run in runs:
                if run.status != "done":  # skip a build-time load error
                    await go(run, False)
    else:
        for run in runs:
            if run.status != "done":
                await go(run, verbose)
            # A simulation's detail closes the conversation above it; the verdict
            # line comes last, as a scripted scenario's does after its turns.
            if verbose and isinstance(run.result, EvalSimulationResult):
                _print_simulation_detail(run.result)
            _print_eval_line(run, show_attempt=grouped)


async def _run_scenarios_with_bot(
    runs: list[EvalRun],
    *,
    bot: Path,
    port: int,
    runner_body: Path | None,
    logs_dir: str,
    **kwargs,
) -> None:
    """Spawn ``bot`` on ``port``, run scenarios against it, then stop it.

    Bot output goes to ``<logs-dir>/<bot stem>.log``. Harness's connect retry and
    ``--bot-ready-timeout`` cover bot startup.
    """
    Path(logs_dir).mkdir(parents=True, exist_ok=True)
    proc = await spawn_bot(
        spawn_template=DEFAULT_SPAWN,
        python=sys.executable,
        bot_path=bot,
        port=port,
        log_path=Path(logs_dir) / f"{bot.stem}.log",
        runner_body_path=runner_body,
    )
    try:
        await _run_scenarios_all(runs, logs_dir=logs_dir, **kwargs)
    finally:
        await stop_bot(proc)


# `--include-dir`, shared by the commands that load scenario files.
_INCLUDE_DIR_OPTION = typer.Option(
    None,
    "--include-dir",
    help="Directory to look for an !include in when it is not beside the including file; "
    "repeatable, searched in order, before a manifest's include_dirs and "
    f"${INCLUDE_PATH_ENV}.",
)


def _resolved_include_dirs(include_dir: list[Path] | None) -> list[Path]:
    """``--include-dir`` values, resolved against the working directory."""
    return [d.resolve() for d in include_dir or []]


# URL schemes a subject argument may start with: a bot's WebSocket URL, or a
# session-start URL such as a Pipecat Cloud agent's /start route.
_URL_SCHEMES = ("ws://", "wss://", "http://", "https://")


def _subject_kind(value: str) -> str | None:
    """What kind of subject an argument is, or ``None`` for a scenario argument.

    A subject — the system under test in the ``<subject> --against <scenario>``
    form — is a bot file (``bot``), a bot URL (``url``), or a conversation
    recording (``recording``). A trailing ``:label`` is tolerated, so compare
    subjects classify the same way.
    """
    if value.startswith(_URL_SCHEMES):
        return "url"
    base = value if Path(value).exists() else value.rsplit(":", 1)[0] if ":" in value else value
    if base.endswith(".py"):
        return "bot"
    if base.endswith(".conversation.json") or (Path(base).is_file() and is_conversation_file(base)):
        return "recording"
    return None


# Options that apply only to a manifest, by parameter name.
_MANIFEST_OPTIONS = {
    "pattern": "--pattern",
    "kind": "--kind",
    "bots_dir": "--bots-dir",
    "scenarios_dir": "--scenarios-dir",
    "concurrency": "--concurrency",
    "base_port": "--base-port",
    "spawn": "--spawn",
    "python": "--python",
}

# Options that apply only to scenarios run against a fixed bot, by parameter name.
_SCENARIO_OPTIONS = {
    "jury": "--jury",
    "bot_url": "--bot-url",
    "bot_key": "--bot-key",
    "bot_token": "--bot-token",
    "bot": "--bot",
    "port": "--port",
    "runner_body": "--runner-body",
    "record_dir": "--record-dir",
    "logs_dir": "--logs-dir",
    "stop_bot": "--stop-bot",
    "trigger_disconnect": "--trigger-disconnect",
    "bot_ready_timeout": "--bot-ready-timeout",
}


def _given_options(ctx: typer.Context, options: dict[str, str]) -> list[str]:
    """Flags in ``options`` set on the command line."""
    sources = {param: ctx.get_parameter_source(param) for param in options}
    return [
        flag
        for param, flag in options.items()
        if getattr(sources[param], "name", None) == "COMMANDLINE"
    ]


def _select_scenarios(
    args: list[Path], include_dirs: Sequence[Path] = ()
) -> list[tuple[Path, str | None]]:
    """Scenario files to run, each with the one scenario selected from it or ``None`` for all.

    An existing path, or one ending in ``.yaml``/``.yml``, is taken as a path;
    any other argument is a scenario name, resolved under ``./evals`` and
    ``./scenarios``.
    """
    selected: list[tuple[Path, str | None]] = []
    for arg in args:
        if arg.exists() or arg.suffix in SCENARIO_SUFFIXES:
            selected.extend((path, None) for path in _expand_scenario_paths([arg], include_dirs))
            continue
        try:
            selected.append(resolve(str(arg), discovery_roots(None, None), include_dirs))
        except ValueError as e:
            raise typer.BadParameter(str(e), param_hint="SCENARIOS")
    return selected


def _apply_jury(runs: list[EvalRun], *, report: bool = True) -> list[EvalRun]:
    """Judge each audio scripted run with the nearest jury file's ``judge:`` block (``--jury``).

    A run with no jury file found, or one that judges text or is a
    simulation, keeps its own judge, and ``report`` prints one line saying why
    for each such scenario.

    Raises:
        typer.BadParameter: If a jury file found is not an audio judge block.
    """
    reported: set[str] = set()

    def skip(run: EvalRun, why: str) -> None:
        if report and run.scenario not in reported:
            reported.add(run.scenario)
            print(f"--jury: {why}; running {run.scenario} with its own judge.")

    for run in runs:
        loaded = run.loaded
        if loaded is None:
            continue
        if not isinstance(loaded, EvalScriptScenario):
            skip(run, f"{run.scenario} is a simulation, which listens with one ear")
            continue
        if not loaded.bot_audio:
            skip(run, f"{run.scenario} judges the bot's text, not its audio")
            continue
        searched = jury_search_paths(run.scenario_path)
        found = next((path for path in searched if path.is_file()), None)
        if found is None:
            names = ", ".join(str(path) for path in searched)
            skip(run, f"no jury file found (searched {names})")
            continue
        try:
            transcriber, judge = load_jury(found, run.include_dirs)
        except (ValueError, OSError, yaml.YAMLError) as e:
            raise typer.BadParameter(str(e), param_hint="--jury")
        run.loaded = with_jury(loaded, transcriber, judge)
    return runs


def _expected_call_names(scenario: EvalScriptScenario) -> list[str]:
    """The function names the scenario's ``function_call`` expectations assert, in order, deduped."""
    names = [
        spec.name
        for turn in scenario.turns
        for exp in turn.expect
        if exp.event in FUNCTION_CALL_EVENTS
        for spec in exp.calls or []
        if spec.name
    ]
    return list(dict.fromkeys(names))


def _nearest_manifest(scenario_path: Path) -> Path | None:
    """The closest ``manifest.yaml`` to the scenario: its directory, then parents up to the working directory."""
    cwd = Path.cwd().resolve()
    directory = scenario_path.resolve().parent
    directories = [directory]
    while directory.is_relative_to(cwd) and directory != cwd:
        directory = directory.parent
        directories.append(directory)
    for candidate in (d / "manifest.yaml" for d in directories):
        if candidate.is_file() and is_manifest_file(candidate):
            return candidate
    return None


def _warn_unregistered_tools(runs: list[EvalRun], bot: Path) -> None:
    """Warn when a scenario asserting function calls is paired with other bots, not ``bot``.

    The nearest manifest to each scenario is the curated bot pairing: a
    scenario it lists, but never with this bot file, likely expects tools the
    bot does not register. One line per scenario file; the run proceeds, and
    a manifest that cannot be read warns about nothing.
    """
    warned: set[Path] = set()
    for run in runs:
        scenario_file = run.scenario_path.resolve()
        if scenario_file in warned or not isinstance(run.loaded, EvalScriptScenario):
            continue
        names = _expected_call_names(run.loaded)
        if not names:
            continue
        manifest_path = _nearest_manifest(scenario_file)
        if manifest_path is None:
            continue
        try:
            manifest = EvalManifest.load(manifest_path)
        except Exception:  # noqa: BLE001
            continue
        paired = {
            r.bot_path.resolve()
            for r in manifest.runs
            if r.bot_path is not None and r.scenario_path.resolve() == scenario_file
        }
        if paired and bot.resolve() not in paired:
            warned.add(scenario_file)
            print(
                f"the scenario expects function calls ({', '.join(names)}) "
                f"that this bot ({bot.name}) may not register"
            )


def _build_selected_runs(
    selected: list[tuple[Path, str | None]],
    bot_url: str,
    name: str | None = None,
    include_dirs: Sequence[Path] = (),
) -> list[EvalRun]:
    """Build runs for each selected file, keeping only the selected scenario when one is named."""
    runs: list[EvalRun] = []
    for path, scenario in selected:
        built = _build_scenario_runs([path], bot_url, name=name, include_dirs=include_dirs)
        runs.extend(run for run in built if scenario is None or run.scenario == scenario)
    return runs


def _run_output_dirs(
    runs_dir: Path | None, name: str | None, logs_dir: str | None, record_dir: str | None
) -> tuple[str, str]:
    """Logs and recordings dirs for a single-bot run or a compare.

    Both default under ``<runs-dir>/<name>/`` — ``eval-runs/`` and a timestamp
    when unset — so each invocation's output is grouped the way a suite's is. An
    explicit ``--logs-dir`` or ``--record-dir`` overrides its own path.
    """
    run_dir = (runs_dir or Path("eval-runs")) / (name or datetime.now().strftime("%Y%m%d_%H%M%S"))
    logs = logs_dir if logs_dir is not None else str(run_dir / "logs")
    recordings = record_dir if record_dir is not None else str(run_dir / "recordings")
    return logs, recordings


@eval_app.command("run")
def run(
    ctx: typer.Context,
    scenarios: list[str] = typer.Argument(
        ...,
        help="The subject to evaluate — a bot file to spawn, a bot URL to connect to, or a "
        "conversation recording to judge — with the scenarios in --against. Or, the other "
        "shape: one or more scenario YAML files (scripted, or simulations), directories of "
        "them, or scenario names (`<file>` or `<file>/<scenario>`, see `pipecat eval list`), "
        "run against --bot/--bot-url; or a single manifest YAML listing bots and their "
        "scenarios.",
    ),
    bot_url: str = typer.Option(
        "ws://localhost:7860/ws",
        "--bot-url",
        help="WebSocket URL of the bot (the dev runner's /ws route, or a Pipecat Cloud "
        "session's), or an https:// session-start URL such as a Pipecat Cloud agent's "
        "/start route: the harness then starts a fresh session per scenario with --bot-key "
        "and connects to the wsUrl it returns, sending its token.",
    ),
    bot_key: str = typer.Option(
        None,
        "--bot-key",
        help="API key a session-start --bot-url is called with "
        "(default $PIPECAT_PUBLIC_KEY). One key covers the whole run.",
    ),
    bot_token: str = typer.Option(
        None,
        "--bot-token",
        help="Bearer token sent as the Authorization header on each scenario's connection "
        "to a WebSocket --bot-url. A one-time-use token covers a single scenario; a "
        "session-start --bot-url mints its own token instead.",
    ),
    bot: Path = typer.Option(
        None,
        "--bot",
        help="Bot file to spawn for the scenarios (`python <bot> --port <port>`), "
        "in place of connecting to --bot-url; its output goes to <logs-dir>/<bot>.log.",
    ),
    port: int = typer.Option(
        DEFAULT_BASE_PORT, "--port", help="With --bot: port the spawned bot listens on."
    ),
    runner_body: Path = typer.Option(
        None,
        "--runner-body",
        help="With --bot: body file passed to the bot as --runner-body; its directory "
        "is the bot's working directory.",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Print a line for each turn and expectation as it resolves; for a "
        "simulation, the conversation as it happens and the judge's reasons at the end.",
    ),
    record: bool = typer.Option(
        False,
        "--record",
        help="Record each scenario's conversation audio (audio-mode scenarios).",
    ),
    audio: bool = typer.Option(
        False,
        "-a",
        "--audio",
        help="Deprecated: use --record.",
    ),
    jury: bool = typer.Option(
        False,
        "--jury",
        help="Judge each audio scenario with the nearest jury_audio.yaml (the scenario's "
        "directory up to the working directory): several STTs transcribe the bot, and an "
        "expectation passes when any one's transcript passes.",
    ),
    record_dir: str = typer.Option(
        None,
        "--record-dir",
        help="Directory for --record recordings (default <runs-dir>/<name>/recordings): "
        "<record-dir>/<scenario>.wav.",
    ),
    cache_dir: str = typer.Option(
        None,
        "--cache-dir",
        help="Directory for cached synthesized user audio (default <user-cache-dir>/pipecat/tts).",
    ),
    no_cache: bool = typer.Option(
        False,
        "--no-cache",
        help="Disable the user-audio cache: re-synthesize every turn (no reads or writes).",
    ),
    timeout: int = typer.Option(
        60,
        "-t",
        "--timeout",
        help="Default per-expectation timeout in seconds (for expectations without their own "
        "within_ms).",
    ),
    logs_dir: str = typer.Option(
        None,
        "--logs-dir",
        help="Directory for each scenario's logs (default <runs-dir>/<name>/logs): "
        "<logs-dir>/<scenario>.eval.log (+ .debug.log, and a simulation's "
        ".conversation.json). Created if missing.",
    ),
    debug: bool = typer.Option(
        False,
        "-d",
        "--debug",
        help="Also save <scenario>.debug.log with the harness's full per-pipeline logs.",
    ),
    stop_bot: bool = typer.Option(
        False,
        "--stop-bot",
        help="Deprecated, no effect: the harness always ends the bot's session after a run.",
    ),
    trigger_disconnect: bool = typer.Option(
        False,
        "--trigger-disconnect",
        help="Deprecated: a bot fires on_client_disconnected whenever the eval client "
        "disconnects. Only affects a bot serving the server EvalTransport.",
    ),
    bot_ready_timeout: float = typer.Option(
        DEFAULT_BOT_READY_TIMEOUT_S,
        "--bot-ready-timeout",
        help="Seconds to wait, once connected, for the bot's RTVI bot-ready, which "
        "covers the bot's startup.",
    ),
    seed: int | None = typer.Option(
        None,
        "--seed",
        help="Base seed for simulated callers, overriding each simulation's simulator.seed. "
        "Each run's caller is seeded from it, the simulation and the attempt, so every bot "
        "meets the same caller for the same simulation and attempt. Best-effort: it fixes "
        "the caller's sampling, not the conversation.",
    ),
    repeat: int = typer.Option(
        None,
        "-r",
        "--repeat",
        help="Run each scenario this many times, to measure flakiness, and each "
        "simulation this many times instead of its own runs (1 included); a repeated "
        "sweep reports rates and exits 0. Attempts run attempt-major and each writes "
        "its own logs.",
    ),
    pattern: str = typer.Option(
        None,
        "-p",
        "--pattern",
        help="Manifest only: entries whose name or bot path contains this.",
    ),
    against: list[str] = typer.Option(
        None,
        "-s",
        "--scenario",
        "--against",
        help="With a subject argument: the scenarios to evaluate it against (files, "
        "directories or names; repeatable). With a manifest: only this scenario name.",
    ),
    kind: EvalKind = typer.Option(
        None, "-k", "--kind", help="Manifest only: only scenarios of this kind."
    ),
    name: str = typer.Option(
        None,
        "-n",
        "--name",
        help="Run subdir name under runs_dir, holding logs/ and recordings/ (default a "
        "timestamp). For a manifest, the suite's run subdir.",
    ),
    runs_dir: Path = typer.Option(
        None,
        "--runs-dir",
        help="Output base: a <name>/ subdir with logs/ and recordings/ is created under it "
        "(default eval-runs). For a manifest, overrides its runs_dir.",
    ),
    bots_dir: Path = typer.Option(
        None, "--bots-dir", help="Manifest only: override manifest bots_dir."
    ),
    scenarios_dir: Path = typer.Option(
        None, "--scenarios-dir", help="Manifest only: override manifest scenarios_dir."
    ),
    concurrency: int = typer.Option(
        None, "-c", "--concurrency", help="Manifest only: override manifest concurrency."
    ),
    base_port: int = typer.Option(
        None, "--base-port", help="Manifest only: override manifest base_port."
    ),
    spawn: str = typer.Option(
        None, "--spawn", help="Manifest only: override manifest spawn template."
    ),
    python: str = typer.Option(
        None, "--python", help="Manifest only: override manifest python interpreter."
    ),
    include_dir: list[Path] = _INCLUDE_DIR_OPTION,
) -> None:
    """Run a subject against scenarios, or scenarios against one bot, or a manifest's bots.

    The subject form puts the system under test first: ``run <bot.py | url |
    recording> --against <scenario>``. A bot file is spawned, a URL connected
    to, and a conversation recording judged (against simulations or rubrics,
    since a saved transcript has no live events to script against).

    The scenario form puts scenario files (scripted or simulations) first, run
    as a one-bot suite against ``--bot-url`` or a spawned ``--bot``. Either
    way: configs are printed up front, then a live dashboard (or streamed
    lines when piped / ``--verbose``) shows each scenario's status and timing,
    the running tally, and the total time. A simulation runs once unless
    ``-r`` repeats it. An argument that is not a path names a scenario file, or
    one of its scenarios as ``<file>/<scenario>``, found under ``./evals`` or
    ``./scenarios`` (``pipecat eval list`` shows the names).

    A single manifest argument (a YAML file with a top-level ``suite:`` list)
    spawns its bots and runs their scenarios concurrently; everything except the
    ``suite:`` list can be set in the manifest or overridden here.
    \f

    Deprecated options:

        audio: Record each scenario's conversation audio.

            .. deprecated:: 1.18.0
                Use ``record`` (``--record``) instead. Will be removed in 2.0.0.
    """  # noqa: D301
    if audio:
        warn_deprecated(
            "`--audio` is deprecated since 1.18.0 and will be removed in 2.0.0. "
            "Use `--record` instead."
        )
        record = True
    subjects = [(arg, _subject_kind(arg)) for arg in scenarios if _subject_kind(arg)]
    if subjects and len(subjects) != len(scenarios):
        raise typer.BadParameter(
            f"{subjects[0][0]} is a subject (a bot, URL or recording); the scenarios to "
            "evaluate it against go in --against.",
            param_hint="SCENARIOS",
        )
    if len(subjects) > 1:
        raise typer.BadParameter(
            "`run` takes one subject; `pipecat eval compare` runs several.",
            param_hint="SCENARIOS",
        )
    if subjects:
        subject, subject_kind = subjects[0]
        given = _given_options(ctx, {"bot": "--bot", "bot_url": "--bot-url"})
        if given:
            raise typer.BadParameter(
                f"{given[0]} does not combine with a subject argument.", param_hint=given[0]
            )
        if not against:
            hint = (
                "a recording is judged against a simulation or rubric: --against <scenario>. "
                f"To draft a scenario from it first: `pipecat eval convert {subject}`."
                if subject_kind == "recording"
                else "pass the scenarios to run: --against <file, directory or name> (repeatable)."
            )
            raise typer.BadParameter(hint, param_hint="--against")
        if subject_kind == "recording":
            _judge_recording_subject(
                Path(subject), against, _resolved_include_dirs(include_dir), verbose
            )
        if subject_kind == "bot":
            bot = Path(subject)
        else:
            bot_url = subject
        scenarios = list(against)
    elif against and not (len(scenarios) == 1 and is_manifest_file(Path(scenarios[0]))):
        raise typer.BadParameter(
            "--against goes with a subject argument (a bot file, URL or recording); here "
            "the scenarios are positional.",
            param_hint="--against",
        )

    manifests = [Path(path) for path in scenarios if is_manifest_file(Path(path))]
    if manifests:
        if len(scenarios) > 1:
            raise typer.BadParameter(
                f"{manifests[0]} is a manifest, which runs on its own; pass it without "
                "other scenario or manifest paths.",
                param_hint="SCENARIOS",
            )
        given = _given_options(ctx, _SCENARIO_OPTIONS)
        if given:
            raise typer.BadParameter(
                f"{', '.join(given)} applies to scenario files, not a manifest.",
                param_hint=given[0],
            )
        if against and len(against) > 1:
            raise typer.BadParameter(
                "a manifest filters by one scenario name.", param_hint="--scenario"
            )
        exit_code = _run_manifest(
            manifests[0],
            pattern=pattern,
            scenario=against[0] if against else None,
            kind=kind,
            name=name,
            runs_dir=runs_dir,
            bots_dir=bots_dir,
            scenarios_dir=scenarios_dir,
            concurrency=concurrency,
            repeat=repeat,
            base_port=base_port,
            cache_dir=cache_dir,
            no_cache=no_cache,
            timeout=timeout,
            spawn=spawn,
            python=python,
            record=record,
            debug=debug,
            verbose=verbose,
            include_dirs=_resolved_include_dirs(include_dir),
            seed=seed,
        )
        raise typer.Exit(code=exit_code)

    given = _given_options(ctx, _MANIFEST_OPTIONS)
    if given:
        raise typer.BadParameter(
            f"{', '.join(given)} applies only to a manifest.", param_hint=given[0]
        )

    given = _given_options(ctx, {"port": "--port", "runner_body": "--runner-body"})
    if bot is None and given:
        raise typer.BadParameter(f"{given[0]} applies only with --bot.", param_hint=given[0])
    if bot is not None:
        if _given_options(ctx, {"bot_url": "--bot-url"}):
            raise typer.BadParameter("pass --bot or --bot-url, not both.", param_hint="--bot-url")
        given = _given_options(ctx, {"bot_token": "--bot-token", "bot_key": "--bot-key"})
        if given:
            raise typer.BadParameter(
                f"{given[0]} applies only with --bot-url.", param_hint=given[0]
            )
        if not bot.is_file():
            raise typer.BadParameter(f"bot not found: {bot}", param_hint="--bot")
        bot = bot.resolve()
        if runner_body is not None:
            if not runner_body.is_file():
                raise typer.BadParameter(
                    f"body not found: {runner_body}", param_hint="--runner-body"
                )
            runner_body = runner_body.resolve()
        bot_url = f"ws://localhost:{port}/ws"

    # Group this run's logs and recordings under <runs-dir>/<name>/, a timestamped
    # subdir by default, the way a suite's output is grouped.
    logs_dir, record_dir = _run_output_dirs(runs_dir, name, logs_dir, record_dir)

    # pipecat's own logs are captured to <scenario>.debug.log under --debug; either
    # way, silence the console sink so it can't corrupt the live display.
    logger.remove()

    include_dirs = _resolved_include_dirs(include_dir)
    built = _build_selected_runs(
        _select_scenarios([Path(path) for path in scenarios], include_dirs),
        bot_url,
        name=bot.stem if bot else None,
        include_dirs=include_dirs,
    )
    runs = _repeat_runs(_apply_jury(built) if jury else built, repeat)
    if not runs:
        print(
            "Nothing to run: the given paths hold no scripted scenario or simulation "
            "(a rubric is judged with `pipecat eval judge`)."
        )
        raise typer.Exit(code=1)
    if bot is not None:
        _warn_unregistered_tools(runs, bot)
    _print_scenario_configs(runs)
    # Printed only under --record, to say which of the runs will actually record.
    if record:
        _print_run_settings(runs, None, record)

    if stop_bot:
        _console.print(
            "[yellow]--stop-bot is deprecated since 1.13.0 and has no effect: "
            "the harness always ends the bot's session after a run.[/yellow]"
        )
    if trigger_disconnect:
        _console.print(
            "[yellow]--trigger-disconnect is deprecated since 1.13.0: a bot fires "
            "on_client_disconnected whenever the eval client disconnects.[/yellow]"
        )

    if bot_token:
        if not bot_url.startswith(("ws://", "wss://")):
            raise typer.BadParameter(
                "--bot-token goes with a WebSocket --bot-url; a session-start URL "
                "mints its own token.",
                param_hint="--bot-token",
            )
        if bot_url.startswith("ws://") and not is_local_url(bot_url):
            raise typer.BadParameter(
                f"{bot_url} would send the token in cleartext; use wss://.",
                param_hint="--bot-token",
            )
    if bot_key and not bot_url.startswith(("http://", "https://")):
        raise typer.BadParameter(
            "--bot-key goes with a session-start --bot-url (an http(s):// endpoint).",
            param_hint="--bot-key",
        )

    params = EvalSessionParams(
        default_timeout_ms=timeout * 1000,
        cache_dir=cache_dir,
        use_cache=not no_cache,
        trigger_disconnect=trigger_disconnect,
        bot_ready_timeout_s=bot_ready_timeout,
        bot_headers={"Authorization": f"Bearer {bot_token}"} if bot_token else None,
        bot_start_key=bot_key,
        persona_seed=seed,
    )
    started = time.monotonic()
    if bot is not None:
        asyncio.run(
            _run_scenarios_with_bot(
                runs,
                bot=bot,
                port=port,
                runner_body=runner_body,
                record=record,
                record_dir=record_dir,
                params=params,
                logs_dir=logs_dir,
                verbose=verbose,
                debug=debug,
                started=started,
            )
        )
    else:
        asyncio.run(
            _run_scenarios_all(
                runs,
                record=record,
                record_dir=record_dir,
                params=params,
                logs_dir=logs_dir,
                verbose=verbose,
                debug=debug,
                started=started,
            )
        )
    dashboard_shown = _console.is_terminal and not verbose
    exit_code = _finalize_evals(
        runs, Path(logs_dir).resolve(), time.monotonic() - started, dashboard_shown, results=False
    )
    raise typer.Exit(code=exit_code)


#
# `pipecat eval compare` — run the same scenarios against several bot variants.
#

# Environment variable carrying a spawned variant's label.
_VARIANT_ENV = "PIPECAT_EVAL_VARIANT"

# Characters a variant label may hold; it lands in file names.
_VARIANT_LABEL = re.compile(r"[A-Za-z0-9_.-]+")


@dataclasses.dataclass
class _CompareVariant:
    """One bot variant under comparison.

    Parameters:
        label: Name shown in output and added to file names.
        bot: Bot file to spawn, or ``None`` for a deployed bot.
        port: Port the spawned bot listens on; unused for a deployed bot.
        bot_url: WebSocket or session-start URL of a deployed bot
            (``--bot-url``), or ``None`` for a spawned one.
        token: Bearer token sent as the Authorization header on a deployed
            variant's connections (``--bot-token``), or ``None``.
        key: API key a deployed variant's session-start URL is called with
            (``--bot-key``), or ``None``.
        recording: Conversation recording judged in place of a live run, or
            ``None`` for a live variant.
    """

    label: str
    bot: Path | None = None
    port: int = 0
    bot_url: str | None = None
    token: str | None = None
    key: str | None = None
    recording: Path | None = None

    @property
    def url(self) -> str:
        """URL the variant's scenarios connect to."""
        return self.bot_url or f"ws://localhost:{self.port}/ws"

    def session_params(self, base: EvalSessionParams) -> EvalSessionParams:
        """``base``, with this variant's token header and session-start key when it has them."""
        update: dict = {}
        if self.token:
            update["bot_headers"] = {"Authorization": f"Bearer {self.token}"}
        if self.key:
            update["bot_start_key"] = self.key
        return base.model_copy(update=update) if update else base


def _check_variant_label(label: str, variants: list[_CompareVariant], hint: str) -> None:
    """Reject a malformed or already-used variant label."""
    if not _VARIANT_LABEL.fullmatch(label):
        raise typer.BadParameter(
            f"invalid variant label {label!r}: use letters, digits, '_', '-' or '.'.",
            param_hint=hint,
        )
    if any(v.label == label for v in variants):
        raise typer.BadParameter(
            f"variant label {label!r} is used twice; label each variant with :label.",
            param_hint=hint,
        )


def _parse_variants(
    bots: list[str],
    bot_urls: list[str],
    base_port: int,
    tokens: list[str] | None = None,
    keys: list[str] | None = None,
    recordings: list[str] | None = None,
) -> list[_CompareVariant]:
    """Variants from ``--bot-url`` values (``url:label``, deployed, first), then ``--bot`` files.

    A ``--bot`` is ``path`` or ``path:label`` (label defaults to the file's
    stem), spawned on ``base_port`` up. A ``--bot-url`` needs an explicit
    label; a trailing ``:<digits>`` is a port, part of the URL. A ``--bot-token``
    is ``label:token`` and names a WebSocket variant; a ``--bot-key`` is
    ``label:key`` and names a session-start (``http(s)://``) variant. A
    recording is ``path`` or ``path:label`` (label defaults to the file's name
    without ``.conversation.json``), judged in place of a live run.
    """
    variants: list[_CompareVariant] = []
    for value in bot_urls:
        url, _, label = value.rpartition(":")
        if not url or "/" in label or label.isdigit():
            raise typer.BadParameter(
                f"give the deployed variant a label: --bot-url <url>:<label> (got {value!r}).",
                param_hint="--bot-url",
            )
        if not url.startswith(("ws://", "wss://", "http://", "https://")):
            raise typer.BadParameter(
                f"a bot URL starts with ws:// or wss://, or a session-start URL with "
                f"http:// or https://: {url!r}.",
                param_hint="--bot-url",
            )
        _check_variant_label(label, variants, "--bot-url")
        variants.append(_CompareVariant(label=label, bot_url=url))
    for i, value in enumerate(bots):
        path, label = Path(value), None
        if not path.is_file() and ":" in value:
            raw, label = value.rsplit(":", 1)
            path = Path(raw)
        if not path.is_file():
            raise typer.BadParameter(f"bot not found: {path}", param_hint="--bot")
        label = label or path.stem
        _check_variant_label(label, variants, "--bot")
        variants.append(_CompareVariant(label=label, bot=path.resolve(), port=base_port + i))
    for value in recordings or []:
        path, label = Path(value), None
        if not path.is_file() and ":" in value:
            raw, label = value.rsplit(":", 1)
            path = Path(raw)
        if not path.is_file():
            raise typer.BadParameter(f"recording not found: {path}", param_hint="SUBJECTS")
        label = label or path.name.removesuffix(".conversation.json").removesuffix(".json")
        _check_variant_label(label, variants, "SUBJECTS")
        variants.append(_CompareVariant(label=label, recording=path.resolve()))
    if len(variants) < 2:
        raise typer.BadParameter(
            "compare needs at least two variants (subjects, or --bot/--bot-url).",
            param_hint="--bot",
        )
    _assign_variant_credentials(variants, tokens or [], "--bot-token", "token", ("ws://", "wss://"))
    _assign_variant_credentials(variants, keys or [], "--bot-key", "key", ("http://", "https://"))
    return variants


def _assign_variant_credentials(
    variants: list[_CompareVariant],
    values: list[str],
    flag: str,
    attr: str,
    schemes: tuple[str, ...],
) -> None:
    """Attach ``label:value`` credentials to the deployed variants they name.

    ``attr`` is the :class:`_CompareVariant` field set; the named variant's URL
    must start with one of ``schemes``.
    """
    kind = "session-start" if schemes[0].startswith("http") else "WebSocket"
    for value in values:
        label, sep, secret = value.partition(":")
        if not sep or not label or not secret:
            raise typer.BadParameter(
                f"name the variant: {flag} <label>:<value> (got {value!r}).", param_hint=flag
            )
        variant = next((v for v in variants if v.label == label), None)
        if variant is None or variant.bot_url is None or not variant.bot_url.startswith(schemes):
            raise typer.BadParameter(
                f"{flag} {label!r} names no {kind} --bot-url variant.", param_hint=flag
            )
        if getattr(variant, attr) is not None:
            raise typer.BadParameter(f"variant {label!r} is given two {attr}s.", param_hint=flag)
        if (
            attr == "token"
            and variant.bot_url.startswith("ws://")
            and not is_local_url(variant.bot_url)
        ):
            raise typer.BadParameter(
                f"{variant.bot_url} would send {label!r}'s token in cleartext; use wss://.",
                param_hint=flag,
            )
        setattr(variant, attr, secret)


def _by_scenario(variant_runs: list[tuple[_CompareVariant, list[EvalRun]]]) -> list[EvalRun]:
    """Every variant's runs, ordered by scenario so variants of one scenario sit together."""
    return [run for group in zip(*(runs for _, runs in variant_runs), strict=True) for run in group]


async def _spawn_variant(
    variant: _CompareVariant, runs: list[EvalRun], *, logs_dir: str
) -> asyncio.subprocess.Process | None:
    """Spawn ``variant`` with its label in ``PIPECAT_EVAL_VARIANT``.

    Bot output goes to ``<logs-dir>/<label>.log``. A bot that fails to start
    marks its pending runs done with the error and returns None.
    """
    assert variant.bot is not None  # deployed variants are never spawned
    Path(logs_dir).mkdir(parents=True, exist_ok=True)
    try:
        return await spawn_bot(
            spawn_template=DEFAULT_SPAWN,
            python=sys.executable,
            bot_path=variant.bot,
            port=variant.port,
            log_path=Path(logs_dir) / f"{variant.label}.log",
            env={_VARIANT_ENV: variant.label},
        )
    except Exception as e:  # noqa: BLE001
        for run in runs:
            if run.status != "done":
                run.error = f"bot failed to start: {type(e).__name__}: {e}"
                run.status = "done"
        return None


def _print_variant_banner(label: str) -> None:
    """Print ``══ variant: <label> ══…`` rule opening a variant's output."""
    head = f"══ variant: {label} "
    print()
    print(_bold(head + "═" * max(3, min(_terminal_width(), 80) - len(head))), flush=True)


async def _judge_recording_run(variant: _CompareVariant, run: EvalRun) -> None:
    """Fill ``run``'s result by judging the variant's recording against the run's simulation."""
    # Scripted runs were rejected at argument parsing; a recording variant always has a path.
    assert isinstance(run.loaded, EvalSimulationScenario) and variant.recording is not None
    run.status = "running"
    run.result = await _judge_conversation(run.loaded, variant.recording)
    run.status = "done"


async def _run_compare_sequential(
    variant_runs: list[tuple[_CompareVariant, list[EvalRun]]],
    *,
    logs_dir: str,
    params: EvalSessionParams,
    verbose: bool,
    **kwargs,
) -> None:
    """Run each variant in turn: spawn it (a deployed one is already up), run its scenarios, stop it.

    Each variant's runs show as a live dashboard (or result lines when piped);
    ``verbose`` streams every turn and expectation instead.
    """
    for variant, runs in variant_runs:
        _print_variant_banner(variant.label)
        if variant.recording is not None:
            for run in runs:
                if run.status != "done":
                    await _judge_recording_run(variant, run)
                _print_eval_line(run)
            continue
        proc = None
        if variant.bot is not None:
            proc = await _spawn_variant(variant, runs, logs_dir=logs_dir)
            if proc is None:
                for run in runs:
                    _print_eval_line(run)
                continue
        try:
            await _run_scenarios_all(
                runs,
                logs_dir=logs_dir,
                params=variant.session_params(params),
                verbose=verbose,
                label_files=True,
                **kwargs,
            )
        finally:
            if proc is not None:
                await stop_bot(proc)


async def _run_compare_parallel(
    variant_runs: list[tuple[_CompareVariant, list[EvalRun]]],
    *,
    record: bool,
    record_dir: str,
    params: EvalSessionParams,
    logs_dir: str,
    debug: bool,
    started: float,
    verbose: bool,
) -> None:
    """Spawn every variant at once and run their scenarios concurrently.

    Each variant runs its scenarios in order. Live dashboard in an interactive
    terminal; streamed result lines otherwise. ``verbose`` streams every turn
    instead, the variants' lines interleaving as they run.
    """
    # Each spawn registers itself, so the cleanup below reaches bots already
    # started when a later spawn fails or is cancelled.
    procs: list[asyncio.subprocess.Process] = []

    async def up(variant: _CompareVariant, runs: list[EvalRun]) -> None:
        if variant.bot is None:
            return  # a deployed bot is already up
        proc = await _spawn_variant(variant, runs, logs_dir=logs_dir)
        if proc is not None:
            procs.append(proc)

    dashboard = _console.is_terminal and not verbose

    async def go(variant: _CompareVariant, runs: list[EvalRun]) -> None:
        if variant.recording is not None:
            for run in runs:
                if run.status != "done":
                    await _judge_recording_run(variant, run)
                if not dashboard:
                    _print_eval_line(run)
            return
        for run in runs:
            if run.status != "done":
                await _execute_scenario(
                    run,
                    record=record,
                    record_dir=record_dir,
                    params=variant.session_params(params),
                    logs_dir=logs_dir,
                    debug=debug,
                    verbose=verbose,
                    label_files=True,
                )
            if not dashboard:
                _print_eval_line(run)

    try:
        await asyncio.gather(*(up(variant, runs) for variant, runs in variant_runs))
        if dashboard:
            view = _EvalDashboard(_by_scenario(variant_runs), started)
            with Live(view, console=_console, refresh_per_second=12.5):
                await asyncio.gather(*(go(variant, runs) for variant, runs in variant_runs))
        else:
            await asyncio.gather(*(go(variant, runs) for variant, runs in variant_runs))
    finally:
        await asyncio.gather(*(stop_bot(proc) for proc in procs))


@eval_app.command("compare")
def compare(
    scenarios: list[str] = typer.Argument(
        ...,
        help="The subjects to compare — bot files, bot URLs (`url:label`), and conversation "
        "recordings, each with an optional `:label` — with the scenarios in --against. Or, "
        "the other shape: scenario YAML files, directories of them, or scenario names "
        "(see `pipecat eval list`) to run against every --bot/--bot-url variant.",
    ),
    against: list[str] = typer.Option(
        None,
        "-s",
        "--scenario",
        "--against",
        help="With subjects as the arguments: the scenarios to compare them against "
        "(files, directories or names; repeatable).",
    ),
    bots: list[str] = typer.Option(
        None,
        "--bot",
        help="Bot variant file to spawn, as `path` or `path:label` (label defaults to "
        "the file's stem); give two or more. Each runs with PIPECAT_EVAL_VARIANT=<label>.",
    ),
    bot_urls: list[str] = typer.Option(
        None,
        "--bot-url",
        help="Deployed bot variant, as `url:label`: a WebSocket URL (wss://host/ws:baseline) "
        "or an https:// session-start URL such as a Pipecat Cloud agent's /start route, "
        "which the harness calls per scenario with --bot-key, connecting to the wsUrl it "
        "returns with its token. Mixable with --bot; deployed variants run first. Latency "
        "expectations compare unfairly against localhost variants.",
    ),
    bot_keys: list[str] = typer.Option(
        None,
        "--bot-key",
        help="API key a session-start --bot-url variant is called with, as `label:key` "
        "(default $PIPECAT_PUBLIC_KEY). One key covers the whole run.",
    ),
    bot_tokens: list[str] = typer.Option(
        None,
        "--bot-token",
        help="Bearer token for a WebSocket --bot-url variant, as `label:token`; sent as "
        "the Authorization header on that variant's connections. A one-time-use token "
        "covers a single scenario; a session-start --bot-url mints its own token instead.",
    ),
    parallel: bool = typer.Option(
        False,
        "--parallel",
        help="Spawn every variant at once and run them concurrently, with a live "
        "dashboard; variants otherwise run one after another.",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Stream each conversation as it happens: a line per turn and expectation, "
        "and a simulation's judge reasons at the end (with --parallel, the variants' "
        "lines interleave).",
    ),
    base_port: int = typer.Option(
        DEFAULT_BASE_PORT,
        "--base-port",
        help="Port of the first variant; each next variant takes the next port.",
    ),
    name: str = typer.Option(
        None,
        "-n",
        "--name",
        help="Run subdir name under runs_dir, holding logs/ and recordings/ (default a timestamp).",
    ),
    runs_dir: Path = typer.Option(
        None,
        "--runs-dir",
        help="Output base: a <name>/ subdir with logs/ and recordings/ is created under it "
        "(default eval-runs).",
    ),
    record: bool = typer.Option(
        False,
        "--record",
        help="Record each scenario's conversation audio (audio-mode scenarios).",
    ),
    record_dir: str = typer.Option(
        None,
        "--record-dir",
        help="Directory for --record recordings (default <runs-dir>/<name>/recordings): "
        "<record-dir>/<scenario>.<label>.wav.",
    ),
    jury: bool = typer.Option(
        False,
        "--jury",
        help="Judge each audio scenario with the nearest jury_audio.yaml (the scenario's "
        "directory up to the working directory): several STTs transcribe the bot, and an "
        "expectation passes when any one's transcript passes.",
    ),
    cache_dir: str = typer.Option(
        None,
        "--cache-dir",
        help="Directory for cached synthesized user audio (default <user-cache-dir>/pipecat/tts).",
    ),
    no_cache: bool = typer.Option(
        False,
        "--no-cache",
        help="Disable the user-audio cache: re-synthesize every turn (no reads or writes).",
    ),
    timeout: int = typer.Option(
        60,
        "-t",
        "--timeout",
        help="Default per-expectation timeout in seconds (for expectations without their own "
        "within_ms).",
    ),
    logs_dir: str = typer.Option(
        None,
        "--logs-dir",
        help="Directory for logs (default <runs-dir>/<name>/logs): "
        "<logs-dir>/<scenario>.<label>.eval.log (+ .debug.log, and a simulation's "
        ".conversation.json), and each bot's <logs-dir>/<label>.log. Created if missing.",
    ),
    debug: bool = typer.Option(
        False,
        "-d",
        "--debug",
        help="Also save <scenario>.<label>.debug.log with the harness's full per-pipeline logs.",
    ),
    bot_ready_timeout: float = typer.Option(
        DEFAULT_BOT_READY_TIMEOUT_S,
        "--bot-ready-timeout",
        help="Seconds to wait, once connected, for the bot's RTVI bot-ready, which "
        "covers the bot's startup.",
    ),
    include_dir: list[Path] = _INCLUDE_DIR_OPTION,
) -> None:
    """Run the same scenarios against two or more bot variants.

    The subject form lists the variants first: ``compare bot.py
    prod-call.conversation.json --against <scenario>``. A bot file is
    spawned, a URL connected to, and a conversation recording judged in place
    of a live run — so a recorded call can be the baseline a candidate bot is
    compared against. With a recording variant, the scenarios must all be
    simulations (a transcript has no live events to script against).

    The scenario form lists scenarios first, with variants as ``--bot`` files
    and ``--bot-url url:label`` URLs (e.g. a deployed baseline against a local
    candidate): a WebSocket URL, authenticated with ``--bot-token label:token``
    when needed, or a session-start URL, called with ``--bot-key label:key``.
    Each spawned variant runs with ``PIPECAT_EVAL_VARIANT`` set to its label,
    and every output line, log and recording carries the label.
    Variants run one after another by default; ``--parallel`` runs them at
    once. Either way a live dashboard (or result lines when piped) shows each
    run's status, and ``-v`` streams every conversation's turns instead. The
    summary puts each scenario's variants side by side. Exits 1 when any
    variant fails.
    """
    subjects = [(arg, _subject_kind(arg)) for arg in scenarios if _subject_kind(arg)]
    recordings: list[str] = []
    if subjects and len(subjects) != len(scenarios):
        raise typer.BadParameter(
            f"{subjects[0][0]} is a subject (a bot, URL or recording); the scenarios to "
            "compare against go in --against.",
            param_hint="SUBJECTS",
        )
    if subjects:
        if bots or bot_urls:
            raise typer.BadParameter(
                "--bot/--bot-url do not combine with subject arguments.", param_hint="--bot"
            )
        if not against:
            raise typer.BadParameter(
                "pass the scenarios to compare against: --against <file, directory or name> "
                "(repeatable).",
                param_hint="--against",
            )
        bots = [value for value, kind in subjects if kind == "bot"]
        bot_urls = [value for value, kind in subjects if kind == "url"]
        recordings = [value for value, kind in subjects if kind == "recording"]
        scenarios = list(against)
    elif against:
        raise typer.BadParameter(
            "--against goes with subject arguments (bot files, URLs or recordings); here "
            "the scenarios are positional.",
            param_hint="--against",
        )
    variants = _parse_variants(
        bots or [], bot_urls or [], base_port, bot_tokens or [], bot_keys or [], recordings
    )
    # Group this run's logs and recordings under <runs-dir>/<name>/, a timestamped
    # subdir by default, the way a suite's output is grouped.
    logs_dir, record_dir = _run_output_dirs(runs_dir, name, logs_dir, record_dir)
    include_dirs = _resolved_include_dirs(include_dir)
    selected = _select_scenarios([Path(path) for path in scenarios], include_dirs)

    # pipecat's own logs are captured to <scenario>.<label>.debug.log under --debug;
    # either way, silence the console sink so it can't corrupt the output.
    logger.remove()

    variant_runs = [
        (
            variant,
            _build_selected_runs(
                selected, variant.url, name=variant.label, include_dirs=include_dirs
            ),
        )
        for variant in variants
    ]
    if jury:
        for i, (_, runs) in enumerate(variant_runs):
            _apply_jury(runs, report=i == 0)
    if not variant_runs[0][1]:
        print(
            "Nothing to run: the given paths hold no scripted scenario or simulation "
            "(a rubric is judged with `pipecat eval judge`)."
        )
        raise typer.Exit(code=1)
    if any(variant.recording for variant, _ in variant_runs):
        scripted = [
            run.scenario
            for run in variant_runs[0][1]
            if run.status != "done" and run.kind is not EvalKind.SIMULATION
        ]
        if scripted:
            raise typer.BadParameter(
                "a recording variant is judged, not driven, so the scenarios must all be "
                f"simulations; scripted: {', '.join(scripted)}.",
                param_hint="--against",
            )
    _print_scenario_configs(variant_runs[0][1])
    if record:
        _print_run_settings([run for _, runs in variant_runs for run in runs], None, record)

    params = EvalSessionParams(
        default_timeout_ms=timeout * 1000,
        cache_dir=cache_dir,
        use_cache=not no_cache,
        bot_ready_timeout_s=bot_ready_timeout,
    )
    started = time.monotonic()
    if parallel:
        asyncio.run(
            _run_compare_parallel(
                variant_runs,
                record=record,
                record_dir=record_dir,
                params=params,
                logs_dir=logs_dir,
                debug=debug,
                started=started,
                verbose=verbose,
            )
        )
    else:
        asyncio.run(
            _run_compare_sequential(
                variant_runs,
                record=record,
                record_dir=record_dir,
                params=params,
                logs_dir=logs_dir,
                debug=debug,
                started=started,
                verbose=verbose,
            )
        )

    ordered = _by_scenario(variant_runs)
    dashboard_shown = parallel and _console.is_terminal and not verbose
    if not dashboard_shown:
        print()
        print(f"  {_bold('Summary')}")
        _print_compare_summary(variant_runs)
    exit_code = _finalize_evals(
        ordered,
        Path(logs_dir).resolve(),
        time.monotonic() - started,
        dashboard_shown,
        results=False,
    )
    raise typer.Exit(code=exit_code)


#
# `pipecat eval list` — show the scenarios under the discovery roots.
#


@eval_app.command("init")
def init(
    directory: Path = typer.Argument(
        None, help="Where to write the files (default: the current directory, the bot's)."
    ),
    force: bool = typer.Option(
        False, "--force", help="Replace existing files (never .env.eval, which holds keys)."
    ),
) -> None:
    """Set up a hosted judge and simulated caller for this bot's evals.

    Writes ``eval_judge.py`` (factories for TypeSafe's Jev and an OpenAI model),
    ``eval-judge.yaml`` (a judge and simulator naming them, for ``--judge-config``),
    ``.env.eval.example`` (the keys they need) and ``.env.eval`` (a copy to fill in),
    and adds ``.env.eval`` to the directory's ``.gitignore``. Existing files are kept
    unless ``--force``. Run ``pipecat eval`` from that directory so the factories import.
    """
    target = Path.cwd() if directory is None else directory
    result = write_eval_files(target, force=force)
    width = max([len(name) for name, _ in result.written] + [len(n) for n in result.kept] + [0])
    for name, what in result.written:
        print(f"{_green('wrote')}  {name:<{width}}  {_dim(what)}")
    for name in result.kept:
        why = "holds keys; never replaced" if name == ENV_FILE else "exists; --force replaces it"
        print(f"{_dim('kept ')}  {name:<{width}}  {_dim(why)}")
    if result.gitignored:
        print(f"{_green('added')}  {ENV_FILE} to .gitignore")
    elif result.gitignore_missing:
        print(f"{_dim('note ')}  no .gitignore here: keep {ENV_FILE} out of version control")
    where = "" if directory is None else f" (from {target})"
    print(
        f"\nNext: put your keys in {ENV_FILE}, then{where}:\n"
        f"  pipecat eval convert <call>.conversation.json --judge-config {JUDGE_CONFIG}"
    )


@eval_app.command("list")
def list_scenarios(
    directory: Path = typer.Argument(
        None,
        help="Directory to search (default ./evals and ./scenarios, when they exist).",
    ),
    include_dir: list[Path] = _INCLUDE_DIR_OPTION,
) -> None:
    """List the scenario files `pipecat eval run` accepts.

    Prints one line per file: the kinds it holds (``scripted``, ``simulation``,
    or ``rubric``, which only ``pipecat eval judge`` uses) and its path. A file
    that fails to load is listed with its error.
    """
    if directory is not None and not directory.is_dir():
        raise typer.BadParameter(f"not a directory: {directory}", param_hint="DIRECTORY")
    roots = discovery_roots(directory, None)
    if not roots:
        print(
            "No scenario directories: create evals/ or scenarios/, or pass a directory "
            "(`pipecat eval list <dir>`)."
        )
        raise typer.Exit(code=1)
    found = discover(roots, _resolved_include_dirs(include_dir))
    if not found:
        print(f"No scenarios found under {', '.join(str(root) for root in roots)}.")
        raise typer.Exit(code=1)

    files: dict[Path, list[DiscoveredScenario]] = {}
    for entry in found:
        files.setdefault(entry.path, []).append(entry)
    kinds = {
        path: ",".join(dict.fromkeys(entry.kind for entry in entries))
        for path, entries in files.items()
    }
    kind_width = max(len(kind) for kind in kinds.values())
    for path, entries in files.items():
        line = f"{kinds[path]:<{kind_width}}  {path}"
        if all(entry.kind == "rubric" for entry in entries):
            line += "  (judge only)"
        elif entries[0].error:
            line += f"  ({entries[0].error})"
        print(line)


#
# `pipecat eval convert` — draft a scenario file from a conversation recording.
#


def _convert_conversation_json(
    conversation: Path,
    output: Path,
    *,
    kinds: Sequence[str] = ("scripted",),
    focus: str | None = None,
    judge_config: Path | None = None,
    check: bool = True,
    conversation_hint: str = "CONVERSATION",
) -> None:
    """Draft ``output`` from a conversation recording, validate it, and print follow-up commands.

    Exits 1 when drafting fails or the draft does not load; drafting failure
    writes no file.
    """
    if any(kind not in KINDS for kind in kinds):
        raise typer.BadParameter(f"each must be one of {', '.join(KINDS)}", param_hint="--kind")
    try:
        conversation_turns(load_conversation(conversation))
    except (ValueError, OSError) as e:
        raise typer.BadParameter(str(e), param_hint=conversation_hint)
    try:
        llm = drafting_llm(judge_config)
        blocks = config_blocks(judge_config)
    except (ValueError, OSError, ImportError, AttributeError) as e:
        raise typer.BadParameter(str(e), param_hint="--judge-config")

    try:
        written = asyncio.run(
            draft_scenario_file(
                conversation,
                output,
                kinds=kinds,
                focus=focus,
                llm=llm,
                judge=blocks.get("judge"),
                check_recording=check,
                blocks=blocks,
            )
        )
    except DraftError as e:
        print(f"Drafting failed, no file written: {e}")
        raise typer.Exit(code=1)

    try:
        loaded = EvalScenarioFile.load(written)
    except ValueError as e:
        print(f"Wrote {written}, but it does not load: {e}")
        raise typer.Exit(code=1)
    print(f"Wrote {written}: {', '.join(scenario.name for scenario in loaded)}")
    review = [
        line.removeprefix("# REVIEW: ")
        for line in written.read_text(encoding="utf-8").splitlines()
        if line.startswith("# REVIEW: ")
    ]
    if review:
        print("\nThe draft still fails these checks (noted at the top of the file):")
        for note in review:
            print(f"  - {note}")
    print()
    print("Review every drafted assertion, then run a bot against it:")
    print(f"  $EDITOR {written}")
    print(f"  pipecat eval run <your_bot>.py --against {written}")


def _judge_recording_subject(
    recording: Path, against: list[str], include_dirs: list[Path], verbose: bool
) -> None:
    """Judge ``recording`` against each ``--against`` simulation or rubric, then exit.

    Prints one verdict per scenario, with the judge's reasons under
    ``verbose``. Exits 0 when every verdict passed, 1 otherwise.
    """
    logger.remove()
    selections = _select_scenarios([Path(value) for value in against], include_dirs)
    judged = [_judged_scenario(path, name, include_dirs) for path, name in selections]

    async def judge_all() -> list[EvalSimulationResult]:
        return [await _judge_conversation(scenario, recording) for scenario in judged]

    results = asyncio.run(judge_all())
    for result in results:
        _print_judgement(recording, result, verbose)
    passed = sum(1 for result in results if result.passed)
    print()
    print(
        f"  {_color(f'{passed}/{len(results)} passed', '32' if passed == len(results) else '31')}"
    )
    print()
    raise typer.Exit(code=0 if passed == len(results) else 1)


@eval_app.command("convert")
def convert_cmd(
    conversation: Path = typer.Argument(
        ...,
        help="Conversation recording to draft from: a run's <stem>.conversation.json, or the "
        "same format saved from a real call.",
    ),
    output: Path = typer.Option(
        None,
        "-o",
        "--output",
        help="Scenario YAML file to write (default: <stem>.repro.yaml beside the recording).",
    ),
    kind: list[str] = typer.Option(
        None,
        "--kind",
        help="Scenario kind to draft: scripted (replay the user's turns) or simulation "
        "(persona, goal, success). Repeat the flag to draft both into one file "
        "(default: scripted).",
    ),
    focus: str = typer.Option(
        None, "--focus", help="What went wrong in the conversation; steers the drafted assertions."
    ),
    judge_config: Path = typer.Option(
        None,
        "--judge-config",
        help="Scenario file whose judge.eval block (its explainer, when set) drafts the "
        "assertions and whose judge checks them; its judge:, user: and simulator: blocks "
        "go into the drafted file, so it runs with them (default: the default judge's "
        "local Ollama model, reasoning on, and no blocks).",
    ),
    no_check: bool = typer.Option(
        False,
        "--no-check",
        help="Skip judging the recording against a simulation draft (with --focus the "
        "recording must fail the drafted success; without, pass it), which redrafts one "
        "that doesn't. Saves the judge calls.",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Show drafting detail from the start: the LLM's raw answers and warnings. "
        "Retried attempts show it regardless.",
    ),
) -> None:
    """Convert a conversation recording into a scenario file.

    A scripted draft replays the user's turns verbatim, expects each call the
    bot made, and carries an LLM-drafted ``eval:`` criterion per bot reply. A
    simulation draft gets an LLM-drafted persona, goal, success and metrics,
    checked before it's written: the persona must carry every detail the
    caller gave that the bot used, and the recording is judged against it (with
    --judge-config's judge) and must fail it with --focus, pass it without. A
    draft failing a check is redrafted with the reason; one still failing is
    written with the problem noted at its top. Review every drafted assertion
    before first run. Exits 1 when drafting fails, writing no file.
    """
    if output is None:
        output = repro_path(conversation)
        if output.exists():
            raise typer.BadParameter(
                f"{output} already exists; draft to another path with -o <path>.",
                param_hint="-o",
            )
    logger.remove()
    if verbose:
        logger.add(sys.stderr, level="DEBUG")
    else:
        # Retried draft attempts run loud: first failure turns debug logging on.
        eval_authoring.on_first_retry = lambda: logger.add(sys.stderr, level="DEBUG")
    _convert_conversation_json(
        conversation,
        output,
        kinds=tuple(dict.fromkeys(kind)) if kind else ("scripted",),
        focus=focus,
        judge_config=judge_config,
        check=not no_check,
    )


#
# `pipecat eval judge` — judge saved conversations against a simulation or a rubric.
#


def _judged_scenario(
    path: Path, name: str | None, include_dirs: Sequence[Path] = ()
) -> EvalSimulationScenario | EvalRubric:
    """The simulation or rubric in ``path`` to judge with: the one called ``name``, or the file's only one."""
    try:
        file = EvalScenarioFile.load(path, include_dirs)
    except (ValueError, FileNotFoundError) as e:
        raise typer.BadParameter(str(e), param_hint="SCENARIO_PATH")
    judging = [s for s in file if isinstance(s, (EvalSimulationScenario, EvalRubric))]
    names = ", ".join(s.name for s in judging) or "none"
    if name is None and len(judging) != 1:
        raise typer.BadParameter(
            f"pick one of the file's simulations and rubrics: {names}", param_hint="-s"
        )
    matches = [s for s in judging if name is None or s.name in (name, f"{file.name}/{name}")]
    if not matches:
        raise typer.BadParameter(
            f"no simulation or rubric {name!r}; the file has: {names}", param_hint="-s"
        )
    return matches[0]


async def _judge_conversation(
    simulation: EvalSimulationScenario | EvalRubric, path: Path
) -> EvalSimulationResult:
    """Judge one conversation file, with a judge of its own that explains every verdict.

    A file that can't be read or judged is the result's error.
    """
    try:
        messages = json.loads(path.read_text(encoding="utf-8"))
        judgement = await EvalSimulationJudge(simulation, explain_below=math.inf).judge(messages)
    except Exception as e:  # noqa: BLE001
        return EvalSimulationResult(
            simulation_name=simulation.name,
            succeeded=False,
            error=f"error: {type(e).__name__}: {e}",
            success=simulation.success,
        )
    goal = judgement.goal
    return EvalSimulationResult(
        simulation_name=simulation.name,
        succeeded=goal.verdict == "yes",
        reason=goal.reason,
        confidence=goal.confidence,
        probabilities=goal.probabilities,
        error=f"judge gave no verdict on the goal: {goal.reason}"
        if goal.verdict == "none"
        else None,
        metrics=judgement.metrics,
        messages=[
            {"role": m["role"], "content": m["content"]}
            for m in messages
            if m["role"] in ("user", "assistant")
        ],
        conversation=messages,
        turns=sum(1 for m in messages if m["role"] == "user"),
        success=simulation.success,
    )


def _judgement_record(path: Path, result: EvalSimulationResult) -> dict:
    """The JSONL line of a judged conversation: the goal's verdict and every metric's, each with the wording it was judged on, and each turn's with its reason and what the bot said."""
    bot_turns = [m["content"] for m in result.messages if m["role"] == "assistant"]
    return {
        "conversation": str(path),
        "scenario": result.simulation_name,
        "success": result.success,
        "passed": result.passed,
        "succeeded": result.succeeded,
        "error": result.error,
        "confidence": result.confidence,
        "probabilities": result.probabilities,
        "reason": result.reason,
        "metrics": [
            {
                "name": m.name,
                "criterion": m.criterion,
                "score": m.score,
                "passed": m.passed,
                "min_score": m.min_score,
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
                        "text": bot_turns[v.turn - 1] if v.turn <= len(bot_turns) else "",
                    }
                    for v in m.verdicts
                ],
            }
            for m in result.metrics
        ],
    }


def _print_judgement(path: Path, result: EvalSimulationResult, verbose: bool) -> None:
    """Print a judged conversation's verdict line and, verbose, the judge's reasons under it."""
    if result.passed:
        print(f"  {_green('✓')} {path}")
    else:
        print(f"  {_red('✗')} {path}  {_dim(result.failure or '')}")
    if verbose:
        _print_simulation_detail(result)


async def _judge_all(
    simulation: EvalSimulationScenario | EvalRubric,
    paths: list[Path],
    output: Path,
    concurrency: int,
    verbose: bool,
) -> list[EvalSimulationResult]:
    """Judge every conversation, ``concurrency`` at a time, writing each line as it is judged."""
    semaphore = asyncio.Semaphore(concurrency)
    results: list[EvalSimulationResult] = []
    with output.open("w", encoding="utf-8") as f:

        async def judge_one(path: Path) -> None:
            async with semaphore:
                result = await _judge_conversation(simulation, path)
            f.write(json.dumps(_judgement_record(path, result)) + "\n")
            f.flush()
            _print_judgement(path, result, verbose)
            results.append(result)

        await asyncio.gather(*(judge_one(path) for path in paths))
    return results


@eval_app.command("judge")
def judge(
    scenario_path: Path = typer.Argument(
        ...,
        help="A conversation recording to judge (with the simulation or rubric in "
        "--against), or the other shape: the scenario YAML file holding the simulation "
        "or rubric, followed by the recordings.",
    ),
    conversations: list[Path] = typer.Argument(
        None,
        help="Further conversation files to judge: a run's <stem>.conversation.json, or "
        "the same format saved from a real call.",
    ),
    scenario: str = typer.Option(
        None,
        "-s",
        "--scenario",
        "--against",
        help="The simulation or rubric judging the conversations: with recordings as the "
        "arguments, a scenario file or name (order-status, or order-status/simulation); "
        "with a scenario file as the first argument, the name inside it when it holds "
        "several.",
    ),
    output: Path = typer.Option(
        Path("judged.jsonl"), "-o", "--output", help="JSONL file to write, one line per file."
    ),
    concurrency: int = typer.Option(
        4, "-c", "--concurrency", help="How many conversations to judge at once."
    ),
    verbose: bool = typer.Option(
        False, "-v", "--verbose", help="Print the judge's reason and each metric's score."
    ),
    include_dir: list[Path] = _INCLUDE_DIR_OPTION,
) -> None:
    """Judge saved conversations against a simulation's or a rubric's success and criterion metrics.

    Each conversation gets the verdicts a simulation's own run would, with a
    reason for every one, passes included. A rubric judges a recorded call the
    same way, with no simulation behind it. Measured metrics are left out, since
    they come from a live run. Exits non-zero when a conversation did not pass.
    """
    logger.remove()
    include_dirs = _resolved_include_dirs(include_dir)
    conversations = conversations or []
    if is_conversation_file(scenario_path):
        conversations = [scenario_path, *conversations]
        stray = [path for path in conversations if not is_conversation_file(path)]
        if stray:
            raise typer.BadParameter(
                f"{stray[0]} is not a conversation recording; with recordings as the "
                "arguments, the scenario goes in --against.",
                param_hint="CONVERSATIONS",
            )
        if not scenario:
            raise typer.BadParameter(
                "give the simulation or rubric to judge with: --against <scenario>.",
                param_hint="--against",
            )
        selections = _select_scenarios([Path(scenario)], include_dirs)
        if len(selections) != 1:
            raise typer.BadParameter(
                f"--against {scenario!r} selects {len(selections)} scenario files; give one.",
                param_hint="--against",
            )
        simulation = _judged_scenario(selections[0][0], selections[0][1], include_dirs)
    else:
        if not conversations:
            raise typer.BadParameter(
                "give the conversation files to judge.", param_hint="CONVERSATIONS"
            )
        simulation = _judged_scenario(scenario_path, scenario, include_dirs)
    results = asyncio.run(_judge_all(simulation, conversations, output, concurrency, verbose))
    passed = sum(1 for r in results if r.passed)
    print()
    print(
        f"  {_color(f'{passed}/{len(results)} passed', '32' if passed == len(results) else '31')}"
    )
    print(f"  results: {output}")
    print()
    raise typer.Exit(code=0 if passed == len(results) else 1)


#
# `pipecat eval suite` — spawn the bots in a manifest and run their scenarios.
#

_EVAL_GLYPH = {
    "passed": ("✓", "green", "32"),
    "failed": ("✗", "red", "31"),
    "skipped": ("⊘", "yellow", "33"),
    "error": ("✗", "red", "31"),
}


def _eval_verdict(r: EvalRun) -> str:
    """Collapse a run into a display verdict."""
    if r.status != "done":
        return r.status  # pending | running
    if r.error or r.result is None:
        return "error"
    if isinstance(r.result, EvalScriptResult) and r.result.skipped:
        return "skipped"
    if isinstance(r.result, EvalSimulationResult) and r.result.error:
        return "error"
    return "passed" if r.result.passed else "failed"


def _turn_tally(r: EvalRun) -> str:
    """The run's detail beside its verdict, or ``""``.

    A scenario: ``7/10 turns`` for a run that drove every turn and failed some.
    A rate needs every turn scored. A run that stopped at its first failure left
    the rest undriven, and a fraction over those would read as turns that failed
    when they were never attempted — what it stopped on is in the failure listing
    instead. A run that passed is already said by the ✓.

    A simulation: how it ended, e.g. ``end_call``.
    """
    result = r.result
    if isinstance(result, EvalSimulationResult):
        return result.ended_by
    if result is None or not result.turns:
        return ""
    if any(t.status == "not_run" for t in result.turns):
        return ""
    failed = sum(1 for t in result.turns if t.status == "failed")
    if not failed:
        return ""
    return f"{len(result.turns) - failed}/{len(result.turns)} turns"


def _fmt_duration(seconds: float) -> str:
    """Human-friendly elapsed time, e.g. ``12.3s`` or ``2m 04s``.

    Tenths under a minute, then minutes and seconds, deciding on the rounded
    value so nothing ever reads ``60.0s``.
    """
    tenths = round(seconds, 1)
    if tenths < 60:
        return f"{tenths:.1f}s"
    m, s = divmod(int(round(seconds)), 60)
    return f"{m}m {s:02d}s"


def _clock(seconds: float) -> str:
    """A running clock, padded to the width of ``2m 04s`` so what sits beside it never moves."""
    return f"{_fmt_duration(seconds):>6}"


def _eval_status_cell(r: EvalRun, spinner: Spinner):
    """A rich renderable for the status column.

    Args:
        r: The run the cell is for.
        spinner: The spinner shown while it runs. One instance outlives the
            frames: a spinner animates from the time it was first drawn, so a
            fresh one per frame would sit on its first glyph forever.
    """
    if r.status == "pending":
        return Text("·", style="dim")
    if r.status == "running":
        return spinner
    glyph, style, _ = _EVAL_GLYPH[_eval_verdict(r)]
    return Text(glyph, style=style)


def _pass_rate(passed: int, done: int) -> str:
    """``23/50 (46%)`` over the attempts that finished, or a placeholder if none have."""
    if not done:
        return "—"
    return f"{passed}/{done} ({100 * passed // done}%)"


# Rate colors, as a rich style and the matching ANSI code for the non-TTY path.
_RATE_ANSI = {"green": "32", "red": "31", "dim": "2"}


def _rate_level(passed: int, done: int) -> str:
    """Color for a pass rate: green when every finished attempt passed, red once one has not, dim before any finished."""
    if not done:
        return "dim"
    return "green" if passed == done else "red"


def _row_seconds(group: list[EvalRun]) -> float | None:
    """How long a row has been going: from its first attempt's start to now, or to its last attempt's end.

    ``None`` before any attempt has started. An attempt without a start time,
    one loaded rather than run, counts for its duration alone.
    """
    started = [r.started_at for r in group if r.started_at is not None]
    if not started:
        durations = [r.duration_ms for r in group if r.duration_ms is not None]
        return sum(durations) / 1000 if durations else None
    if any(r.status != "done" for r in group):
        return time.monotonic() - min(started)
    ended = [
        r.started_at + r.duration_ms / 1000
        for r in group
        if r.started_at is not None and r.duration_ms is not None
    ]
    return (max(ended) if ended else time.monotonic()) - min(started)


def _group_key(r: EvalRun) -> tuple[str, str]:
    return (r.label, r.scenario)


def _grouped_runs(runs: list[EvalRun]) -> dict[tuple[str, str], list[EvalRun]]:
    """Runs bucketed by (bot, scenario), in first-seen order."""
    groups: dict[tuple[str, str], list[EvalRun]] = {}
    for r in runs:
        groups.setdefault(_group_key(r), []).append(r)
    return groups


class _EvalDashboard:
    """Live table rendered every frame from the shared list of runs.

    With ``grouped``, attempts of the same (bot, scenario) collapse into a single
    row carrying a pass counter — a repeated sweep is hundreds of runs, which as
    one row apiece would scroll the table faster than it could be read.
    """

    def __init__(self, runs: list[EvalRun], started_at: float, *, grouped: bool = False):
        self.runs = runs
        self.started_at = started_at
        self.grouped = grouped
        # Shared by every running row and kept across frames, so it animates.
        self._spinner = Spinner("dots", style="cyan")

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        # Rendered against the height Rich hands over at draw time, which is the
        # terminal's as it is now (a tmux pane, a resized window), rather than
        # the size the module's console measured at import.
        height, width = options.max_height, options.max_width
        if self.grouped:
            yield self._render_grouped(height, width)
            return
        rows = self.runs
        n = len(rows)
        start, end = self._window([r.status for r in rows], height)

        cells = []
        for r in rows[start:end]:
            if r.status == "running" and r.started_at is not None:
                detail = _clock(time.monotonic() - r.started_at)
            elif r.status == "done" and r.duration_ms is not None:
                detail = f"{r.duration_ms}ms"
            else:
                detail = ""
            cells.append(
                (
                    _eval_status_cell(r, self._spinner),
                    Text(r.label),
                    Text(r.scenario, style="cyan"),
                    Text(detail, style="dim"),
                )
            )

        yield self._framed(self._table(cells, 4, width), start, end, n)

    @staticmethod
    def _table(cells: list[tuple], columns: int, width: int) -> Table:
        """A grid of ``cells`` that fits ``width`` with every row on one line.

        The window counts rows as lines, so a row that wrapped would push the
        tally off the bottom of the screen. The status glyph and the numbers
        are as wide as their widest cell, and the bot and scenario columns get
        what is left, cut with an ellipsis only when the row would not fit. A
        narrow pane thus shortens a path rather than dropping the glyph or the
        numbers, and a wide one keeps the columns together at the left, the
        timing next to its row.

        Args:
            cells: One tuple of renderables per row: status, bot, scenario,
                then the numbers, right-justified.
            columns: How many cells a row has, for an empty window.
            width: The terminal's width.
        """
        widths = [
            max((1 if isinstance(row[i], Spinner) else row[i].cell_len for row in cells), default=1)
            for i in range(columns)
        ]
        fixed = sum(w for i, w in enumerate(widths) if i not in (1, 2)) + 2 * (columns - 1)
        budget = max(20, width - fixed - 1)
        paths = widths[1] + widths[2]
        if paths > budget:
            # Cut the cells rather than cap the columns: a grid whose natural
            # width fits is one Rich never shrinks, so the numbers stay whole.
            bot_width = max(10, budget * widths[1] // paths)
            scenario_width = max(10, budget - bot_width)
            for row in cells:
                row[1].truncate(bot_width, overflow="ellipsis")
                row[2].truncate(scenario_width, overflow="ellipsis")

        table = Table.grid(padding=(0, 2))
        for i in range(columns):
            table.add_column(no_wrap=True, justify="right" if i >= 3 else "left")
        for row in cells:
            table.add_row(*row)
        return table

    def _window(self, statuses: list[str], height: int) -> tuple[int, int]:
        """The slice of rows to show, sized to the terminal and sliding with the active runs.

        Only as many rows as fit above the pinned tally are shown. Otherwise,
        once the first screenful finishes, Rich crops the bottom, hiding the
        still running and pending rows and the tally itself, and there is no
        way to see the rest make progress.

        Args:
            statuses: Each row's status, ``running``, ``done`` or pending, in
                display order.
            height: The lines available to the whole dashboard.

        Returns:
            The ``(start, end)`` of the rows to render.
        """
        n = len(statuses)
        avail = max(3, height - 3)  # leave room for a blank line + the tally (+1 slack)
        if n <= avail:
            return 0, n
        # Anchor on the active frontier (the last running row, or the first
        # pending one) and keep a couple of upcoming rows in view below it, so
        # completed rows scroll off the top as new ones start.
        running = [i for i, status in enumerate(statuses) if status == "running"]
        done_n = sum(1 for status in statuses if status == "done")
        anchor = max(running) if running else min(done_n, n - 1)
        body = max(1, avail - 2)  # 2 lines reserved for the ↑/↓ "more" markers
        end = min(n, anchor + 1 + min(2, body - 1))
        start = max(0, end - body)
        end = min(n, start + body)
        return start, end

    def _framed(self, table: Table, start: int, end: int, n: int) -> Group:
        """The table between its scroll markers, with the tally pinned below."""
        total = len(self.runs)
        done = sum(1 for r in self.runs if r.status == "done")
        passed = sum(1 for r in self.runs if _eval_verdict(r) == "passed")
        # The total time ticks live next to the tally, so it doubles as the
        # "still working" signal (no spinner needed); it keeps advancing through
        # the bot-teardown tail (see _stop_bot) until Live exits, leaving the
        # final time on screen. The first column is kept blank so the tally stays
        # aligned with the rows above. _finalize_evals intentionally does not
        # reprint this line (it would duplicate the last frame).
        elapsed = _fmt_duration(time.monotonic() - self.started_at)
        summary = Table.grid(padding=(0, 1))
        summary.add_column()  # blank, for alignment with the status column
        summary.add_column()  # tally
        summary.add_row(
            Text(" "),
            Text(f"{passed}/{total} passed  ·  {done}/{total} done  ·  {elapsed}", "bold"),
        )

        # Replace Rich's bottom-crop "…" with scroll markers that count what's
        # hidden above/below the window, so the tally below always stays on screen.
        parts: list = []
        if start > 0:
            parts.append(Text(f"   ↑ {start} more", style="dim"))
        parts.append(table)
        if end < n:
            parts.append(Text(f"   ↓ {n - end} more", style="dim"))
        return Group(*parts, Text(""), summary)

    def _render_grouped(self, height: int, width: int) -> Group:
        """One row per (bot, scenario), showing that pair's pass rate and pace."""
        groups = list(_grouped_runs(self.runs).items())
        n = len(groups)
        start, end = self._window(
            [
                "done"
                if all(r.status == "done" for r in group)
                else "running"
                if any(r.status == "running" or r.stopping for r in group)
                else "pending"
                for _, group in groups
            ],
            height,
        )

        # The progress columns are as wide as the widest text any row can reach,
        # "10 left" and "3/3 (100%)", from the first frame, so nothing moves as
        # the counts change.
        left_width = max((len(f"{len(g)} left") for _, g in groups), default=0)
        rate_width = max((len(_pass_rate(len(g), len(g))) for _, g in groups), default=0)

        cells = []
        for (bot, scenario), group in groups[start:end]:
            done = [r for r in group if r.status == "done"]
            passed, _, _ = _group_outcome(group)
            # Three states, and only the last is a verdict: spinning while a slot is
            # held, a still dot while waiting for one, and ✓/✗ once every attempt is
            # in. A slot stays held while a finished attempt's bot is stopped, so
            # the row keeps spinning through that tail rather than looking idle.
            # Motion is reserved for the runs actually in flight — most rows of a
            # long sweep are waiting, and animating those too would leave nothing
            # for movement to mean.
            if len(done) == len(group):
                glyph, style, _ = _EVAL_GLYPH["passed" if passed == len(group) else "failed"]
                status = Text(glyph, style=style)
            elif any(r.status == "running" or r.stopping for r in group):
                status = self._spinner
            else:
                status = Text("·", style="dim")
            # Two columns say where the row is: what is left while attempts
            # remain, and how many of the row's attempts have passed. The rate
            # is over every attempt, so it climbs as they come in, and its color
            # is a verdict on the ones that finished. Beside them the row's
            # clock, running from its first attempt's start and stopped at its
            # last one's end.
            remaining = len(group) - len(done)
            left = Text(f"{remaining} left".rjust(left_width) if remaining else "", style="dim")
            rate = Text(
                _pass_rate(passed, len(group)).rjust(rate_width),
                style=_rate_level(passed, len(done)),
            )
            seconds = _row_seconds(group)
            clock = "" if seconds is None else _clock(seconds)
            cells.append(
                (
                    status,
                    Text(bot),
                    Text(scenario, style="cyan"),
                    left,
                    rate,
                    Text(clock, style="dim"),
                )
            )

        return self._framed(self._table(cells, 6, width), start, end, n)


def _eval_line(r: EvalRun, *, show_attempt: bool = False) -> tuple[str, int]:
    """One result line: its colored text and its visible width."""
    glyph, _, code = _EVAL_GLYPH[_eval_verdict(r)]
    extra = f"({r.duration_ms}ms)" if r.duration_ms is not None and not r.error else (r.error or "")
    tally = _turn_tally(r)
    if tally:
        extra = f"{tally} {extra}"
    scenario = f"{r.scenario} #{r.attempt}" if show_attempt else r.scenario
    text = f"{_color(glyph, code)} {r.label} {_color(scenario, '36')} {_dim(extra)}"
    return text, len(f"{glyph} {r.label} {scenario} {extra}")


def _print_eval_line(r: EvalRun, *, show_attempt: bool = False) -> None:
    """Print a single result line (non-TTY fallback, streamed as each finishes)."""
    if r.status != "done":
        return
    text, _ = _eval_line(r, show_attempt=show_attempt)
    print(f"  {text}", flush=True)


def _print_compare_summary(variant_runs: list[tuple["_CompareVariant", list[EvalRun]]]) -> None:
    """Print each scenario's variants side by side, one aligned column per variant."""
    rows = [
        [_eval_line(run) for run in group if run.status == "done"]
        for group in zip(*(runs for _, runs in variant_runs), strict=True)
    ]
    rows = [row for row in rows if row]
    if not rows:
        return
    columns = max(len(row) for row in rows)
    widths = [max(row[i][1] for row in rows if len(row) > i) for i in range(columns)]
    for row in rows:
        cells = [text + " " * (widths[i] - width) for i, (text, width) in enumerate(row)]
        print(f"  {' | '.join(cells).rstrip()}", flush=True)


def _plural(count: int, noun: str) -> str:
    """``1 eval`` / ``2 evals`` — count plus its noun, pluralized with a trailing -s."""
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _audio_runs(runs: list[EvalRun]) -> int:
    """How many of ``runs`` are audio-mode, the only kind the harness records.

    A run whose scenario fails to load counts as text: it fails before it could
    record anyway.
    """
    bot_audio: dict[tuple[Path, str], bool] = {}
    for r in runs:
        key = (r.scenario_path, r.scenario)
        if key not in bot_audio:
            try:
                bot_audio[key] = r.load().bot_audio
            except Exception:  # noqa: BLE001
                bot_audio[key] = False
    return sum(bot_audio[(r.scenario_path, r.scenario)] for r in runs)


def _recording_setting(runs: list[EvalRun], record: bool) -> str:
    """The ``recording`` settings value: whether the selected runs will produce audio.

    Only an audio-mode run records: a text-mode bot skips TTS and the user's
    turns go over as text, so there is nothing to record. The note names the
    text-mode runs recording skips.
    """
    if not record:
        return "off"
    audio, total = _audio_runs(runs), len(runs)
    if audio == total:
        return "on"
    if audio == 0:
        return f"off {_color('(all runs text mode)', '33')}"
    return f"on {_color(f'({audio} of {total} runs; text mode skipped)', '33')}"


def _print_run_settings(runs: list[EvalRun], concurrency: int | None, record: bool) -> None:
    """Print how the suite will execute, in the shape of the configs above it.

    Only what the terminal doesn't otherwise show while the run is going, and that
    a manifest can turn on without it appearing on the command line: the run count
    (arithmetic, and the difference between 8 runs and several thousand), the
    concurrency, and whether audio is being recorded — a few MB per run, so it
    grows with the sweep, and only for audio-mode runs. What the caller just typed
    stays out; it's already in their scrollback. ``concurrency`` is ``None`` when
    the runs go one at a time against a fixed bot.
    """
    total = len(runs)
    counts = str(total)
    attempts = sorted({r.attempts for r in runs})
    if attempts and attempts[-1] > 1:
        evals = len(_grouped_runs(runs))
        if len(attempts) == 1:
            counts = f"{total} ({_plural(evals, 'eval')} x {_plural(attempts[0], 'attempt')})"
        else:
            counts = (
                f"{total} ({_plural(evals, 'eval')}, {attempts[0]}-{attempts[-1]} attempts each)"
            )
    settings = [("runs", counts)]
    if concurrency is not None:
        settings.append(("concurrency", str(concurrency)))
    settings.append(("recording", _recording_setting(runs, record)))
    print("Settings:")
    for label, value in settings:
        print(f"  {_color(f'{label:11s}', '1')} -> {value}")
    print()


def _print_scenario_configs(runs: list[EvalRun]) -> None:
    """Print each distinct scenario's and simulation's config once, up front.

    Done before the runs (not per-run) so it doesn't interleave with the live
    display, with a trailing blank line separating it from the runs.
    """
    for kind, heading in (
        (EvalKind.SCRIPT, "Scripted scenarios:"),
        (EvalKind.SIMULATION, "Simulated scenarios:"),
    ):
        seen: set[str] = set()
        for r in runs:
            if r.kind != kind or r.scenario in seen:
                continue
            if not seen:
                print(heading)
            seen.add(r.scenario)
            try:
                loaded = r.load()
                if isinstance(loaded, EvalSimulationScenario):
                    cfg = describe_simulation(loaded, color=sys.stdout.isatty())
                else:
                    cfg = describe_config(loaded, color=sys.stdout.isatty())
            except Exception as e:  # noqa: BLE001
                cfg = f"(failed to load: {e})"
            print(f"  {_color(r.scenario + ':', '1;36')}")
            for line in cfg.splitlines():
                print(f"    {line}")
        if seen:
            print()


def _print_failures(failed: list[EvalRun], total: int, *, show_attempt: bool) -> None:
    """Print every failed run: what it was, and what went wrong.

    Every failure is listed, however many there are. Reading them is how a person
    tells a bot that misbehaved from one that never started, and only the failure's
    own ``reason`` carries that — ``kind`` says which assertion gave way, not what
    the bot did. Counting and grouping belong to the ``results.jsonl`` written
    alongside, which is the structured record of the same failures. A simulation
    that failed carries the judge's verdict instead of assertions.

    Args:
        failed: The runs that failed or errored.
        total: How many runs there were, for the header's denominator.
        show_attempt: Include each run's attempt number — worth the noise only
            when a sweep repeats, since that is what says which log to open.
    """
    if not failed:
        return
    print()
    print(f"  {_color(f'Failures ({len(failed)} of {total}):', '1;31')}")
    print()
    for r in failed:
        attempt = f" {_dim('#' + str(r.attempt))}" if show_attempt else ""
        tally = _turn_tally(r)
        header = f"  {_red('✗')} {r.label} {_color(r.scenario, '36')}{attempt}"
        if tally and isinstance(r.result, EvalScriptResult):
            header = f"{header} {_dim(tally + ' passed')}"
        if r.error:
            print(f"{header} {_dim('— ' + r.error)}")
        elif isinstance(r.result, EvalSimulationResult):
            result = r.result
            if result.error:
                print(f"{header} {_dim('— ' + result.error)}")
            else:
                print(header)
                print(f"      {_red('•')} {result.failure} {_dim(tally)}")
        elif r.result is not None:
            print(header)
            for f in r.result.failures:
                turn = f"turn {f.turn_index}" if f.turn_index >= 0 else "run"
                print(
                    f"      {_red('•')} {turn} {f.event_name} {_color(f.kind, '31')} — "
                    f"{_with_said(f.reason, f.said)}"
                )


def _group_outcome(group: list[EvalRun]) -> tuple[int, int, int]:
    """A (bot, scenario) group's ``(passed, completed, errored)``.

    Errored runs are left out of the completed count: a run that crashed or never
    connected says nothing about whether the bot did its job, and folding it into
    the rate would both drag the rate down unfairly and hide an infrastructure
    problem behind a behavioral one.
    """
    verdicts = [_eval_verdict(r) for r in group]
    passed = sum(1 for v in verdicts if v == "passed")
    errored = sum(1 for v in verdicts if v == "error")
    completed = sum(1 for v in verdicts if v in ("passed", "failed", "skipped"))
    return passed, completed, errored


def _print_repeat_summary(runs: list[EvalRun], failed: list[EvalRun], *, show_rates: bool) -> None:
    """Print per-(bot, scenario) pass rates and every failure.

    A repeated sweep is measuring a rate, not a verdict, so the useful output is
    how often each pair passed and which runs account for the rest. A simulation
    running its own ``runs`` is a requirement instead, marked ✓ or ✗ beside its
    rate: every run had to pass. Either way how many runs errored (those are
    outside the rate) and the mean run time follow.
    ``show_rates`` is False when the live dashboard ran: its final frame is already
    a per-(bot, scenario) rate table, so repeating it here would just duplicate it.
    """
    if show_rates:
        print()
        print(f"  {_color('Pass rate:', '1')}")
        groups = _grouped_runs(runs)
        bot_w = max(len(bot) for bot, _ in groups)
        scenario_w = max(len(scenario) for _, scenario in groups)
        for (bot, scenario), group in groups.items():
            passed, completed, errored = _group_outcome(group)
            rate_text = f"{_pass_rate(passed, completed):>14s}"
            rate = _color(rate_text, _RATE_ANSI[_rate_level(passed, completed)])
            extra = []
            if errored:
                extra.append(f"{errored} errored")
            seconds = _row_seconds(group)
            if seconds is not None:
                extra.append(_fmt_duration(seconds))
            mark = ""
            if not group[0].sweep:
                mark = f"  {_green('✓') if passed == len(group) else _red('✗')}"
            print(
                f"  {bot:{bot_w}s}  {_color(f'{scenario:{scenario_w}s}', '36')}  {rate}{mark}  "
                f"{_dim(' · '.join(e for e in extra if e))}"
            )
    _print_failures(failed, len(runs), show_attempt=True)


def _finalize_evals(
    runs: list[EvalRun],
    runs_dir: Path,
    elapsed_s: float,
    dashboard_shown: bool,
    *,
    results: bool = True,
) -> int:
    """Print the failed set + final tally; return the process exit code.

    ``results`` prints the ``results.jsonl`` path after a repeated run; a run
    against a fixed bot writes none.
    """
    failed = [r for r in runs if _eval_verdict(r) in ("failed", "error")]
    passed = sum(1 for r in runs if _eval_verdict(r) == "passed")
    skipped = sum(1 for r in runs if _eval_verdict(r) == "skipped")
    if any(r.attempts > 1 for r in runs):
        _print_repeat_summary(runs, failed, show_rates=not dashboard_shown)
        print()
        if not dashboard_shown:
            summary = f"{passed}/{len(runs)} passed  ·  {_fmt_duration(elapsed_s)}"
            print(f"  {_color(summary, '31' if failed else '32')}")
        print(f"  logs: {runs_dir}")
        if results:
            print(f"  results: {runs_dir / 'results.jsonl'}")
        print()
        # A repeated sweep measures a pass rate; what counts as acceptable is the
        # caller's policy, so failures there are data rather than a build break.
        # A simulation's own runs are a requirement, and one of them failing is
        # a break.
        return 1 if any(not r.sweep for r in failed) else 0
    _print_failures(failed, len(runs), show_attempt=False)
    print()
    # When the live dashboard ran, its last frame already shows the tally and the
    # (now final) elapsed time, so reprinting it here would just duplicate that
    # line. Without a dashboard (piped, or run --verbose) print the tally here.
    if not dashboard_shown:
        summary = f"{passed}/{len(runs)} passed"
        if failed:
            summary += f", {len(failed)} failed"
        if skipped:
            summary += f", {skipped} skipped"
        summary += f"  ·  {_fmt_duration(elapsed_s)}"
        print(f"  {_color(summary, '31' if failed else '32')}")
    print(f"  logs: {runs_dir}")
    print()
    return 0 if not failed else 1


async def _run_suite_all(
    suite: EvalSuite,
    logs_dir: Path,
    record_dir: Path | None,
    results_path: Path | None,
    started: float,
    debug: bool,
    params: EvalSessionParams,
    verbose: bool = False,
) -> None:
    """Run the suite with a live dashboard (TTY) or streamed lines (piped or ``verbose``)."""
    grouped = any(r.attempts > 1 for r in suite.runs)
    if _console.is_terminal and not verbose:
        dashboard = _EvalDashboard(suite.runs, started, grouped=grouped)
        with Live(dashboard, console=_console, refresh_per_second=12.5):
            await suite.run(
                logs_dir,
                record_dir=record_dir,
                results_path=results_path,
                debug=debug,
                params=params,
            )
    else:
        suite.add_event_handler(
            "on_update", lambda _suite, run: _print_eval_line(run, show_attempt=grouped)
        )
        await suite.run(
            logs_dir,
            record_dir=record_dir,
            results_path=results_path,
            debug=debug,
            params=params,
        )


def _run_manifest(
    manifest_path: Path,
    *,
    pattern: str | None = None,
    scenario: str | None = None,
    kind: EvalKind | None = None,
    name: str | None = None,
    runs_dir: Path | None = None,
    bots_dir: Path | None = None,
    scenarios_dir: Path | None = None,
    concurrency: int | None = None,
    repeat: int | None = None,
    base_port: int | None = None,
    cache_dir: str | None = None,
    no_cache: bool = False,
    timeout: int = 60,
    spawn: str | None = None,
    python: str | None = None,
    record: bool = False,
    debug: bool = False,
    verbose: bool = False,
    include_dirs: Sequence[Path] = (),
    seed: int | None = None,
) -> int:
    """Spawn the bots in a manifest, run their scenarios, and return the exit code.

    Everything except the ``suite:`` list can be set in the manifest or
    overridden here (arguments win). ``verbose`` streams result lines in place
    of the live dashboard. ``seed`` overrides every simulation's
    ``simulator.seed`` (see :class:`~pipecat.evals.session.EvalSessionParams`).
    """
    manifest = EvalManifest.load(
        manifest_path,
        bots_dir=bots_dir,
        scenarios_dir=scenarios_dir,
        runs_dir=runs_dir,
        spawn=spawn,
        python=python,
        concurrency=concurrency,
        repeat=repeat,
        base_port=base_port,
        record=record or None,
        cache_dir=cache_dir,
        include_dirs=list(include_dirs),
    )

    suite = EvalSuite(manifest)
    runs = suite.filter(pattern=pattern, scenario=scenario, kind=kind)
    if not runs:
        print("No runs match.")
        return 1

    # Per-run subdir named by --name (default timestamp) holds logs and recordings.
    base = manifest.runs_dir or Path("eval-runs")
    run_dir = base / (name or datetime.now().strftime("%Y%m%d_%H%M%S"))
    logs_dir = run_dir / "logs"
    record_dir = (run_dir / "recordings") if manifest.record else None

    _print_scenario_configs(runs)
    _print_run_settings(runs, manifest.concurrency, manifest.record)

    started = time.monotonic()
    asyncio.run(
        _run_suite_all(
            suite,
            logs_dir,
            record_dir,
            run_dir / "results.jsonl",
            started,
            debug,
            EvalSessionParams(
                default_timeout_ms=timeout * 1000, use_cache=not no_cache, persona_seed=seed
            ),
            verbose=verbose,
        )
    )
    return _finalize_evals(
        runs,
        run_dir,
        time.monotonic() - started,
        dashboard_shown=_console.is_terminal and not verbose,
    )


@eval_app.command("suite")
def suite(
    manifest_path: Path = typer.Argument(
        ..., help="Manifest YAML listing bots + their scenarios (scripted, or simulations)."
    ),
    pattern: str = typer.Option(
        None, "-p", "--pattern", help="Only entries whose name or bot path contains this."
    ),
    scenario: str = typer.Option(None, "-s", "--scenario", help="Only this scenario name."),
    kind: EvalKind = typer.Option(None, "-k", "--kind", help="Only scenarios of this kind."),
    name: str = typer.Option(
        None, "-n", "--name", help="Run subdir name under runs_dir (default a timestamp)."
    ),
    runs_dir: Path = typer.Option(
        None,
        "--runs-dir",
        help="Output base, overriding the manifest's runs_dir (a <name>/ subdir with "
        "logs/ and recordings/ is created under it; default eval-runs).",
    ),
    bots_dir: Path = typer.Option(None, "--bots-dir", help="Override manifest bots_dir."),
    scenarios_dir: Path = typer.Option(
        None, "--scenarios-dir", help="Override manifest scenarios_dir."
    ),
    concurrency: int = typer.Option(
        None, "-c", "--concurrency", help="Override manifest concurrency."
    ),
    repeat: int = typer.Option(
        None,
        "-r",
        "--repeat",
        help="Run each (bot, scenario) this many times, to measure flakiness, and "
        "each simulation this many times instead of its own runs (1 included); a "
        "repeated sweep reports rates and exits 0. Attempts run attempt-major across "
        "bots and each writes its own logs.",
    ),
    base_port: int = typer.Option(None, "--base-port", help="Override manifest base_port."),
    cache_dir: str = typer.Option(None, "--cache-dir", help="Override manifest cache_dir."),
    no_cache: bool = typer.Option(
        False,
        "--no-cache",
        help="Disable the user-audio cache: re-synthesize every turn (no reads or writes).",
    ),
    timeout: int = typer.Option(
        60,
        "-t",
        "--timeout",
        help="Default per-expectation timeout in seconds (for expectations without their own "
        "within_ms).",
    ),
    spawn: str = typer.Option(None, "--spawn", help="Override manifest spawn template."),
    python: str = typer.Option(None, "--python", help="Override manifest python interpreter."),
    record: bool = typer.Option(False, "--record", help="Record conversation audio."),
    audio: bool = typer.Option(False, "-a", "--audio", help="Deprecated: use --record."),
    debug: bool = typer.Option(
        False,
        "-d",
        "--debug",
        help="Also save <run>.debug.log with the harness's full per-pipeline logs.",
    ),
) -> None:
    """Spawn the bots in a manifest and run their scenarios concurrently.

    The same run as ``pipecat eval run <manifest>``, which takes the same flags.
    \f

    Deprecated options:

        audio: Record conversation audio.

            .. deprecated:: 1.18.0
                Use ``record`` (``--record``) instead. Will be removed in 2.0.0.
    """  # noqa: D301
    if audio:
        warn_deprecated(
            "`--audio` is deprecated since 1.18.0 and will be removed in 2.0.0. "
            "Use `--record` instead."
        )
        record = True
    exit_code = _run_manifest(
        manifest_path,
        pattern=pattern,
        scenario=scenario,
        kind=kind,
        name=name,
        runs_dir=runs_dir,
        bots_dir=bots_dir,
        scenarios_dir=scenarios_dir,
        concurrency=concurrency,
        repeat=repeat,
        base_port=base_port,
        cache_dir=cache_dir,
        no_cache=no_cache,
        timeout=timeout,
        spawn=spawn,
        python=python,
        record=record,
        debug=debug,
    )
    raise typer.Exit(code=exit_code)
