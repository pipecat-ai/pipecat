#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Scenario files for Pipecat behavioral evaluations, of every kind.

A scenario describes one conversation to hold with a bot and how to judge it.
A file holds one or more of them under ``scenarios:``, each with a ``name:``,
and a scenario's keys say which kind it is:

``turns:``
    a *scripted* scenario: the user's turns are written out, each with the
    events expected back from the bot (:mod:`pipecat.evals.script`).

``persona:``
    a *simulated* scenario, a simulation for short: an LLM plays a caller with a
    goal, and a judge reads the whole conversation
    (:mod:`pipecat.evals.simulation`).

``success:``, with neither of the above
    a *rubric*: what a simulation is judged on, without the caller, to judge a
    conversation the harness didn't drive, such as a production call
    (:class:`~pipecat.evals.simulation.EvalRubric`). It has nothing to run, so
    ``pipecat eval run`` skips it.

They carry the same ``user:`` and ``judge:`` blocks
(:mod:`pipecat.evals.scenario_config`), a rubric only the judge's. A file is
read by a ``SafeLoader`` that resolves only plain-decimal integers, so a DTMF ``012`` keeps its digits, with
an ``!include <path>`` tag that splices in another YAML file relative to the
including one, so files can share their ``user:`` and ``judge:`` blocks.

A path that is not beside the including file is looked up on the *include
search path*: the directories given to :meth:`EvalScenarioFile.load`
(``pipecat eval``'s ``--include-dir``, a manifest's ``include_dirs:``), then
those in :data:`INCLUDE_PATH_ENV`, separated like ``PATH``. Scenarios kept apart
from the blocks they share, such as a bot's scenarios in the bot's repository
and a judge kept with the tooling that runs them, include those blocks by name::

    judge: !include judge_text.yaml      # found on the include search path

Either kind may carry ``bot_data:``, a mapping the harness hands the bot for
that scenario: right after the handshake it sends an ``eval-scenario`` RTVI
client message whose data is ``{"scenario": <name>, "bot_data": <mapping>}``
(:data:`~pipecat.evals.serializer.EVAL_SCENARIO_MESSAGE_TYPE`). The eval
transport passes it through, so the bot reads it in its RTVI
``on_client_message`` handler. The harness gives it no meaning. A bot uses it to
set up what the scenario assumes, such as the records a mock backend starts
with, and a bot that does not handle it ignores it. A scenario without
``bot_data:`` sends nothing::

    - name: cancel_booking
      persona: "Mark, cancelling Tuesday's appointment."
      bot_data:
        appointments: [{id: APT_0000, day: Tuesday, status: scheduled}]

Any key a scenario can have may also sit at the top of the file. There it is
the default for every scenario in the file. A scenario that sets the same key
replaces the whole value; nothing is merged, so a ``context:`` is written out in
full, never added to. A scenario is named ``<file name>/<scenario name>``.

Most files hold one scenario. A file holds several when they test one behavior
through many short conversations::

    name: turn_completion
    judge: !include ../judge_text.yaml
    context:
      - role: system
        content: "You are a travel assistant."

    scenarios:
      - name: short_answer
        turns:
          - user: "Japan."
            expect:
              - event: response
      - name: with_history
        context:                      # replaces the file's context
          - role: system
            content: "You are a travel assistant."
          - role: assistant
            content: "Where would you go?"
        turns:
          - user: "Japan."
            expect:
              - event: response

``turns:`` and ``persona:`` may sit at the top too. That is for a file whose
scenarios hold the same conversation and differ in one thing only. Two common
shapes:

The same turns, judged differently. The turns are written once, and each
scenario names its own judge or modality, so every judge sees exactly the same
conversation::

    name: interruption
    turns:
      - user: "Tell me a long story about Paris."
        expect:
          - event: llm_started
      - user: "Actually, what's the capital of Japan?"
        send_after: {event: llm_started, delay_ms: 2000}
        expect:
          - event: bot_interrupted
          - event: response
            eval: "says Tokyo instead of continuing the story"

    scenarios:
      - name: text
        judge: !include ../judge_text.yaml
      - name: audio
        user: !include ../user_audio.yaml
        judge: !include ../judge_audio.yaml

The same caller, with different goals. The persona and what counts as success
are written once, and each scenario gives the caller a different errand::

    name: diner
    persona: "Jamie, calling a restaurant. Friendly and to the point."
    success: "the bot did what the caller asked and confirmed it"

    scenarios:
      - name: book
        goal: "Book a table for two at 6 PM tonight, then end the call."
      - name: cancel
        goal: "Cancel tonight's booking under the name Jamie, then end the call."

The scenarios of a file are independent: each runs on its own, against its
own bot.

A rubric takes the file's defaults like any entry, so a ``persona:`` at the top
of a file makes every entry in it a simulation. Of the file's ``metrics:``, a
rubric takes the judged ones: a measured metric is scored only in a simulation.

.. deprecated:: 1.11.0
    Use a ``scenarios:`` list instead of a scenario's own keys (``turns:`` or
    ``persona:``) at a file's top level. Such a file still loads, as that one
    scenario under the file's ``name:``, with a ``DeprecationWarning``. Will be
    removed in 2.0.0.

This module gathers the public names of every kind, :class:`EvalScenarioFile`
loads a file as the scenarios it holds, and :func:`is_scenario_file` tells a
scenario from a fragment it includes.
"""

import dataclasses
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import yaml

from pipecat.evals.scenario_config import EvalConfigured, _parse_judge_block, describe_config
from pipecat.evals.script import (
    FUNCTION_CALL_EVENTS,
    JUDGEABLE_EVENTS,
    EvalExpectation,
    EvalFunctionCall,
    EvalScenario,
    EvalScriptScenario,
    EvalScriptTurn,
    EvalSendAfter,
    EvalTurn,
    _parse_script,
)
from pipecat.evals.simulation import (
    EvalRubric,
    EvalSimulationMetric,
    EvalSimulationScenario,
    _parse_simulation,
    describe_simulation,
)
from pipecat.utils.deprecation import deprecated, warn_deprecated
from pipecat.utils.yaml import include_loader

__all__ = [
    "FUNCTION_CALL_EVENTS",
    "JUDGEABLE_EVENTS",
    "EvalConfigured",
    "EvalKind",
    "EvalRubric",
    "EvalExpectation",
    "EvalFunctionCall",
    "EvalScenario",
    "EvalScenarioFile",
    "EvalScriptScenario",
    "EvalScriptTurn",
    "EvalSendAfter",
    "EvalSimulationMetric",
    "EvalSimulationScenario",
    "EvalTurn",
    "INCLUDE_PATH_ENV",
    "JURY_FILE",
    "describe_config",
    "describe_simulation",
    "include_search_path",
    "is_scenario_file",
    "jury_search_paths",
    "load_jury",
    "load_scenario_file",
    "with_jury",
]


# Directories, separated by ``os.pathsep``, where an ``!include`` path not found
# beside the including file is looked for, after those a caller passes.
INCLUDE_PATH_ENV = "PIPECAT_EVAL_INCLUDE_PATH"


def include_search_path(include_dirs: Sequence[str | Path] = ()) -> tuple[Path, ...]:
    """The include search path: ``include_dirs``, then :data:`INCLUDE_PATH_ENV`'s directories.

    Args:
        include_dirs: Directories to search first, in order.

    Returns:
        Every directory to try, in order.
    """
    from_env = [d for d in os.environ.get(INCLUDE_PATH_ENV, "").split(os.pathsep) if d]
    return tuple(Path(d) for d in (*include_dirs, *from_env))


class _ScenarioLoader(yaml.SafeLoader):
    """A SafeLoader that reads only plain decimal numbers as ints.

    YAML 1.1 would read ``010`` as octal and ``0x10`` as hex, which rewrites a
    DTMF sequence before the scenario sees it. With those resolvers dropped,
    ``dtmf: 123`` still loads as an int and ``dtmf: 012`` stays a string.
    """


# Strip the inherited int resolvers (which match octal/hex/binary/sexagesimal)
# and register a decimal-only replacement. Underscores stay allowed to match
# YAML's grouping syntax (e.g. ``1_000``); a leading zero (``012``) no longer
# matches, so such tokens load as strings.
_ScenarioLoader.yaml_implicit_resolvers = {
    ch: [(tag, rx) for tag, rx in resolvers if tag != "tag:yaml.org,2002:int"]
    for ch, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
yaml.add_implicit_resolver(
    "tag:yaml.org,2002:int",
    re.compile(r"^[-+]?(?:0|[1-9][0-9_]*)$"),
    list("-+0123456789"),
    Loader=_ScenarioLoader,
)


class EvalKind(StrEnum):
    """The two kinds of scenario, as a run, a session, and a results record name them."""

    SCRIPT = "script"
    SIMULATION = "simulation"


EvalLoadedScenario = EvalScriptScenario | EvalSimulationScenario | EvalRubric


@dataclass
class EvalScenarioFile:
    """A scenario file: what it is called, where it is, and the scenarios it holds.

    Manifests and ``pipecat eval run`` load files through :meth:`load`, so
    every kind of scenario mixes in one list. ``file[name]`` picks a scenario by
    its ``<file name>/<scenario name>``.

    Parameters:
        name: The file's ``name:``.
        path: The file it was read from.
        scenarios: The scenarios it holds, in file order.
    """

    name: str
    path: Path
    scenarios: list[EvalLoadedScenario]

    @classmethod
    def load(cls, path: str | Path, include_dirs: Sequence[str | Path] = ()) -> "EvalScenarioFile":
        """Read a scenario file, parsing each scenario as whichever kind it is.

        A file in the deprecated shape, a scenario's own keys at the top level
        and no ``scenarios:``, loads as that one scenario under the file's
        ``name:`` and warns.

        Args:
            path: Path to a scenario YAML file.
            include_dirs: Directories an ``!include`` not found beside the file
                is looked for in, before :data:`INCLUDE_PATH_ENV`'s.

        Returns:
            The loaded file.

        Raises:
            ValueError: If the file is malformed, or a scenario is of no kind,
                claims to be two, or is invalid for its kind.
            FileNotFoundError: If the path doesn't exist.
        """
        path = Path(path)
        data = _load_mapping(path, include_dirs)
        name = data.get("name")
        if not name or not isinstance(name, str):
            raise ValueError(f"{path}: missing or invalid 'name:' field")

        entries = data.get("scenarios")
        if entries is None:
            warn_deprecated(
                "`top-level turns: or persona:` is deprecated since 1.11.0 and will be "
                "removed in 2.0.0. Use a `scenarios:` list instead. "
                f"Found in {path}.",
                stacklevel=2,
            )
            return cls(name=name, path=path, scenarios=[_scenario_from_mapping(data, path)])

        if not isinstance(entries, list) or not entries:
            raise ValueError(f"{path}: 'scenarios:' must be a non-empty list")
        defaults = {key: value for key, value in data.items() if key != "scenarios"}

        scenarios: list[EvalLoadedScenario] = []
        for idx, entry in enumerate(entries):
            if not isinstance(entry, dict):
                raise ValueError(f"{path}: scenario #{idx} must be a mapping")
            if "scenarios" in entry:
                raise ValueError(
                    f"{path}: scenario #{idx} cannot hold a 'scenarios:' list of its own"
                )
            entry_name = entry.get("name")
            if not entry_name or not isinstance(entry_name, str):
                raise ValueError(f"{path}: scenario #{idx} needs a 'name:'")
            merged = {**defaults, **entry, "name": f"{name}/{entry_name}"}
            scenarios.append(_scenario_from_mapping(merged, path, own=entry))

        names = [scenario.name for scenario in scenarios]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(f"{path}: duplicate scenario names: {', '.join(duplicates)}")
        return cls(name=name, path=path, scenarios=scenarios)

    def __getitem__(self, name: str) -> EvalLoadedScenario:
        """The scenario called ``name``.

        Raises:
            KeyError: If the file holds no scenario of that name.
        """
        for scenario in self.scenarios:
            if scenario.name == name:
                return scenario
        names = ", ".join(scenario.name for scenario in self.scenarios)
        raise KeyError(f"{self.path}: no scenario called {name!r} (has {names})")

    def __iter__(self):
        """Iterate over the scenarios, in file order."""
        return iter(self.scenarios)

    def __len__(self) -> int:
        """How many scenarios the file holds."""
        return len(self.scenarios)


@deprecated(
    "`load_scenario_file` is deprecated since 1.11.0 and will be removed in 2.0.0. "
    "Use `EvalScenarioFile.load` instead."
)
def load_scenario_file(path: str | Path) -> EvalLoadedScenario:
    """Load a file holding one scenario, as whichever kind it is.

    .. deprecated:: 1.11.0
        Use :meth:`EvalScenarioFile.load` instead, which returns every scenario
        a file holds. Will be removed in 2.0.0.

    Args:
        path: Path to a scenario or simulation YAML file.

    Returns:
        The parsed scenario.

    Raises:
        ValueError: If the file holds several scenarios, or is invalid.
    """
    scenarios = EvalScenarioFile.load(path).scenarios
    if len(scenarios) != 1:
        raise ValueError(f"{path}: holds {len(scenarios)} scenarios; use EvalScenarioFile.load()")
    return scenarios[0]


def _load_yaml(path: Path, include_dirs: Sequence[str | Path] = ()):
    """Load a scenario file's YAML, resolving ``!include`` tags beside the file, then on the search path."""
    loader = include_loader(
        path.parent, base=_ScenarioLoader, search_path=include_search_path(include_dirs)
    )
    with path.open(encoding="utf-8") as f:
        return yaml.load(f, loader)


def _load_mapping(path: Path, include_dirs: Sequence[str | Path] = ()) -> dict:
    """Load a scenario file's top-level mapping, resolving ``!include`` tags as :func:`_load_yaml` does.

    Raises:
        ValueError: If the file isn't valid YAML, or its top level is not a mapping.
    """
    try:
        data = _load_yaml(path, include_dirs)
    except yaml.YAMLError as e:
        raise ValueError(f"{path}: not valid YAML: {e}") from e
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    return data


def _scenario_from_mapping(data: dict, path: Path, own: dict | None = None) -> EvalLoadedScenario:
    """Parse one scenario's mapping as a simulation (``persona:``), a script (``turns:``), or a rubric (``success:``).

    ``own`` is the entry's keys without the file's defaults, ``None`` when the
    mapping is all the entry's own. A rubric that takes its ``metrics:`` from
    the file leaves out the measured ones, which only a simulation can score; a
    measured metric the rubric lists itself is refused.
    """
    if "persona" in data and "turns" in data:
        raise ValueError(
            f"{path}: a scenario is scripted ('turns:') or a simulation ('persona:'), not both"
        )
    if "persona" in data:
        return _parse_simulation(data, path)
    if "turns" in data:
        return _parse_script(data, path)
    if "success" in data:
        if own is not None and "metrics" not in own:
            judged = [
                m for m in data.get("metrics") or [] if not (isinstance(m, dict) and "measure" in m)
            ]
            data = {**data, "metrics": judged}
        return EvalRubric.from_dict(data, source=path)
    raise ValueError(
        f"{path}: a scenario needs 'turns:' (scripted), 'persona:' (a simulation), or "
        "'success:' (a rubric)"
    )


def is_scenario_file(path: str | Path, include_dirs: Sequence[str | Path] = ()) -> bool:
    """Whether a YAML file is a scenario of either kind, rather than a fragment one includes.

    Every scenario file is a mapping with a ``name:``; an included fragment is
    a mapping without one, or not a mapping at all (a turns list). A file that
    does not parse counts as a scenario, so loading it reports the error
    instead of a directory run skipping it silently.

    Args:
        path: Path to a YAML file.
        include_dirs: The include search path's first directories, as for
            :meth:`EvalScenarioFile.load`.

    Returns:
        True unless the file parses to something other than a mapping with a ``name``.
    """
    try:
        data = _load_yaml(Path(path), include_dirs)
    except (OSError, yaml.YAMLError):
        return True
    return isinstance(data, dict) and "name" in data


# The judge block ``--jury`` swaps in: a ``judge:`` whose ``transcription:`` lists the ears.
JURY_FILE = "jury_audio.yaml"


def jury_search_paths(scenario_path: Path, cwd: Path | None = None) -> list[Path]:
    """Where ``--jury`` looks for :data:`JURY_FILE`, nearest first.

    The scenario file's directory, then each parent up to and including the
    working directory; a scenario outside the working directory has its own
    directory searched alone.

    Args:
        scenario_path: The scenario file.
        cwd: The working directory; the process's when ``None``.

    Returns:
        The candidate jury file paths, in search order.
    """
    cwd = (cwd or Path.cwd()).resolve()
    directory = scenario_path.resolve().parent
    if not directory.is_relative_to(cwd):
        return [directory / JURY_FILE]
    paths = [directory / JURY_FILE]
    while directory != cwd:
        directory = directory.parent
        paths.append(directory / JURY_FILE)
    return paths


def load_jury(
    path: Path, include_dirs: Sequence[str | Path] = ()
) -> tuple[dict | list[dict], dict]:
    """Read a jury file into ``(transcriber, judge eval config)``.

    Args:
        path: The jury file, a ``judge:`` block with ``modality: audio``.
        include_dirs: The include search path's first directories, as for
            :meth:`EvalScenarioFile.load`.

    Returns:
        The ``transcription:`` value and the ``eval:`` config.

    Raises:
        ValueError: If the file is not an audio-modality judge block.
    """
    bot_audio, transcriber, judge = _parse_judge_block(_load_mapping(path, include_dirs), path)
    if not bot_audio or transcriber is None:
        raise ValueError(f"{path}: a jury file needs 'modality: audio' and 'transcription:'")
    return transcriber, judge


def with_jury(
    scenario: EvalScriptScenario, transcriber: dict | list[dict], judge: dict
) -> EvalScriptScenario:
    """The audio-modality ``scenario`` with its ``judge:`` block replaced by a jury file's.

    Args:
        scenario: A scripted scenario that judges the bot's audio.
        transcriber: The jury file's ``transcription:`` value.
        judge: The jury file's ``eval:`` config.

    Returns:
        A copy of the scenario judged by the jury.
    """
    return dataclasses.replace(scenario, transcriber=transcriber, judge=judge)
