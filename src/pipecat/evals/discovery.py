#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Find scenario files on disk and resolve scenario names to them.

``pipecat eval list`` prints what :func:`discover` finds, and ``pipecat eval
run`` turns an argument that is not a path into a file (and optionally one of
its scenarios) with :func:`resolve`.

Roots come from :func:`discovery_roots`: an explicit directory, else
``./evals`` and ``./scenarios`` when they exist, plus a manifest's
``scenarios_dir``. Each root is searched recursively for ``.yaml``/``.yml``
scenario files; fragments (no ``name:``, or a non-mapping top level such as a
turns list) and manifests are skipped.
"""

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from pipecat.evals.scenario import (
    EvalRubric,
    EvalScenarioFile,
    EvalSimulationScenario,
    is_scenario_file,
)
from pipecat.evals.suite import SCENARIO_SUFFIXES, is_manifest_file

if TYPE_CHECKING:
    from pipecat.evals.suite import EvalManifest

DEFAULT_ROOTS = ("evals", "scenarios")


@dataclass
class DiscoveredScenario:
    """One scenario found on disk, or a scenario file that failed to load.

    Parameters:
        qualified_name: ``<file name>/<scenario name>``, or the file's stem when
            it failed to load.
        kind: ``scripted``, ``simulation``, ``rubric``, or ``error``.
        path: The file holding the scenario.
        file_name: The file's ``name:``, ``None`` when it failed to load.
        error: Why the file failed to load, ``None`` otherwise.
    """

    qualified_name: str
    kind: str
    path: Path
    file_name: str | None
    error: str | None = None


def discovery_roots(
    explicit: Path | None,
    manifest: "EvalManifest | None",
    cwd: Path | None = None,
) -> list[Path]:
    """Directories to search for scenarios.

    Args:
        explicit: Directory given on the command line; used alone when set.
        manifest: Manifest whose ``scenarios_dir`` is searched too.
        cwd: Directory the default roots are looked up in (default the
            current directory); default roots are returned relative to it.

    Returns:
        Existing directories, in search order, without duplicates.
    """
    if explicit is not None:
        return [explicit]
    base = cwd or Path.cwd()
    roots = [Path(name) for name in DEFAULT_ROOTS if (base / name).is_dir()]
    if manifest is not None:
        extra = Path(manifest.scenarios_dir)
        resolved = {(base / root).resolve() for root in roots}
        if extra.is_dir() and (base / extra).resolve() not in resolved:
            roots.append(extra)
    return roots


def _scenario_paths(roots: list[Path], include_dirs: Sequence[str | Path] = ()) -> list[Path]:
    """Scenario files under ``roots``, sorted per root, each file once."""
    seen: set[Path] = set()
    paths: list[Path] = []
    for root in roots:
        candidates = sorted(
            path for path in root.rglob("*") if path.suffix in SCENARIO_SUFFIXES and path.is_file()
        )
        for path in candidates:
            resolved = path.resolve()
            if (
                resolved in seen
                or is_manifest_file(path)
                or not is_scenario_file(path, include_dirs)
            ):
                continue
            seen.add(resolved)
            paths.append(path)
    return paths


def _kind(scenario) -> str:
    if isinstance(scenario, EvalRubric):
        return "rubric"
    if isinstance(scenario, EvalSimulationScenario):
        return "simulation"
    return "scripted"


def discover(
    roots: list[Path], include_dirs: Sequence[str | Path] = ()
) -> list[DiscoveredScenario]:
    """Every scenario in the scenario files under ``roots``.

    A file that fails to load is listed once, as kind ``error`` with the reason.

    Args:
        roots: Directories to search recursively.
        include_dirs: Directories an ``!include`` not found beside its file is
            looked for in, as for :meth:`EvalScenarioFile.load`.

    Returns:
        The scenarios, in file order within sorted file paths.
    """
    found: list[DiscoveredScenario] = []
    for path in _scenario_paths(roots, include_dirs):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                file = EvalScenarioFile.load(path, include_dirs)
        except (ValueError, FileNotFoundError, yaml.YAMLError) as e:
            found.append(DiscoveredScenario(path.stem, "error", path, None, str(e)))
            continue
        for scenario in file:
            found.append(DiscoveredScenario(scenario.name, _kind(scenario), path, file.name))
    return found


def resolve(
    nameish: str, roots: list[Path], include_dirs: Sequence[str | Path] = ()
) -> tuple[Path, str | None]:
    """Resolve a scenario name to its file and, optionally, one of its scenarios.

    ``nameish`` names a file by its ``name:`` or its filename stem, or one
    scenario as ``<file>/<scenario>`` with either form of the file's name.

    Args:
        nameish: Name to resolve.
        roots: Directories to search.
        include_dirs: Directories an ``!include`` not found beside its file is
            looked for in, as for :meth:`EvalScenarioFile.load`.

    Returns:
        The file's path and the selected scenario's qualified name, or ``None``
        when the whole file is selected.

    Raises:
        ValueError: If nothing matches, or several files do.
    """
    found = discover(roots, include_dirs)

    def names_file(entry: DiscoveredScenario, name: str) -> bool:
        return name in (entry.file_name, entry.path.stem)

    files = sorted({entry.path for entry in found if names_file(entry, nameish)})
    if not files and "/" in nameish:
        file_part, scenario_part = nameish.split("/", 1)
        matches = sorted(
            {
                (entry.path, entry.qualified_name)
                for entry in found
                if names_file(entry, file_part)
                and entry.qualified_name == f"{entry.file_name}/{scenario_part}"
            }
        )
        if len(matches) == 1:
            return matches[0]
        files = [path for path, _ in matches]
    if len(files) == 1:
        return files[0], None
    if files:
        files_text = "\n".join(f"  {path}" for path in files)
        raise ValueError(f"{nameish!r} is ambiguous; it matches:\n{files_text}")
    searched = ", ".join(str(root) for root in roots) or "no scenario directories"
    raise ValueError(
        f"no scenario called {nameish!r} under {searched}; "
        "run `pipecat eval list` to see the names."
    )
