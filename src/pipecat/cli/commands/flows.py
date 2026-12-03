#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""``pipecat flows`` typer commands, mounted by :mod:`pipecat.cli.main`.

Each loads a :class:`~pipecat.flows.graph.NodeRegistry` by its import path and
writes out what :mod:`pipecat.flows.graph` gives for it.
"""

import json
import os
import pkgutil
import sys
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any

import typer

if TYPE_CHECKING:
    from pipecat.flows.graph import NodeRegistry

flows_app = typer.Typer(
    name="flows",
    help="Tools for Pipecat Flows drawn as graphs of typed nodes",
    no_args_is_help=True,
)

_REGISTRY_HELP = "The registry, as module:name, such as nodes:REGISTRY."
_REGISTRY_HINT = "'MODULE:REGISTRY'"


@flows_app.callback()
def _flows_callback() -> None:
    """Make ``flows`` a command group, however many commands it has."""


def _registry(target: str) -> "NodeRegistry":
    """Import the registry ``target`` names, from the working directory as Python would."""
    # Imported here so the rest of the CLI doesn't import Flows to start up.
    from pipecat.flows.graph import NodeRegistry

    if ":" not in target:
        raise typer.BadParameter(
            f"give it as module:name, not {target!r}", param_hint=_REGISTRY_HINT
        )
    # A console script's path starts at its own folder; `python -m` would start here.
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())
    try:
        registry = pkgutil.resolve_name(target)
    except Exception as error:
        raise typer.BadParameter(
            f"can't load {target}: {error}", param_hint=_REGISTRY_HINT
        ) from error
    if not isinstance(registry, NodeRegistry):
        raise typer.BadParameter(f"{target} isn't a NodeRegistry", param_hint=_REGISTRY_HINT)
    return registry


def _canonical(text: str) -> Any:
    """A JSON document as a value equal only to the same document.

    Layout, key order and how a number is written don't count: JSON has one
    number type, so ``3`` and ``3.0`` match, compared exactly as decimals. A
    value's type does, so ``false`` never matches ``0``.
    """
    return _typed(json.loads(text, parse_float=Decimal, parse_int=Decimal))


def _typed(value: Any) -> Any:
    """``value`` with each part paired with its JSON type."""
    if isinstance(value, dict):
        return "object", {key: _typed(item) for key, item in value.items()}
    if isinstance(value, list):
        return "array", [_typed(item) for item in value]
    return type(value).__name__, value


@flows_app.command("catalog")
def catalog_command(
    target: str = typer.Argument(..., metavar="MODULE:REGISTRY", help=_REGISTRY_HELP),
    output: Path | None = typer.Option(
        None, "-o", "--output", help="Write the catalog to this file rather than to stdout."
    ),
    check: bool = typer.Option(
        False, "--check", help="Write nothing; exit 1 if the -o file isn't the registry's catalog."
    ),
) -> None:
    """Write a registry's NodeCatalog as JSON, for an editor or a coding agent to draw graphs with.

    Run it as the bot is built, and with --check in CI to fail a build whose
    kept catalog doesn't match its node types.
    """
    text = _registry(target).catalog().model_dump_json(indent=2) + "\n"
    if check:
        if output is None:
            raise typer.BadParameter(
                "needs the file to compare, given as -o", param_hint="'--check'"
            )
        try:
            current = _canonical(output.read_text(encoding="utf-8")) == _canonical(text)
        except (OSError, ValueError, RecursionError):
            current = False
        if not current:
            typer.echo(
                f"{output} is out of date; run `pipecat flows catalog {target} -o {output}`",
                err=True,
            )
            raise typer.Exit(code=1)
        typer.echo(f"{output} is up to date")
    elif output is None:
        typer.echo(text, nl=False)
    else:
        output.write_text(text, encoding="utf-8")
        typer.echo(f"wrote {output}")


@flows_app.command("check")
def check_command(
    target: str = typer.Argument(..., metavar="MODULE:REGISTRY", help=_REGISTRY_HELP),
    graphs: list[Path] = typer.Argument(
        ..., metavar="GRAPH.json...", help="Graph documents to check.", exists=True, dir_okay=False
    ),
) -> None:
    """Check graph documents against a registry, printing each one's issues as JSON.

    Prints an object of each file's GraphIssue list, empty for a graph that is
    right, and exits 1 when any graph has issues.
    """
    from pipecat.flows.graph import validate_graph

    registry = _registry(target)
    found = {
        str(path): [
            issue.model_dump(mode="json") for issue in validate_graph(path.read_bytes(), registry)
        ]
        for path in graphs
    }
    typer.echo(json.dumps(found, indent=2))
    raise typer.Exit(code=1 if any(found.values()) else 0)
