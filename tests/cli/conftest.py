#
# Copyright (c) 2025-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Pytest configuration for the CLI test suite.

The CLI lives behind the optional ``pipecat-ai[cli]`` extra (typer, rich,
jinja2, questionary, ruff). When that extra is not installed, skip collecting
``tests/cli`` entirely instead of failing collection with ImportErrors, so a
lean ``uv run pytest`` still works. CI installs the ``cli`` extra so these run.
"""

import importlib.util
import subprocess

import pytest

# Skip the whole directory if the CLI dependencies are not available.
if importlib.util.find_spec("questionary") is None:
    collect_ignore_glob = ["*"]


@pytest.fixture(autouse=True)
def _no_real_hub_registration(monkeypatch):
    """Keep `pipecat init` from registering the Context Hub with the real coding agents.

    Every scaffolding path runs the hub's `install`, which edits the developer's own agent
    config, so it succeeds here without running. Other commands run as usual, and tests
    that check registration fake it themselves.
    """
    real_run = subprocess.run

    def _run(args, *a, **kwargs):
        if "pipecat_context_hub" in args:
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
        return real_run(args, *a, **kwargs)

    monkeypatch.setattr(subprocess, "run", _run)
