#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The import-time version banner is suppressed for the pipecat/pc CLI."""

import subprocess
import sys

import pipecat


def _banner_shown(program: str) -> bool:
    """Whether importing pipecat, in a program run as ``program``, logs the banner."""
    code = f"import sys; sys.argv[0] = {program!r}; import pipecat"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    return f"Pipecat {pipecat.version()}" in result.stderr


def test_banner_suppressed_for_cli_programs():
    for prog in ("pipecat", "pc", "/usr/local/bin/pipecat", "pipecat.exe"):
        assert not _banner_shown(prog), prog


def test_banner_shown_for_bots_and_library_use():
    for prog in ("bot.py", "python", "-c", "pytest", "/path/to/myapp"):
        assert _banner_shown(prog), prog
