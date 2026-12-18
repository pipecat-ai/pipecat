#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""``pipecat eval`` callback behavior: loads the nearest ``.env``, puts cwd on
``sys.path`` so ``factory:`` modules beside the scenarios import."""

import importlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from typer.testing import CliRunner

from pipecat.cli.commands.eval import eval_app


def _invoke_any_subcommand() -> None:
    """Run an eval subcommand, so the setup every subcommand shares runs first.

    A missing manifest stops the subcommand itself right after.
    """
    CliRunner().invoke(eval_app, ["suite", "missing.yaml"])


class TestEvalLoadsDotenv(unittest.TestCase):
    """The root conftest stubs ``load_dotenv`` for the whole session, so the
    check is on the call: the file found walking up from the working directory,
    loaded without overriding the shell."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._cwd = os.getcwd()
        self.base = Path(self._tmp.name).resolve()
        (self.base / ".env").write_text("OPENAI_API_KEY=from-file\n")
        (self.base / "bots").mkdir()
        os.chdir(self.base / "bots")

    def tearDown(self):
        os.chdir(self._cwd)
        self._tmp.cleanup()

    def test_the_nearest_env_file_is_loaded_without_overriding_the_shell(self):
        calls: list[tuple[str, dict]] = []
        with mock.patch(
            "pipecat.cli.commands.eval.load_dotenv",
            side_effect=lambda path, **kw: calls.append((path, kw)) or True,
        ):
            _invoke_any_subcommand()
        self.assertEqual(len(calls), 1)
        path, kwargs = calls[0]
        self.assertEqual(Path(path).resolve(), self.base / ".env")
        self.assertFalse(kwargs.get("override", False))

    def test_env_eval_is_loaded_first_so_its_variables_win(self):
        (self.base / ".env.eval").write_text("TYPESAFE_API_KEY=harness\n")
        calls: list[tuple[str, dict]] = []
        with mock.patch(
            "pipecat.cli.commands.eval.load_dotenv",
            side_effect=lambda path, **kw: calls.append((path, kw)) or True,
        ):
            _invoke_any_subcommand()
        self.assertEqual(
            [Path(path).resolve() for path, _ in calls],
            [self.base / ".env.eval", self.base / ".env"],
        )
        self.assertFalse(any(kw.get("override", False) for _, kw in calls))


class TestEvalPutsCwdOnSysPath(unittest.TestCase):
    """The console script, unlike ``python -m``, starts without cwd on
    ``sys.path``; the callback adds it so a scenario's ``factory:`` dotted
    path (a module in the working directory) imports under both."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._cwd = os.getcwd()
        self._sys_path = list(sys.path)
        os.chdir(self._tmp.name)
        self.cwd = os.getcwd()
        sys.path[:] = [p for p in sys.path if p not in ("", self.cwd)]

    def tearDown(self):
        sys.modules.pop("eval_env_factory_mod", None)
        sys.path[:] = self._sys_path
        os.chdir(self._cwd)
        self._tmp.cleanup()

    def test_cwd_is_prepended_and_a_factory_module_there_imports(self):
        Path("eval_env_factory_mod.py").write_text("MARK = 'here'\n")
        _invoke_any_subcommand()
        self.assertEqual(sys.path[0], self.cwd)
        self.assertEqual(importlib.import_module("eval_env_factory_mod").MARK, "here")

    def test_cwd_already_present_is_not_duplicated(self):
        sys.path.insert(0, self.cwd)
        _invoke_any_subcommand()
        self.assertEqual(sys.path.count(self.cwd), 1)

    def test_empty_string_entry_counts_as_cwd(self):
        sys.path.insert(0, "")
        _invoke_any_subcommand()
        self.assertNotIn(self.cwd, sys.path)
