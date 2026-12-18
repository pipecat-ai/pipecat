#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for ``pipecat eval init``: the hosted judge, its config and the key files."""

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

import yaml
from typer.testing import CliRunner

from pipecat.cli.commands.eval import eval_app
from pipecat.evals.init import ENV_EVAL_EXAMPLE

FILES = ("eval_judge.py", "eval-judge.yaml", ".env.eval.example", ".env.eval")


class TestEvalInit(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name).resolve()
        self._cwd = os.getcwd()
        os.chdir(self.base)

    def tearDown(self):
        os.chdir(self._cwd)
        self._tmp.cleanup()

    def invoke(self, *args):
        return CliRunner().invoke(eval_app, ["init", *args])

    def test_writes_the_judge_its_config_and_the_key_files(self):
        result = self.invoke()
        self.assertEqual(result.exit_code, 0, result.output)
        for name in FILES:
            self.assertTrue((self.base / name).is_file(), name)
            self.assertIn(name, result.output)
        self.assertEqual((self.base / ".env.eval").read_text(), ENV_EVAL_EXAMPLE)
        self.assertIn("--judge-config eval-judge.yaml", result.output)
        self.assertIn("no .gitignore here", result.output)

    def test_the_config_names_the_factories_it_wrote(self):
        self.invoke()
        config = yaml.safe_load((self.base / "eval-judge.yaml").read_text())
        factories = {
            config["judge"]["eval"]["factory"],
            config["judge"]["eval"]["explainer"]["factory"],
            config["simulator"]["factory"],
        }
        spec = importlib.util.spec_from_file_location("eval_judge", self.base / "eval_judge.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for factory in factories:
            module_name, _, name = factory.rpartition(".")
            self.assertEqual(module_name, "eval_judge")
            self.assertTrue(callable(getattr(module, name)), factory)

    def test_the_factories_read_keys_from_env_eval_without_exporting_them(self):
        self.invoke()
        (self.base / ".env.eval").write_text("TYPESAFE_API_KEY=from-file\n")
        spec = importlib.util.spec_from_file_location(
            "eval_judge_keys", self.base / "eval_judge.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        saved = os.environ.pop("TYPESAFE_API_KEY", None)
        try:
            built = module.classifier({"model": "jev-1.13.0"})
            self.assertEqual(type(built).__name__, "JevClassifier")
            self.assertNotIn("TYPESAFE_API_KEY", os.environ)
        finally:
            if saved is not None:
                os.environ["TYPESAFE_API_KEY"] = saved

    def test_existing_files_are_kept_and_env_eval_is_never_replaced(self):
        (self.base / "eval-judge.yaml").write_text("mine\n")
        (self.base / ".env.eval").write_text("OPENAI_API_KEY=secret\n")
        result = self.invoke()
        self.assertEqual((self.base / "eval-judge.yaml").read_text(), "mine\n")
        self.assertIn("--force replaces it", result.output)
        result = self.invoke("--force")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertNotEqual((self.base / "eval-judge.yaml").read_text(), "mine\n")
        self.assertEqual((self.base / ".env.eval").read_text(), "OPENAI_API_KEY=secret\n")
        self.assertIn("never replaced", result.output)

    def test_env_eval_is_gitignored_once(self):
        (self.base / ".gitignore").write_text("__pycache__/")
        self.invoke()
        self.invoke()
        self.assertEqual((self.base / ".gitignore").read_text(), "__pycache__/\n.env.eval\n")

    def test_writes_into_a_given_directory(self):
        result = self.invoke("bot")
        self.assertEqual(result.exit_code, 0, result.output)
        for name in FILES:
            self.assertTrue((self.base / "bot" / name).is_file(), name)
        self.assertIn("(from bot)", result.output)


if __name__ == "__main__":
    sys.exit(unittest.main())
