#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for scenario discovery: roots, listing, and name resolution."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from pipecat.evals.discovery import (
    DiscoveredScenario,
    discover,
    discovery_roots,
    resolve,
)
from pipecat.evals.scenario import is_scenario_file

SCRIPTED = (
    "name: greeting\nscenarios:\n  - name: hello\n    turns: []\n  - name: bye\n    turns: []\n"
)
SIMULATION = (
    "name: booking\nscenarios:\n  - name: table\n    persona: a diner\n"
    "    goal: book a table\n    success: the bot books a table\n"
)
RUBRIC = "name: polite\nscenarios:\n  - name: tone\n    success: the bot is polite\n"
FRAGMENT = "rubric: be nice\n"
LIST_FRAGMENT = "- user: hi\n  expect:\n    - event: response\n"
UNPARSEABLE = "name: [unclosed\n"
MANIFEST = "suite:\n  - bot: bot.py\n    scenarios: [greeting]\n"


class _TmpDir(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name).resolve()

    def tearDown(self):
        self._tmp.cleanup()

    def write(self, rel: str, text: str) -> Path:
        path = self.base / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path


class TestDiscoveryRoots(_TmpDir):
    def test_explicit_dir_wins(self):
        (self.base / "evals").mkdir()
        explicit = self.base / "mine"
        explicit.mkdir()
        self.assertEqual(discovery_roots(explicit, None, cwd=self.base), [explicit])

    def test_default_dirs_when_they_exist(self):
        self.assertEqual(discovery_roots(None, None, cwd=self.base), [])
        (self.base / "scenarios").mkdir()
        self.assertEqual(discovery_roots(None, None, cwd=self.base), [Path("scenarios")])
        (self.base / "evals").mkdir()
        self.assertEqual(
            discovery_roots(None, None, cwd=self.base), [Path("evals"), Path("scenarios")]
        )

    def test_manifest_scenarios_dir_is_added(self):
        (self.base / "evals").mkdir()
        extra = self.base / "suite_scenarios"
        extra.mkdir()
        manifest = SimpleNamespace(scenarios_dir=extra)
        self.assertEqual(discovery_roots(None, manifest, cwd=self.base), [Path("evals"), extra])


class TestDiscover(_TmpDir):
    def test_lists_every_scenario_with_its_kind(self):
        self.write("evals/greeting.yaml", SCRIPTED)
        self.write("evals/sims/booking.yml", SIMULATION)
        self.write("evals/polite.yaml", RUBRIC)
        self.write("evals/judge.yaml", FRAGMENT)
        self.write("evals/manifest.yaml", MANIFEST)
        found = discover([self.base / "evals"])
        self.assertEqual(
            [(d.qualified_name, d.kind) for d in found],
            [
                ("greeting/hello", "scripted"),
                ("greeting/bye", "scripted"),
                ("polite/tone", "rubric"),
                ("booking/table", "simulation"),
            ],
        )
        self.assertTrue(all(isinstance(d, DiscoveredScenario) for d in found))
        self.assertEqual(found[0].file_name, "greeting")
        self.assertEqual(found[0].path, self.base / "evals" / "greeting.yaml")

    def test_broken_file_is_listed_with_its_error(self):
        self.write("evals/broken.yaml", "name: broken\nscenarios: []\n")
        (found,) = discover([self.base / "evals"])
        self.assertEqual(found.kind, "error")
        self.assertEqual(found.qualified_name, "broken")
        self.assertIsNone(found.file_name)
        self.assertIn("non-empty", found.error)

    def test_file_under_two_roots_is_listed_once(self):
        self.write("evals/greeting.yaml", SCRIPTED)
        found = discover([self.base / "evals", self.base / "evals"])
        self.assertEqual(len(found), 2)

    def test_list_fragment_is_skipped(self):
        self.write("evals/greeting.yaml", SCRIPTED)
        self.write("evals/turns/accepted.yaml", LIST_FRAGMENT)
        found = discover([self.base / "evals"])
        self.assertEqual([d.kind for d in found], ["scripted", "scripted"])

    def test_unparseable_yaml_is_listed_as_error(self):
        self.write("evals/bad.yaml", UNPARSEABLE)
        (found,) = discover([self.base / "evals"])
        self.assertEqual(found.kind, "error")
        self.assertEqual(found.qualified_name, "bad")


class TestIsScenarioFile(_TmpDir):
    def test_list_fragment_is_not_a_scenario(self):
        path = self.write("evals/turns/accepted.yaml", LIST_FRAGMENT)
        self.assertFalse(is_scenario_file(path))

    def test_mapping_fragment_is_not_a_scenario(self):
        path = self.write("evals/judge.yaml", FRAGMENT)
        self.assertFalse(is_scenario_file(path))

    def test_unparseable_counts_as_scenario(self):
        path = self.write("evals/bad.yaml", UNPARSEABLE)
        self.assertTrue(is_scenario_file(path))

    def test_named_mapping_is_a_scenario(self):
        path = self.write("evals/greeting.yaml", SCRIPTED)
        self.assertTrue(is_scenario_file(path))


class TestResolve(_TmpDir):
    def setUp(self):
        super().setUp()
        self.greeting = self.write("evals/hi.yaml", SCRIPTED)
        self.booking = self.write("evals/booking.yaml", SIMULATION)
        self.roots = [self.base / "evals"]

    def test_file_by_name_key(self):
        self.assertEqual(resolve("greeting", self.roots), (self.greeting, None))

    def test_file_by_stem(self):
        self.assertEqual(resolve("hi", self.roots), (self.greeting, None))

    def test_file_slash_scenario_selects_one(self):
        self.assertEqual(resolve("greeting/bye", self.roots), (self.greeting, "greeting/bye"))
        self.assertEqual(resolve("hi/bye", self.roots), (self.greeting, "greeting/bye"))

    def test_unknown_points_at_list(self):
        with self.assertRaises(ValueError) as cm:
            resolve("nope", self.roots)
        self.assertIn("nope", str(cm.exception))
        self.assertIn("pipecat eval list", str(cm.exception))

    def test_unknown_scenario_in_known_file(self):
        with self.assertRaises(ValueError) as cm:
            resolve("greeting/nope", self.roots)
        self.assertIn("pipecat eval list", str(cm.exception))

    def test_ambiguous_lists_matches(self):
        other = self.write("evals/more/greeting.yaml", SCRIPTED.replace("greeting", "other"))
        with self.assertRaises(ValueError) as cm:
            resolve("greeting", self.roots)
        message = str(cm.exception)
        self.assertIn("ambiguous", message)
        self.assertIn(str(self.greeting), message)
        self.assertIn(str(other), message)

    def test_broken_file_resolves_by_stem(self):
        broken = self.write("evals/broken.yaml", "name: broken\nscenarios: []\n")
        self.assertEqual(resolve("broken", self.roots), (broken, None))


if __name__ == "__main__":
    unittest.main()
