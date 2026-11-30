#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for ``pipecat eval import``."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml
from typer.testing import CliRunner

from pipecat.cli.commands.eval import eval_app

CONVERSATION = [
    {"role": "assistant", "content": "Hi, how can I help?"},
    {"role": "user", "content": "A table for four on Friday, please."},
    {
        "role": "tool_call",
        "name": "check_availability",
        "arguments": {"day": "Friday"},
        "cancelled": False,
    },
    {"role": "assistant", "content": "Friday at seven works."},
]

SIM_DRAFT = json.dumps(
    {
        "persona": "A diner.",
        "goal": "Book Friday.",
        "success": "the bot books Friday",
        "metrics": [{"name": "brevity", "criterion": "replies are short"}],
    }
)


class FakeLLM:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.prompts: list[str] = []

    async def run_inference(
        self, context, max_tokens=None, system_instruction=None, response_schema=None
    ):
        self.prompts.append(context.get_messages()[-1]["content"])
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


class TestEvalImport(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)
        self.conversation = self.base / "call.conversation.json"
        self.conversation.write_text(json.dumps(CONVERSATION))
        self.output = self.base / "booking.yaml"

    def tearDown(self):
        self._tmp.cleanup()

    def invoke(self, llm, *args):
        with mock.patch("pipecat.cli.commands.eval.drafting_llm", return_value=llm) as drafting:
            result = CliRunner().invoke(
                eval_app, ["import", str(self.conversation), "-o", str(self.output), *args]
            )
        return result, drafting

    def test_scripted_default(self):
        llm = FakeLLM(json.dumps({"criteria": ["greets", "offers Friday at seven"]}))
        result, drafting = self.invoke(llm)
        self.assertEqual(result.exit_code, 0, result.output)
        drafting.assert_called_once_with(None)
        data = yaml.safe_load(self.output.read_text())
        self.assertEqual([s["name"] for s in data["scenarios"]], ["replay"])
        self.assertIn(f"pipecat eval run {self.output} --bot bot.py", result.output)
        self.assertIn("booking/replay", result.output)

    def test_both_and_focus(self):
        llm = FakeLLM(json.dumps({"criteria": ["a", "b"]}), SIM_DRAFT)
        result, _ = self.invoke(llm, "--kind", "both", "--focus", "wrong day")
        self.assertEqual(result.exit_code, 0, result.output)
        data = yaml.safe_load(self.output.read_text())
        self.assertEqual([s["name"] for s in data["scenarios"]], ["replay", "simulation"])
        self.assertTrue(all("wrong day" in p for p in llm.prompts))

    def test_judge_config_passed(self):
        judge = self.base / "judge.yaml"
        judge.write_text("name: j\n")
        llm = FakeLLM(SIM_DRAFT)
        result, drafting = self.invoke(llm, "--kind", "simulation", "--judge-config", str(judge))
        self.assertEqual(result.exit_code, 0, result.output)
        drafting.assert_called_once_with(judge)

    def test_unknown_kind(self):
        result, _ = self.invoke(FakeLLM(), "--kind", "nope")
        self.assertNotEqual(result.exit_code, 0)
        self.assertFalse(self.output.exists())

    def test_llm_failure_exits_1_without_file(self):
        result, _ = self.invoke(FakeLLM(ConnectionError("refused")))
        self.assertEqual(result.exit_code, 1)
        self.assertIn("refused", result.output)
        self.assertFalse(self.output.exists())

    def test_bad_judge_config_is_bad_parameter(self):
        with mock.patch(
            "pipecat.cli.commands.eval.drafting_llm", side_effect=ValueError("no judge.eval block")
        ):
            result = CliRunner().invoke(
                eval_app, ["import", str(self.conversation), "-o", str(self.output)]
            )
        self.assertEqual(result.exit_code, 2)
        self.assertFalse(self.output.exists())

    def test_malformed_conversation_is_bad_parameter(self):
        self.conversation.write_text("{}")
        result, _ = self.invoke(FakeLLM())
        self.assertEqual(result.exit_code, 2)
        self.assertFalse(self.output.exists())

    def test_output_required(self):
        result = CliRunner().invoke(eval_app, ["import", str(self.conversation)])
        self.assertEqual(result.exit_code, 2)


if __name__ == "__main__":
    unittest.main()
