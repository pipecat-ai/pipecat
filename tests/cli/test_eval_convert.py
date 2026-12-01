#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for ``pipecat eval convert`` and ``run`` handed a conversation recording."""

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


class TestEvalConvert(unittest.TestCase):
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
                eval_app, ["convert", str(self.conversation), "-o", str(self.output), *args]
            )
        return result, drafting

    def test_scripted_default(self):
        llm = FakeLLM(json.dumps({"criteria": ["greets", "offers Friday at seven"]}))
        result, drafting = self.invoke(llm)
        self.assertEqual(result.exit_code, 0, result.output)
        drafting.assert_called_once_with(None)
        data = yaml.safe_load(self.output.read_text())
        self.assertEqual([s["name"] for s in data["scenarios"]], ["replay"])
        self.assertIn(f"pipecat eval run {self.output} --bot <your_bot>.py", result.output)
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
                eval_app, ["convert", str(self.conversation), "-o", str(self.output)]
            )
        self.assertEqual(result.exit_code, 2)
        self.assertFalse(self.output.exists())

    def test_malformed_conversation_is_bad_parameter(self):
        self.conversation.write_text("{}")
        result, _ = self.invoke(FakeLLM())
        self.assertEqual(result.exit_code, 2)
        self.assertFalse(self.output.exists())

    def test_output_required(self):
        result = CliRunner().invoke(eval_app, ["convert", str(self.conversation)])
        self.assertEqual(result.exit_code, 2)

    def test_import_command_gone(self):
        result = CliRunner().invoke(
            eval_app, ["import", str(self.conversation), "-o", str(self.output)]
        )
        self.assertEqual(result.exit_code, 2)
        self.assertFalse(self.output.exists())


class TestRunRecording(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)
        self.conversation = self.base / "call.conversation.json"
        self.conversation.write_text(json.dumps(CONVERSATION))
        self.draft = self.base / "call.repro.yaml"
        self.bot = self.base / "bot.py"
        self.bot.write_text("")

    def tearDown(self):
        self._tmp.cleanup()

    def invoke(self, *args, llm=None):
        llm = llm or FakeLLM(json.dumps({"criteria": ["greets", "offers Friday at seven"]}))
        with (
            mock.patch("pipecat.cli.commands.eval.drafting_llm", return_value=llm) as drafting,
            mock.patch("pipecat.cli.commands.eval.spawn_bot") as spawn,
            mock.patch("pipecat.cli.commands.eval._run_scenarios_all") as run_all,
        ):
            result = CliRunner().invoke(eval_app, ["run", *args])
        return result, drafting, spawn, run_all

    def test_drafts_and_stops(self):
        result, drafting, spawn, run_all = self.invoke(str(self.conversation))
        self.assertEqual(result.exit_code, 0, result.output)
        drafting.assert_called_once_with(None)
        spawn.assert_not_called()
        run_all.assert_not_called()
        data = yaml.safe_load(self.draft.read_text())
        self.assertEqual([s["name"] for s in data["scenarios"]], ["replay"])
        self.assertIn(str(self.draft), result.output)
        self.assertIn("Review every drafted assertion", result.output)
        self.assertIn(f"pipecat eval run {self.draft}\n", result.output)

    def test_follow_up_names_bot(self):
        result, _, spawn, run_all = self.invoke(str(self.conversation), "--bot", str(self.bot))
        self.assertEqual(result.exit_code, 0, result.output)
        spawn.assert_not_called()
        run_all.assert_not_called()
        self.assertIn(f"pipecat eval run {self.draft} --bot {self.bot}", result.output)

    def test_existing_draft_not_overwritten(self):
        self.draft.write_text("keep me\n")
        result, drafting, _, _ = self.invoke(str(self.conversation))
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("pipecat eval convert", result.output)
        self.assertIn("-o", result.output)
        self.assertEqual(self.draft.read_text(), "keep me\n")
        drafting.assert_not_called()

    def test_recording_mixed_with_scenarios(self):
        scenario = self.base / "s.yaml"
        scenario.write_text("name: s\nturns:\n  - user: hi\n")
        result, drafting, _, _ = self.invoke(str(self.conversation), str(scenario))
        self.assertEqual(result.exit_code, 2, result.output)
        self.assertFalse(self.draft.exists())
        drafting.assert_not_called()

    def test_llm_failure_exits_1_without_file(self):
        result, _, _, _ = self.invoke(
            str(self.conversation), llm=FakeLLM(ConnectionError("refused"))
        )
        self.assertEqual(result.exit_code, 1)
        self.assertIn("refused", result.output)
        self.assertFalse(self.draft.exists())


if __name__ == "__main__":
    unittest.main()
