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
from pipecat.evals.judge import JudgeVerdict
from pipecat.evals.simulation_judge import EvalSimulationJudgement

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

    def invoke(self, llm, *args, problems=()):
        """Run convert; the recording check is stubbed to find ``problems``, never a real judge."""
        self.checks = []

        def recording_check(messages, judge, focus):
            self.checks.append({"judge": judge, "focus": focus})

            async def check(draft):
                return list(problems)

            return check

        with (
            mock.patch("pipecat.cli.commands.eval.drafting_llm", return_value=llm) as drafting,
            mock.patch("pipecat.evals.authoring.recording_check", side_effect=recording_check),
        ):
            result = CliRunner().invoke(
                eval_app, ["convert", str(self.conversation), "-o", str(self.output), *args]
            )
        return result, drafting

    def test_the_recording_check_uses_the_judge_config_and_focus(self):
        judge = self.base / "judge.yaml"
        judge.write_text("judge:\n  eval:\n    service: ollama\n")
        llm = FakeLLM(SIM_DRAFT)
        result, _ = self.invoke(
            llm, "--kind", "simulation", "--focus", "wrong day", "--judge-config", str(judge)
        )
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(
            self.checks, [{"judge": {"eval": {"service": "ollama"}}, "focus": "wrong day"}]
        )

    def test_the_judge_configs_blocks_go_into_the_draft(self):
        judge = self.base / "judge.yaml"
        judge.write_text(
            "judge:\n  eval:\n    factory: j.classifier\nsimulator:\n  factory: j.llm\n  model: m\n"
        )
        result, _ = self.invoke(
            FakeLLM(SIM_DRAFT), "--kind", "simulation", "--judge-config", str(judge)
        )
        self.assertEqual(result.exit_code, 0, result.output)
        data = yaml.safe_load(self.output.read_text())
        self.assertEqual(data["judge"], {"eval": {"factory": "j.classifier"}})
        self.assertEqual(data["simulator"], {"factory": "j.llm", "model": "m"})
        self.assertEqual(list(data)[:3], ["name", "judge", "simulator"])  # before scenarios

    def test_a_scripted_only_draft_takes_no_simulator(self):
        judge = self.base / "judge.yaml"
        judge.write_text("judge:\n  eval:\n    factory: j.classifier\nsimulator:\n  model: m\n")
        llm = FakeLLM(json.dumps({"criteria": ["a", "b"]}))
        result, _ = self.invoke(llm, "--judge-config", str(judge))
        self.assertEqual(result.exit_code, 0, result.output)
        data = yaml.safe_load(self.output.read_text())
        self.assertIn("judge", data)
        self.assertNotIn("simulator", data)

    def test_no_check_skips_the_recording_check(self):
        result, _ = self.invoke(FakeLLM(SIM_DRAFT), "--kind", "simulation", "--no-check")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(self.checks, [])

    def test_a_check_still_failing_is_written_for_review(self):
        problem = "the recorded call passes this success"
        llm = FakeLLM(SIM_DRAFT, SIM_DRAFT, SIM_DRAFT)
        result, _ = self.invoke(llm, "--kind", "simulation", "--focus", "x", problems=[problem])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn(f"# REVIEW: simulation: {problem}", self.output.read_text())
        self.assertIn(problem, result.output)

    def test_scripted_default(self):
        llm = FakeLLM(json.dumps({"criteria": ["greets", "offers Friday at seven"]}))
        result, drafting = self.invoke(llm)
        self.assertEqual(result.exit_code, 0, result.output)
        drafting.assert_called_once_with(None)
        data = yaml.safe_load(self.output.read_text())
        self.assertEqual([s["name"] for s in data["scenarios"]], ["replay"])
        self.assertIn(f"pipecat eval run <your_bot>.py --against {self.output}", result.output)
        self.assertIn("booking/replay", result.output)

    def test_both_kinds_and_focus(self):
        llm = FakeLLM(json.dumps({"criteria": ["a", "b"]}), SIM_DRAFT)
        result, _ = self.invoke(
            llm, "--kind", "scripted", "--kind", "simulation", "--focus", "wrong day"
        )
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

    def test_output_defaults_beside_recording(self):
        llm = FakeLLM(json.dumps({"criteria": ["greets"]}))
        with mock.patch("pipecat.cli.commands.eval.drafting_llm", return_value=llm):
            result = CliRunner().invoke(eval_app, ["convert", str(self.conversation)])
        self.assertEqual(result.exit_code, 0, result.output)
        draft = self.base / "call.repro.yaml"
        self.assertTrue(draft.exists())
        self.assertIn(str(draft), result.output)

    def test_existing_default_output_is_bad_parameter(self):
        draft = self.base / "call.repro.yaml"
        draft.write_text("edited by hand\n")
        result = CliRunner().invoke(eval_app, ["convert", str(self.conversation)])
        self.assertEqual(result.exit_code, 2)
        self.assertIn("-o", result.output)
        self.assertEqual(draft.read_text(), "edited by hand\n")

    def test_import_command_gone(self):
        result = CliRunner().invoke(
            eval_app, ["import", str(self.conversation), "-o", str(self.output)]
        )
        self.assertEqual(result.exit_code, 2)
        self.assertFalse(self.output.exists())


SIM_SCENARIO = (
    "name: order\n"
    "scenarios:\n"
    "  - name: sim\n"
    "    persona: A diner.\n"
    "    goal: Book Friday.\n"
    "    success: the bot books Friday\n"
)


class TestRunRecordingSubject(unittest.TestCase):
    """``run <recording> --against <scenario>`` judges the recording."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)
        self.conversation = self.base / "call.conversation.json"
        self.conversation.write_text(json.dumps(CONVERSATION))
        self.scenario = self.base / "order.yaml"
        self.scenario.write_text(SIM_SCENARIO)

    def tearDown(self):
        self._tmp.cleanup()

    def invoke(self, *args, succeeded=True):
        judge = mock.AsyncMock(
            return_value=EvalSimulationJudgement(
                goal=JudgeVerdict(
                    verdict="yes" if succeeded else "no", reason="judged", raw_response=""
                ),
                metrics=[],
            )
        )

        class _Judge:
            """Stand-in for EvalSimulationJudge, deciding every conversation the same way."""

            def __init__(self, simulation, **kwargs):
                pass

            async def judge(self, messages):
                return await judge(messages)

        with mock.patch("pipecat.cli.commands.eval.EvalSimulationJudge", _Judge):
            result = CliRunner().invoke(eval_app, ["run", *args])
        return result, judge

    def test_judged_against_simulation(self):
        result, judge = self.invoke(str(self.conversation), "--against", str(self.scenario))
        self.assertEqual(result.exit_code, 0, result.output)
        judge.assert_awaited_once()
        self.assertIn("1/1 passed", result.output)

    def test_failing_verdict_exits_1(self):
        result, _ = self.invoke(
            str(self.conversation), "--against", str(self.scenario), succeeded=False
        )
        self.assertEqual(result.exit_code, 1, result.output)

    def test_without_against_points_at_convert(self):
        result, judge = self.invoke(str(self.conversation))
        self.assertEqual(result.exit_code, 2, result.output)
        self.assertIn("convert", result.output)
        judge.assert_not_called()

    def test_mixed_with_scenario_arguments(self):
        result, judge = self.invoke(str(self.conversation), str(self.scenario))
        self.assertEqual(result.exit_code, 2, result.output)
        judge.assert_not_called()

    def test_scripted_scenario_rejected(self):
        scripted = self.base / "s.yaml"
        scripted.write_text("name: s\nscenarios:\n  - name: a\n    turns: []\n")
        result, judge = self.invoke(str(self.conversation), "--against", str(scripted))
        self.assertEqual(result.exit_code, 2, result.output)
        judge.assert_not_called()


if __name__ == "__main__":
    unittest.main()
