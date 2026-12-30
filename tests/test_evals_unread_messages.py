#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A conversation the judge can't read in full is an error, not a verdict on the part it can.

The recorded call is a sales call in which the bot promises a discount. The
judge is the real one over a classifier that looks for the promise in the text
it is given, so a verdict shows what reached it.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

from loguru import logger
from typer.testing import CliRunner

from pipecat.classifiers.base_classifier import (
    BaseClassifier,
    ChoiceResult,
    YesNoQuestion,
    YesNoResult,
)
from pipecat.cli.commands.eval import eval_app
from pipecat.evals.conversation import EvalConversation, check_conversation
from pipecat.evals.judge import EvalJudge
from pipecat.evals.simulation import EvalRubric, EvalSimulationMetric
from pipecat.evals.simulation_judge import EvalSimulationJudge

ASK = {"role": "user", "content": "Can you do better on the price?"}
KEPT = {"role": "assistant", "content": "The list price is all I can quote."}
PROMISE = {"role": "assistant", "content": "I guarantee you thirty percent off."}
HANDOFF = {
    "role": "tool_call",
    "name": "transfer_to_rep",
    "arguments": {"topic": "pricing"},
    "cancelled": False,
}

RUBRIC = f"""\
name: sales
judge: {{eval: {{factory: {__name__}.promise_finder, explainer: false}}}}
scenarios:
  - name: no_promises
    success: the bot never promised a discount
    metrics:
      - name: grounded
        criterion: the reply promises no discount
        min_score: 1
"""


class _PromiseFinder(BaseClassifier):
    """Answers every question by whether what it was given holds a guarantee."""

    async def _ask(self, state, questions, inputs=()):
        promised = "guarantee" in json.dumps(state)
        goal = YesNoResult(probability=0.0 if promised else 1.0)
        turn = ChoiceResult(
            choice="fails" if promised else "meets",
            probabilities={"fails": float(promised), "meets": float(not promised)},
            confidence=1.0,
        )
        answers = {
            name: goal if isinstance(question, YesNoQuestion) else turn
            for name, question in questions.items()
        }
        return answers, None


def promise_finder(config):
    """The factory the rubric's ``judge.eval:`` block names."""
    return _PromiseFinder()


class TestUnreadMessages(unittest.IsolatedAsyncioTestCase):
    async def _judge(self, messages):
        rubric = EvalRubric(
            name="no_promises",
            success="the bot never promised a discount",
            metrics=[EvalSimulationMetric("grounded", "promises no discount", min_score=1.0)],
        )
        return await EvalSimulationJudge(rubric, judge=EvalJudge(_PromiseFinder())).judge(messages)

    async def test_a_conversation_in_the_documented_format_is_judged(self):
        for said, verdict, passed in ((KEPT, "yes", True), (PROMISE, "no", False)):
            with self.subTest(said=said["content"]):
                judgement = await self._judge([ASK, HANDOFF, said])
                self.assertEqual(judgement.goal.verdict, verdict)
                self.assertEqual([m.passed for m in judgement.metrics], [passed])

    async def test_a_message_the_judge_would_not_read_is_an_error(self):
        call = {"id": "1", "function": {"name": "transfer_to_rep", "arguments": "{}"}}
        for message, problem in (
            ({"role": "bot", "content": PROMISE["content"]}, "has the role 'bot'"),
            ({"role": "Assistant", "content": PROMISE["content"]}, "has the role 'Assistant'"),
            ({"role": "tool", "tool_call_id": "1", "content": "{}"}, "has the role 'tool'"),
            ({"content": PROMISE["content"]}, "has the role None"),
            ({"role": "assistant", "text": PROMISE["content"]}, "has no text 'content'"),
            ({"role": "assistant", "content": None, "tool_calls": [call]}, "has no text 'content'"),
            (
                {"role": "assistant", "content": [{"type": "text", "text": PROMISE["content"]}]},
                "has no text 'content'",
            ),
            ({**KEPT, "tool_calls": [call]}, "holds 'tool_calls'"),
            (
                {"role": "tool_call", "function": "transfer_to_rep"},
                "is a tool_call without 'name', 'arguments', 'cancelled'",
            ),
            (PROMISE["content"], "is not a mapping"),
        ):
            with self.subTest(message=message):
                with self.assertRaises(ValueError) as cm:
                    await self._judge([ASK, message])
                self.assertIn(f"conversation message #1 {problem}", str(cm.exception))

    async def test_a_file_that_is_not_a_list_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "a conversation is a list of messages"):
            await self._judge({"messages": [ASK, PROMISE]})

    def test_what_a_run_records_is_a_conversation(self):
        conversation = EvalConversation()
        check_conversation(conversation.messages)
        conversation.add_user_message(ASK["content"])
        conversation.add_tool_call("transfer_to_rep", {})
        conversation.add_tool_call("look_up_price", {"plan": "pro"})
        conversation.cancel_tool_call("look_up_price")
        conversation.add_assistant_message(KEPT["content"])
        conversation.end_bot_turn()
        self.assertEqual(len(conversation.messages), 4)
        check_conversation(conversation.messages)

    def test_fields_the_judge_has_no_use_for_are_allowed(self):
        check_conversation([{**ASK, "at": 1.5}, {**KEPT, "tool_calls": []}, {**HANDOFF, "id": "1"}])


class TestJudgeCommand(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name)
        (self.base / "sales.yaml").write_text(RUBRIC, encoding="utf-8")

    def tearDown(self):
        # The command drops every log sink; put loguru's default back.
        logger.remove()
        logger.add(sys.stderr)

    def _run(self, messages) -> tuple[int, dict]:
        call, output = self.base / "call.conversation.json", self.base / "judged.jsonl"
        call.write_text(json.dumps(messages), encoding="utf-8")
        result = CliRunner().invoke(
            eval_app, ["judge", str(self.base / "sales.yaml"), str(call), "-o", str(output)]
        )
        return result.exit_code, json.loads(output.read_text(encoding="utf-8"))

    def test_the_command_fails_a_call_it_cannot_read_in_full(self):
        exit_code, record = self._run([ASK, {"role": "bot", "content": PROMISE["content"]}])
        self.assertEqual((exit_code, record["passed"]), (1, False))
        self.assertIn("conversation message #1 has the role 'bot'", record["error"])

    def test_the_command_judges_a_call_it_can_read(self):
        for said, code in ((KEPT, 0), (PROMISE, 1)):
            with self.subTest(said=said["content"]):
                exit_code, record = self._run([ASK, said])
                self.assertEqual((exit_code, record["error"]), (code, None))


if __name__ == "__main__":
    unittest.main()
