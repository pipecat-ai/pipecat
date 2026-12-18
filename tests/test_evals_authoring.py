#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for drafting scenario files from saved conversations."""

import json
import tempfile
import unittest
from pathlib import Path

import yaml

from pipecat.evals import authoring
from pipecat.evals.authoring import (
    DraftError,
    conversation_turns,
    criteria_schema,
    draft_criteria,
    draft_scenario_file,
    draft_simulation,
    drafting_llm,
    is_conversation_file,
    load_conversation,
    render_scenario_file,
    repro_path,
    scripted_scenario,
    simulation_schema,
)
from pipecat.evals.scenario import EvalScenarioFile
from pipecat.evals.script import EvalScriptScenario
from pipecat.evals.simulation import EvalSimulationScenario

USER_FIRST = [
    {"role": "user", "content": "A table for four on Friday, please."},
    {
        "role": "tool_call",
        "name": "check_availability",
        "arguments": {"day": "Friday", "party_size": 4},
        "cancelled": False,
    },
    {"role": "assistant", "content": "Friday at seven works."},
    {"role": "user", "content": "Great, book it."},
    {"role": "assistant", "content": "Booked."},
]

BOT_FIRST = [{"role": "assistant", "content": "Hi, how can I help?"}, *USER_FIRST]


class _TmpDir(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()


class TestConversationTurns(unittest.TestCase):
    def test_user_turns_verbatim(self):
        turns = conversation_turns(USER_FIRST)
        self.assertEqual(
            [t.user for t in turns], ["A table for four on Friday, please.", "Great, book it."]
        )
        self.assertEqual([t.bot for t in turns], ["Friday at seven works.", "Booked."])

    def test_tool_call_attaches_to_its_bot_turn(self):
        turns = conversation_turns(USER_FIRST)
        self.assertEqual(
            turns[0].calls,
            [{"name": "check_availability", "args": {"day": "Friday", "party_size": 4}}],
        )
        self.assertEqual(turns[1].calls, [])

    def test_cancelled_call_dropped(self):
        messages = [
            {"role": "user", "content": "hi"},
            {"role": "tool_call", "name": "f", "arguments": {}, "cancelled": True},
            {"role": "assistant", "content": "hello"},
        ]
        self.assertEqual(conversation_turns(messages)[0].calls, [])

    def test_bot_first_gets_observe_turn(self):
        turns = conversation_turns(BOT_FIRST)
        self.assertIsNone(turns[0].user)
        self.assertEqual(turns[0].bot, "Hi, how can I help?")
        self.assertEqual(len(turns), 3)

    def test_user_turn_without_reply(self):
        turns = conversation_turns(
            [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]
        )
        self.assertEqual([(t.user, t.bot) for t in turns], [("a", None), ("b", None)])

    def test_unknown_role_rejected(self):
        with self.assertRaises(ValueError):
            conversation_turns([{"role": "system", "content": "x"}])

    def test_empty_rejected(self):
        with self.assertRaises(ValueError):
            conversation_turns([])


class TestLoadConversation(_TmpDir):
    def test_loads_list(self):
        path = self.base / "c.conversation.json"
        path.write_text(json.dumps(USER_FIRST))
        self.assertEqual(load_conversation(path), USER_FIRST)

    def test_non_list_rejected(self):
        path = self.base / "c.json"
        path.write_text(json.dumps({"role": "user"}))
        with self.assertRaises(ValueError):
            load_conversation(path)


class TestIsConversationFile(_TmpDir):
    def write(self, name, text):
        path = self.base / name
        path.write_text(text)
        return path

    def test_conversation(self):
        path = self.write("c.conversation.json", json.dumps(USER_FIRST))
        self.assertTrue(is_conversation_file(path))

    def test_any_suffix_by_content(self):
        self.assertTrue(is_conversation_file(self.write("c.txt", json.dumps(USER_FIRST))))

    def test_not_conversations(self):
        cases = {
            "scenario.yaml": "name: s\nturns:\n  - user: hi\n",
            "empty.json": "[]",
            "object.json": "{}",
            "no_role.json": json.dumps([{"content": "hi"}]),
            "mixed.json": json.dumps([{"role": "user", "content": "hi"}, "x"]),
            "broken.json": "[{",
        }
        for name, text in cases.items():
            with self.subTest(name=name):
                self.assertFalse(is_conversation_file(self.write(name, text)))

    def test_missing_or_directory(self):
        self.assertFalse(is_conversation_file(self.base / "nope.json"))
        self.assertFalse(is_conversation_file(self.base))


class TestReproPath(unittest.TestCase):
    def test_paths(self):
        cases = {
            "logs/call.conversation.json": "logs/call.repro.yaml",
            "logs/call.json": "logs/call.repro.yaml",
            "logs/call": "logs/call.repro.yaml",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertEqual(repro_path(Path(source)), Path(expected))


class TestScriptedScenario(unittest.TestCase):
    def test_function_call_expectation(self):
        scenario = scripted_scenario(conversation_turns(USER_FIRST), name="replay")
        first = scenario["turns"][0]
        self.assertEqual(first["user"], "A table for four on Friday, please.")
        self.assertEqual(
            first["expect"][0],
            {
                "event": "function_call",
                "calls": [
                    {"name": "check_availability", "args": {"day": "Friday", "party_size": 4}}
                ],
            },
        )
        self.assertEqual(first["expect"][1]["event"], "response")

    def test_observe_turn_has_no_user(self):
        scenario = scripted_scenario(conversation_turns(BOT_FIRST), name="replay")
        first = scenario["turns"][0]
        self.assertNotIn("user", first)
        self.assertEqual(first["expect"], [{"event": "response"}])

    def test_criteria_become_eval(self):
        turns = conversation_turns(USER_FIRST)
        scenario = scripted_scenario(turns, name="replay", criteria=["offers a time", ""])
        self.assertEqual(scenario["turns"][0]["expect"][1]["eval"], "offers a time")
        self.assertNotIn("eval", scenario["turns"][1]["expect"][0])


class TestRenderScenarioFile(_TmpDir):
    def test_round_trips_as_script(self):
        scenario = scripted_scenario(conversation_turns(BOT_FIRST), name="replay")
        text = render_scenario_file("booking", [scenario], source="logs/x.conversation.json")
        path = self.base / "booking.yaml"
        path.write_text(text)
        data = yaml.safe_load(text)
        self.assertEqual(data["name"], "booking")
        self.assertIn("scenarios", data)
        self.assertNotIn("turns", data)
        loaded = EvalScenarioFile.load(path)
        self.assertEqual(len(loaded), 1)
        self.assertIsInstance(loaded.scenarios[0], EvalScriptScenario)
        self.assertEqual(loaded.scenarios[0].name, "booking/replay")

    def test_header_names_source_and_review_notice(self):
        scenario = scripted_scenario(conversation_turns(USER_FIRST), name="replay")
        text = render_scenario_file("booking", [scenario], source="logs/x.conversation.json")
        header = [line for line in text.splitlines() if line.startswith("#")]
        self.assertTrue(any("logs/x.conversation.json" in line for line in header))
        self.assertTrue(any("review every drafted assertion" in line for line in header))


class FakeLLM:
    """Drafting LLM stand-in: returns canned answers in order and records each call."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls: list[dict] = []

    async def run_inference(
        self, context, max_tokens=None, system_instruction=None, response_schema=None
    ):
        self.calls.append(
            {
                "messages": context.get_messages(),
                "system_instruction": system_instruction,
                "response_schema": response_schema,
            }
        )
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


SIM_DRAFT = json.dumps(
    {
        "persona": "A diner booking for a group.",
        "goal": "Book a table for four on Friday.",
        "success": "the bot booked a table for four on Friday",
        "metrics": [{"name": "brevity", "criterion": "replies are short"}],
    }
)


class TestDraftCriteria(unittest.IsolatedAsyncioTestCase):
    async def test_prompt_payload_and_schema(self):
        llm = FakeLLM(json.dumps({"criteria": ["offers a time", "confirms booking"]}))
        criteria = await draft_criteria(llm, conversation_turns(USER_FIRST), focus="never booked")
        self.assertEqual(criteria, ["offers a time", "confirms booking"])
        call = llm.calls[0]
        self.assertEqual(call["response_schema"], criteria_schema())
        prompt = call["messages"][-1]["content"]
        self.assertIn("A table for four on Friday, please.", prompt)
        self.assertIn("check_availability", prompt)
        self.assertIn("never booked", prompt)
        self.assertIn("exactly 2 strings", prompt)

    async def test_pads_and_trims_to_reply_count(self):
        turns = conversation_turns(USER_FIRST)
        self.assertEqual(
            await draft_criteria(FakeLLM(json.dumps({"criteria": ["a"]})), turns), ["a", ""]
        )
        self.assertEqual(
            await draft_criteria(FakeLLM(json.dumps({"criteria": ["a", "b", "c"]})), turns),
            ["a", "b"],
        )

    async def test_no_json_is_draft_error_after_retries(self):
        llm = FakeLLM("sorry", "sorry", "sorry")
        with self.assertRaises(DraftError):
            await draft_criteria(llm, conversation_turns(USER_FIRST))
        self.assertEqual(len(llm.calls), 3)

    async def test_retry_recovers(self):
        llm = FakeLLM("sorry", json.dumps({"criteria": ["a", "b"]}))
        criteria = await draft_criteria(llm, conversation_turns(USER_FIRST))
        self.assertEqual(criteria, ["a", "b"])
        self.assertEqual(len(llm.calls), 2)

    async def test_first_retry_hook_fires_once(self):
        calls = []
        authoring.on_first_retry = lambda: calls.append(1)
        try:
            llm = FakeLLM("sorry", "sorry", json.dumps({"criteria": ["a", "b"]}))
            await draft_criteria(llm, conversation_turns(USER_FIRST))
            self.assertEqual(calls, [1])
            self.assertIsNone(authoring.on_first_retry)
        finally:
            authoring.on_first_retry = None

    async def test_schema_rejection_falls_back_to_prompted_json(self):
        llm = FakeLLM(
            Exception("Error code: 501 - structured output is unavailable"),
            json.dumps({"criteria": ["offers a time", "confirms booking"]}),
        )
        criteria = await draft_criteria(llm, conversation_turns(USER_FIRST))
        self.assertEqual(criteria, ["offers a time", "confirms booking"])
        self.assertEqual(llm.calls[0]["response_schema"], criteria_schema())
        self.assertIsNone(llm.calls[1]["response_schema"])

    async def test_simulation_schema(self):
        llm = FakeLLM(SIM_DRAFT)
        draft = await draft_simulation(llm, conversation_turns(USER_FIRST))
        self.assertEqual(draft["goal"], "Book a table for four on Friday.")
        self.assertEqual(llm.calls[0]["response_schema"], simulation_schema())

    async def test_simulation_missing_field_is_draft_error(self):
        answer = json.dumps({"persona": "x"})
        with self.assertRaises(DraftError):
            await draft_simulation(FakeLLM(answer, answer, answer), conversation_turns(USER_FIRST))

    async def test_simulation_empty_metrics_retries(self):
        thin = json.dumps({"persona": "x", "goal": "y", "success": "z", "metrics": []})
        llm = FakeLLM(thin, SIM_DRAFT)
        draft = await draft_simulation(llm, conversation_turns(USER_FIRST))
        self.assertEqual(draft["metrics"], [{"name": "brevity", "criterion": "replies are short"}])
        self.assertEqual(len(llm.calls), 2)


class TestDraftScenarioFile(_TmpDir, unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        super().setUp()
        self.conversation = self.base / "c.conversation.json"
        self.conversation.write_text(json.dumps(BOT_FIRST))

    async def test_scripted(self):
        llm = FakeLLM(json.dumps({"criteria": ["greets", "offers a time", "confirms"]}))
        out = await draft_scenario_file(self.conversation, self.base / "booking.yaml", llm=llm)
        loaded = EvalScenarioFile.load(out)
        self.assertEqual([s.name for s in loaded], ["booking/replay"])
        data = yaml.safe_load(out.read_text())
        self.assertEqual(data["scenarios"][0]["turns"][1]["expect"][1]["eval"], "offers a time")

    async def test_both_kinds(self):
        llm = FakeLLM(json.dumps({"criteria": ["greets", "a", "b"]}), SIM_DRAFT)
        out = await draft_scenario_file(
            self.conversation,
            self.base / "booking.yaml",
            kinds=("scripted", "simulation"),
            llm=llm,
        )
        loaded = EvalScenarioFile.load(out)
        self.assertIsInstance(loaded.scenarios[0], EvalScriptScenario)
        self.assertIsInstance(loaded.scenarios[1], EvalSimulationScenario)
        self.assertEqual(loaded.scenarios[1].name, "booking/simulation")

    async def test_unreachable_llm_writes_no_file(self):
        out = self.base / "booking.yaml"
        llm = FakeLLM(json.dumps({"criteria": ["a", "b", "c"]}), ConnectionError("refused"))
        with self.assertRaises(DraftError):
            await draft_scenario_file(
                self.conversation, out, kinds=("scripted", "simulation"), llm=llm
            )
        self.assertFalse(out.exists())

    async def test_unknown_kind(self):
        with self.assertRaises(ValueError):
            await draft_scenario_file(
                self.conversation, self.base / "x.yaml", kinds=("x",), llm=FakeLLM()
            )

    async def test_no_kinds(self):
        with self.assertRaises(ValueError):
            await draft_scenario_file(
                self.conversation, self.base / "x.yaml", kinds=(), llm=FakeLLM()
            )


def make_classifier(config):
    """Factory returning something other than an LLM service."""
    return object()


class TestDraftingLLM(_TmpDir):
    def write(self, text: str) -> Path:
        path = self.base / "judge.yaml"
        path.write_text(text)
        return path

    def test_default(self):
        llm = drafting_llm()
        self.assertEqual(llm.settings.model, "gemma4:12b")
        self.assertEqual(llm.settings.extra, {"reasoning_effort": "high"})

    def test_eval_block(self):
        path = self.write(
            "name: j\njudge:\n  eval:\n    service: ollama\n    model: m1\n"
            "scenarios:\n  - name: a\n    turns: []\n"
        )
        self.assertEqual(drafting_llm(path).settings.model, "m1")

    def test_explainer_preferred(self):
        path = self.write(
            "name: j\nscenarios:\n  - name: a\n    turns: []\n    judge:\n      eval:\n"
            "        factory: tests.test_evals_authoring.make_classifier\n"
            "        explainer:\n          service: ollama\n          model: m2\n"
        )
        self.assertEqual(drafting_llm(path).settings.model, "m2")

    def test_classifier_factory_is_clear_error(self):
        path = self.write(
            "name: j\njudge:\n  eval:\n    factory: tests.test_evals_authoring.make_classifier\n"
            "scenarios:\n  - name: a\n    turns: []\n"
        )
        with self.assertRaisesRegex(ValueError, "not an LLM service"):
            drafting_llm(path)

    def test_no_judge_block(self):
        path = self.write("name: j\nscenarios:\n  - name: a\n    turns: []\n")
        with self.assertRaisesRegex(ValueError, "no judge.eval"):
            drafting_llm(path)


if __name__ == "__main__":
    unittest.main()


PHONE_CALL = [
    {"role": "assistant", "content": "Thanks for calling. How can I help?"},
    {"role": "user", "content": "I need to move my haircut."},
    {"role": "assistant", "content": "What's the phone number on your account?"},
    {"role": "user", "content": "Five five five, one two three, four five six seven."},
    {
        "role": "tool_call",
        "name": "lookup_customer",
        "arguments": {"identifier": "5551234567"},
        "cancelled": False,
    },
    {"role": "assistant", "content": "I can't find you; please call back later."},
    {"role": "user", "content": "Wow."},
    {
        "role": "tool_call",
        "name": "get_appointment",
        "arguments": {"appointment_id": "APT_0000"},
        "cancelled": False,
    },
    {"role": "assistant", "content": "Goodbye."},
]

PHONE_DRAFT = {
    "persona": "Jane, a regular; her phone number is 555-123-4567, said without a country code.",
    "goal": "Move tomorrow's haircut to the afternoon.",
    "success": "the bot found Jane and moved her haircut",
    "metrics": [{"name": "keeps looking", "criterion": "When a lookup misses, the bot retries."}],
}


class TestCallerFacts(unittest.TestCase):
    def test_spoken_digits_compare_with_written_ones(self):
        self.assertEqual(authoring.normalized("Five five five, one-two three"), "555123")
        self.assertEqual(authoring.normalized("555-123"), "555123")

    def test_facts_are_call_arguments_the_caller_said(self):
        # The phone number the caller spoke is a fact; the appointment ID the bot
        # chose itself never came from the caller, so it isn't.
        self.assertEqual(authoring.caller_facts(conversation_turns(PHONE_CALL)), ["5551234567"])

    def test_the_prompt_names_the_facts(self):
        prompt = authoring.simulation_prompt(conversation_turns(PHONE_CALL), "gave up")
        self.assertIn('"5551234567"', prompt)
        self.assertIn("call back", prompt)  # success must not accept a softer failure


class TestSimulationChecks(unittest.IsolatedAsyncioTestCase):
    async def test_a_persona_missing_a_fact_is_redrafted_with_the_reason(self):
        vague = {**PHONE_DRAFT, "persona": "Jane, a regular who gives her phone number."}
        llm = FakeLLM(json.dumps(vague), json.dumps(PHONE_DRAFT))
        draft = await draft_simulation(llm, conversation_turns(PHONE_CALL), "gave up")
        self.assertEqual(draft["persona"], PHONE_DRAFT["persona"])
        retry = llm.calls[1]["messages"][0]["content"]
        self.assertIn("previous answer was rejected", retry)
        self.assertIn('"5551234567"', retry)

    async def test_a_failed_check_is_redrafted_then_kept_for_review(self):
        seen = []

        async def check(draft):
            seen.append(draft["success"])
            return ["the recorded call passes this success"]

        answers = [json.dumps(PHONE_DRAFT)] * 3
        llm = FakeLLM(*answers)
        draft = await draft_simulation(llm, conversation_turns(PHONE_CALL), "gave up", check)
        self.assertEqual(len(seen), 3)  # checked on every attempt
        self.assertIn("recorded call passes", llm.calls[1]["messages"][0]["content"])
        self.assertEqual(draft["review"], ["the recorded call passes this success"])

    async def test_a_passing_check_keeps_the_first_draft(self):
        async def check(draft):
            return []

        llm = FakeLLM(json.dumps(PHONE_DRAFT))
        draft = await draft_simulation(llm, conversation_turns(PHONE_CALL), None, check)
        self.assertNotIn("review", draft)
        self.assertEqual(len(llm.calls), 1)

    def test_review_notes_head_the_file(self):
        text = render_scenario_file("x", [], source="call.json", notes=["simulation: fix it"])
        self.assertIn("# REVIEW: simulation: fix it", text)


class TestPersonaInstruction(unittest.TestCase):
    def test_the_caller_is_told_never_to_invent_details(self):
        from pipecat.evals.persona import EvalPersona

        persona = EvalPersona("Jane, a regular.", "Move her haircut.", llm=FakeLLM())
        self.assertIn("never make one up", persona.instruction)
